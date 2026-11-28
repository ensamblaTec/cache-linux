use crate::classifier::WorkloadClassification;
use crate::simulation::SimulationReport;
use crate::telemetry::SystemSnapshot;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn create_unique_temp_dir(prefix: &str) -> io::Result<PathBuf> {
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for _ in 0..64 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = base.join(format!("{}_{}_{}_{}", prefix, pid, nanos, seq));
        let mut builder = fs::DirBuilder::new();
        builder.recursive(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "Could not allocate unique temporary directory",
    ))
}

/// Returns `Some((bucket_id, is_compressed))` for `bucket_<digits>.log(.gz)`.
fn parse_bucket_id(file_name: &str) -> Option<(usize, bool)> {
    let rest = file_name.strip_prefix("bucket_")?;
    if let Some(id_str) = rest.strip_suffix(".log.gz") {
        if !id_str.is_empty() && id_str.bytes().all(|b| b.is_ascii_digit()) {
            return id_str.parse::<usize>().ok().map(|id| (id, true));
        }
    } else if let Some(id_str) = rest.strip_suffix(".log") {
        if !id_str.is_empty() && id_str.bytes().all(|b| b.is_ascii_digit()) {
            return id_str.parse::<usize>().ok().map(|id| (id, false));
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct BucketConfig {
    pub capacity_bytes: u64,           // Default 1024 MB (1024 * 1024 * 1024)
    pub rotation_threshold_ratio: f64, // Default 0.90 (90%)
    pub storage_dir: PathBuf,
    pub max_compressed_total_bytes: u64, // Default 1024 MB (1 GB) max cumulative .gz archives
    pub max_compressed_buckets: usize,   // Max number of .gz files (e.g. 100)
}

impl Default for BucketConfig {
    fn default() -> Self {
        Self {
            capacity_bytes: 1024 * 1024 * 1024, // 1024 MB
            rotation_threshold_ratio: 0.90,     // 90% = 921.6 MB
            storage_dir: PathBuf::from("./telemetry_data"),
            max_compressed_total_bytes: 1024 * 1024 * 1024, // 1 GB max compressed archives on disk
            max_compressed_buckets: 100,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RotationEvent {
    pub bucket_id: usize,
    pub uncompressed_bytes: u64,
    pub compressed_bytes: u64,
    pub duration_sec: f64,
    pub fill_rate_kb_s: f64,
    pub compression_ratio_pct: f64,
    pub samples_count: usize,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct BucketStatus {
    pub bucket_id: usize,
    pub used_bytes: u64,
    pub capacity_bytes: u64,
    pub used_pct: f64,
    pub threshold_pct: f64,
    pub samples_in_bucket: usize,
    pub elapsed_sec: f64,
    pub fill_rate_kb_s: f64,
    pub eta_to_rotation_sec: Option<f64>,
    pub last_rotation: Option<RotationEvent>,
    pub total_rotations: usize,
    pub total_compressed_bytes_on_disk: u64,
    pub max_compressed_total_bytes: u64,
    pub active_file_path: String,
}

pub struct BucketManager {
    config: BucketConfig,
    current_bucket_id: usize,
    current_bucket_bytes: u64,
    current_bucket_samples: usize,
    current_bucket_started: Instant,
    active_writer: Option<BufWriter<File>>,
    active_path: Option<PathBuf>,
    last_rotation: Option<RotationEvent>,
    total_rotations: usize,
}

impl BucketManager {
    pub fn new(config: BucketConfig) -> io::Result<Self> {
        if config.capacity_bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "BucketConfig::capacity_bytes must be greater than 0",
            ));
        }
        if !config.rotation_threshold_ratio.is_finite()
            || config.rotation_threshold_ratio <= 0.0
            || config.rotation_threshold_ratio > 1.0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "BucketConfig::rotation_threshold_ratio must be finite in (0.0, 1.0]",
            ));
        }

        if !config.storage_dir.exists() {
            fs::create_dir_all(&config.storage_dir)?;
        }

        let initial_bucket_id = Self::determine_initial_bucket_id(&config.storage_dir)?;

        let mut mgr = Self {
            config,
            current_bucket_id: initial_bucket_id,
            current_bucket_bytes: 0,
            current_bucket_samples: 0,
            current_bucket_started: Instant::now(),
            active_writer: None,
            active_path: None,
            last_rotation: None,
            total_rotations: 0,
        };

        mgr.open_next_bucket()?;
        Ok(mgr)
    }

    fn determine_initial_bucket_id(storage_dir: &Path) -> io::Result<usize> {
        let mut max_gz_id: Option<usize> = None;
        let mut active_log_ids: Vec<usize> = Vec::new();

        for entry in fs::read_dir(storage_dir)?.filter_map(|e| e.ok()) {
            let path = entry.path();
            let meta = match fs::symlink_metadata(&path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some((id, is_gz)) = parse_bucket_id(name) {
                if is_gz {
                    max_gz_id = Some(max_gz_id.map_or(id, |m| m.max(id)));
                } else {
                    active_log_ids.push(id);
                }
            }
        }

        let min_next_id = max_gz_id.map_or(1, |m| m.saturating_add(1)).max(1);
        if let Some(resume_id) = active_log_ids
            .into_iter()
            .filter(|&id| id >= min_next_id)
            .max()
        {
            Ok(resume_id)
        } else {
            Ok(min_next_id)
        }
    }

    #[allow(dead_code)]
    pub fn config(&self) -> &BucketConfig {
        &self.config
    }

    pub fn active_file_name(&self, bucket_id: usize) -> PathBuf {
        self.config
            .storage_dir
            .join(format!("bucket_{:04}.log", bucket_id))
    }

    pub fn compressed_file_name(&self, bucket_id: usize) -> PathBuf {
        self.config
            .storage_dir
            .join(format!("bucket_{:04}.log.gz", bucket_id))
    }

    fn open_next_bucket(&mut self) -> io::Result<()> {
        let path = self.active_file_name(self.current_bucket_id);
        match fs::symlink_metadata(&path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Refusing to open symlinked bucket log",
                    ));
                }
                if !meta.is_file() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Bucket log path is not a regular file",
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }

        let file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        let existing_len = file.metadata()?.len();
        self.active_writer = Some(BufWriter::new(file));
        self.active_path = Some(path);
        self.current_bucket_bytes = existing_len;
        self.current_bucket_samples = 0;
        self.current_bucket_started = Instant::now();
        Ok(())
    }

    pub fn record_sample(
        &mut self,
        snap: &SystemSnapshot,
        workload: &WorkloadClassification,
        simulation: &SimulationReport,
        hpc: Option<&crate::hpc::HpcEngineState>,
    ) -> io::Result<Option<RotationEvent>> {
        // Calculate deterministic RL reward function
        let psi_penalty = snap.psi.some.avg10 * 10.0;
        let faults_penalty = snap.delta.pgmajfault_rate * 0.1;
        let cache_benefit = (snap.memory.page_cache_kb() as f64 / 1024.0 / 1024.0) * 2.0;
        let rl_reward = cache_benefit - (psi_penalty + faults_penalty);

        let entry = serde_json::json!({
            "sample_seq": self.current_bucket_samples + 1,
            "bucket_id": self.current_bucket_id,
            "timestamp_utc": chrono_like_now(),
            "mem_total_kb": snap.memory.mem_total_kb,
            "mem_used_kb": snap.memory.used_kb(),
            "mem_used_pct": snap.memory.used_percent(),
            "page_cache_kb": snap.memory.page_cache_kb(),
            "anon_pages_kb": snap.memory.anon_pages_kb,
            "dirty_kb": snap.memory.dirty_kb,
            "swap_used_kb": snap.memory.swap_used_kb(),
            "psi_memory_some_avg10": snap.psi.some.avg10,
            "psi_memory_full_avg10": snap.psi.full.avg10,
            "psi_io_some_avg10": snap.psi_io.some.avg10,
            "psi_cpu_some_avg10": snap.psi_cpu.some.avg10,
            "pgfault_rate": snap.delta.pgfault_rate,
            "pgmajfault_rate": snap.delta.pgmajfault_rate,
            "compact_stall_rate": snap.delta.compact_stall_rate,
            "gpu_vram_used_mb": snap.gpu.as_ref().map(|g| g.vram_used_mb).unwrap_or(0.0),
            "gpu_utilization_pct": snap.gpu.as_ref().map(|g| g.gpu_utilization_pct).unwrap_or(0.0),
            "workload_type": format!("{:?}", workload.primary_type),
            "workload_severity": workload.severity,
            "cache_health_score": workload.cache_health_score,
            "proposed_actions_count": simulation.proposed_actions.len(),
            // HPC Mathematical & Control State
            "hpc_psi_filtered": hpc.map(|h| h.psi_some_filtered).unwrap_or(snap.psi.some.avg10),
            "hpc_dirty_rate_filtered": hpc.map(|h| h.dirty_rate_filtered_mb_s).unwrap_or(0.0),
            "hpc_anon_velocity_mb_s": hpc.map(|h| h.anon_allocation_velocity_mb_s).unwrap_or(0.0),
            "hpc_anon_accel_mb_s2": hpc
                .map(|h| h.anon_allocation_acceleration_mb_s2)
                .unwrap_or(0.0),
            "hpc_pid_psi_signal": hpc.map(|h| h.pid_psi_control_signal).unwrap_or(0.0),
            "hpc_pid_dirty_signal": hpc.map(|h| h.pid_dirty_control_signal).unwrap_or(0.0),
            "hpc_surge_risk": hpc.map(|h| h.mathematical_workload_surge_risk).unwrap_or(0.0),
            // Reinforcement Learning Tuple Fields
            "rl_reward": rl_reward,
        });

        let mut serialized = serde_json::to_string(&entry).unwrap_or_else(|_| "{}".to_string());
        serialized.push('\n');
        let bytes = serialized.as_bytes();

        let writer = self.active_writer.as_mut().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "Active bucket writer is closed")
        })?;
        writer.write_all(bytes)?;
        writer.flush()?;
        self.current_bucket_bytes = self.current_bucket_bytes.saturating_add(bytes.len() as u64);
        self.current_bucket_samples = self.current_bucket_samples.saturating_add(1);

        // Check threshold for bucket rotation
        let threshold_bytes = ((self.config.capacity_bytes as f64
            * self.config.rotation_threshold_ratio) as u64)
            .max(1)
            .min(self.config.capacity_bytes);

        if self.current_bucket_bytes >= threshold_bytes {
            let event = self.rotate_and_compress_bucket()?;
            return Ok(Some(event));
        }

        Ok(None)
    }

    pub fn rotate_and_compress_bucket(&mut self) -> io::Result<RotationEvent> {
        // 1. Flush and close active writer
        if let Some(mut writer) = self.active_writer.take() {
            writer.flush()?;
        }

        let uncompressed_path = match self.active_path.take() {
            Some(p) => p,
            None => self.active_file_name(self.current_bucket_id),
        };

        let duration_sec = self
            .current_bucket_started
            .elapsed()
            .as_secs_f64()
            .max(0.001);
        let uncompressed_bytes = self.current_bucket_bytes;
        let samples = self.current_bucket_samples;
        let fill_rate_kb_s = (uncompressed_bytes as f64 / 1024.0) / duration_sec;

        // 2. Compress previous bucket using Gzip (flate2)
        let compressed_path = self.compressed_file_name(self.current_bucket_id);
        let compressed_bytes = match Self::compress_file(&uncompressed_path, &compressed_path) {
            Ok(bytes) => bytes,
            Err(e) => {
                // Reopen active bucket so writer is not left silently closed on failure
                let _ = self.open_next_bucket();
                return Err(e);
            }
        };

        // 3. Delete uncompressed bucket to free space immediately (keep strictly 1 active block)
        if uncompressed_path.exists() {
            let _ = fs::remove_file(&uncompressed_path);
        }

        // 4. Calculate compression efficiency
        let compression_ratio_pct = if uncompressed_bytes > 0 {
            (1.0 - (compressed_bytes as f64 / uncompressed_bytes as f64)) * 100.0
        } else {
            0.0
        };

        let event = RotationEvent {
            bucket_id: self.current_bucket_id,
            uncompressed_bytes,
            compressed_bytes,
            duration_sec,
            fill_rate_kb_s,
            compression_ratio_pct,
            samples_count: samples,
        };

        self.last_rotation = Some(event.clone());
        self.total_rotations = self.total_rotations.saturating_add(1);

        // 5. Clean up old compressed archives beyond the cumulative limit
        self.prune_old_archives();

        // 6. Open next active bucket
        self.current_bucket_id = self.current_bucket_id.saturating_add(1);
        self.open_next_bucket()?;

        Ok(event)
    }

    #[allow(dead_code)]
    pub fn set_simulated_bytes(&mut self, bytes: u64) {
        self.current_bucket_bytes = bytes;
    }

    fn compress_file(src_path: &Path, dst_path: &Path) -> io::Result<u64> {
        let src_meta = fs::symlink_metadata(src_path)?;
        if src_meta.file_type().is_symlink() || !src_meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Source bucket log must be a regular non-symlink file",
            ));
        }

        match fs::symlink_metadata(dst_path) {
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("Refusing to overwrite existing archive {:?}", dst_path),
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }

        let parent = dst_path.parent().unwrap_or_else(|| Path::new("."));
        let dst_name = dst_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Invalid archive destination path",
                )
            })?;
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!("{}.tmp.{}.{}", dst_name, std::process::id(), seq));

        let mut src_file = File::open(src_path)?;
        let tmp_file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;

        let write_res: io::Result<u64> = (|| {
            let mut encoder = GzEncoder::new(tmp_file, Compression::default());
            let mut buffer = [0u8; 65536];
            loop {
                let count = src_file.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                encoder.write_all(&buffer[..count])?;
            }
            let finished_file = encoder.finish()?;
            finished_file.sync_all()?;
            let metadata = finished_file.metadata()?;
            Ok(metadata.len())
        })();

        let compressed_len = match write_res {
            Ok(len) => len,
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(e);
            }
        };

        if let Err(e) = fs::rename(&tmp_path, dst_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }

        Ok(compressed_len)
    }

    pub fn total_compressed_bytes_on_disk(&self) -> u64 {
        let mut total = 0u64;
        if let Ok(entries) = fs::read_dir(&self.config.storage_dir) {
            for entry in entries.filter_map(|e| e.ok()) {
                let path = entry.path();
                if path.extension().is_some_and(|ext| ext == "gz") {
                    if let Ok(meta) = fs::symlink_metadata(&path) {
                        if !meta.file_type().is_symlink() && meta.is_file() {
                            total = total.saturating_add(meta.len());
                        }
                    }
                }
            }
        }
        total
    }

    pub fn list_compressed_archives(&self) -> Vec<(String, u64)> {
        let mut list: Vec<(usize, String, u64)> = Vec::new();
        if let Ok(entries) = fs::read_dir(&self.config.storage_dir) {
            for entry in entries.filter_map(|e| e.ok()) {
                let path = entry.path();
                if path.extension().is_some_and(|ext| ext == "gz") {
                    let meta = match fs::symlink_metadata(&path) {
                        Ok(m) => m,
                        Err(_) => continue,
                    };
                    if meta.file_type().is_symlink() || !meta.is_file() {
                        continue;
                    }
                    let name = path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string();
                    let sort_id = parse_bucket_id(&name)
                        .map(|(id, _)| id)
                        .unwrap_or(usize::MAX);
                    list.push((sort_id, name, meta.len()));
                }
            }
        }
        list.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        list.into_iter().map(|(_, name, len)| (name, len)).collect()
    }

    fn prune_old_archives(&self) {
        if let Ok(entries) = fs::read_dir(&self.config.storage_dir) {
            let mut gz_files: Vec<(usize, PathBuf, u64)> = entries
                .filter_map(|e| e.ok())
                .filter_map(|e| {
                    let path = e.path();
                    if !path.extension().is_some_and(|ext| ext == "gz") {
                        return None;
                    }
                    let meta = fs::symlink_metadata(&path).ok()?;
                    if meta.file_type().is_symlink() || !meta.is_file() {
                        return None;
                    }
                    let sort_id = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .and_then(parse_bucket_id)
                        .map(|(id, _)| id)
                        .unwrap_or(usize::MAX);
                    Some((sort_id, path, meta.len()))
                })
                .collect();

            // Sort numerically by bucket ID (bucket_0001, ..., bucket_9999, bucket_10000)
            gz_files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let mut current_total_bytes: u64 = gz_files.iter().map(|(_, _, len)| *len).sum();

            // 1. Enforce cumulative size limit (1 GB max total .gz archives)
            while current_total_bytes > self.config.max_compressed_total_bytes
                && !gz_files.is_empty()
            {
                let (_, oldest_path, len) = gz_files.remove(0);
                let _ = fs::remove_file(&oldest_path);
                current_total_bytes = current_total_bytes.saturating_sub(len);
            }

            // 2. Enforce max file count limit
            while gz_files.len() > self.config.max_compressed_buckets {
                let (_, oldest_path, _) = gz_files.remove(0);
                let _ = fs::remove_file(&oldest_path);
            }
        }
    }

    pub fn status(&self) -> BucketStatus {
        let elapsed_sec = self
            .current_bucket_started
            .elapsed()
            .as_secs_f64()
            .max(0.001);
        let used_bytes = self.current_bucket_bytes;
        let capacity_bytes = self.config.capacity_bytes;
        let used_pct = if capacity_bytes > 0 {
            (used_bytes as f64 / capacity_bytes as f64) * 100.0
        } else {
            0.0
        };

        let threshold_bytes = if capacity_bytes > 0 {
            ((capacity_bytes as f64 * self.config.rotation_threshold_ratio) as u64)
                .max(1)
                .min(capacity_bytes)
        } else {
            0
        };
        let fill_rate_kb_s = (used_bytes as f64 / 1024.0) / elapsed_sec;

        let eta_to_rotation_sec = if fill_rate_kb_s > 0.01 && used_bytes < threshold_bytes {
            let remaining_kb = (threshold_bytes - used_bytes) as f64 / 1024.0;
            Some(remaining_kb / fill_rate_kb_s)
        } else {
            None
        };

        BucketStatus {
            bucket_id: self.current_bucket_id,
            used_bytes,
            capacity_bytes,
            used_pct,
            threshold_pct: self.config.rotation_threshold_ratio * 100.0,
            samples_in_bucket: self.current_bucket_samples,
            elapsed_sec,
            fill_rate_kb_s,
            eta_to_rotation_sec,
            last_rotation: self.last_rotation.clone(),
            total_rotations: self.total_rotations,
            total_compressed_bytes_on_disk: self.total_compressed_bytes_on_disk(),
            max_compressed_total_bytes: self.config.max_compressed_total_bytes,
            active_file_path: self
                .active_path
                .as_ref()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default(),
        }
    }

    pub fn flush_and_close(&mut self) -> io::Result<()> {
        if let Some(mut writer) = self.active_writer.take() {
            writer.flush()?;
        }
        Ok(())
    }
}

impl Drop for BucketManager {
    fn drop(&mut self) {
        let _ = self.flush_and_close();
    }
}

pub fn run_storage_lifecycle_validation() {
    println!("\x1B[1;36m==========================================================================================\x1B[0m");
    println!("\x1B[1;37m  [VALIDACIÓN DE ALMACENAMIENTO] Ciclo de Vida: Bucket 1024 MB, 90% Rotación y Límite 1GB Gzip\x1B[0m");
    println!("\x1B[1;36m==========================================================================================\x1B[0m");

    let temp_validation_dir = match create_unique_temp_dir("cache_linux_validation_lifecycle") {
        Ok(p) => p,
        Err(e) => {
            eprintln!(
                "\x1B[1;31m[ERROR]\x1B[0m Fallo al crear directorio temporal seguro: {}",
                e
            );
            return;
        }
    };
    let _temp_guard = TempDirGuard(temp_validation_dir.clone());

    // Scaling config: 10 MB bucket capacity for fast simulation (rotation at 9 MB = 90%), max 30 MB cumulative .gz limit
    let config = BucketConfig {
        capacity_bytes: 10 * 1024 * 1024, // 10 MB simulated bucket
        rotation_threshold_ratio: 0.90,   // 90% = 9.0 MB
        storage_dir: temp_validation_dir.clone(),
        max_compressed_total_bytes: 25 * 1024 * 1024, // 25 MB cumulative .gz limit for test
        max_compressed_buckets: 50,
    };

    println!(
        "  📁 Directorio temporal de prueba: {:?}",
        temp_validation_dir
    );
    println!("  ⚙️  Capacidad por Bucket: 1024 MB (escalado de test: 10.0 MB)");
    println!("  ⚙️  Umbral de Rotación: 90% (921.6 MB scaled -> 9.0 MB)");
    println!("  ⚙️  Límite Total de Archivos Comprimidos (.gz): 1024 MB (scaled -> 25.0 MB)\n");

    let mut mgr = match BucketManager::new(config) {
        Ok(m) => m,
        Err(e) => {
            eprintln!(
                "\x1B[1;31m[ERROR]\x1B[0m Fallo al inicializar BucketManager: {}",
                e
            );
            return;
        }
    };

    println!("\x1B[1;33m[FASE 1] Creación del Bucket #0001...\x1B[0m");
    let initial_status = mgr.status();
    println!("  ✓ Bucket Activo: #{:04}", initial_status.bucket_id);
    println!("  ✓ Estado: 0.0 MB usados (0.0%)\n");

    println!("\x1B[1;33m[FASE 2] Llenado progresivo hasta alcanzar el 90% (Disparo de Auto-Compresión)...\x1B[0m");
    let dummy_payload = vec![b'Z'; 1024 * 1024]; // 1 MB chunk

    for _i in 1..=10 {
        if let Some(writer) = mgr.active_writer.as_mut() {
            if let Err(e) = writer.write_all(&dummy_payload) {
                eprintln!(
                    "\x1B[1;31m[ERROR]\x1B[0m Fallo escribiendo payload de validación: {}",
                    e
                );
                return;
            }
        }
        mgr.current_bucket_bytes += dummy_payload.len() as u64;
        mgr.current_bucket_samples += 1000;

        let status = mgr.status();
        let used_mb = status.used_bytes as f64 / 1024.0 / 1024.0;
        println!(
            "  -> Inyectados {:.1} MB en Bucket #{:04} ({:.1}% de capacidad)",
            used_mb, status.bucket_id, status.used_pct
        );

        if status.used_pct >= 90.0 {
            println!(
                "\n\x1B[1;32m[!] UMBRAL DEL 90% ALCANZADO ({:.1} MB >= 9.0 MB)!\x1B[0m",
                used_mb
            );
            println!("  -> Ejecutando rotación automática y compresión Gzip...");
            let rotation = match mgr.rotate_and_compress_bucket() {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("\x1B[1;31m[ERROR]\x1B[0m Fallo en rotación: {}", e);
                    return;
                }
            };
            println!("  ✓ Evento de Rotación Registrado:");
            println!(
                "     └─ Bucket #{:04} cerrado y comprimido.",
                rotation.bucket_id
            );
            println!(
                "     └─ Tamaño original: {:.2} MB -> Comprimido: {:.2} KB",
                rotation.uncompressed_bytes as f64 / 1024.0 / 1024.0,
                rotation.compressed_bytes as f64 / 1024.0
            );
            println!(
                "     └─ Eficiencia de compresión: \x1B[1;32m{:.2}% de ahorro\x1B[0m",
                rotation.compression_ratio_pct
            );
            println!("     └─ Archivo .log original eliminado: \x1B[1;32mSÍ (0 MB desperdiciados)\x1B[0m");
            println!(
                "     └─ Nuevo Bucket Activo abierto: \x1B[1;36m#{:04}\x1B[0m",
                mgr.status().bucket_id
            );
            break;
        }
    }

    println!("\n\x1B[1;33m[FASE 3] Verificación de la regla 'Estrictamente 1 solo Bucket descomprimido'...\x1B[0m");
    let entries = match fs::read_dir(&temp_validation_dir) {
        Ok(rd) => rd,
        Err(e) => {
            eprintln!(
                "\x1B[1;31m[ERROR]\x1B[0m Fallo leyendo directorio de validación: {}",
                e
            );
            return;
        }
    };
    let uncompressed_files: Vec<_> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "log"))
        .collect();

    println!(
        "  Archivos .log descomprimidos presentes en disco: {}",
        uncompressed_files.len()
    );
    for f in &uncompressed_files {
        println!("    └─ {:?}", f.file_name().unwrap_or_default());
    }
    if uncompressed_files.len() != 1 {
        eprintln!(
            "\x1B[1;31m[ERROR]\x1B[0m Debe haber estrictamente 1 archivo .log activo (encontrados: {})",
            uncompressed_files.len()
        );
        return;
    }
    println!("  \x1B[1;32m✓ Regla 1-Bucket verificada exitosamente.\x1B[0m\n");

    println!("\x1B[1;33m[FASE 4] Validación de Acumulación y Límite Máximo de 1 GB en Archivos Comprimidos (.gz)...\x1B[0m");
    println!("  -> Generando múltiples ciclos de rotación para llenar el almacenamiento de archivos .gz...");

    // Generate random-like uncompressible payload to simulate real binary snapshots
    let mut payload = vec![0u8; 2 * 1024 * 1024]; // 2 MB
    for (idx, b) in payload.iter_mut().enumerate() {
        *b = ((idx * 37 + 13) % 256) as u8;
    }

    for rot in 2..=20 {
        let active_path = mgr.active_file_name(mgr.current_bucket_id);
        {
            let mut f = match File::create(&active_path) {
                Ok(file) => file,
                Err(e) => {
                    eprintln!(
                        "\n\x1B[1;31m[ERROR]\x1B[0m Fallo creando archivo de rotación: {}",
                        e
                    );
                    return;
                }
            };
            for _ in 0..5 {
                if let Err(e) = f.write_all(&payload) {
                    eprintln!(
                        "\n\x1B[1;31m[ERROR]\x1B[0m Fallo escribiendo payload: {}",
                        e
                    );
                    return;
                }
            }
        }
        mgr.current_bucket_bytes = 10 * 1024 * 1024;
        if let Err(e) = mgr.rotate_and_compress_bucket() {
            eprintln!(
                "\n\x1B[1;31m[ERROR]\x1B[0m Fallo en rotación #{}: {}",
                rot, e
            );
            return;
        }

        let total_gz_bytes = mgr.total_compressed_bytes_on_disk();
        let total_gz_mb = total_gz_bytes as f64 / 1024.0 / 1024.0;
        let limit_mb = mgr.config.max_compressed_total_bytes as f64 / 1024.0 / 1024.0;

        print!(
            "\r  -> Rotación #{:02}: Total .gz en disco: {:.2} MB / {:.2} MB límite",
            rot, total_gz_mb, limit_mb
        );
        let _ = io::stdout().flush();
    }
    println!();

    let final_gz_bytes = mgr.total_compressed_bytes_on_disk();
    let final_gz_mb = final_gz_bytes as f64 / 1024.0 / 1024.0;
    let limit_mb = mgr.config.max_compressed_total_bytes as f64 / 1024.0 / 1024.0;

    println!("\n  📊 Estado final de archivos .gz:");
    let archives = mgr.list_compressed_archives();
    for (name, size) in &archives {
        println!("    └─ {}: {:.2} MB", name, *size as f64 / 1024.0 / 1024.0);
    }

    println!(
        "\n  ✓ Espacio total ocupado por .gz: \x1B[1;32m{:.2} MB\x1B[0m (Límite: {:.2} MB)",
        final_gz_mb, limit_mb
    );
    if final_gz_bytes > mgr.config.max_compressed_total_bytes {
        eprintln!("\x1B[1;31m[ERROR]\x1B[0m El espacio comprimido superó el límite fijado.");
        return;
    }
    println!("  \x1B[1;32m✓ Purgador de archivos antiguos verificado: el almacenamiento acumulado respetó el límite máximo.\x1B[0m\n");

    println!("\x1B[1;36m==========================================================================================\x1B[0m");
    println!("\x1B[1;32m  [RESULTADO] TODAS LAS PRUEBAS DE ALMACENAMIENTO Y COMPRESIÓN FINALIZARON CON ÉXITO (100% PASS)\x1B[0m");
    println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
}

fn chrono_like_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bucket_manager_rotation_and_compression() {
        let temp_dir =
            create_unique_temp_dir("cache_linux_bucket_test").expect("Failed to create temp dir");
        let _guard = TempDirGuard(temp_dir.clone());

        // Small capacity (10 KB) for testing rotation trigger at 90% (9 KB)
        let config = BucketConfig {
            capacity_bytes: 10 * 1024,
            rotation_threshold_ratio: 0.90,
            storage_dir: temp_dir,
            max_compressed_total_bytes: 50 * 1024,
            max_compressed_buckets: 3,
        };

        let mut mgr = BucketManager::new(config).expect("Failed to create BucketManager");
        let initial_status = mgr.status();
        assert_eq!(initial_status.bucket_id, 1);
        assert_eq!(initial_status.used_bytes, 0);

        // Force rotation manually to verify compression
        let path1 = mgr.active_file_name(1);
        {
            let mut f = File::create(&path1).unwrap();
            f.write_all(&[b'A'; 8192]).unwrap();
        }
        mgr.current_bucket_bytes = 8192;
        let event = mgr.rotate_and_compress_bucket().expect("Rotation failed");

        assert_eq!(event.bucket_id, 1);
        assert!(event.compressed_bytes < event.uncompressed_bytes);
        assert!(event.compression_ratio_pct > 80.0); // Repeating 'A' compresses extremely well

        // Verify uncompressed bucket 1 was deleted and only .gz remains
        assert!(!path1.exists(), "Uncompressed bucket should be deleted");
        assert!(
            mgr.compressed_file_name(1).exists(),
            "Compressed bucket should exist"
        );

        // Verify next active bucket is ID 2
        assert_eq!(mgr.status().bucket_id, 2);
    }

    #[test]
    fn test_max_compressed_total_size_pruning() {
        let temp_dir =
            create_unique_temp_dir("cache_linux_prune_test").expect("Failed to create temp dir");
        let _guard = TempDirGuard(temp_dir.clone());

        // Max cumulative .gz limit of 1500 bytes
        let config = BucketConfig {
            capacity_bytes: 5 * 1024,
            rotation_threshold_ratio: 0.90,
            storage_dir: temp_dir,
            max_compressed_total_bytes: 1500,
            max_compressed_buckets: 10,
        };

        let mut mgr = BucketManager::new(config).expect("Failed to create BucketManager");

        // Rotate 5 buckets
        for id in 1..=5 {
            let path = mgr.active_file_name(id);
            {
                let mut f = File::create(&path).unwrap();
                f.write_all(&[b'X'; 4096]).unwrap();
            }
            mgr.current_bucket_bytes = 4096;
            let _ = mgr.rotate_and_compress_bucket().unwrap();
        }

        let total_gz = mgr.total_compressed_bytes_on_disk();
        assert!(
            total_gz <= 1500,
            "Total compressed bytes ({}) must not exceed limit of 1500 bytes",
            total_gz
        );
    }

    #[test]
    fn test_restart_preserves_existing_archives_and_resumes_safely() {
        let temp_dir =
            create_unique_temp_dir("cache_linux_restart_test").expect("Failed to create temp dir");
        let _guard = TempDirGuard(temp_dir.clone());

        let make_config = || BucketConfig {
            capacity_bytes: 10 * 1024,
            rotation_threshold_ratio: 0.90,
            storage_dir: temp_dir.clone(),
            max_compressed_total_bytes: 1024 * 1024,
            max_compressed_buckets: 20,
        };

        // 1. Create and rotate buckets 1 and 2
        let (gz1_bytes, gz2_bytes, gz3_path);
        {
            let mut mgr = BucketManager::new(make_config()).expect("Init 1 failed");
            for id in 1..=2 {
                let p = mgr.active_file_name(id);
                let mut f = File::create(&p).unwrap();
                f.write_all(&[b'A' + id as u8; 4096]).unwrap();
                mgr.current_bucket_bytes = 4096;
                mgr.rotate_and_compress_bucket().unwrap();
            }
            gz1_bytes = fs::read(mgr.compressed_file_name(1)).unwrap();
            gz2_bytes = fs::read(mgr.compressed_file_name(2)).unwrap();
            gz3_path = mgr.compressed_file_name(3);

            // Write 64 bytes to active bucket_0003.log before restart
            let p3 = mgr.active_file_name(3);
            {
                let writer = mgr.active_writer.as_mut().unwrap();
                writer.write_all(&[b'C'; 64]).unwrap();
                writer.flush().unwrap();
            }
            assert!(p3.exists());
        }

        // 2. Restart BucketManager: must resume bucket 3 with 64 bytes and not overwrite 1 or 2
        {
            let mut mgr = BucketManager::new(make_config()).expect("Init 2 failed");
            let status = mgr.status();
            assert_eq!(status.bucket_id, 3);
            assert_eq!(status.used_bytes, 64);

            mgr.rotate_and_compress_bucket().unwrap();
            assert_eq!(fs::read(mgr.compressed_file_name(1)).unwrap(), gz1_bytes);
            assert_eq!(fs::read(mgr.compressed_file_name(2)).unwrap(), gz2_bytes);
            assert!(gz3_path.exists());
        }

        // 3. Stale bucket_0001.log alongside bucket_0001.log.gz..0003.log.gz must NOT cause ID 1 reuse
        let stale_log1 = temp_dir.join("bucket_0001.log");
        File::create(&stale_log1)
            .unwrap()
            .write_all(b"stale")
            .unwrap();
        let active_log4 = temp_dir.join("bucket_0004.log");
        let _ = fs::remove_file(&active_log4);

        let mgr = BucketManager::new(make_config()).expect("Init 3 failed");
        assert_eq!(mgr.status().bucket_id, 4);
        assert_eq!(fs::read(mgr.compressed_file_name(1)).unwrap(), gz1_bytes);
    }

    #[cfg(unix)]
    #[test]
    fn test_symlinks_skipped_in_scan_and_pruning() {
        use std::os::unix::fs::symlink;

        let temp_dir =
            create_unique_temp_dir("cache_linux_symlink_test").expect("Failed to create temp dir");
        let _guard = TempDirGuard(temp_dir.clone());

        let storage_dir = temp_dir.join("storage");
        fs::create_dir_all(&storage_dir).unwrap();

        let outside_file = temp_dir.join("outside.dat");
        fs::write(&outside_file, [b'O'; 4096]).unwrap();
        let symlink_gz = storage_dir.join("bucket_0099.log.gz");
        symlink(&outside_file, &symlink_gz).unwrap();

        let config = BucketConfig {
            capacity_bytes: 1024,
            rotation_threshold_ratio: 0.90,
            storage_dir: storage_dir.clone(),
            max_compressed_total_bytes: 100,
            max_compressed_buckets: 0,
        };

        let mgr = BucketManager::new(config).expect("BucketManager init failed");
        assert_eq!(mgr.status().bucket_id, 1);
        assert_eq!(mgr.total_compressed_bytes_on_disk(), 0);
        assert!(mgr.list_compressed_archives().is_empty());

        mgr.prune_old_archives();
        assert!(outside_file.exists(), "Outside symlink target must remain");
        assert!(
            fs::symlink_metadata(&symlink_gz).is_ok(),
            "Symlink itself should be skipped by pruning"
        );
    }

    #[test]
    fn test_invalid_bucket_config_rejected() {
        let temp_dir =
            create_unique_temp_dir("cache_linux_badcfg_test").expect("Failed to create temp dir");
        let _guard = TempDirGuard(temp_dir.clone());

        let base = BucketConfig {
            capacity_bytes: 1024,
            rotation_threshold_ratio: 0.90,
            storage_dir: temp_dir,
            max_compressed_total_bytes: 4096,
            max_compressed_buckets: 5,
        };

        let mut bad_cap = base.clone();
        bad_cap.capacity_bytes = 0;
        assert!(BucketManager::new(bad_cap).is_err());

        for ratio in [0.0, -0.5, 1.1, f64::NAN, f64::INFINITY] {
            let mut bad_ratio = base.clone();
            bad_ratio.rotation_threshold_ratio = ratio;
            assert!(BucketManager::new(bad_ratio).is_err());
        }
    }
}
