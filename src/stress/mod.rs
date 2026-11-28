use std::fs::File;
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

pub const MAX_STRESS_MEMORY_MB: usize = 32768;
const STRESS_CHUNK_SIZE_BYTES: usize = 64 * 1024 * 1024;
static STRESS_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct StressConfig {
    pub memory_mb: usize,
    pub duration_secs: u64,
    pub write_dirty_files: bool,
}

pub struct TempStressDirGuard {
    dir: PathBuf,
}

impl TempStressDirGuard {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    #[cfg(test)]
    pub fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for TempStressDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub fn compute_chunk_sizes(memory_mb: usize) -> Result<Vec<usize>, String> {
    if memory_mb == 0 {
        return Ok(Vec::new());
    }
    let capped_mb = memory_mb.min(MAX_STRESS_MEMORY_MB);
    let total_bytes = capped_mb
        .checked_mul(1024 * 1024)
        .ok_or_else(|| "Desbordamiento al calcular memoria de estrés".to_string())?;
    let full_chunks = total_bytes / STRESS_CHUNK_SIZE_BYTES;
    let remainder = total_bytes % STRESS_CHUNK_SIZE_BYTES;
    let mut chunks = vec![STRESS_CHUNK_SIZE_BYTES; full_chunks];
    if remainder > 0 {
        chunks.push(remainder);
    }
    Ok(chunks)
}

pub fn create_secure_stress_file(base_dir: &Path) -> std::io::Result<(PathBuf, PathBuf, File)> {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    for _ in 0..16 {
        let seq = STRESS_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base_dir.join(format!("cache_linux_stress_{}_{}_{}", pid, nanos, seq));
        let mut dir_builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            dir_builder.mode(0o700);
        }
        match dir_builder.create(&dir) {
            Ok(()) => {
                let file_path = dir.join("stress.bin");
                let mut opts = std::fs::OpenOptions::new();
                opts.write(true).create_new(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    opts.mode(0o600);
                }
                match opts.open(&file_path) {
                    Ok(file) => return Ok((dir, file_path, file)),
                    Err(e) => {
                        let _ = std::fs::remove_dir_all(&dir);
                        return Err(e);
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }

    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "No se pudo crear directorio temporal único para stress test",
    ))
}

pub struct MemoryStressTester;

impl MemoryStressTester {
    pub fn run(config: &StressConfig) {
        let effective_mb = config.memory_mb.min(MAX_STRESS_MEMORY_MB);
        let chunk_sizes = match compute_chunk_sizes(config.memory_mb) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("\x1B[1;31m[ERROR STRESS]\x1B[0m {}", e);
                return;
            }
        };

        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("\x1B[1;37m  💥 CACHE-LINUX | GENERADOR DE ESTRÉS DE MEMORIA & PRUEBA DE PRESIÓN EN VIVO\x1B[0m");
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        if config.memory_mb > MAX_STRESS_MEMORY_MB {
            eprintln!(
                "  [AVISO] Memoria solicitada ({} MB) acotada al límite seguro de {} MB.",
                config.memory_mb, MAX_STRESS_MEMORY_MB
            );
        }
        println!(
            "  ⚙️  Asignación de Memoria Objetivo: \x1B[1;33m{} MB ({:.2} GB)\x1B[0m",
            effective_mb,
            effective_mb as f64 / 1024.0
        );
        println!(
            "  ⚙️  Duración de la Prueba: \x1B[1;33m{} segundos\x1B[0m",
            config.duration_secs
        );
        println!(
            "  ⚙️  Escritura de Páginas Sucias: \x1B[1;32m{}\x1B[0m",
            if config.write_dirty_files {
                "ACTIVA (I/O Burst)"
            } else {
                "Solo RAM"
            }
        );
        println!("\n\x1B[1;33m[FASE 1] Inyectando ráfaga de asignación rápida de memoria (dx/dt y d²x/dt²)...\x1B[0m");

        let start = Instant::now();
        let mut memory_blocks: Vec<Vec<u8>> = Vec::with_capacity(chunk_sizes.len());
        let mut allocated_bytes: usize = 0;

        for (idx_chunk, &chunk_len) in chunk_sizes.iter().enumerate() {
            let mut block = vec![0u8; chunk_len];
            // Touch and dirty all pages in chunk
            for idx in (0..chunk_len).step_by(4096) {
                block[idx] = ((idx_chunk.wrapping_add(1) * 17 + idx) % 255) as u8;
            }
            memory_blocks.push(block);
            allocated_bytes = allocated_bytes.saturating_add(chunk_len);

            let allocated_mb = allocated_bytes / (1024 * 1024);
            let elapsed = start.elapsed().as_secs_f64().max(0.001);
            let speed_mb_s = allocated_mb as f64 / elapsed;

            print!(
                "\r  -> Asignados: \x1B[1;32m{} MB / {} MB\x1B[0m | Velocidad de Inyección: \x1B[1;36m{:.1} MB/s\x1B[0m",
                allocated_mb, effective_mb, speed_mb_s
            );
            let _ = std::io::stdout().flush();
            thread::sleep(Duration::from_millis(50));
        }
        println!();

        if config.write_dirty_files {
            println!("\n\x1B[1;33m[FASE 2] Generando ráfaga de I/O de disco (Dirty Page Surge)...\x1B[0m");
            match create_secure_stress_file(&std::env::temp_dir()) {
                Ok((dir, file_path, mut f)) => {
                    let _guard = TempStressDirGuard::new(dir);
                    let dummy_payload = vec![0xAAu8; 1024 * 1024]; // 1 MB
                    let mut write_ok = true;
                    for _ in 0..256 {
                        if let Err(e) = f.write_all(&dummy_payload) {
                            eprintln!("  [AVISO STRESS] Error escribiendo carga sucia: {}", e);
                            write_ok = false;
                            break;
                        }
                    }
                    let _ = f.flush();
                    if write_ok {
                        println!(
                            "  ✓ 256 MB de páginas sucias generadas de forma segura en {:?}",
                            file_path
                        );
                    }
                }
                Err(e) => {
                    eprintln!(
                        "  [AVISO STRESS] No se pudo crear archivo temporal seguro: {}",
                        e
                    );
                }
            }
        }

        println!(
            "\n\x1B[1;33m[FASE 3] Sosteniendo carga de estrés por {} segundos...\x1B[0m",
            config.duration_secs
        );
        let (web_ip, web_port) = crate::web::resolve_web_endpoint_from_env();
        if web_port > 0 {
            let web_addr = SocketAddr::new(crate::web::client_connect_ip(web_ip), web_port);
            println!(
                "  👉 Puedes ver la reacción en vivo en el Web Dashboard: \x1B[1;36mhttp://{}\x1B[0m",
                web_addr
            );
        }

        let hold_start = Instant::now();
        let mut loop_cnt = 0;
        while hold_start.elapsed().as_secs() < config.duration_secs {
            // Mutate memory lightly to keep pages active in working-set
            loop_cnt += 1;
            for block in &mut memory_blocks {
                if let Some(first) = block.first_mut() {
                    *first = first.wrapping_add(1);
                }
            }
            let remaining = config
                .duration_secs
                .saturating_sub(hold_start.elapsed().as_secs());
            print!(
                "\r  ⏳ Sosteniendo presión de memoria... Tiempo restante: \x1B[1;33m{}s\x1B[0m (Ciclo #{})",
                remaining, loop_cnt
            );
            let _ = std::io::stdout().flush();
            thread::sleep(Duration::from_millis(500));
        }
        println!();

        println!("\n\x1B[1;33m[FASE 4] Liberando memoria y enfriando el sistema...\x1B[0m");
        drop(memory_blocks);
        thread::sleep(Duration::from_millis(500));

        let total_time = start.elapsed().as_secs_f64();
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "  \x1B[1;32m✓ PRUEBA DE ESTRÉS FINALIZADA EXITOSAMENTE EN {:.1} SEGUNDOS.\x1B[0m",
            total_time
        );
        println!("  Toda la memoria de prueba ha sido liberada y devuelta al kernel.");
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_chunk_sizes_handles_sub_64mb_and_overflow() {
        assert_eq!(compute_chunk_sizes(0).unwrap(), Vec::<usize>::new());
        assert_eq!(compute_chunk_sizes(32).unwrap(), vec![32 * 1024 * 1024]);
        assert_eq!(
            compute_chunk_sizes(100).unwrap(),
            vec![64 * 1024 * 1024, 36 * 1024 * 1024]
        );

        let max_chunks = compute_chunk_sizes(usize::MAX).unwrap();
        let total_bytes: usize = max_chunks.iter().sum();
        assert_eq!(total_bytes, MAX_STRESS_MEMORY_MB * 1024 * 1024);
    }

    #[test]
    fn test_create_secure_stress_file_unique_and_cleans_up() {
        let base =
            std::env::temp_dir().join(format!("cache_linux_stress_unit_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&base);

        let (dir1, file1, f1) = create_secure_stress_file(&base).unwrap();
        let (dir2, file2, f2) = create_secure_stress_file(&base).unwrap();
        assert_ne!(dir1, dir2);
        assert_ne!(file1, file2);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&dir1).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700);
        }

        drop(f1);
        drop(f2);
        {
            let guard1 = TempStressDirGuard::new(dir1.clone());
            let guard2 = TempStressDirGuard::new(dir2.clone());
            assert!(guard1.path().exists());
            assert!(guard2.path().exists());
        }
        assert!(!dir1.exists());
        assert!(!dir2.exists());

        // Verify create_new(true) refuses to follow an existing symlink
        let victim = base.join("victim.txt");
        std::fs::write(&victim, b"INTACT").unwrap();
        #[cfg(unix)]
        {
            let symlink_path = base.join("symlink_stress.bin");
            let _ = std::fs::remove_file(&symlink_path);
            std::os::unix::fs::symlink(&victim, &symlink_path).unwrap();
            let err = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&symlink_path)
                .unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
            assert_eq!(std::fs::read(&victim).unwrap(), b"INTACT");
        }

        let _ = std::fs::remove_dir_all(&base);
    }
}
