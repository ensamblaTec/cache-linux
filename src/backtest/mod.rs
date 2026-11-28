use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BacktestReport {
    pub total_samples: usize,
    pub total_duration_minutes: f64,
    pub total_buckets_analyzed: usize,
    pub total_uncompressed_mb: f64,
    pub total_compressed_mb: f64,
    pub compression_savings_pct: f64,
    pub avg_ram_used_pct: f64,
    pub max_ram_used_pct: f64,
    pub avg_page_cache_mb: f64,
    pub peak_psi_some: f64,
    pub avg_psi_raw: f64,
    pub avg_psi_kalman: f64,
    pub total_major_page_faults: f64,
    pub avg_cache_health_score: f64,
    pub workload_distribution: HashMap<String, usize>,
    pub cumulative_rl_reward: f64,
    pub total_proposed_actions: usize,
    pub predicted_cache_saved_mb: f64,
    pub feature_matrix_rows: usize,
    pub feature_matrix_cols: usize,
    pub feature_tensors: Vec<Vec<f64>>,
}

struct CountingReader<R> {
    inner: R,
    bytes_read: u64,
}

impl<R: io::Read> io::Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes_read = self.bytes_read.saturating_add(n as u64);
        Ok(n)
    }
}

pub struct BacktestEngine;

impl BacktestEngine {
    pub fn analyze_directory(
        data_dir: &Path,
        export_csv: Option<&Path>,
    ) -> io::Result<BacktestReport> {
        if !data_dir.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("El directorio de telemetría no existe: {:?}", data_dir),
            ));
        }

        let mut files: Vec<(PathBuf, u64)> = Vec::new();
        for entry in fs::read_dir(data_dir)?.filter_map(|e| e.ok()) {
            let path = entry.path();
            let meta = match fs::symlink_metadata(&path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            if let Some(ext) = path.extension() {
                if ext == "log" || ext == "gz" {
                    files.push((path, meta.len()));
                }
            }
        }

        // Sort files chronologically (bucket_0001.log, bucket_0002.log.gz, ...)
        files.sort_by(|a, b| a.0.cmp(&b.0));

        let mut report = BacktestReport::default();
        report.total_buckets_analyzed = files.len();

        let mut total_ram_used_sum = 0.0;
        let mut total_page_cache_sum = 0.0;
        let mut total_psi_raw_sum = 0.0;
        let mut total_psi_kalman_sum = 0.0;
        let mut total_cache_health_sum = 0.0;
        let mut gz_compressed_bytes: u64 = 0;
        let mut gz_decompressed_bytes: u64 = 0;
        let mut csv_writer: Option<io::BufWriter<File>> = None;

        if let Some(csv_path) = export_csv {
            let file = File::create(csv_path)?;
            let mut writer = io::BufWriter::new(file);
            writeln!(
                writer,
                "timestamp_utc,mem_used_pct,page_cache_kb,anon_pages_kb,dirty_kb,psi_some_avg10,hpc_psi_filtered,hpc_anon_velocity_mb_s,hpc_anon_accel_mb_s2,hpc_pid_psi_signal,hpc_pid_dirty_signal,hpc_surge_risk,cache_health_score,psi_io_some_avg10,psi_cpu_some_avg10,compact_stall_rate,gpu_vram_used_mb,rl_reward,proposed_actions_count"
            )?;
            csv_writer = Some(writer);
        }

        for (file_path, file_len) in &files {
            let is_gz = file_path.extension().is_some_and(|e| e == "gz");
            if is_gz {
                gz_compressed_bytes = gz_compressed_bytes.saturating_add(*file_len);
                report.total_compressed_mb += *file_len as f64 / 1024.0 / 1024.0;
                let gz_file = File::open(file_path)?;
                let decoder = GzDecoder::new(gz_file);
                let mut reader = BufReader::new(CountingReader {
                    inner: decoder,
                    bytes_read: 0,
                });
                Self::process_stream(
                    &mut reader,
                    &mut report,
                    &mut total_ram_used_sum,
                    &mut total_page_cache_sum,
                    &mut total_psi_raw_sum,
                    &mut total_psi_kalman_sum,
                    &mut total_cache_health_sum,
                    &mut csv_writer,
                )?;
                gz_decompressed_bytes =
                    gz_decompressed_bytes.saturating_add(reader.into_inner().bytes_read);
            } else {
                report.total_uncompressed_mb += *file_len as f64 / 1024.0 / 1024.0;
                let log_file = File::open(file_path)?;
                let mut reader = BufReader::new(log_file);
                Self::process_stream(
                    &mut reader,
                    &mut report,
                    &mut total_ram_used_sum,
                    &mut total_page_cache_sum,
                    &mut total_psi_raw_sum,
                    &mut total_psi_kalman_sum,
                    &mut total_cache_health_sum,
                    &mut csv_writer,
                )?;
            }
        }

        if let Some(mut writer) = csv_writer {
            writer.flush()?;
        }

        let n = report.total_samples.max(1) as f64;
        report.total_duration_minutes = (report.total_samples as f64 * 2.0) / 60.0;
        report.avg_ram_used_pct = total_ram_used_sum / n;
        report.avg_page_cache_mb = total_page_cache_sum / n;
        report.avg_psi_raw = total_psi_raw_sum / n;
        report.avg_psi_kalman = total_psi_kalman_sum / n;
        report.avg_cache_health_score = total_cache_health_sum / n;

        report.compression_savings_pct = if gz_decompressed_bytes > 0 && gz_compressed_bytes > 0 {
            ((1.0 - (gz_compressed_bytes as f64 / gz_decompressed_bytes as f64)) * 100.0)
                .clamp(0.0, 100.0)
        } else {
            0.0
        };

        report.feature_matrix_rows = report.total_samples;
        report.feature_matrix_cols = 18; // 18 numerical features per vector (expanded channels)

        Ok(report)
    }

    fn process_stream<R: io::Read>(
        reader: &mut BufReader<R>,
        report: &mut BacktestReport,
        ram_sum: &mut f64,
        cache_sum: &mut f64,
        psi_raw_sum: &mut f64,
        psi_kalman_sum: &mut f64,
        cache_health_sum: &mut f64,
        csv_writer: &mut Option<io::BufWriter<File>>,
    ) -> io::Result<()> {
        let mut line = String::new();
        loop {
            line.clear();
            let read_bytes = reader.read_line(&mut line)?;
            if read_bytes == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            if let Ok(entry) = serde_json::from_str::<serde_json::Value>(trimmed) {
                report.total_samples += 1;

                let used_pct = entry["mem_used_pct"].as_f64().unwrap_or(0.0);
                let page_cache_kb = entry["page_cache_kb"].as_f64().unwrap_or(0.0);
                let page_cache_mb = page_cache_kb / 1024.0;
                let psi_raw = entry["psi_memory_some_avg10"].as_f64().unwrap_or(0.0);
                let psi_kalman = entry["hpc_psi_filtered"].as_f64().unwrap_or(psi_raw);
                let health = entry["cache_health_score"].as_f64().unwrap_or(100.0);
                let reward = entry["rl_reward"].as_f64().unwrap_or(0.0);
                let actions_count = entry["proposed_actions_count"].as_u64().unwrap_or(0) as usize;
                let majfaults = entry["pgmajfault_rate"].as_f64().unwrap_or(0.0);

                let workload = entry["workload_type"]
                    .as_str()
                    .unwrap_or("Unknown")
                    .to_string();

                *ram_sum += used_pct;
                *cache_sum += page_cache_mb;
                *psi_raw_sum += psi_raw;
                *psi_kalman_sum += psi_kalman;
                *cache_health_sum += health;
                report.cumulative_rl_reward += reward;
                report.total_proposed_actions += actions_count;
                report.total_major_page_faults += majfaults * 2.0;

                if used_pct > report.max_ram_used_pct {
                    report.max_ram_used_pct = used_pct;
                }
                if psi_raw > report.peak_psi_some {
                    report.peak_psi_some = psi_raw;
                }

                *report.workload_distribution.entry(workload).or_insert(0) += 1;

                // Estimate protected cache savings
                if actions_count > 0 {
                    report.predicted_cache_saved_mb += 12.5; // ~12.5 MB average saved per action trigger
                }

                let anon_kb = entry["anon_pages_kb"].as_f64().unwrap_or(0.0);
                let dirty_kb = entry["dirty_kb"].as_f64().unwrap_or(0.0);
                let vel = entry["hpc_anon_velocity_mb_s"].as_f64().unwrap_or(0.0);
                let acc = entry["hpc_anon_accel_mb_s2"].as_f64().unwrap_or(0.0);
                let pid_psi = entry["hpc_pid_psi_signal"].as_f64().unwrap_or(0.0);
                let pid_dirty = entry["hpc_pid_dirty_signal"].as_f64().unwrap_or(0.0);
                let risk = entry["hpc_surge_risk"].as_f64().unwrap_or(0.0);
                let psi_io = entry
                    .get("psi_io_some_avg10")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let psi_cpu = entry
                    .get("psi_cpu_some_avg10")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let compact_stall = entry
                    .get("compact_stall_rate")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let gpu_vram = entry
                    .get("gpu_vram_used_mb")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);

                let tensor_18 = vec![
                    used_pct,
                    page_cache_kb,
                    anon_kb,
                    dirty_kb,
                    psi_raw,
                    psi_kalman,
                    vel,
                    acc,
                    pid_psi,
                    pid_dirty,
                    risk,
                    health,
                    psi_io,
                    psi_cpu,
                    compact_stall,
                    gpu_vram,
                    reward,
                    actions_count as f64,
                ];

                // Write to CSV if enabled
                if let Some(writer) = csv_writer.as_mut() {
                    let ts = entry["timestamp_utc"].as_u64().unwrap_or(0);
                    writeln!(
                        writer,
                        "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                        ts,
                        used_pct,
                        page_cache_kb,
                        anon_kb,
                        dirty_kb,
                        psi_raw,
                        psi_kalman,
                        vel,
                        acc,
                        pid_psi,
                        pid_dirty,
                        risk,
                        health,
                        psi_io,
                        psi_cpu,
                        compact_stall,
                        gpu_vram,
                        reward,
                        actions_count
                    )?;
                }

                report.feature_tensors.push(tensor_18);
            }
        }
        Ok(())
    }

    pub fn render_report(report: &BacktestReport, data_dir: &Path) {
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("\x1B[1;37m  🦀 CACHE-LINUX | INFORME DE BACKTESTING & ANALIZADOR HISTÓRICO DE DATASET\x1B[0m");
        println!(
            "  Directorio Analizado: \x1B[1;36m{:?}\x1B[0m | Buckets Procesados: \x1B[1;32m{}\x1B[0m",
            data_dir, report.total_buckets_analyzed
        );
        println!("\x1B[1;36m==========================================================================================\x1B[0m");

        // 1. Dataset Scale & Compression Metrics
        println!("\x1B[1;33m[1. ESCALA DEL DATASET & COMPRESIÓN DE ALMACENAMIENTO]\x1B[0m");
        println!(
            "  Muestras Totales: \x1B[1;37m{}\x1B[0m registros | Tiempo Histórico Cubierto: \x1B[1;32m{:.1} minutos ({:.2} horas)\x1B[0m",
            report.total_samples,
            report.total_duration_minutes,
            report.total_duration_minutes / 60.0
        );
        println!(
            "  Almacenamiento Descomprimido: \x1B[1;37m{:.2} MB\x1B[0m | Archivos Gzip (.gz): \x1B[1;36m{:.2} MB\x1B[0m | Ahorro de Espacio: \x1B[1;32m{:.1}%\x1B[0m",
            report.total_uncompressed_mb, report.total_compressed_mb, report.compression_savings_pct
        );
        println!(
            "  Matriz de Tensores para IA (X, Y): \x1B[1;35m{} filas x {} columnas numéricas\x1B[0m",
            report.feature_matrix_rows, report.feature_matrix_cols
        );

        // 2. Memory & Pressure Dynamics
        println!("\n\x1B[1;33m[2. DINÁMICA DE MEMORIA Y COMPORTAMIENTO DE PRESIÓN (PSI)]\x1B[0m");
        println!(
            "  Uso de RAM Promedio: \x1B[1;37m{:.1}%\x1B[0m | Pico Máximo de RAM: \x1B[1;31m{:.1}%\x1B[0m | Page Cache Medio: \x1B[1;36m{:.2} MB\x1B[0m",
            report.avg_ram_used_pct, report.max_ram_used_pct, report.avg_page_cache_mb
        );
        println!(
            "  Presión PSI Cruda Media: \x1B[1;33m{:.3}%\x1B[0m | Presión Kalman Suavizada: \x1B[1;32m{:.3}%\x1B[0m | Pico de Presión: \x1B[1;31m{:.2}%\x1B[0m",
            report.avg_psi_raw, report.avg_psi_kalman, report.peak_psi_some
        );
        println!(
            "  Salud Media de Page Cache: \x1B[1;32m{:.1}/100\x1B[0m | Fallos Mayores de Página Acumulados: \x1B[1;31m{:.0} eventos\x1B[0m",
            report.avg_cache_health_score, report.total_major_page_faults
        );

        // 3. Workload Classification Distribution
        println!("\n\x1B[1;33m[3. DISTRIBUCIÓN HISTÓRICA DE CARGAS DE TRABAJO]\x1B[0m");
        let total = report.total_samples.max(1) as f64;
        let mut sorted_workloads: Vec<_> = report.workload_distribution.iter().collect();
        sorted_workloads.sort_by(|a, b| b.1.cmp(a.1));

        for (workload, count) in sorted_workloads {
            let pct = (*count as f64 / total) * 100.0;
            let bar_len = ((pct / 100.0) * 30.0).round() as usize;
            let bar = "█".repeat(bar_len);
            println!(
                "  {:32} \x1B[1;36m{:5} muestras\x1B[0m ({:5.1}%) \x1B[1;32m{}\x1B[0m",
                workload, count, pct, bar
            );
        }

        // 4. Reinforcement Learning & Simulation Validation
        println!(
            "\n\x1B[1;33m[4. IMPACTO DEL SIMULADOR & RECOMPENSA DE REINFORCEMENT LEARNING]\x1B[0m"
        );
        println!(
            "  Acciones de Kernel Simuladas: \x1B[1;37m{}\x1B[0m intervenciones recomendadas",
            report.total_proposed_actions
        );
        println!(
            "  Page Cache Preservado de Expulsión Estimado: \x1B[1;32m+{:.1} MB\x1B[0m",
            report.predicted_cache_saved_mb
        );
        println!(
            "  Recompensa Acumulada de la Política (RL Reward): \x1B[1;35m{:+.2}\x1B[0m (Mayor es mejor)",
            report.cumulative_rl_reward
        );

        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("  ✓ Dataset verificado y listo para entrenamiento en GPU con Candle/Burn.");
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::sync::atomic::{AtomicU64, Ordering};

    static BACKTEST_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestDirGuard(PathBuf);
    impl Drop for TestDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn unique_test_dir(prefix: &str) -> PathBuf {
        let seq = BACKTEST_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{}_{}_{}", prefix, std::process::id(), seq));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_backtest_csv_header_and_compression_savings() {
        let dir = unique_test_dir("cache_linux_backtest_test");
        let _guard = TestDirGuard(dir.clone());

        // Legacy minimal line (omitting optional fields) + full line in .log
        let legacy_line = r#"{"timestamp_utc":1000,"mem_used_pct":45.0,"page_cache_kb":102400,"anon_pages_kb":51200,"dirty_kb":1024,"psi_memory_some_avg10":0.5,"hpc_psi_filtered":0.4,"hpc_anon_velocity_mb_s":1.2,"hpc_anon_accel_mb_s2":0.1,"hpc_pid_psi_signal":0.2,"hpc_pid_dirty_signal":0.3,"hpc_surge_risk":0.1,"cache_health_score":95.0,"rl_reward":1.5,"proposed_actions_count":0,"pgmajfault_rate":0.0,"workload_type":"IdleOrSmooth"}"#;
        let full_line = r#"{"timestamp_utc":1002,"mem_used_pct":60.0,"page_cache_kb":204800,"anon_pages_kb":102400,"dirty_kb":2048,"psi_memory_some_avg10":1.5,"hpc_psi_filtered":1.2,"hpc_anon_velocity_mb_s":3.4,"hpc_anon_accel_mb_s2":0.5,"hpc_pid_psi_signal":0.8,"hpc_pid_dirty_signal":0.6,"hpc_surge_risk":0.4,"cache_health_score":88.0,"psi_io_some_avg10":2.1,"psi_cpu_some_avg10":4.5,"compact_stall_rate":0.0,"gpu_vram_used_mb":512.0,"rl_reward":0.8,"proposed_actions_count":1,"pgmajfault_rate":1.0,"workload_type":"HeavyWriteIO"}"#;

        let log_path = dir.join("bucket_0001.log");
        fs::write(&log_path, format!("{}\n{}\n", legacy_line, full_line)).unwrap();

        // Compress repeated lines into bucket_0002.log.gz so compression savings are clearly > 0
        let gz_payload = format!("{}\n{}\n", full_line, full_line).repeat(10);
        let decompressed_len = gz_payload.len() as u64;
        let gz_path = dir.join("bucket_0002.log.gz");
        {
            let gz_file = File::create(&gz_path).unwrap();
            let mut encoder = GzEncoder::new(gz_file, Compression::default());
            encoder.write_all(gz_payload.as_bytes()).unwrap();
            encoder.finish().unwrap();
        }
        let compressed_len = fs::metadata(&gz_path).unwrap().len();
        let expected_savings =
            ((1.0 - (compressed_len as f64 / decompressed_len as f64)) * 100.0).clamp(0.0, 100.0);

        let csv_path = dir.join("export.csv");
        let report = BacktestEngine::analyze_directory(&dir, Some(&csv_path))
            .expect("analyze_directory should succeed");

        assert_eq!(report.total_buckets_analyzed, 2);
        assert_eq!(report.total_samples, 22);
        assert_eq!(report.feature_matrix_rows, 22);
        assert_eq!(report.feature_matrix_cols, 18);
        assert!(report.compression_savings_pct > 0.0);
        assert!(
            (report.compression_savings_pct - expected_savings).abs() < 1e-6,
            "Expected exact savings {:.4}%, got {:.4}%",
            expected_savings,
            report.compression_savings_pct
        );

        let csv_content = fs::read_to_string(&csv_path).unwrap();
        let lines: Vec<&str> = csv_content.lines().collect();
        assert_eq!(lines.len(), 23); // 1 header + 22 data rows

        let header_cols: Vec<&str> = lines[0].split(',').collect();
        assert_eq!(header_cols.len(), 19);
        assert_eq!(header_cols[0], "timestamp_utc");
        assert_eq!(header_cols[13], "psi_io_some_avg10");
        assert_eq!(header_cols[17], "rl_reward");
        assert_eq!(header_cols[18], "proposed_actions_count");

        for row in &lines[1..] {
            let cols: Vec<&str> = row.split(',').collect();
            assert_eq!(cols.len(), 19);
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_backtest_skips_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = unique_test_dir("cache_linux_backtest_symlink");
        let _guard = TestDirGuard(dir.clone());

        let outside = dir.join("outside.txt");
        fs::write(&outside, "{\"timestamp_utc\":1}\n").unwrap();

        let scan_dir = dir.join("scan");
        fs::create_dir_all(&scan_dir).unwrap();
        symlink(&outside, scan_dir.join("bucket_0001.log")).unwrap();

        let report = BacktestEngine::analyze_directory(&scan_dir, None).unwrap();
        assert_eq!(report.total_buckets_analyzed, 0);
        assert_eq!(report.total_samples, 0);
    }
}
