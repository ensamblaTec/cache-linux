use crate::hpc::HpcEngineState;
use crate::simulation::SimulationReport;
use crate::storage::BucketStatus;
use crate::telemetry::SystemSnapshot;
use crate::validation::PredictionValidator;

pub struct Dashboard;

impl Dashboard {
    pub fn render(
        snap: &SystemSnapshot,
        report: &SimulationReport,
        validator: &PredictionValidator,
        bucket_status: Option<&BucketStatus>,
        hpc: Option<&HpcEngineState>,
        dry_run: bool,
        iteration: usize,
    ) {
        // Clear screen and move cursor to top
        print!("\x1B[2J\x1B[1;1H");

        let mode_tag = if dry_run {
            "\x1B[1;44;37m [MODO SOMBRA / SIMULACIÓN DIGITAL ACTIVA] \x1B[0m (Sin tocar el kernel)"
        } else {
            "\x1B[1;41;37m [MODO ACTUADOR EN VIVO] \x1B[0m (Modificando sysctl en caliente)"
        };

        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "\x1B[1;37m  CACHE-LINUX v{}\x1B[0m - Motor HPC Matemático & Control de Memoria en Rust",
            env!("CARGO_PKG_VERSION")
        );
        println!("  Estado: {} | Muestra #{}", mode_tag, iteration);
        println!(
            "  Footprint de este proceso: \x1B[1;32m{:.2} MB RAM\x1B[0m (VSS: {:.1} MB)",
            snap.self_footprint.resident_size_kb as f64 / 1024.0,
            snap.self_footprint.virtual_size_kb as f64 / 1024.0
        );
        println!("\x1B[1;36m==========================================================================================\x1B[0m");

        // 1. Memory & Cache Breakdown
        let total_gb = snap.memory.mem_total_kb as f64 / 1024.0 / 1024.0;
        let used_gb = snap.memory.used_kb() as f64 / 1024.0 / 1024.0;
        let avail_gb = snap.memory.mem_available_kb as f64 / 1024.0 / 1024.0;
        let cached_gb = snap.memory.page_cache_kb() as f64 / 1024.0 / 1024.0;
        let anon_gb = snap.memory.anon_pages_kb as f64 / 1024.0 / 1024.0;
        let dirty_mb = snap.memory.dirty_kb as f64 / 1024.0;
        let slab_gb = snap.memory.slab_kb as f64 / 1024.0 / 1024.0;

        let swap_total_gb = snap.memory.swap_total_kb as f64 / 1024.0 / 1024.0;
        let swap_used_gb = snap.memory.swap_used_kb() as f64 / 1024.0 / 1024.0;

        println!("\x1B[1;33m[1. DESGLOSE DE RAM & PAGE CACHE]\x1B[0m");
        println!(
            "  RAM Total: \x1B[1;37m{:.2} GB\x1B[0m | En Uso: \x1B[1;31m{:.2} GB ({:.1}%)\x1B[0m | Disponible: \x1B[1;32m{:.2} GB\x1B[0m",
            total_gb, used_gb, snap.memory.used_percent(), avail_gb
        );
        println!(
            "  Page Cache: \x1B[1;36m{:.2} GB\x1B[0m | Mem Anónima (Apps): \x1B[1;35m{:.2} GB\x1B[0m | Slab/Dentry: \x1B[1;34m{:.2} GB\x1B[0m",
            cached_gb, anon_gb, slab_gb
        );
        println!(
            "  Páginas Sucias (Dirty): \x1B[1;33m{:.2} MB\x1B[0m (Tasa: {:+.1} MB/s) | Swap Usado: \x1B[1;37m{:.2} / {:.2} GB ({:.1}%)\x1B[0m",
            dirty_mb,
            snap.delta.dirty_delta_kb_s / 1024.0,
            swap_used_gb,
            swap_total_gb,
            snap.memory.swap_used_percent()
        );

        Self::render_mem_bar(snap);

        // 2. PSI & Latency Pressure
        println!("\n\x1B[1;33m[2. PRESIÓN DEL SISTEMA & PSI (Pressure Stall Information)]\x1B[0m");
        let format_psi = |val: f64| -> String {
            if val < 1.0 {
                format!("\x1B[1;32m{:.2}%\x1B[0m", val)
            } else if val < 5.0 {
                format!("\x1B[1;33m{:.2}%\x1B[0m", val)
            } else {
                format!("\x1B[1;31m{:.2}%\x1B[0m (ALERTA)", val)
            }
        };

        println!(
            "  PSI Memory: {} | PSI I/O (Disk): {} | PSI CPU: {}",
            format_psi(snap.psi.some.avg10),
            format_psi(snap.psi_io.some.avg10),
            format_psi(snap.psi_cpu.some.avg10)
        );
        let gpu_str = if let Some(g) = &snap.gpu {
            format!(
                " | GPU VRAM: \x1B[1;35m{:.0} / {:.0} MB\x1B[0m (\x1B[1;32m{:.0}%\x1B[0m util, \x1B[1;33m{:.0}°C\x1B[0m)",
                g.vram_used_mb,
                g.vram_total_mb,
                g.gpu_utilization_pct,
                g.temperature_c
            )
        } else {
            String::new()
        };
        println!(
            "  Fallos de Página: \x1B[1;37m{:.0}/s\x1B[0m | Fallos Mayores: \x1B[1;31m{:.0}/s\x1B[0m | Compact Stalls: \x1B[1;33m{:.0}/s\x1B[0m{}",
            snap.delta.pgfault_rate,
            snap.delta.pgmajfault_rate,
            snap.delta.compact_stall_rate,
            gpu_str
        );

        // 3. HPC Mathematics & Control State
        if let Some(h) = hpc {
            println!("\n\x1B[1;33m[3. MOTOR HPC MATEMÁTICO & CONTROL DE LAZO CERRADO PID]\x1B[0m");
            println!(
                "  Filtro de Kalman (PSI): \x1B[1;36m{:.3}%\x1B[0m (Crudo: {:.2}%) | Salud de Caché (Kalman): \x1B[1;32m{:.1}/100\x1B[0m",
                h.psi_some_filtered, snap.psi.some.avg10, h.cache_health_filtered
            );
            println!(
                "  Derivadas de Memoria: Velocidad (dx/dt): \x1B[1;37m{:+.2} MB/s\x1B[0m | Aceleración (d²x/dt²): \x1B[1;37m{:+.2} MB/s²\x1B[0m",
                h.anon_allocation_velocity_mb_s, h.anon_allocation_acceleration_mb_s2
            );
            println!(
                "  Cinemática 6D T_eviction: \x1B[1;36m{:.1}s\x1B[0m (Riesgo: \x1B[1;33m{:.1}%\x1B[0m) | Entropía Shannon: \x1B[1;32m{:.2} bits\x1B[0m ({:?})",
                h.time_to_eviction_sec, h.eviction_risk_score, h.shannon_entropy, h.entropy_pattern
            );
            println!(
                "  Señal de Control PID: PSI: \x1B[1;33m{:+.2}\x1B[0m | Dirty Flush: \x1B[1;33m{:+.2}\x1B[0m | Riesgo de Spike: \x1B[1;32m{:.1}%\x1B[0m | Estabilidad SIMD: \x1B[1;32m{:.1}%\x1B[0m",
                h.pid_psi_control_signal,
                h.pid_dirty_control_signal,
                h.mathematical_workload_surge_risk * 100.0,
                h.simd_vector_stability_score
            );
        }

        // 4. Sysctl Kernel Parameters
        println!("\n\x1B[1;33m[4. PARÁMETROS ACTUALES DEL KERNEL (SYSCTL)]\x1B[0m");
        println!(
            "  vm.swappiness = \x1B[1;36m{}\x1B[0m | vm.vfs_cache_pressure = \x1B[1;36m{}\x1B[0m | vm.dirty_ratio = \x1B[1;36m{}%\x1B[0m (bg: {}%)",
            snap.sysctl.swappiness,
            snap.sysctl.vfs_cache_pressure,
            snap.sysctl.dirty_ratio,
            snap.sysctl.dirty_background_ratio
        );
        if snap.sysctl.dirty_bytes > 0 || snap.sysctl.dirty_background_bytes > 0 {
            println!(
                "  vm.dirty_bytes = \x1B[1;36m{:.1} MB\x1B[0m ({} B) | vm.dirty_background_bytes = \x1B[1;36m{:.1} MB\x1B[0m ({} B) [modo bytes activo]",
                snap.sysctl.dirty_bytes as f64 / (1024.0 * 1024.0),
                snap.sysctl.dirty_bytes,
                snap.sysctl.dirty_background_bytes as f64 / (1024.0 * 1024.0),
                snap.sysctl.dirty_background_bytes
            );
        }

        // 5. Workload Diagnosis
        println!("\n\x1B[1;33m[5. DIAGNÓSTICO DE CARGA DE TRABAJO (CLASSIFIER)]\x1B[0m");
        let severity_color = match report.current_workload.severity {
            1..=3 => "\x1B[1;32m",
            4..=6 => "\x1B[1;33m",
            _ => "\x1B[1;31m",
        };
        println!(
            "  Patrón Detectado: {}{:?} (Severidad: {}/10)\x1B[0m",
            severity_color, report.current_workload.primary_type, report.current_workload.severity
        );
        println!("  Motivo: {}", report.current_workload.reason);

        // 6. Simulation & Predictions (Shadow Mode)
        println!("\n\x1B[1;33m[6. SIMULADOR DIGITAL & PREDICCIONES (SHADOW MODE)]\x1B[0m");
        for (idx, action) in report.proposed_actions.iter().enumerate() {
            println!(
                "  \x1B[1;37m[Opción #{}] {}\x1B[0m (Confianza: \x1B[1;32m{:.0}%\x1B[0m)",
                idx + 1,
                action.name,
                action.confidence_score * 100.0
            );
            println!("    └─ Por qué: {}", action.rationale);
            println!(
                "    └─ Impacto simulado: \x1B[1;36m{}\x1B[0m",
                action.expected_benefit
            );
            if action.predicted_psi_delta_percent.abs() > 0.01 {
                println!(
                    "    └─ Reducción estimada de presión PSI: \x1B[1;32m{:.1}%\x1B[0m",
                    action.predicted_psi_delta_percent
                );
            }
            if action.predicted_cache_saved_mb > 0.01 {
                println!(
                    "    └─ Page Cache preservado de expulsión: \x1B[1;32m+{:.1} MB\x1B[0m",
                    action.predicted_cache_saved_mb
                );
            }
        }

        // 7. Validation Score
        println!("\n\x1B[1;33m[7. VALIDACIÓN EMPÍRICA DE PREDICCIONES]\x1B[0m");
        let stats = validator.stats();
        let acc_color = if stats.accuracy_percentage >= 80.0 {
            "\x1B[1;32m"
        } else if stats.accuracy_percentage >= 50.0 {
            "\x1B[1;33m"
        } else {
            "\x1B[1;31m"
        };
        println!(
            "  Predicciones Totales: {} | Verificadas: {} | Aciertos: {} | Precisión Global: {}{:.1}%\x1B[0m",
            stats.total_predictions,
            stats.verified_predictions,
            stats.accurate_predictions,
            acc_color,
            stats.accuracy_percentage
        );

        // 8. Storage Arena / 1024MB Bucket & Compression Manager
        if let Some(b) = bucket_status {
            println!("\n\x1B[1;33m[8. GESTOR DE ALMACENAMIENTO & BUCKETS ROTATIVOS (Límite: 1024 MB)]\x1B[0m");
            let used_mb = b.used_bytes as f64 / 1024.0 / 1024.0;
            let cap_mb = b.capacity_bytes as f64 / 1024.0 / 1024.0;
            let threshold_mb = cap_mb * (b.threshold_pct / 100.0);

            println!(
                "  Bucket Activo: \x1B[1;37m#{:04}\x1B[0m | Capacidad Máx: \x1B[1;36m{:.1} MB\x1B[0m | Umbral de Rotación (90%): \x1B[1;33m{:.1} MB\x1B[0m",
                b.bucket_id, cap_mb, threshold_mb
            );
            println!(
                "  Ocupación Actual: \x1B[1;32m{:.2} MB\x1B[0m ({:.2}%) | Muestras: {} | Tasa de Llenado: \x1B[1;37m{:.2} KB/s\x1B[0m",
                used_mb, b.used_pct, b.samples_in_bucket, b.fill_rate_kb_s
            );

            Self::render_bucket_bar(b.used_pct, b.threshold_pct);

            if let Some(eta) = b.eta_to_rotation_sec {
                if eta < 60.0 {
                    println!(
                        "  Tiempo estimado hasta el 90% (auto-compresión): \x1B[1;33m{:.0} segundos\x1B[0m",
                        eta
                    );
                } else if eta < 3600.0 {
                    println!(
                        "  Tiempo estimado hasta el 90% (auto-compresión): \x1B[1;32m{:.1} minutos\x1B[0m",
                        eta / 60.0
                    );
                } else {
                    println!(
                        "  Tiempo estimado hasta el 90% (auto-compresión): \x1B[1;32m{:.1} horas\x1B[0m",
                        eta / 3600.0
                    );
                }
            } else {
                println!("  Tiempo estimado hasta el 90%: \x1B[1;30mCalculando velocidad de llenado...\x1B[0m");
            }
        }

        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("  Presiona Ctrl+C para salir.");
    }

    fn render_mem_bar(snap: &SystemSnapshot) {
        let total = snap.memory.mem_total_kb as f64;
        if total == 0.0 {
            return;
        }

        let width: usize = 50;
        let anon_slots =
            ((snap.memory.anon_pages_kb as f64 / total) * width as f64).round() as usize;
        let cache_slots =
            ((snap.memory.page_cache_kb() as f64 / total) * width as f64).round() as usize;
        let slab_slots = ((snap.memory.slab_kb as f64 / total) * width as f64).round() as usize;
        let used_slots = anon_slots + cache_slots + slab_slots;
        let free_slots = width.saturating_sub(used_slots);

        print!("  [");
        print!("\x1B[1;35m{}\x1B[0m", "█".repeat(anon_slots));
        print!("\x1B[1;36m{}\x1B[0m", "▒".repeat(cache_slots));
        print!("\x1B[1;34m{}\x1B[0m", "▓".repeat(slab_slots));
        print!("\x1B[1;30m{}\x1B[0m", "░".repeat(free_slots));
        println!("] (█ Apps | ▒ Cache | ▓ Slab | ░ Libre)");
    }

    fn render_bucket_bar(used_pct: f64, threshold_pct: f64) {
        let width: usize = 40;
        let filled_slots = ((used_pct / 100.0) * width as f64).round() as usize;
        let threshold_slot = ((threshold_pct / 100.0) * width as f64).round() as usize;

        print!("  Nivel Bucket: [");
        for i in 0..width {
            if i < filled_slots {
                if i >= threshold_slot {
                    print!("\x1B[1;31m█\x1B[0m");
                } else {
                    print!("\x1B[1;32m█\x1B[0m");
                }
            } else if i == threshold_slot {
                print!("\x1B[1;33m|\x1B[0m");
            } else {
                print!("\x1B[1;30m░\x1B[0m");
            }
        }
        println!("] (Marcador '|' = 90% Rotación & Zip)");
    }
}
