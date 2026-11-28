use crate::ai::tcn::MemoryTcnModel;
use crate::telemetry::proc_reader::ProcReader;
use crate::telemetry::SystemSnapshot;
use std::time::Duration;

pub struct WhatIfSimulator;

#[derive(Debug, Clone)]
pub struct WhatIfConfig {
    pub workload_name: String,
    pub surge_mb: usize,
    pub duration_s: usize,
    pub simulated_threads: usize,
}

#[derive(Debug, Clone)]
pub struct WhatIfSummary {
    pub max_simulated_ram_pct: f64,
    pub max_psi_p90: f64,
    pub min_t_evict: f64,
}

impl WhatIfSimulator {
    pub fn safe_used_pct(used_mb: f64, total_ram_mb: f64) -> f64 {
        if total_ram_mb <= 0.0 || !used_mb.is_finite() || !total_ram_mb.is_finite() {
            0.0
        } else {
            ((used_mb / total_ram_mb) * 100.0).clamp(0.0, 100.0)
        }
    }

    #[allow(dead_code)]
    pub fn simulate_trajectory(
        config: &WhatIfConfig,
        base_snap: &SystemSnapshot,
        model: Option<&MemoryTcnModel>,
    ) -> Result<WhatIfSummary, String> {
        Self::simulate_trajectory_inner(config, base_snap, model, |_, _, _, _, _, _, _| {})
    }

    fn simulate_trajectory_inner<F>(
        config: &WhatIfConfig,
        base_snap: &SystemSnapshot,
        model: Option<&MemoryTcnModel>,
        mut on_step: F,
    ) -> Result<WhatIfSummary, String>
    where
        F: FnMut(usize, f64, f64, f64, f64, f64, f64),
    {
        let total_ram_mb = base_snap.memory.mem_total_kb as f64 / 1024.0;
        if !total_ram_mb.is_finite() || total_ram_mb <= 0.0 {
            return Err(
                "No se puede ejecutar simulación What-If: mem_total_kb es 0 o inválido."
                    .to_string(),
            );
        }

        let mut current_used_mb = base_snap.memory.used_kb() as f64 / 1024.0;
        let mut current_cache_mb = base_snap.memory.page_cache_kb() as f64 / 1024.0;
        let mut max_simulated_ram_pct = 0.0f64;
        let mut max_psi_p90 = 0.0f64;
        let mut min_t_evict = 999.0f64;

        let steps = (config.duration_s / 2).max(1);
        let ram_step = config.surge_mb as f64 / (steps as f64 * 0.6).max(1.0);

        for step in 0..=steps {
            let t = step * 2;
            if step <= (steps as f64 * 0.6) as usize {
                current_used_mb = (current_used_mb + ram_step).min(total_ram_mb * 0.96);
                current_cache_mb = (current_cache_mb - ram_step * 0.35).max(400.0);
            } else {
                // Cooling/reclaiming phase
                current_used_mb = (current_used_mb - ram_step * 0.5)
                    .max(base_snap.memory.used_kb() as f64 / 1024.0);
                current_cache_mb = (current_cache_mb + ram_step * 0.2)
                    .min(base_snap.memory.page_cache_kb() as f64 / 1024.0 * 1.2);
            }

            let used_pct = Self::safe_used_pct(current_used_mb, total_ram_mb);
            if used_pct > max_simulated_ram_pct {
                max_simulated_ram_pct = used_pct;
            }

            // Analytical Time-to-eviction
            let v_anon = ram_step / 2.0; // MB/s
            let t_evict = if v_anon > 0.1 && step <= (steps as f64 * 0.6) as usize {
                (current_cache_mb * 0.6 / v_anon).max(1.0)
            } else {
                999.0
            };
            if t_evict < min_t_evict {
                min_t_evict = t_evict;
            }

            // Neural Network TCN Quantile Projection
            let (_p10, p50, p90) = if let Some(m) = model {
                let simulated_feat = vec![
                    used_pct,
                    current_cache_mb * 1024.0,
                    (current_used_mb - current_cache_mb) * 1024.0,
                    15.0 * 1024.0,
                    (used_pct * 0.05).max(0.0),
                    (used_pct * 0.04).max(0.0),
                    v_anon,
                    2.5,
                    -1.5,
                    -5.0,
                    if used_pct > 85.0 { 0.8 } else { 0.2 },
                    80.0,
                    0.5,
                    config.simulated_threads as f64 * 5.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ];
                let q = m.predict_quantiles(&simulated_feat);
                (q.horizon_15s.p10, q.horizon_15s.p50, q.horizon_15s.p90)
            } else {
                (0.0, used_pct * 0.02, used_pct * 0.08)
            };

            if p90 > max_psi_p90 {
                max_psi_p90 = p90;
            }

            on_step(
                t,
                used_pct,
                current_used_mb,
                current_cache_mb,
                p50,
                p90,
                t_evict,
            );
        }

        Ok(WhatIfSummary {
            max_simulated_ram_pct,
            max_psi_p90,
            min_t_evict,
        })
    }

    pub fn run(config: &WhatIfConfig, model: Option<&MemoryTcnModel>) {
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("\x1B[1;37m  🧪 CACHE-LINUX | SIMULADOR DIGITAL INTERACTIVO 'WHAT-IF' (GEMELO DIGITAL)\x1B[0m");
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "  🎯 Escenario Simulado:       \x1B[1;33m{}\x1B[0m",
            config.workload_name
        );
        println!(
            "  📦 Ráfaga de RAM Asignada:   \x1B[1;36m{} MB ({:.2} GB)\x1B[0m",
            config.surge_mb,
            config.surge_mb as f64 / 1024.0
        );
        println!(
            "  ⏱️  Horizonte de Proyección:  \x1B[1;32m{} segundos\x1B[0m (Muestreo cada 2s)",
            config.duration_s
        );
        println!(
            "  🧵 Hilos de Cómputo CPU:     \x1B[1;35m{} hilos concurrentes\x1B[0m",
            config.simulated_threads
        );
        println!("  🧠 Modelo Predictivo:        \x1B[1;32mTCN 18-Channel Quantile Head (P10/P50/P90 Pinball Loss)\x1B[0m");
        println!("\x1B[1;36m------------------------------------------------------------------------------------------\x1B[0m");

        // Take base live snapshot
        let mut reader = ProcReader::new();
        let base_snap = reader.take_snapshot(None);

        let total_ram_mb = base_snap.memory.mem_total_kb as f64 / 1024.0;
        if !total_ram_mb.is_finite() || total_ram_mb <= 0.0 {
            eprintln!(
                "\x1B[1;31m[ERROR SIMULADOR]\x1B[0m mem_total_kb es 0 o inválido; abortando simulación What-If."
            );
            return;
        }

        println!(
            "\x1B[1;37m[TRAYECTORIA DINÁMICA DE MEMORIA PROYECTADA SEGUNDO A SEGUNDO]\x1B[0m\n"
        );

        let summary = match Self::simulate_trajectory_inner(
            config,
            &base_snap,
            model,
            |t, used_pct, current_used_mb, current_cache_mb, p50, p90, t_evict| {
                // Visual bar rendering
                let bar_len: usize = 24;
                let filled = ((used_pct / 100.0) * bar_len as f64).round() as usize;
                let bar_color = if used_pct > 88.0 {
                    "\x1B[1;31m"
                } else if used_pct > 75.0 {
                    "\x1B[1;33m"
                } else {
                    "\x1B[1;32m"
                };

                let bar_str: String =
                    "█".repeat(filled.min(bar_len)) + &"░".repeat(bar_len.saturating_sub(filled));

                let alert_tag = if t_evict < 15.0 {
                    "\x1B[1;31m⚠️ ALERTA DEVICTION\x1B[0m"
                } else if used_pct > 88.0 {
                    "\x1B[1;33m⚡ ALTA PRESIÓN\x1B[0m"
                } else {
                    "\x1B[1;32m✓ SEGURO\x1B[0m"
                };

                println!(
                    "  t={:>2}s: [{}{}\x1B[0m] {:>5.1}% ({:>4.1} GB) | Cache: {:>4.1} GB | PSI P50: {:>4.2}% [P90: {:>4.2}%] | T_evict: {:>5.1}s  {}",
                    t,
                    bar_color,
                    bar_str,
                    used_pct,
                    current_used_mb / 1024.0,
                    current_cache_mb / 1024.0,
                    p50,
                    p90,
                    t_evict,
                    alert_tag
                );

                std::thread::sleep(Duration::from_millis(30));
            },
        ) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("\x1B[1;31m[ERROR SIMULADOR]\x1B[0m {}", e);
                return;
            }
        };

        println!("\n\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "\x1B[1;37m  📊 DICTAMEN DE RESILIENCIA DEL GEMELO DIGITAL (AI & HPC VERDICT)\x1B[0m"
        );
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "  • Pico Máximo Proyectado de RAM:    \x1B[1;33m{:.1}%\x1B[0m ({:.2} / {:.2} GB)",
            summary.max_simulated_ram_pct,
            (summary.max_simulated_ram_pct / 100.0) * total_ram_mb / 1024.0,
            total_ram_mb / 1024.0
        );
        println!(
            "  • Margen de Holgura Libre Mínimo:   \x1B[1;32m{:.2} GB de RAM física disponible\x1B[0m",
            (total_ram_mb - (summary.max_simulated_ram_pct / 100.0) * total_ram_mb) / 1024.0
        );
        println!(
            "  • Peor Escenario de Presión (P90):  \x1B[1;36m{:.2}%\x1B[0m (Intervalo de confianza 90%)",
            summary.max_psi_p90
        );
        println!(
            "  • Mínimo Tiempo a Evicción (T_ev):  \x1B[1;37m{:.1} segundos\x1B[0m",
            summary.min_t_evict
        );

        if summary.max_simulated_ram_pct > 92.0 {
            println!("  \x1B[1;31m✗ RIESGO DETECTADO:\x1B[0m La carga saturará el 92% de la RAM. Se activará compresión/Swap.");
            println!("  🛡️  Recomendación Activa: Ejecutar con \x1B[1;32m'cache-linux conf mode=SafeAutoTune'\x1B[0m antes de lanzar la tarea.");
        } else {
            println!("  \x1B[1;32m✓ SISTEMA SEGURO:\x1B[0m El Page Cache y la RAM física absorberán la carga sin congelamientos.");
            println!("  🚀 Recomendación: Puedes ejecutar la carga a máxima capacidad de hilos.");
        }
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::*;
    use std::time::Instant;

    fn make_base_snap(mem_total_kb: u64, mem_available_kb: u64, cached_kb: u64) -> SystemSnapshot {
        SystemSnapshot {
            timestamp: Instant::now(),
            memory: MemoryMetrics {
                mem_total_kb,
                mem_free_kb: mem_available_kb / 2,
                mem_available_kb,
                cached_kb,
                ..Default::default()
            },
            psi: PsiMetrics::default(),
            psi_io: PsiMetrics::default(),
            psi_cpu: PsiMetrics::default(),
            vmstat: VmStatMetrics::default(),
            sysctl: SysctlVmMetrics::default(),
            delta: DeltaMetrics::default(),
            self_footprint: SelfFootprint::default(),
            gpu: None,
        }
    }

    #[test]
    fn test_whatif_zero_ram_guard() {
        assert_eq!(WhatIfSimulator::safe_used_pct(100.0, 0.0), 0.0);
        assert_eq!(WhatIfSimulator::safe_used_pct(100.0, -5.0), 0.0);
        assert_eq!(WhatIfSimulator::safe_used_pct(f64::NAN, 1024.0), 0.0);
        assert_eq!(WhatIfSimulator::safe_used_pct(512.0, f64::INFINITY), 0.0);

        let cfg = WhatIfConfig {
            workload_name: "zero-ram".to_string(),
            surge_mb: 1024,
            duration_s: 10,
            simulated_threads: 4,
        };
        let zero_snap = make_base_snap(0, 0, 0);
        assert!(WhatIfSimulator::simulate_trajectory(&cfg, &zero_snap, None).is_err());
    }

    #[test]
    fn test_whatif_trajectory_with_tcn_model() {
        let cfg = WhatIfConfig {
            workload_name: "build-surge".to_string(),
            surge_mb: 2048,
            duration_s: 10,
            simulated_threads: 8,
        };
        let snap = make_base_snap(16_000_000, 8_000_000, 4_000_000);
        let model = MemoryTcnModel::new();
        let summary = WhatIfSimulator::simulate_trajectory(&cfg, &snap, Some(&model))
            .expect("Valid snapshot should simulate trajectory");

        assert!(summary.max_simulated_ram_pct.is_finite());
        assert!(summary.max_simulated_ram_pct > 0.0 && summary.max_simulated_ram_pct <= 100.0);
        assert!(summary.max_psi_p90.is_finite() && summary.max_psi_p90 >= 0.0);
        assert!(summary.min_t_evict.is_finite() && summary.min_t_evict > 0.0);
    }
}
