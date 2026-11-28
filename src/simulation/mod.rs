pub mod whatif;

use crate::classifier::{WorkloadClassification, WorkloadType};
use crate::telemetry::SystemSnapshot;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ActionType {
    TuneVfsCachePressure { from: u32, to: u32 },
    TuneSwappiness { from: u32, to: u32 },
    TuneDirtyRatios { bg_ratio_to: u32, ratio_to: u32 },
    BypassStreamCacheFadvise { stream_mb: f64 },
    ProactiveMemoryCompaction,
    ProactiveSwapReclaim { swap_mb_to_reclaim: f64 },
    NoActionNeeded,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulatedAction {
    pub name: String,
    pub action_type: ActionType,
    pub rationale: String,
    pub expected_benefit: String,
    pub predicted_psi_delta_percent: f64,
    pub predicted_cache_saved_mb: f64,
    pub confidence_score: f64, // 0.0 to 1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationReport {
    pub timestamp_sec: f64,
    pub current_workload: WorkloadClassification,
    pub proposed_actions: Vec<SimulatedAction>,
    pub summary: String,
}

pub struct SimulationEngine;

impl SimulationEngine {
    pub fn evaluate(snap: &SystemSnapshot, workload: &WorkloadClassification) -> SimulationReport {
        let mut proposed_actions = Vec::new();
        let curr_swappiness = snap.sysctl.swappiness;
        let curr_vfs = snap.sysctl.vfs_cache_pressure;
        let curr_dirty_bg = snap.sysctl.dirty_background_ratio;

        let free_mem_mb = snap.memory.mem_available_kb as f64 / 1024.0;
        let total_mem_mb = snap.memory.mem_total_kb as f64 / 1024.0;
        let mem_available_pct = if total_mem_mb > 0.0 {
            ((free_mem_mb / total_mem_mb) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let cached_mb = snap.memory.cached_kb as f64 / 1024.0;
        let byte_dirty_limits_active =
            snap.sysctl.dirty_bytes != 0 || snap.sysctl.dirty_background_bytes != 0;

        match workload.primary_type {
            WorkloadType::HeavyWriteIO => {
                if !byte_dirty_limits_active && curr_dirty_bg > 5 {
                    let dirty_mb = snap.memory.dirty_kb as f64 / 1024.0;
                    proposed_actions.push(SimulatedAction {
                        name: "Flushing Temprano de Páginas Sucias".to_string(),
                        action_type: ActionType::TuneDirtyRatios {
                            bg_ratio_to: 5,
                            ratio_to: 10,
                        },
                        rationale: format!(
                            "Páginas sucias acumuladas ({:.1} MB). Bajar background ratio activa `pdflush`/`kswapd` antes, evitando que los procesos se sincronicen en ráfagas que congelan la UI.",
                            dirty_mb
                        ),
                        expected_benefit: "Reduce micro-congelamientos de I/O en ~65% y suaviza la tasa de escritura a disco.".to_string(),
                        predicted_psi_delta_percent: -40.0,
                        predicted_cache_saved_mb: 0.0,
                        confidence_score: 0.88,
                    });
                }
            }

            WorkloadType::StreamingReadCachePollution => {
                let stream_estimate_mb = (snap.delta.cached_delta_kb_s / 1024.0) * 10.0;
                proposed_actions.push(SimulatedAction {
                    name: "Evicción Selectiva de Streams (Anti-Pollution)".to_string(),
                    action_type: ActionType::BypassStreamCacheFadvise {
                        stream_mb: stream_estimate_mb,
                    },
                    rationale: format!(
                        "Flujo de lectura secuencial detectado (~{:.1} MB/s). Sin fadvise(POSIX_FADV_DONTNEED), este stream desplazará la memoria activa de navegadores y herramientas.",
                        snap.delta.cached_delta_kb_s / 1024.0
                    ),
                    expected_benefit: format!(
                        "Preserva ~{:.0} MB de Page Cache útil para aplicaciones interactivas.",
                        stream_estimate_mb.min(cached_mb * 0.3)
                    ),
                    predicted_psi_delta_percent: -25.0,
                    predicted_cache_saved_mb: stream_estimate_mb.min(cached_mb * 0.3),
                    confidence_score: 0.92,
                });
            }

            WorkloadType::MemoryStallPSI | WorkloadType::ActiveSwapping => {
                if total_mem_mb > 0.0 && curr_swappiness > 20 && mem_available_pct < 15.0 {
                    proposed_actions.push(SimulatedAction {
                        name: "Reducción de Swappiness bajo Presión".to_string(),
                        action_type: ActionType::TuneSwappiness {
                            from: curr_swappiness,
                            to: 10,
                        },
                        rationale: format!(
                            "Presión de memoria alta (PSI {:.1}%). Forzar menos swap a disco lento reduce el stall de CPU esperando páginas de swap.",
                            snap.psi.some.avg10
                        ),
                        expected_benefit: "Disminución de fallos mayores de página (pgmajfault) y desbloqueo de hilos en espera de I/O.".to_string(),
                        predicted_psi_delta_percent: -35.0,
                        predicted_cache_saved_mb: 0.0,
                        confidence_score: 0.85,
                    });
                }

                if snap.vmstat.compact_stall > 0 || snap.memory.mem_free_kb < 300_000 {
                    proposed_actions.push(SimulatedAction {
                        name: "Compactación Preventiva de Memoria".to_string(),
                        action_type: ActionType::ProactiveMemoryCompaction,
                        rationale: "Fragmentación de páginas en memoria impidiendo asignaciones contiguas rápidas.".to_string(),
                        expected_benefit: "Mejora la velocidad de asignación de bloques contiguos de páginas HugePages.".to_string(),
                        predicted_psi_delta_percent: -15.0,
                        predicted_cache_saved_mb: 0.0,
                        confidence_score: 0.78,
                    });
                }
            }

            WorkloadType::MetadataHeavyChurn => {
                if curr_vfs > 50 {
                    proposed_actions.push(SimulatedAction {
                        name: "Protección de Dentry/Inode Cache (vfs_cache_pressure)".to_string(),
                        action_type: ActionType::TuneVfsCachePressure {
                            from: curr_vfs,
                            to: 50,
                        },
                        rationale: format!(
                            "Alto volumen de metadatos en Slab ({:.1} GB). Reducir vfs_cache_pressure de {} a 50 evita que el kernel descarte metadatos de archivos abiertos frecuentemente.",
                            snap.memory.slab_kb as f64 / 1024.0 / 1024.0,
                            curr_vfs
                        ),
                        expected_benefit: "Acelera búsquedas de archivos, git status y compilaciones en un 15-30%.".to_string(),
                        predicted_psi_delta_percent: -10.0,
                        predicted_cache_saved_mb: (snap.memory.sreclaimable_kb as f64 / 1024.0)
                            * 0.2,
                        confidence_score: 0.89,
                    });
                }
            }

            WorkloadType::CompilationOrMemorySurge => {
                if curr_vfs != 50 {
                    proposed_actions.push(SimulatedAction {
                        name: "Perfil de Alto Rendimiento para Builds".to_string(),
                        action_type: ActionType::TuneVfsCachePressure {
                            from: curr_vfs,
                            to: 50,
                        },
                        rationale: "Fase de compilación intensiva detectada. Mantener árboles de directorios e inodes en RAM acelera el linker y rustc/gcc.".to_string(),
                        expected_benefit: "Reducción de I/O en árbol de `target/` o `node_modules`.".to_string(),
                        predicted_psi_delta_percent: -12.0,
                        predicted_cache_saved_mb: 0.0,
                        confidence_score: 0.90,
                    });
                }
            }

            WorkloadType::HeavyDiskStallIO => {
                if !byte_dirty_limits_active && curr_dirty_bg > 5 {
                    proposed_actions.push(SimulatedAction {
                        name: "Flushing de Emergencia de Disco (I/O Stall)".to_string(),
                        action_type: ActionType::TuneDirtyRatios {
                            bg_ratio_to: 5,
                            ratio_to: 10,
                        },
                        rationale: format!(
                            "Presión de I/O en disco alta (PSI I/O {:.1}%). Forzar inicio temprano de escritura reduce los picos de bloqueo de la cola de disco.",
                            snap.psi_io.some.avg10
                        ),
                        expected_benefit: "Descongestiona la cola de I/O y reduce la latencia de disco.".to_string(),
                        predicted_psi_delta_percent: -30.0,
                        predicted_cache_saved_mb: 0.0,
                        confidence_score: 0.86,
                    });
                }
            }

            WorkloadType::MemoryFragmentationStall => {
                proposed_actions.push(SimulatedAction {
                    name: "Compactación Preventiva de Memoria Fragmentada".to_string(),
                    action_type: ActionType::ProactiveMemoryCompaction,
                    rationale: format!(
                        "Estancamientos de compactación detectados ({:.0} eventos/s). Compactar proactivamente evita pausas al solicitar páginas contiguas.",
                        snap.delta.compact_stall_rate
                    ),
                    expected_benefit: "Reduce la latencia de asignación contigua en 40-70%.".to_string(),
                    predicted_psi_delta_percent: -20.0,
                    predicted_cache_saved_mb: 0.0,
                    confidence_score: 0.82,
                });
            }

            WorkloadType::IdleOrSmooth => {
                // Check if current system parameters are non-optimal even in idle
                if mem_available_pct > 40.0 && curr_swappiness > 15 {
                    proposed_actions.push(SimulatedAction {
                        name: "Optimización de Latencia en Reposo / Escritorio".to_string(),
                        action_type: ActionType::TuneSwappiness {
                            from: curr_swappiness,
                            to: 10,
                        },
                        rationale: format!(
                            "Sistema con {:.1}% de RAM libre. Swappiness={} es innecesariamente agresivo; 10 mantiene las apps en RAM sin ir a swap.",
                            mem_available_pct, curr_swappiness
                        ),
                        expected_benefit: "Respuesta instantánea al cambiar entre aplicaciones en segundo plano.".to_string(),
                        predicted_psi_delta_percent: -5.0,
                        predicted_cache_saved_mb: 0.0,
                        confidence_score: 0.94,
                    });
                }

                let swap_used_mb = snap.memory.swap_used_kb() as f64 / 1024.0;
                let available_mb = snap.memory.mem_available_kb as f64 / 1024.0;
                let margin_mb = 1536.0;
                if swap_used_mb > 256.0
                    && available_mb > (swap_used_mb + margin_mb)
                    && snap.psi.some.avg10 < 1.0
                {
                    proposed_actions.push(SimulatedAction {
                        name: "Reclamación Proactiva de Swap a RAM".to_string(),
                        action_type: ActionType::ProactiveSwapReclaim {
                            swap_mb_to_reclaim: swap_used_mb,
                        },
                        rationale: format!(
                            "Sistema en reposo con {:.1} GB de RAM disponible y {:.1} GB en Swap. Evacuar la Swap a RAM física elimina latencias de lectura en disco.",
                            available_mb / 1024.0,
                            swap_used_mb / 1024.0
                        ),
                        expected_benefit: "Respuesta de 0ms al despertar aplicaciones inactivas sin fallos de página.".to_string(),
                        predicted_psi_delta_percent: -10.0,
                        predicted_cache_saved_mb: 0.0,
                        confidence_score: 0.95,
                    });
                }
            }
        }

        if proposed_actions.is_empty() {
            proposed_actions.push(SimulatedAction {
                name: "Configuración Óptima".to_string(),
                action_type: ActionType::NoActionNeeded,
                rationale: "Los parámetros actuales coinciden con la carga de trabajo observada."
                    .to_string(),
                expected_benefit: "Sin cambios requeridos.".to_string(),
                predicted_psi_delta_percent: 0.0,
                predicted_cache_saved_mb: 0.0,
                confidence_score: 1.0,
            });
        }

        let summary = format!(
            "Simulación evaluada con {} acciones propuestas para mitigar '{}'.",
            proposed_actions.len(),
            workload.reason
        );

        SimulationReport {
            timestamp_sec: snap.delta.elapsed_sec,
            current_workload: workload.clone(),
            proposed_actions,
            summary,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classifier::Classifier;
    use crate::telemetry::*;
    use std::time::Instant;

    #[test]
    fn test_simulation_stream_pollution() {
        let snap = SystemSnapshot {
            timestamp: Instant::now(),
            memory: MemoryMetrics {
                mem_total_kb: 16_000_000,
                mem_free_kb: 2_000_000,
                mem_available_kb: 4_000_000,
                cached_kb: 8_000_000,
                ..Default::default()
            },
            psi: PsiMetrics::default(),
            vmstat: VmStatMetrics::default(),
            sysctl: SysctlVmMetrics {
                swappiness: 60,
                vfs_cache_pressure: 100,
                dirty_ratio: 20,
                dirty_background_ratio: 10,
                watermark_boost_factor: 15000,
                ..Default::default()
            },
            delta: DeltaMetrics {
                elapsed_sec: 1.0,
                cached_delta_kb_s: 45_000.0,
                pgpgin_rate: 15_000.0,
                ..Default::default()
            },
            self_footprint: SelfFootprint::default(),
            psi_io: PsiMetrics::default(),
            psi_cpu: PsiMetrics::default(),
            gpu: None,
        };

        let classification = Classifier::classify(&snap);
        let report = SimulationEngine::evaluate(&snap, &classification);
        assert!(!report.proposed_actions.is_empty());
        assert!(matches!(
            report.proposed_actions[0].action_type,
            ActionType::BypassStreamCacheFadvise { .. }
        ));
    }

    #[test]
    fn test_simulation_zero_total_ram_no_nan() {
        let snap = SystemSnapshot {
            timestamp: Instant::now(),
            memory: MemoryMetrics::default(),
            psi: PsiMetrics::default(),
            psi_io: PsiMetrics::default(),
            psi_cpu: PsiMetrics::default(),
            vmstat: VmStatMetrics::default(),
            sysctl: SysctlVmMetrics {
                swappiness: 60,
                vfs_cache_pressure: 100,
                dirty_ratio: 20,
                dirty_background_ratio: 10,
                watermark_boost_factor: 15000,
                ..Default::default()
            },
            delta: DeltaMetrics::default(),
            self_footprint: SelfFootprint::default(),
            gpu: None,
        };

        for wt in [
            WorkloadType::IdleOrSmooth,
            WorkloadType::MemoryStallPSI,
            WorkloadType::HeavyWriteIO,
        ] {
            let classification = WorkloadClassification {
                primary_type: wt,
                severity: 5,
                reason: "zero-ram test".to_string(),
                psi_warning: false,
                cache_health_score: 100.0,
            };
            let report = SimulationEngine::evaluate(&snap, &classification);
            assert!(!report.proposed_actions.is_empty());
            for action in &report.proposed_actions {
                assert!(action.predicted_psi_delta_percent.is_finite());
                assert!(action.predicted_cache_saved_mb.is_finite());
                assert!(action.confidence_score.is_finite());
            }
        }
    }

    #[test]
    fn test_simulation_respects_dirty_bytes() {
        let make_snap_with_dirty = |dirty_bytes: u64, dirty_background_bytes: u64| SystemSnapshot {
            timestamp: Instant::now(),
            memory: MemoryMetrics {
                mem_total_kb: 16_000_000,
                mem_free_kb: 4_000_000,
                mem_available_kb: 8_000_000,
                dirty_kb: 256_000,
                ..Default::default()
            },
            psi: PsiMetrics::default(),
            psi_io: PsiMetrics::default(),
            psi_cpu: PsiMetrics::default(),
            vmstat: VmStatMetrics::default(),
            sysctl: SysctlVmMetrics {
                swappiness: 60,
                vfs_cache_pressure: 100,
                dirty_ratio: 20,
                dirty_background_ratio: 10,
                watermark_boost_factor: 15000,
                dirty_bytes,
                dirty_background_bytes,
            },
            delta: DeltaMetrics::default(),
            self_footprint: SelfFootprint::default(),
            gpu: None,
        };

        for wt in [WorkloadType::HeavyWriteIO, WorkloadType::HeavyDiskStallIO] {
            let classification = WorkloadClassification {
                primary_type: wt,
                severity: 6,
                reason: "dirty test".to_string(),
                psi_warning: false,
                cache_health_score: 90.0,
            };

            for (db, dbg) in [
                (1_073_741_824, 0),
                (0, 268_435_456),
                (1_073_741_824, 268_435_456),
            ] {
                let snap = make_snap_with_dirty(db, dbg);
                let report = SimulationEngine::evaluate(&snap, &classification);
                assert!(
                    !report
                        .proposed_actions
                        .iter()
                        .any(|a| matches!(a.action_type, ActionType::TuneDirtyRatios { .. })),
                    "Should not propose TuneDirtyRatios when byte limits are active ({}, {})",
                    db,
                    dbg
                );
            }

            let snap_zero = make_snap_with_dirty(0, 0);
            let report_zero = SimulationEngine::evaluate(&snap_zero, &classification);
            assert!(
                report_zero
                    .proposed_actions
                    .iter()
                    .any(|a| matches!(a.action_type, ActionType::TuneDirtyRatios { .. })),
                "Should propose TuneDirtyRatios when byte limits are both 0"
            );
        }
    }
}
