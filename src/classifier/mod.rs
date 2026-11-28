use crate::telemetry::SystemSnapshot;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkloadType {
    IdleOrSmooth,
    HeavyWriteIO,
    HeavyDiskStallIO,
    StreamingReadCachePollution,
    CompilationOrMemorySurge,
    MemoryStallPSI,
    MemoryFragmentationStall,
    ActiveSwapping,
    MetadataHeavyChurn,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkloadClassification {
    pub primary_type: WorkloadType,
    pub severity: u8, // 1 to 10
    pub reason: String,
    pub psi_warning: bool,
    pub cache_health_score: f64, // 0.0 to 100.0
}

pub struct Classifier;

impl Classifier {
    pub fn classify(snap: &SystemSnapshot) -> WorkloadClassification {
        let dirty_mb = snap.memory.dirty_kb as f64 / 1024.0;
        let dirty_limit_mb = if snap.sysctl.dirty_bytes > 0 {
            snap.sysctl.dirty_bytes as f64 / (1024.0 * 1024.0)
        } else {
            (snap.memory.mem_total_kb as f64 * (snap.sysctl.dirty_ratio as f64 / 100.0)) / 1024.0
        };
        let dirty_percent_of_limit = if dirty_limit_mb > 0.0 {
            (dirty_mb / dirty_limit_mb) * 100.0
        } else {
            0.0
        };

        let psi_some = snap.psi.some.avg10;
        let psi_full = snap.psi.full.avg10;
        let psi_io_some = snap.psi_io.some.avg10;
        let psi_cpu_some = snap.psi_cpu.some.avg10;
        let majfaults_per_sec = snap.delta.pgmajfault_rate;
        let pswpin_rate = snap.delta.pswpin_rate;
        let pswpout_rate = snap.delta.pswpout_rate;
        let compact_stall_rate = snap.delta.compact_stall_rate;
        let dirty_growth_mb_s = snap.delta.dirty_delta_kb_s / 1024.0;
        let cached_growth_mb_s = snap.delta.cached_delta_kb_s / 1024.0;
        let anon_growth_mb_s = snap.delta.anon_delta_kb_s / 1024.0;
        let read_rate_mb_s = snap.delta.pgpgin_rate * 4.0 / 1024.0; // 1 page = 4KB approx

        // Cache health calculation
        let mut cache_score = 100.0;
        if psi_some > 2.0 {
            cache_score -= (psi_some * 4.0).min(40.0);
        }
        if psi_io_some > 5.0 {
            cache_score -= (psi_io_some * 2.0).min(20.0);
        }
        if majfaults_per_sec > 10.0 {
            cache_score -= (majfaults_per_sec * 0.5).min(25.0);
        }
        if pswpin_rate > 5.0 {
            cache_score -= 15.0;
        }
        let cache_health_score = cache_score.clamp(0.0, 100.0);

        // 1. Severe PSI memory stalls
        if psi_full > 1.0 || psi_some > 8.0 || majfaults_per_sec > 50.0 {
            return WorkloadClassification {
                primary_type: WorkloadType::MemoryStallPSI,
                severity: 9,
                reason: format!(
                    "Alerta de latencia: PSI memory stall {:.1}%, fallos mayores de página {:.0}/s",
                    psi_some, majfaults_per_sec
                ),
                psi_warning: true,
                cache_health_score,
            };
        }

        // 2. Active Swapping Thrash
        if pswpin_rate > 20.0 || pswpout_rate > 50.0 {
            return WorkloadClassification {
                primary_type: WorkloadType::ActiveSwapping,
                severity: 8,
                reason: format!(
                    "Swapping activo: in {:.0} ops/s, out {:.0} ops/s",
                    pswpin_rate, pswpout_rate
                ),
                psi_warning: psi_some > 3.0,
                cache_health_score,
            };
        }

        // 3. Severe Disk I/O Stall
        if psi_io_some > 15.0 {
            return WorkloadClassification {
                primary_type: WorkloadType::HeavyDiskStallIO,
                severity: 7,
                reason: format!(
                    "Saturación de I/O en Disco: PSI I/O {:.1}%, writeback pendiente {:.1} MB",
                    psi_io_some, dirty_mb
                ),
                psi_warning: true,
                cache_health_score,
            };
        }

        // 4. Memory Compaction Stalls (Fragmentation)
        if compact_stall_rate > 10.0 {
            return WorkloadClassification {
                primary_type: WorkloadType::MemoryFragmentationStall,
                severity: 7,
                reason: format!(
                    "Fragmentación física: estancamientos de compactación a {:.0} eventos/s",
                    compact_stall_rate
                ),
                psi_warning: false,
                cache_health_score,
            };
        }

        // 5. Heavy Write I/O (Dirty memory filling up fast)
        if dirty_growth_mb_s > 15.0 || dirty_percent_of_limit > 50.0 {
            return WorkloadClassification {
                primary_type: WorkloadType::HeavyWriteIO,
                severity: 6,
                reason: format!(
                    "Escritura I/O masiva: páginas sucias crecen a {:.1} MB/s ({:.1}% del límite dirty)",
                    dirty_growth_mb_s, dirty_percent_of_limit
                ),
                psi_warning: false,
                cache_health_score,
            };
        }

        // 6. Large streaming read (Cache pollution)
        if cached_growth_mb_s > 30.0 && read_rate_mb_s > 40.0 && majfaults_per_sec < 5.0 {
            return WorkloadClassification {
                primary_type: WorkloadType::StreamingReadCachePollution,
                severity: 5,
                reason: format!(
                    "Lectura secuencial masiva: Caché llenándose a {:.1} MB/s (posible expulsión de binarios activos)",
                    cached_growth_mb_s
                ),
                psi_warning: false,
                cache_health_score,
            };
        }

        // 7. Memory Allocation Surge / Heavy Compilation
        if anon_growth_mb_s > 40.0 || (psi_cpu_some > 20.0 && anon_growth_mb_s > 10.0) {
            return WorkloadClassification {
                primary_type: WorkloadType::CompilationOrMemorySurge,
                severity: 4,
                reason: format!(
                    "Carga intensiva de compilación/CPU: PSI CPU {:.1}%, asignación anon +{:.1} MB/s",
                    psi_cpu_some, anon_growth_mb_s
                ),
                psi_warning: false,
                cache_health_score,
            };
        }

        // 8. Metadata heavy churn
        if snap.memory.slab_kb > (snap.memory.mem_total_kb / 4)
            && snap.sysctl.vfs_cache_pressure > 80
        {
            return WorkloadClassification {
                primary_type: WorkloadType::MetadataHeavyChurn,
                severity: 3,
                reason: format!(
                    "Uso elevado de Slab/Dentry ({:.1} GB) con vfs_cache_pressure={}",
                    snap.memory.slab_kb as f64 / 1024.0 / 1024.0,
                    snap.sysctl.vfs_cache_pressure
                ),
                psi_warning: false,
                cache_health_score,
            };
        }

        // 9. Idle / Smooth
        WorkloadClassification {
            primary_type: WorkloadType::IdleOrSmooth,
            severity: 1,
            reason: "Sistema equilibrado, baja presión de I/O y memoria".to_string(),
            psi_warning: false,
            cache_health_score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::*;
    use std::time::Instant;

    #[test]
    fn test_idle_classification() {
        let snap = SystemSnapshot {
            timestamp: Instant::now(),
            memory: MemoryMetrics {
                mem_total_kb: 16_000_000,
                mem_free_kb: 8_000_000,
                mem_available_kb: 10_000_000,
                ..Default::default()
            },
            psi: PsiMetrics::default(),
            psi_io: PsiMetrics::default(),
            psi_cpu: PsiMetrics::default(),
            vmstat: VmStatMetrics::default(),
            sysctl: SysctlVmMetrics {
                swappiness: 15,
                vfs_cache_pressure: 100,
                dirty_ratio: 20,
                dirty_background_ratio: 10,
                watermark_boost_factor: 15000,
                dirty_bytes: 0,
                dirty_background_bytes: 0,
            },
            delta: DeltaMetrics::default(),
            self_footprint: SelfFootprint::default(),
            gpu: None,
        };

        let res = Classifier::classify(&snap);
        assert_eq!(res.primary_type, WorkloadType::IdleOrSmooth);
        assert_eq!(res.severity, 1);
    }

    #[test]
    fn test_heavy_write_io_dirty_bytes_fallback() {
        let snap = SystemSnapshot {
            timestamp: Instant::now(),
            memory: MemoryMetrics {
                mem_total_kb: 16_000_000,
                mem_free_kb: 8_000_000,
                mem_available_kb: 10_000_000,
                dirty_kb: 600 * 1024, // 600 MB > 50% of 1 GB dirty_bytes limit
                ..Default::default()
            },
            psi: PsiMetrics::default(),
            psi_io: PsiMetrics::default(),
            psi_cpu: PsiMetrics::default(),
            vmstat: VmStatMetrics::default(),
            sysctl: SysctlVmMetrics {
                swappiness: 15,
                vfs_cache_pressure: 100,
                dirty_ratio: 0,
                dirty_background_ratio: 0,
                watermark_boost_factor: 15000,
                dirty_bytes: 1_073_741_824,
                dirty_background_bytes: 268_435_456,
            },
            delta: DeltaMetrics::default(),
            self_footprint: SelfFootprint::default(),
            gpu: None,
        };

        let res = Classifier::classify(&snap);
        assert_eq!(res.primary_type, WorkloadType::HeavyWriteIO);
    }
}
