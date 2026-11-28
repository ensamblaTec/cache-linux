pub mod proc_reader;

use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryMetrics {
    pub mem_total_kb: u64,
    pub mem_free_kb: u64,
    pub mem_available_kb: u64,
    pub buffers_kb: u64,
    pub cached_kb: u64,
    pub swap_cached_kb: u64,
    pub active_kb: u64,
    pub inactive_kb: u64,
    pub active_anon_kb: u64,
    pub inactive_anon_kb: u64,
    pub active_file_kb: u64,
    pub inactive_file_kb: u64,
    pub swap_total_kb: u64,
    pub swap_free_kb: u64,
    pub dirty_kb: u64,
    pub writeback_kb: u64,
    pub anon_pages_kb: u64,
    pub mapped_kb: u64,
    pub shmem_kb: u64,
    pub slab_kb: u64,
    pub sreclaimable_kb: u64,
    pub zswap_kb: u64,
    pub zswapped_kb: u64,
}

impl MemoryMetrics {
    pub fn used_kb(&self) -> u64 {
        self.mem_total_kb.saturating_sub(self.mem_available_kb)
    }

    pub fn used_percent(&self) -> f64 {
        if self.mem_total_kb == 0 {
            0.0
        } else {
            (self.used_kb() as f64 / self.mem_total_kb as f64) * 100.0
        }
    }

    pub fn page_cache_kb(&self) -> u64 {
        self.cached_kb
            .saturating_add(self.sreclaimable_kb)
            .saturating_sub(self.shmem_kb)
    }

    pub fn swap_used_kb(&self) -> u64 {
        self.swap_total_kb.saturating_sub(self.swap_free_kb)
    }

    pub fn swap_used_percent(&self) -> f64 {
        if self.swap_total_kb == 0 {
            0.0
        } else {
            (self.swap_used_kb() as f64 / self.swap_total_kb as f64) * 100.0
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PsiLine {
    pub avg10: f64,
    pub avg60: f64,
    pub avg300: f64,
    pub total_usec: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PsiMetrics {
    pub some: PsiLine,
    pub full: PsiLine,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuMetrics {
    pub gpu_utilization_pct: f64,
    pub vram_used_mb: f64,
    pub vram_total_mb: f64,
    pub temperature_c: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VmStatMetrics {
    pub pgpgin: u64,
    pub pgpgout: u64,
    pub pswpin: u64,
    pub pswpout: u64,
    pub pgfault: u64,
    pub pgmajfault: u64,
    pub pgalloc_normal: u64,
    pub pgfree: u64,
    pub pgactivate: u64,
    pub pgdeactivate: u64,
    pub compact_stall: u64,
    pub compact_fail: u64,
    pub compact_success: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SysctlVmMetrics {
    pub swappiness: u32,
    pub vfs_cache_pressure: u32,
    pub dirty_ratio: u32,
    pub dirty_background_ratio: u32,
    pub watermark_boost_factor: u32,
    #[serde(default)]
    pub dirty_bytes: u64,
    #[serde(default)]
    pub dirty_background_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SelfFootprint {
    pub virtual_size_kb: u64,
    pub resident_size_kb: u64,
    pub shared_size_kb: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DeltaMetrics {
    pub elapsed_sec: f64,
    pub pgpgin_rate: f64,
    pub pgpgout_rate: f64,
    pub pswpin_rate: f64,
    pub pswpout_rate: f64,
    pub pgfault_rate: f64,
    pub pgmajfault_rate: f64,
    pub compact_stall_rate: f64,
    pub compact_fail_rate: f64,
    pub dirty_delta_kb_s: f64,
    pub cached_delta_kb_s: f64,
    pub anon_delta_kb_s: f64,
}

#[derive(Debug, Clone)]
pub struct SystemSnapshot {
    pub timestamp: Instant,
    pub memory: MemoryMetrics,
    pub psi: PsiMetrics,
    pub psi_io: PsiMetrics,
    pub psi_cpu: PsiMetrics,
    pub vmstat: VmStatMetrics,
    pub sysctl: SysctlVmMetrics,
    pub delta: DeltaMetrics,
    pub self_footprint: SelfFootprint,
    pub gpu: Option<GpuMetrics>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sysctl_vm_metrics_serde_roundtrip() {
        let metrics = SysctlVmMetrics {
            swappiness: 15,
            vfs_cache_pressure: 80,
            dirty_ratio: 0,
            dirty_background_ratio: 0,
            watermark_boost_factor: 15000,
            dirty_bytes: 1_073_741_824,
            dirty_background_bytes: 268_435_456,
        };
        let json = serde_json::to_string(&metrics).expect("serialize SysctlVmMetrics");
        let parsed: SysctlVmMetrics = serde_json::from_str(&json).expect("deserialize roundtrip");
        assert_eq!(parsed, metrics);
    }

    #[test]
    fn test_sysctl_vm_metrics_legacy_json_defaults_dirty_bytes() {
        let legacy_json = r#"{
            "swappiness": 60,
            "vfs_cache_pressure": 100,
            "dirty_ratio": 20,
            "dirty_background_ratio": 10,
            "watermark_boost_factor": 15000
        }"#;
        let parsed: SysctlVmMetrics =
            serde_json::from_str(legacy_json).expect("deserialize legacy SysctlVmMetrics");
        assert_eq!(parsed.swappiness, 60);
        assert_eq!(parsed.dirty_ratio, 20);
        assert_eq!(parsed.dirty_background_ratio, 10);
        assert_eq!(parsed.dirty_bytes, 0);
        assert_eq!(parsed.dirty_background_bytes, 0);
    }
}
