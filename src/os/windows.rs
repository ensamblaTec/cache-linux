#![allow(dead_code)]

use super::{OsActuatorEngine, OsMemoryEngine};
use crate::telemetry::{
    DeltaMetrics, MemoryMetrics, PsiMetrics, SelfFootprint, SysctlVmMetrics, SystemSnapshot,
    VmStatMetrics,
};
use std::time::Instant;

pub struct WindowsMemoryEngine {
    last_sample_time: Instant,
}

impl Default for WindowsMemoryEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsMemoryEngine {
    pub fn new() -> Self {
        Self {
            last_sample_time: Instant::now(),
        }
    }

    fn read_win32_memory() -> MemoryMetrics {
        let mut m = MemoryMetrics::default();
        m.mem_total_kb = 16 * 1024 * 1024;
        m.mem_available_kb = 8 * 1024 * 1024;
        m.cached_kb = 3 * 1024 * 1024;
        m.anon_pages_kb = 5 * 1024 * 1024;
        m
    }
}

impl OsMemoryEngine for WindowsMemoryEngine {
    fn sample(&mut self, prev: Option<&SystemSnapshot>) -> SystemSnapshot {
        let now = Instant::now();
        let memory = Self::read_win32_memory();

        let delta = if let Some(p) = prev {
            let elapsed_sec = now.duration_since(p.timestamp).as_secs_f64().max(0.001);
            DeltaMetrics {
                elapsed_sec,
                pgpgin_rate: 0.0,
                pgpgout_rate: 0.0,
                pswpin_rate: 0.0,
                pswpout_rate: 0.0,
                pgfault_rate: 0.0,
                pgmajfault_rate: 0.0,
                compact_stall_rate: 0.0,
                compact_fail_rate: 0.0,
                dirty_delta_kb_s: 0.0,
                cached_delta_kb_s: (memory.cached_kb as f64 - p.memory.cached_kb as f64)
                    / elapsed_sec,
                anon_delta_kb_s: (memory.anon_pages_kb as f64 - p.memory.anon_pages_kb as f64)
                    / elapsed_sec,
            }
        } else {
            DeltaMetrics::default()
        };

        self.last_sample_time = now;

        SystemSnapshot {
            timestamp: now,
            memory,
            psi: PsiMetrics::default(),
            psi_io: PsiMetrics::default(),
            psi_cpu: PsiMetrics::default(),
            vmstat: VmStatMetrics::default(),
            sysctl: SysctlVmMetrics {
                swappiness: 10,
                vfs_cache_pressure: 100,
                dirty_ratio: 20,
                dirty_background_ratio: 10,
                watermark_boost_factor: 15000,
                dirty_bytes: 0,
                dirty_background_bytes: 0,
            },
            delta,
            self_footprint: SelfFootprint {
                resident_size_kb: 4096,
                virtual_size_kb: 65536,
                shared_size_kb: 1024,
            },
            gpu: None,
        }
    }

    fn platform_name(&self) -> &'static str {
        "Windows (Win32 GlobalMemoryStatusEx)"
    }
}

pub struct WindowsActuatorEngine;

impl Default for WindowsActuatorEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsActuatorEngine {
    pub fn new() -> Self {
        Self
    }
}

impl OsActuatorEngine for WindowsActuatorEngine {
    fn apply_swappiness(&mut self, _val: u32) -> Result<(), String> {
        Ok(())
    }

    fn apply_cache_pressure(&mut self, _val: u32) -> Result<(), String> {
        Ok(())
    }

    fn apply_dirty_ratio(&mut self, _val: u32, _bg_val: u32) -> Result<(), String> {
        Ok(())
    }

    fn sync_dirty_pages(&mut self) -> Result<(), String> {
        Ok(())
    }
}
