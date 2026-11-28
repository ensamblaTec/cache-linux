#![allow(dead_code)]

use super::{OsActuatorEngine, OsMemoryEngine};
use crate::telemetry::{
    DeltaMetrics, MemoryMetrics, PsiMetrics, SelfFootprint, SysctlVmMetrics, SystemSnapshot,
    VmStatMetrics,
};
use std::time::Instant;

pub struct MacOsMemoryEngine {
    last_sample_time: Instant,
}

impl Default for MacOsMemoryEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MacOsMemoryEngine {
    pub fn new() -> Self {
        Self {
            last_sample_time: Instant::now(),
        }
    }

    #[cfg(target_os = "macos")]
    fn parse_vm_stat_page_size(text: &str) -> u64 {
        if let Some(sz) = text
            .lines()
            .next()
            .and_then(|line| line.split("page size of ").nth(1))
            .and_then(|after| after.split_whitespace().next())
            .and_then(|num| num.parse::<u64>().ok())
            .filter(|&sz| sz > 0)
        {
            return sz;
        }
        crate::telemetry::proc_reader::ProcReader::os_page_size_bytes()
    }

    /// Read Mach memory statistics on Darwin macOS
    fn read_darwin_memory() -> MemoryMetrics {
        let mut m = MemoryMetrics::default();

        #[cfg(target_os = "macos")]
        {
            use std::process::Command;
            // Query sysctl hw.memsize
            if let Ok(output) = Command::new("sysctl").arg("-n").arg("hw.memsize").output() {
                if let Ok(text) = std::str::from_utf8(&output.stdout) {
                    if let Ok(bytes) = text.trim().parse::<u64>() {
                        m.mem_total_kb = bytes / 1024;
                    }
                }
            }

            // Query vm_stat for page counters
            if let Ok(output) = Command::new("vm_stat").output() {
                if let Ok(text) = std::str::from_utf8(&output.stdout) {
                    let page_size = Self::parse_vm_stat_page_size(text);
                    for line in text.lines() {
                        let parts: Vec<&str> = line.split(':').collect();
                        if parts.len() == 2 {
                            let key = parts[0].trim();
                            let val_str = parts[1].trim().trim_end_matches('.');
                            if let Ok(count) = val_str.parse::<u64>() {
                                let kb = (count * page_size) / 1024;
                                match key {
                                    "Pages free" => m.mem_free_kb = kb,
                                    "Pages active" => m.active_kb = kb,
                                    "Pages inactive" => m.inactive_kb = kb,
                                    "Pages speculative" => m.cached_kb += kb,
                                    "Pages wired down" => m.slab_kb = kb,
                                    "Pages occupied by compressor" => m.buffers_kb = kb,
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }

            m.mem_available_kb = m.mem_free_kb + m.inactive_kb + m.cached_kb;
            m.anon_pages_kb = m.active_kb;
        }

        #[cfg(not(target_os = "macos"))]
        {
            m.mem_total_kb = 16 * 1024 * 1024;
            m.mem_available_kb = 8 * 1024 * 1024;
            m.cached_kb = 3 * 1024 * 1024;
            m.anon_pages_kb = 5 * 1024 * 1024;
        }

        m
    }
}

impl OsMemoryEngine for MacOsMemoryEngine {
    fn sample(&mut self, prev: Option<&SystemSnapshot>) -> SystemSnapshot {
        let now = Instant::now();
        let memory = Self::read_darwin_memory();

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
        "macOS (Darwin Mach VM Stats)"
    }
}

pub struct MacOsActuatorEngine;

impl Default for MacOsActuatorEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MacOsActuatorEngine {
    pub fn new() -> Self {
        Self
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn sync();
}

impl OsActuatorEngine for MacOsActuatorEngine {
    fn apply_swappiness(&mut self, _val: u32) -> Result<(), String> {
        // macOS uses dynamic compressor pool rather than swappiness sysctl
        Ok(())
    }

    fn apply_cache_pressure(&mut self, _val: u32) -> Result<(), String> {
        Ok(())
    }

    fn apply_dirty_ratio(&mut self, _val: u32, _bg_val: u32) -> Result<(), String> {
        Ok(())
    }

    fn sync_dirty_pages(&mut self) -> Result<(), String> {
        #[cfg(unix)]
        unsafe {
            sync();
        }
        Ok(())
    }
}
