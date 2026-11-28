#![allow(dead_code)]

#[cfg(any(
    target_os = "linux",
    not(any(target_os = "macos", target_os = "windows"))
))]
pub mod linux;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "windows")]
pub mod windows;

use crate::telemetry::SystemSnapshot;

/// Hardware and OS Memory Telemetry Engine Trait
pub trait OsMemoryEngine: Send + Sync {
    fn sample(&mut self, prev: Option<&SystemSnapshot>) -> SystemSnapshot;
    fn platform_name(&self) -> &'static str;
}

/// OS Kernel Actuator Trait for tuning swappiness, cache pressure, and flushing
pub trait OsActuatorEngine: Send + Sync {
    fn apply_swappiness(&mut self, val: u32) -> Result<(), String>;
    fn apply_cache_pressure(&mut self, val: u32) -> Result<(), String>;
    fn apply_dirty_ratio(&mut self, val: u32, bg_val: u32) -> Result<(), String>;
    fn sync_dirty_pages(&mut self) -> Result<(), String>;
}

/// Factory to construct native OS memory engine for the running platform
pub fn create_native_memory_engine() -> Box<dyn OsMemoryEngine> {
    #[cfg(target_os = "linux")]
    {
        Box::new(linux::LinuxMemoryEngine::new())
    }
    #[cfg(target_os = "macos")]
    {
        Box::new(macos::MacOsMemoryEngine::new())
    }
    #[cfg(target_os = "windows")]
    {
        Box::new(windows::WindowsMemoryEngine::new())
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        Box::new(linux::LinuxMemoryEngine::new())
    }
}
