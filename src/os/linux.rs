#![allow(dead_code)]

use super::{OsActuatorEngine, OsMemoryEngine};
use crate::telemetry::proc_reader::ProcReader;
use crate::telemetry::SystemSnapshot;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

pub struct LinuxMemoryEngine {
    reader: ProcReader,
}

impl Default for LinuxMemoryEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxMemoryEngine {
    pub fn new() -> Self {
        Self {
            reader: ProcReader::new(),
        }
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn sync();
}

impl OsMemoryEngine for LinuxMemoryEngine {
    fn sample(&mut self, prev: Option<&SystemSnapshot>) -> SystemSnapshot {
        self.reader.take_snapshot(prev)
    }

    fn platform_name(&self) -> &'static str {
        "Linux (ProcFS + PSI Zero-Alloc)"
    }
}

pub struct LinuxActuatorEngine;

impl Default for LinuxActuatorEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxActuatorEngine {
    pub fn new() -> Self {
        Self
    }

    fn write_sysctl(path: &Path, value: &str) -> Result<(), String> {
        let mut file = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| format!("No se pudo abrir {} para escritura: {}", path.display(), e))?;
        file.write_all(value.as_bytes())
            .map_err(|e| format!("Error al escribir en {}: {}", path.display(), e))?;
        Ok(())
    }

    fn read_sysctl_u64(path: &Path) -> u64 {
        fs::read_to_string(path)
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
    }

    pub(crate) fn apply_dirty_ratio_in_dir(
        dir: &Path,
        val: u32,
        bg_val: u32,
    ) -> Result<(), String> {
        if Self::read_sysctl_u64(&dir.join("dirty_bytes")) != 0
            || Self::read_sysctl_u64(&dir.join("dirty_background_bytes")) != 0
        {
            return Ok(());
        }
        Self::write_sysctl(&dir.join("dirty_ratio"), &val.to_string())?;
        Self::write_sysctl(&dir.join("dirty_background_ratio"), &bg_val.to_string())
    }
}

impl OsActuatorEngine for LinuxActuatorEngine {
    fn apply_swappiness(&mut self, val: u32) -> Result<(), String> {
        Self::write_sysctl(Path::new("/proc/sys/vm/swappiness"), &val.to_string())
    }

    fn apply_cache_pressure(&mut self, val: u32) -> Result<(), String> {
        Self::write_sysctl(
            Path::new("/proc/sys/vm/vfs_cache_pressure"),
            &val.to_string(),
        )
    }

    fn apply_dirty_ratio(&mut self, val: u32, bg_val: u32) -> Result<(), String> {
        Self::apply_dirty_ratio_in_dir(Path::new("/proc/sys/vm"), val, bg_val)
    }

    fn sync_dirty_pages(&mut self) -> Result<(), String> {
        #[cfg(unix)]
        unsafe {
            sync();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_linux_actuator_engine_respects_dirty_bytes() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "cache_linux_os_test_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("dirty_bytes"), "1073741824\n").unwrap();
        fs::write(dir.join("dirty_background_bytes"), "0\n").unwrap();
        fs::write(dir.join("dirty_ratio"), "0\n").unwrap();
        fs::write(dir.join("dirty_background_ratio"), "0\n").unwrap();

        LinuxActuatorEngine::apply_dirty_ratio_in_dir(&dir, 20, 10).unwrap();
        assert_eq!(fs::read_to_string(dir.join("dirty_ratio")).unwrap(), "0\n");
        assert_eq!(
            fs::read_to_string(dir.join("dirty_background_ratio")).unwrap(),
            "0\n"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
