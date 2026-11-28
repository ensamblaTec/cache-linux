use super::{
    DeltaMetrics, GpuMetrics, MemoryMetrics, PsiLine, PsiMetrics, SelfFootprint, SysctlVmMetrics,
    SystemSnapshot, VmStatMetrics,
};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

pub struct ProcReader {
    buffer: Vec<u8>,
    meminfo_file: Option<File>,
    psi_file: Option<File>,
    psi_io_file: Option<File>,
    psi_cpu_file: Option<File>,
    vmstat_file: Option<File>,
    statm_file: Option<File>,
    cached_gpu: Option<GpuMetrics>,
    last_gpu_query: Option<Instant>,
}

impl Default for ProcReader {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcReader {
    pub fn new() -> Self {
        Self {
            buffer: Vec::with_capacity(65536),
            meminfo_file: File::open("/proc/meminfo").ok(),
            psi_file: File::open("/proc/pressure/memory").ok(),
            psi_io_file: File::open("/proc/pressure/io").ok(),
            psi_cpu_file: File::open("/proc/pressure/cpu").ok(),
            vmstat_file: File::open("/proc/vmstat").ok(),
            statm_file: File::open("/proc/self/statm").ok(),
            cached_gpu: None,
            last_gpu_query: None,
        }
    }

    fn read_file_to_str<'a>(
        file_opt: &mut Option<File>,
        buffer: &'a mut Vec<u8>,
        path: &str,
    ) -> Option<&'a str> {
        if file_opt.is_none() {
            *file_opt = File::open(path).ok();
        }
        {
            let file = file_opt.as_mut()?;
            if file.seek(SeekFrom::Start(0)).is_err() {
                *file_opt = None;
            }
        }
        if file_opt.is_none() {
            *file_opt = File::open(path).ok();
        }
        let file = file_opt.as_mut()?;
        buffer.clear();
        if file.read_to_end(buffer).is_err() {
            *file_opt = File::open(path).ok();
            let reopened = file_opt.as_mut()?;
            buffer.clear();
            reopened.read_to_end(buffer).ok()?;
        }
        std::str::from_utf8(buffer).ok()
    }

    pub(crate) fn parse_meminfo_str(content: &str) -> MemoryMetrics {
        let mut m = MemoryMetrics::default();
        for line in content.lines() {
            let mut parts = line.split_whitespace();
            let key = match parts.next() {
                Some(k) => k,
                None => continue,
            };
            let val = match parts.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(v) => v,
                None => continue,
            };

            match key {
                "MemTotal:" => m.mem_total_kb = val,
                "MemFree:" => m.mem_free_kb = val,
                "MemAvailable:" => m.mem_available_kb = val,
                "Buffers:" => m.buffers_kb = val,
                "Cached:" => m.cached_kb = val,
                "SwapCached:" => m.swap_cached_kb = val,
                "Active:" => m.active_kb = val,
                "Inactive:" => m.inactive_kb = val,
                "Active(anon):" => m.active_anon_kb = val,
                "Inactive(anon):" => m.inactive_anon_kb = val,
                "Active(file):" => m.active_file_kb = val,
                "Inactive(file):" => m.inactive_file_kb = val,
                "SwapTotal:" => m.swap_total_kb = val,
                "SwapFree:" => m.swap_free_kb = val,
                "Dirty:" => m.dirty_kb = val,
                "Writeback:" => m.writeback_kb = val,
                "AnonPages:" => m.anon_pages_kb = val,
                "Mapped:" => m.mapped_kb = val,
                "Shmem:" => m.shmem_kb = val,
                "Slab:" => m.slab_kb = val,
                "SReclaimable:" => m.sreclaimable_kb = val,
                "Zswap:" => m.zswap_kb = val,
                "Zswapped:" => m.zswapped_kb = val,
                _ => {}
            }
        }
        m
    }

    pub fn read_meminfo(&mut self) -> MemoryMetrics {
        match Self::read_file_to_str(&mut self.meminfo_file, &mut self.buffer, "/proc/meminfo") {
            Some(c) => Self::parse_meminfo_str(c),
            None => MemoryMetrics::default(),
        }
    }

    pub fn read_psi(&mut self) -> PsiMetrics {
        Self::read_psi_from_file(
            &mut self.psi_file,
            &mut self.buffer,
            "/proc/pressure/memory",
        )
    }

    pub fn read_psi_io(&mut self) -> PsiMetrics {
        Self::read_psi_from_file(&mut self.psi_io_file, &mut self.buffer, "/proc/pressure/io")
    }

    pub fn read_psi_cpu(&mut self) -> PsiMetrics {
        Self::read_psi_from_file(
            &mut self.psi_cpu_file,
            &mut self.buffer,
            "/proc/pressure/cpu",
        )
    }

    fn read_psi_from_file(
        file_opt: &mut Option<File>,
        buffer: &mut Vec<u8>,
        path: &str,
    ) -> PsiMetrics {
        match Self::read_file_to_str(file_opt, buffer, path) {
            Some(c) => Self::parse_psi_str(c),
            None => PsiMetrics::default(),
        }
    }

    pub(crate) fn parse_psi_str(content: &str) -> PsiMetrics {
        let mut psi = PsiMetrics::default();
        for line in content.lines() {
            if line.starts_with("some") {
                psi.some = Self::parse_psi_line(line);
            } else if line.starts_with("full") {
                psi.full = Self::parse_psi_line(line);
            }
        }
        psi
    }

    fn parse_psi_line(line: &str) -> PsiLine {
        let mut res = PsiLine::default();
        for token in line.split_whitespace().skip(1) {
            if let Some((k, v)) = token.split_once('=') {
                match k {
                    "avg10" => res.avg10 = v.parse::<f64>().unwrap_or(0.0),
                    "avg60" => res.avg60 = v.parse::<f64>().unwrap_or(0.0),
                    "avg300" => res.avg300 = v.parse::<f64>().unwrap_or(0.0),
                    "total" => res.total_usec = v.parse::<u64>().unwrap_or(0),
                    _ => {}
                }
            }
        }
        res
    }

    pub(crate) fn parse_vmstat_str(content: &str) -> VmStatMetrics {
        let mut v = VmStatMetrics::default();
        for line in content.lines() {
            let mut parts = line.split_whitespace();
            let key = match parts.next() {
                Some(k) => k,
                None => continue,
            };
            let val = match parts.next().and_then(|x| x.parse::<u64>().ok()) {
                Some(x) => x,
                None => continue,
            };

            match key {
                "pgpgin" => v.pgpgin = val,
                "pgpgout" => v.pgpgout = val,
                "pswpin" => v.pswpin = val,
                "pswpout" => v.pswpout = val,
                "pgfault" => v.pgfault = val,
                "pgmajfault" => v.pgmajfault = val,
                "pgalloc_normal" => v.pgalloc_normal = val,
                "pgfree" => v.pgfree = val,
                "pgactivate" => v.pgactivate = val,
                "pgdeactivate" => v.pgdeactivate = val,
                "compact_stall" => v.compact_stall = val,
                "compact_fail" => v.compact_fail = val,
                "compact_success" => v.compact_success = val,
                _ => {}
            }
        }
        v
    }

    pub fn read_vmstat(&mut self) -> VmStatMetrics {
        match Self::read_file_to_str(&mut self.vmstat_file, &mut self.buffer, "/proc/vmstat") {
            Some(c) => Self::parse_vmstat_str(c),
            None => VmStatMetrics::default(),
        }
    }

    pub fn read_sysctl_vm() -> SysctlVmMetrics {
        Self::read_sysctl_vm_from_dir(Path::new("/proc/sys/vm"))
    }

    pub fn read_sysctl_vm_from_dir(dir: &Path) -> SysctlVmMetrics {
        let read_u32 = |name: &str, default_val: u32| -> u32 {
            std::fs::read_to_string(dir.join(name))
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .unwrap_or(default_val)
        };
        let read_u64 = |name: &str, default_val: u64| -> u64 {
            std::fs::read_to_string(dir.join(name))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(default_val)
        };

        SysctlVmMetrics {
            swappiness: read_u32("swappiness", 60),
            vfs_cache_pressure: read_u32("vfs_cache_pressure", 100),
            dirty_ratio: read_u32("dirty_ratio", 20),
            dirty_background_ratio: read_u32("dirty_background_ratio", 10),
            watermark_boost_factor: read_u32("watermark_boost_factor", 15000),
            dirty_bytes: read_u64("dirty_bytes", 0),
            dirty_background_bytes: read_u64("dirty_background_bytes", 0),
        }
    }

    pub(crate) fn os_page_size_bytes() -> u64 {
        #[cfg(target_os = "linux")]
        {
            const SC_PAGESIZE: std::ffi::c_int = 30;
            unsafe extern "C" {
                fn sysconf(name: std::ffi::c_int) -> std::ffi::c_long;
            }
            let ps = unsafe { sysconf(SC_PAGESIZE) };
            if ps > 0 {
                return ps as u64;
            }
        }
        #[cfg(target_os = "macos")]
        {
            const SC_PAGESIZE: std::ffi::c_int = 29;
            unsafe extern "C" {
                fn sysconf(name: std::ffi::c_int) -> std::ffi::c_long;
            }
            let ps = unsafe { sysconf(SC_PAGESIZE) };
            if ps > 0 {
                return ps as u64;
            }
        }
        #[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
        {
            unsafe extern "C" {
                fn getpagesize() -> std::ffi::c_int;
            }
            let ps = unsafe { getpagesize() };
            if ps > 0 {
                return ps as u64;
            }
        }
        4096
    }

    pub(crate) fn parse_statm_str(content: &str, page_size_kb: u64) -> SelfFootprint {
        let mut footprint = SelfFootprint::default();
        let mut parts = content.split_whitespace();
        if let (Some(size), Some(resident), Some(shared)) =
            (parts.next(), parts.next(), parts.next())
        {
            footprint.virtual_size_kb = size
                .parse::<u64>()
                .unwrap_or(0)
                .saturating_mul(page_size_kb);
            footprint.resident_size_kb = resident
                .parse::<u64>()
                .unwrap_or(0)
                .saturating_mul(page_size_kb);
            footprint.shared_size_kb = shared
                .parse::<u64>()
                .unwrap_or(0)
                .saturating_mul(page_size_kb);
        }
        footprint
    }

    pub fn read_self_footprint(&mut self) -> SelfFootprint {
        let page_size_kb = (Self::os_page_size_bytes() / 1024).max(1);
        match Self::read_file_to_str(&mut self.statm_file, &mut self.buffer, "/proc/self/statm") {
            Some(content) => Self::parse_statm_str(content, page_size_kb),
            None => SelfFootprint::default(),
        }
    }

    pub(crate) fn parse_nvidia_smi_csv(stdout: &str) -> Option<GpuMetrics> {
        let first_line = stdout.lines().map(str::trim).find(|l| !l.is_empty())?;
        let parts: Vec<&str> = first_line.split(',').map(str::trim).collect();
        if parts.len() < 4 {
            return None;
        }
        let parse_f64 = |s: &str| -> f64 {
            s.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
        };
        Some(GpuMetrics {
            gpu_utilization_pct: parse_f64(parts[0]),
            vram_used_mb: parse_f64(parts[1]),
            vram_total_mb: parse_f64(parts[2]),
            temperature_c: parse_f64(parts[3]),
        })
    }

    pub fn read_gpu(&mut self) -> Option<GpuMetrics> {
        // 6s refresh when GPU is present; 300s backoff when absent/failing
        if let Some(last) = self.last_gpu_query {
            let cooldown_secs = if self.cached_gpu.is_some() { 6 } else { 300 };
            if last.elapsed().as_secs() < cooldown_secs {
                return self.cached_gpu.clone();
            }
        }

        self.last_gpu_query = Some(Instant::now());

        let output = match Command::new("nvidia-smi")
            .args([
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            Ok(out) if out.status.success() => out,
            _ => {
                self.cached_gpu = None;
                return None;
            }
        };

        let s = String::from_utf8_lossy(&output.stdout);
        self.cached_gpu = Self::parse_nvidia_smi_csv(&s);
        self.cached_gpu.clone()
    }

    pub fn take_snapshot(&mut self, prev: Option<&SystemSnapshot>) -> SystemSnapshot {
        let now = Instant::now();
        let memory = self.read_meminfo();
        let psi = self.read_psi();
        let psi_io = self.read_psi_io();
        let psi_cpu = self.read_psi_cpu();
        let vmstat = self.read_vmstat();
        let sysctl = Self::read_sysctl_vm();
        let self_footprint = self.read_self_footprint();
        let gpu = self.read_gpu();

        let delta = if let Some(p) = prev {
            let elapsed_sec = now.duration_since(p.timestamp).as_secs_f64().max(0.001);
            let sub_rate = |curr: u64, old: u64| -> f64 {
                if curr >= old {
                    (curr - old) as f64 / elapsed_sec
                } else {
                    0.0
                }
            };

            DeltaMetrics {
                elapsed_sec,
                pgpgin_rate: sub_rate(vmstat.pgpgin, p.vmstat.pgpgin),
                pgpgout_rate: sub_rate(vmstat.pgpgout, p.vmstat.pgpgout),
                pswpin_rate: sub_rate(vmstat.pswpin, p.vmstat.pswpin),
                pswpout_rate: sub_rate(vmstat.pswpout, p.vmstat.pswpout),
                pgfault_rate: sub_rate(vmstat.pgfault, p.vmstat.pgfault),
                pgmajfault_rate: sub_rate(vmstat.pgmajfault, p.vmstat.pgmajfault),
                compact_stall_rate: sub_rate(vmstat.compact_stall, p.vmstat.compact_stall),
                compact_fail_rate: sub_rate(vmstat.compact_fail, p.vmstat.compact_fail),
                dirty_delta_kb_s: (memory.dirty_kb as f64 - p.memory.dirty_kb as f64) / elapsed_sec,
                cached_delta_kb_s: (memory.cached_kb as f64 - p.memory.cached_kb as f64)
                    / elapsed_sec,
                anon_delta_kb_s: (memory.anon_pages_kb as f64 - p.memory.anon_pages_kb as f64)
                    / elapsed_sec,
            }
        } else {
            DeltaMetrics::default()
        };

        SystemSnapshot {
            timestamp: now,
            memory,
            psi,
            psi_io,
            psi_cpu,
            vmstat,
            sysctl,
            delta,
            self_footprint,
            gpu,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_path(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "cache_linux_test_{}_{}_{}",
            label,
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn test_read_file_to_str_exceeding_64kb() {
        let path = unique_temp_path("large_proc");
        let payload = "a".repeat(128 * 1024);
        {
            let mut f = File::create(&path).expect("create large temp file");
            f.write_all(payload.as_bytes())
                .expect("write large payload");
        }

        let mut file_opt = None;
        let mut buffer = Vec::with_capacity(65536);
        let path_str = path.to_str().expect("utf8 path");
        let content = ProcReader::read_file_to_str(&mut file_opt, &mut buffer, path_str)
            .expect("read >64KB file");
        assert_eq!(content.len(), 128 * 1024);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_read_sysctl_vm_from_dir_dirty_bytes() {
        let dir = unique_temp_path("sysctl_vm");
        std::fs::create_dir_all(&dir).expect("create temp sysctl dir");

        std::fs::write(dir.join("swappiness"), "15\n").unwrap();
        std::fs::write(dir.join("vfs_cache_pressure"), "80\n").unwrap();
        std::fs::write(dir.join("dirty_ratio"), "0\n").unwrap();
        std::fs::write(dir.join("dirty_background_ratio"), "0\n").unwrap();
        std::fs::write(dir.join("watermark_boost_factor"), "10000\n").unwrap();
        std::fs::write(dir.join("dirty_bytes"), "1073741824\n").unwrap();
        std::fs::write(dir.join("dirty_background_bytes"), "268435456\n").unwrap();

        let metrics = ProcReader::read_sysctl_vm_from_dir(&dir);
        assert_eq!(metrics.swappiness, 15);
        assert_eq!(metrics.vfs_cache_pressure, 80);
        assert_eq!(metrics.dirty_ratio, 0);
        assert_eq!(metrics.dirty_background_ratio, 0);
        assert_eq!(metrics.watermark_boost_factor, 10000);
        assert_eq!(metrics.dirty_bytes, 1_073_741_824);
        assert_eq!(metrics.dirty_background_bytes, 268_435_456);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_parse_nvidia_smi_csv_multi_gpu_and_malformed() {
        let multi_gpu = "45, 1024, 8192, 62\n10, 512, 8192, 55\n";
        let parsed = ProcReader::parse_nvidia_smi_csv(multi_gpu).expect("parse multi-gpu csv");
        assert!((parsed.gpu_utilization_pct - 45.0).abs() < f64::EPSILON);
        assert!((parsed.vram_used_mb - 1024.0).abs() < f64::EPSILON);
        assert!((parsed.vram_total_mb - 8192.0).abs() < f64::EPSILON);
        assert!((parsed.temperature_c - 62.0).abs() < f64::EPSILON);

        assert!(ProcReader::parse_nvidia_smi_csv("bad").is_none());
        assert!(ProcReader::parse_nvidia_smi_csv("").is_none());
    }

    #[test]
    fn test_parse_statm_dynamic_page_size() {
        let fp = ProcReader::parse_statm_str("100 50 10 0 0 0 0", 16);
        assert_eq!(fp.virtual_size_kb, 1600);
        assert_eq!(fp.resident_size_kb, 800);
        assert_eq!(fp.shared_size_kb, 160);
        assert!(ProcReader::os_page_size_bytes() >= 4096);
    }

    #[test]
    fn test_parse_meminfo_psi_vmstat_helpers() {
        let meminfo =
            "MemTotal:       16384000 kB\nMemAvailable:   8192000 kB\nDirty:            1024 kB\n";
        let m = ProcReader::parse_meminfo_str(meminfo);
        assert_eq!(m.mem_total_kb, 16_384_000);
        assert_eq!(m.mem_available_kb, 8_192_000);
        assert_eq!(m.dirty_kb, 1024);

        let psi = "some avg10=1.25 avg60=0.50 avg300=0.10 total=12345\nfull avg10=0.05 avg60=0.01 avg300=0.00 total=678\n";
        let p = ProcReader::parse_psi_str(psi);
        assert!((p.some.avg10 - 1.25).abs() < f64::EPSILON);
        assert_eq!(p.some.total_usec, 12345);
        assert!((p.full.avg10 - 0.05).abs() < f64::EPSILON);

        let vmstat = "pgpgin 100\npgpgout 200\npgmajfault 3\n";
        let v = ProcReader::parse_vmstat_str(vmstat);
        assert_eq!(v.pgpgin, 100);
        assert_eq!(v.pgpgout, 200);
        assert_eq!(v.pgmajfault, 3);
    }
}
