#![allow(dead_code)]

use crate::telemetry::proc_reader::ProcReader;
use std::time::Instant;

pub struct SystemHardwareCalibrator;

#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub total_ram_gb: f64,
    pub swap_total_gb: f64,
    pub storage_sync_latency_ms: f64,
    pub storage_type: &'static str,
    pub calibrated_swappiness: u32,
    pub calibrated_vfs_pressure: u32,
    pub calibrated_dirty_ratio: u32,
    pub calibrated_dirty_bg_ratio: u32,
    pub pid_kp: f64,
    pub pid_ki: f64,
    pub pid_kd: f64,
}

#[cfg(unix)]
unsafe extern "C" {
    fn sync();
}

impl SystemHardwareCalibrator {
    pub fn calibrate() -> HardwareProfile {
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "\x1B[1;37m  ⚙️  CACHE-LINUX | CALIBRADOR DE HARDWARE & PARÁMETROS DEL KERNEL\x1B[0m"
        );
        println!("\x1B[1;36m==========================================================================================\x1B[0m");

        let mut reader = ProcReader::new();
        let snap = reader.take_snapshot(None);

        let total_ram_gb = snap.memory.mem_total_kb as f64 / 1024.0 / 1024.0;
        let swap_total_gb = snap.memory.swap_total_kb as f64 / 1024.0 / 1024.0;

        print!("  🔍 Midiendo latencia real de vaciado de almacenamiento (sync)... ");
        let _ = std::io::Write::flush(&mut std::io::stdout());

        let t0 = Instant::now();
        #[cfg(unix)]
        unsafe {
            sync();
        }
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("\x1B[1;32m{:.2} ms\x1B[0m", latency_ms);

        let storage_type = if latency_ms < 15.0 {
            "NVMe PCIe Gen3/Gen4 (Ultra Baja Latencia)"
        } else if latency_ms < 60.0 {
            "SATA SSD (Latencia Estándar)"
        } else {
            "HDD Mecánico / Red Lenta"
        };

        // Calibrate swappiness
        let calibrated_swappiness = if total_ram_gb >= 32.0 {
            10
        } else if total_ram_gb >= 16.0 {
            15
        } else {
            20
        };

        // Calibrate VFS cache pressure
        let calibrated_vfs_pressure = if latency_ms < 20.0 {
            80 // Keep dentries hot in RAM
        } else {
            100
        };

        // Calibrate dirty ratios
        let (calibrated_dirty_ratio, calibrated_dirty_bg_ratio) = if latency_ms < 15.0 {
            (20, 10)
        } else if latency_ms < 60.0 {
            (15, 5)
        } else {
            (10, 3)
        };

        // Calibrate PID gains
        let pid_kp = if latency_ms < 20.0 { 1.2 } else { 0.8 };
        let pid_ki = if latency_ms < 20.0 { 0.05 } else { 0.02 };
        let pid_kd = if latency_ms < 20.0 { 0.3 } else { 0.15 };

        let profile = HardwareProfile {
            total_ram_gb,
            swap_total_gb,
            storage_sync_latency_ms: latency_ms,
            storage_type,
            calibrated_swappiness,
            calibrated_vfs_pressure,
            calibrated_dirty_ratio,
            calibrated_dirty_bg_ratio,
            pid_kp,
            pid_ki,
            pid_kd,
        };

        println!("\n\x1B[1;37m[PERFIL DE HARDWARE IDENTIFICADO]\x1B[0m");
        println!(
            "  • RAM Física Total:           \x1B[1;36m{:.2} GB\x1B[0m",
            total_ram_gb
        );
        println!(
            "  • Capacidad de Swap:          \x1B[1;36m{:.2} GB\x1B[0m",
            swap_total_gb
        );
        println!(
            "  • Medio de Almacenamiento:    \x1B[1;33m{}\x1B[0m",
            storage_type
        );
        println!("\n\x1B[1;37m[PARÁMETROS ÓPTIMOS CALIBRADOS PARA ESTE SISTEMA]\x1B[0m");
        println!(
            "  • vm.swappiness óptimo:       \x1B[1;32m{}\x1B[0m",
            calibrated_swappiness
        );
        println!(
            "  • vm.vfs_cache_pressure:      \x1B[1;32m{}\x1B[0m",
            calibrated_vfs_pressure
        );
        println!(
            "  • vm.dirty_ratio:             \x1B[1;32m{}%\x1B[0m (bg: {}%)",
            calibrated_dirty_ratio, calibrated_dirty_bg_ratio
        );
        println!(
            "  • Ganancias PID (Kp/Ki/Kd):   \x1B[1;32m{:.2} / {:.3} / {:.2}\x1B[0m",
            pid_kp, pid_ki, pid_kd
        );
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");

        profile
    }
}
