use crate::telemetry::proc_reader::ProcReader;
use crate::telemetry::SystemSnapshot;
use serde::{Deserialize, Serialize};
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;

static SWAP_RECLAIM_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SwapConfig {
    pub min_swap_trigger_mb: f64,
    pub safety_margin_mb: f64,
    pub safety_margin_ratio: f64,
    pub max_psi_memory: f64,
    pub max_psi_io: f64,
    pub cooldown_secs: u64,
}

impl Default for SwapConfig {
    fn default() -> Self {
        Self {
            min_swap_trigger_mb: 256.0,
            safety_margin_mb: 1536.0,
            safety_margin_ratio: 0.15,
            max_psi_memory: 1.5,
            max_psi_io: 7.5,
            cooldown_secs: 300,
        }
    }
}

impl SwapConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.min_swap_trigger_mb.is_finite() || self.min_swap_trigger_mb < 0.0 {
            return Err("min_swap_trigger_mb debe ser finito y >= 0".to_string());
        }
        if !self.safety_margin_mb.is_finite() || self.safety_margin_mb < 0.0 {
            return Err("safety_margin_mb debe ser finito y >= 0".to_string());
        }
        if !self.safety_margin_ratio.is_finite() || !(0.0..=1.0).contains(&self.safety_margin_ratio)
        {
            return Err("safety_margin_ratio debe estar en [0.0, 1.0]".to_string());
        }
        if !self.max_psi_memory.is_finite() || !(0.0..=100.0).contains(&self.max_psi_memory) {
            return Err("max_psi_memory debe estar en [0.0, 100.0]".to_string());
        }
        if !self.max_psi_io.is_finite() || !(0.0..=100.0).contains(&self.max_psi_io) {
            return Err("max_psi_io debe estar en [0.0, 100.0]".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwapSafetyReport {
    pub is_safe: bool,
    pub swap_used_mb: f64,
    pub swap_total_mb: f64,
    pub mem_available_mb: f64,
    pub required_margin_mb: f64,
    pub remaining_headroom_mb: f64,
    pub psi_memory_some: f64,
    pub psi_io_some: f64,
    pub config: SwapConfig,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwapReclaimResult {
    pub success: bool,
    pub initial_swap_mb: f64,
    pub reclaimed_swap_mb: f64,
    pub final_swap_mb: f64,
    pub elapsed_ms: f64,
    pub message: String,
}

pub struct SwapReclaimEngine;

impl SwapReclaimEngine {
    /// Invariant 1: Dynamic Safety Buffer Calculation based on user configuration
    pub fn calculate_safety_margin_kb(total_mem_kb: u64, config: &SwapConfig) -> u64 {
        let margin_mb = if config.safety_margin_mb.is_finite() && config.safety_margin_mb >= 0.0 {
            config.safety_margin_mb
        } else {
            0.0
        };
        let ratio = if config.safety_margin_ratio.is_finite() {
            config.safety_margin_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let base_kb = (margin_mb * 1024.0) as u64;
        let ratio_kb = (total_mem_kb as f64 * ratio) as u64;
        base_kb.max(ratio_kb)
    }

    /// Evaluates if reclaiming swap to RAM satisfies user-configured guardrails
    pub fn evaluate_safety_with_config(
        snap: &SystemSnapshot,
        config: &SwapConfig,
    ) -> SwapSafetyReport {
        let swap_used_kb = snap.memory.swap_used_kb();
        let swap_total_kb = snap.memory.swap_total_kb;
        let mem_available_kb = snap.memory.mem_available_kb;
        let total_mem_kb = snap.memory.mem_total_kb;

        let swap_used_mb = swap_used_kb as f64 / 1024.0;
        let swap_total_mb = swap_total_kb as f64 / 1024.0;
        let mem_available_mb = mem_available_kb as f64 / 1024.0;

        let safety_margin_kb = Self::calculate_safety_margin_kb(total_mem_kb, config);
        let safety_margin_mb = safety_margin_kb as f64 / 1024.0;
        let required_available_kb = swap_used_kb.saturating_add(safety_margin_kb);

        let psi_mem = snap.psi.some.avg10;
        let psi_io = snap.psi_io.some.avg10;

        if let Err(err) = config.validate() {
            return SwapSafetyReport {
                is_safe: false,
                swap_used_mb,
                swap_total_mb,
                mem_available_mb,
                required_margin_mb: safety_margin_mb,
                remaining_headroom_mb: mem_available_mb - (swap_used_mb + safety_margin_mb),
                psi_memory_some: psi_mem,
                psi_io_some: psi_io,
                config: *config,
                reason: format!("Configuración de Swap inválida: {}", err),
            };
        }

        // Rule 1: Swap used below configured trigger threshold
        if swap_used_mb < config.min_swap_trigger_mb {
            return SwapSafetyReport {
                is_safe: false,
                swap_used_mb,
                swap_total_mb,
                mem_available_mb,
                required_margin_mb: safety_margin_mb,
                remaining_headroom_mb: mem_available_mb - (swap_used_mb + safety_margin_mb),
                psi_memory_some: psi_mem,
                psi_io_some: psi_io,
                config: *config,
                reason: format!(
                    "Swap utilizado ({:.1} MB) por debajo del umbral configurado ({:.1} MB).",
                    swap_used_mb, config.min_swap_trigger_mb
                ),
            };
        }

        // Rule 2: OOM Invariant check (mem_available >= swap_used + margin)
        if mem_available_kb < required_available_kb {
            let needed_more_mb = (required_available_kb - mem_available_kb) as f64 / 1024.0;
            return SwapSafetyReport {
                is_safe: false,
                swap_used_mb,
                swap_total_mb,
                mem_available_mb,
                required_margin_mb: safety_margin_mb,
                remaining_headroom_mb: -needed_more_mb,
                psi_memory_some: psi_mem,
                psi_io_some: psi_io,
                config: *config,
                reason: format!(
                    "RAM disponible insuficiente ({:.2} GB). Se requieren al menos {:.2} GB disponibles (Swap: {:.2} GB + Margen config: {:.2} GB). Faltan {:.0} MB.",
                    mem_available_mb / 1024.0,
                    required_available_kb as f64 / 1024.0 / 1024.0,
                    swap_used_mb / 1024.0,
                    safety_margin_mb / 1024.0,
                    needed_more_mb
                ),
            };
        }

        // Rule 3: High PSI Memory Stall
        if psi_mem > config.max_psi_memory {
            return SwapSafetyReport {
                is_safe: false,
                swap_used_mb,
                swap_total_mb,
                mem_available_mb,
                required_margin_mb: safety_margin_mb,
                remaining_headroom_mb: mem_available_mb - (swap_used_mb + safety_margin_mb),
                psi_memory_some: psi_mem,
                psi_io_some: psi_io,
                config: *config,
                reason: format!(
                    "Presión de memoria alta (PSI Memory {:.2}% > {:.1}%). Operación pospuesta.",
                    psi_mem, config.max_psi_memory
                ),
            };
        }

        // Rule 4: High PSI I/O Disk Stall
        if psi_io > config.max_psi_io {
            return SwapSafetyReport {
                is_safe: false,
                swap_used_mb,
                swap_total_mb,
                mem_available_mb,
                required_margin_mb: safety_margin_mb,
                remaining_headroom_mb: mem_available_mb - (swap_used_mb + safety_margin_mb),
                psi_memory_some: psi_mem,
                psi_io_some: psi_io,
                config: *config,
                reason: format!(
                    "Presión de I/O de disco alta (PSI I/O {:.2}% > {:.1}%). Operación pospuesta.",
                    psi_io, config.max_psi_io
                ),
            };
        }

        let remaining_headroom_mb = mem_available_mb - (swap_used_mb + safety_margin_mb);

        SwapSafetyReport {
            is_safe: true,
            swap_used_mb,
            swap_total_mb,
            mem_available_mb,
            required_margin_mb: safety_margin_mb,
            remaining_headroom_mb,
            psi_memory_some: psi_mem,
            psi_io_some: psi_io,
            config: *config,
            reason: format!(
                "Seguro: {:.2} GB de Swap serán transferidos a RAM física con {:.2} GB de holgura restante (Margen config: {:.2} GB).",
                swap_used_mb / 1024.0,
                remaining_headroom_mb / 1024.0,
                safety_margin_mb / 1024.0
            ),
        }
    }

    /// Evaluates with default config
    pub fn evaluate_safety(snap: &SystemSnapshot) -> SwapSafetyReport {
        Self::evaluate_safety_with_config(snap, &SwapConfig::default())
    }

    fn execute_reclaim_locked(
        snap: &SystemSnapshot,
        config: &SwapConfig,
    ) -> Result<SwapReclaimResult, String> {
        config.validate()?;
        let safety = Self::evaluate_safety_with_config(snap, config);
        if !safety.is_safe {
            return Err(format!(
                "Guardarraíl de seguridad denegado: {}",
                safety.reason
            ));
        }

        let start = Instant::now();
        let initial_swap_mb = safety.swap_used_mb;

        // Execute swapoff -a
        let off_output = Command::new("swapoff")
            .arg("-a")
            .output()
            .map_err(|e| format!("Fallo al ejecutar swapoff: {}", e))?;

        if !off_output.status.success() {
            // Guarantee recovery
            let _ = Command::new("swapon").arg("-a").output();
            let err_msg = String::from_utf8_lossy(&off_output.stderr);
            return Err(format!("swapoff falló: {}", err_msg.trim()));
        }

        // Re-enable swap immediately with swapon -a
        let on_output = Command::new("swapon")
            .arg("-a")
            .output()
            .map_err(|e| format!("Fallo al reactivar swapon: {}", e))?;

        if !on_output.status.success() {
            let err_msg = String::from_utf8_lossy(&on_output.stderr);
            return Err(format!(
                "Aviso: swapoff tuvo éxito pero swapon retornó: {}",
                err_msg.trim()
            ));
        }

        let post_mem = ProcReader::new().read_meminfo();
        let final_swap_mb = if post_mem.mem_total_kb > 0 {
            post_mem.swap_used_kb() as f64 / 1024.0
        } else {
            0.0
        };
        let reclaimed_swap_mb = (initial_swap_mb - final_swap_mb).max(0.0);
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

        Ok(SwapReclaimResult {
            success: true,
            initial_swap_mb,
            reclaimed_swap_mb,
            final_swap_mb,
            elapsed_ms,
            message: format!(
                "✓ {:.2} GB de Swap transferidos exitosamente a memoria RAM física en {:.2}s.",
                reclaimed_swap_mb / 1024.0,
                elapsed_ms / 1000.0
            ),
        })
    }

    /// Performs the safe atomic swap flush (swapoff -a && swapon -a)
    pub fn execute_reclaim_with_config(
        snap: &SystemSnapshot,
        config: &SwapConfig,
    ) -> Result<SwapReclaimResult, String> {
        let _guard = SWAP_RECLAIM_LOCK
            .lock()
            .map_err(|_| "Lock interno de SwapReclaimEngine envenenado".to_string())?;
        Self::execute_reclaim_locked(snap, config)
    }

    pub fn execute_reclaim(snap: &SystemSnapshot) -> Result<SwapReclaimResult, String> {
        Self::execute_reclaim_with_config(snap, &SwapConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::*;

    fn make_swap_snapshot(swap_used_mb: u64, mem_available_kb: u64) -> SystemSnapshot {
        let swap_total_kb = 16_000_000;
        let swap_used_kb = swap_used_mb * 1024;
        SystemSnapshot {
            timestamp: Instant::now(),
            memory: MemoryMetrics {
                mem_total_kb: 16_000_000,
                mem_free_kb: 8_000_000,
                mem_available_kb,
                swap_total_kb,
                swap_free_kb: swap_total_kb.saturating_sub(swap_used_kb),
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
    fn test_swap_safety_rules() {
        let mut snap = SystemSnapshot {
            timestamp: Instant::now(),
            memory: MemoryMetrics {
                mem_total_kb: 16_000_000,
                mem_free_kb: 8_000_000,
                mem_available_kb: 10_000_000, // 10 GB available
                swap_total_kb: 16_000_000,
                swap_free_kb: 12_000_000, // 4 GB swap used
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
        };

        let config = SwapConfig::default();

        // Case 1: 10GB available > 4GB used + 2.4GB safety margin -> SAFE
        let report = SwapReclaimEngine::evaluate_safety_with_config(&snap, &config);
        assert!(report.is_safe);

        // Case 2: Insufficient available RAM (only 5GB available < 4GB + 2.4GB margin) -> UNSAFE
        snap.memory.mem_available_kb = 5_000_000;
        let report2 = SwapReclaimEngine::evaluate_safety_with_config(&snap, &config);
        assert!(!report2.is_safe);
        assert!(report2.reason.contains("RAM disponible insuficiente"));

        // Case 3: High PSI Memory Stall (>1.5%) -> UNSAFE
        snap.memory.mem_available_kb = 10_000_000;
        snap.psi.some.avg10 = 3.5;
        let report3 = SwapReclaimEngine::evaluate_safety_with_config(&snap, &config);
        assert!(!report3.is_safe);
        assert!(report3.reason.contains("Presión de memoria alta"));

        // Case 4: Custom safety margin of 500 MB
        let mut custom_config = SwapConfig::default();
        custom_config.safety_margin_mb = 500.0;
        custom_config.safety_margin_ratio = 0.05; // 800 MB margin
        snap.psi.some.avg10 = 0.1;
        snap.memory.mem_available_kb = 4_900_000; // 4.9 GB available > 4.0 GB swap + 0.8 GB margin
        let report4 = SwapReclaimEngine::evaluate_safety_with_config(&snap, &custom_config);
        assert!(report4.is_safe);
    }

    #[test]
    fn test_min_swap_trigger_threshold() {
        let default_cfg = SwapConfig::default(); // min_swap_trigger_mb = 256.0
        let snap_100mb = make_swap_snapshot(100, 10_000_000);
        let report_100 = SwapReclaimEngine::evaluate_safety_with_config(&snap_100mb, &default_cfg);
        assert!(!report_100.is_safe);
        assert!(
            report_100.reason.contains("256.0 MB"),
            "Unexpected reason: {}",
            report_100.reason
        );

        let snap_300mb = make_swap_snapshot(300, 10_000_000);
        let report_300 = SwapReclaimEngine::evaluate_safety_with_config(&snap_300mb, &default_cfg);
        assert!(report_300.is_safe);

        let low_threshold_cfg = SwapConfig {
            min_swap_trigger_mb: 50.0,
            ..SwapConfig::default()
        };
        let report_low =
            SwapReclaimEngine::evaluate_safety_with_config(&snap_100mb, &low_threshold_cfg);
        assert!(report_low.is_safe);
    }

    #[test]
    fn test_swap_psi_io_rule() {
        let mut snap = make_swap_snapshot(512, 10_000_000);
        snap.psi_io.some.avg10 = 9.0;
        let report = SwapReclaimEngine::evaluate_safety_with_config(&snap, &SwapConfig::default());
        assert!(!report.is_safe);
        assert!(report.reason.contains("PSI I/O"));
    }

    #[test]
    fn test_swap_config_validation() {
        let snap = make_swap_snapshot(512, 10_000_000);
        let invalid_configs = [
            SwapConfig {
                min_swap_trigger_mb: f64::NAN,
                ..SwapConfig::default()
            },
            SwapConfig {
                min_swap_trigger_mb: -1.0,
                ..SwapConfig::default()
            },
            SwapConfig {
                safety_margin_mb: f64::INFINITY,
                ..SwapConfig::default()
            },
            SwapConfig {
                safety_margin_ratio: 1.5,
                ..SwapConfig::default()
            },
            SwapConfig {
                max_psi_memory: -0.1,
                ..SwapConfig::default()
            },
            SwapConfig {
                max_psi_io: 101.0,
                ..SwapConfig::default()
            },
        ];

        for cfg in invalid_configs {
            assert!(cfg.validate().is_err());
            let report = SwapReclaimEngine::evaluate_safety_with_config(&snap, &cfg);
            assert!(!report.is_safe);
            assert!(report.reason.contains("inválida"));
        }
    }
}
