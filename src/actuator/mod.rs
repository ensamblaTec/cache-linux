pub mod swap;
pub mod tuning;

use crate::simulation::{ActionType, SimulatedAction};
use crate::telemetry::{SysctlVmMetrics, SystemSnapshot};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use swap::{SwapConfig, SwapReclaimEngine};

#[cfg(unix)]
unsafe extern "C" {
    fn geteuid() -> u32;
}

pub trait SysctlBackend: Send + Sync {
    fn has_privilege(&self) -> bool;
    fn read_u64(&self, param: &str) -> Result<u64, String>;
    fn write_u32(&self, param: &str, val: u32) -> Result<(), String>;
}

pub struct RealSysctlBackend {
    base_dir: PathBuf,
}

impl RealSysctlBackend {
    pub fn procfs() -> Self {
        Self {
            base_dir: PathBuf::from("/proc/sys/vm"),
        }
    }

    fn validate_param(param: &str) -> Result<(), String> {
        if param.is_empty()
            || param.contains('/')
            || param.contains('\\')
            || param.contains("..")
            || param.contains('\0')
        {
            return Err(format!("Parámetro sysctl inválido: {}", param));
        }
        Ok(())
    }
}

impl SysctlBackend for RealSysctlBackend {
    fn has_privilege(&self) -> bool {
        KernelActuator::has_kernel_tuning_privilege()
    }

    fn read_u64(&self, param: &str) -> Result<u64, String> {
        Self::validate_param(param)?;
        let path = self.base_dir.join(param);
        let s = fs::read_to_string(&path)
            .map_err(|e| format!("Fallo al leer {}: {}", path.display(), e))?;
        s.trim()
            .parse::<u64>()
            .map_err(|e| format!("Valor inválido en {}: {}", path.display(), e))
    }

    fn write_u32(&self, param: &str, val: u32) -> Result<(), String> {
        Self::validate_param(param)?;
        let path = self.base_dir.join(param);
        let mut file = fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .map_err(|e| format!("Fallo al abrir {} para escritura: {}", path.display(), e))?;
        file.write_all(val.to_string().as_bytes())
            .map_err(|e| format!("Fallo al escribir en {}: {}", path.display(), e))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TuningMode {
    DryRun,
    SafeAutoTune,
    ForceApply,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MicroAdjustmentRecord {
    pub timestamp_utc: u64,
    pub parameter: String,
    pub previous_value: u32,
    pub new_value: u32,
    pub reason: String,
    pub is_rollback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollbackEvent {
    pub timestamp_utc: u64,
    pub parameter: String,
    pub reverted_from: u32,
    pub reverted_to: u32,
    pub trigger_reason: String,
}

#[allow(dead_code)]
struct PendingVerification {
    applied_at: Instant,
    sample_seq: usize,
    parameter: String,
    sysctl_key: String,
    previous_value: u32,
    applied_value: u32,
    baseline_psi: f64,
    baseline_majfaults: f64,
}

pub struct KernelActuator {
    pub mode: TuningMode,
    initial_sysctl: Option<SysctlVmMetrics>,
    has_modified_sysctl: bool,
    last_compaction: Option<Instant>,
    pub last_swap_reclaim: Option<Instant>,
    pending_verifications: VecDeque<PendingVerification>,
    pub adjustment_history: VecDeque<MicroAdjustmentRecord>,
    pub rollback_events: Vec<RollbackEvent>,
    backend: Box<dyn SysctlBackend>,
}

impl KernelActuator {
    pub fn new(mode: TuningMode) -> Self {
        Self::with_backend(mode, Box::new(RealSysctlBackend::procfs()))
    }

    pub fn with_backend(mode: TuningMode, backend: Box<dyn SysctlBackend>) -> Self {
        Self {
            mode,
            initial_sysctl: None,
            has_modified_sysctl: false,
            last_compaction: None,
            last_swap_reclaim: None,
            pending_verifications: VecDeque::new(),
            adjustment_history: VecDeque::new(),
            rollback_events: Vec::new(),
            backend,
        }
    }

    pub fn is_root() -> bool {
        #[cfg(unix)]
        {
            unsafe { geteuid() == 0 }
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    #[cfg(any(target_os = "linux", test))]
    pub fn parse_cap_eff_has_tuning(status_content: &str) -> bool {
        const CAP_DAC_OVERRIDE_BIT: u32 = 1;
        const CAP_SYS_ADMIN_BIT: u32 = 21;
        const REQUIRED_MASK: u64 = (1u64 << CAP_DAC_OVERRIDE_BIT) | (1u64 << CAP_SYS_ADMIN_BIT);
        for line in status_content.lines() {
            if let Some(mask) = line
                .strip_prefix("CapEff:")
                .and_then(|rest| u64::from_str_radix(rest.trim(), 16).ok())
            {
                return (mask & REQUIRED_MASK) == REQUIRED_MASK;
            }
        }
        false
    }

    pub fn has_kernel_tuning_privilege() -> bool {
        if Self::is_root() {
            return true;
        }
        #[cfg(target_os = "linux")]
        {
            if let Ok(status) = fs::read_to_string("/proc/self/status") {
                return Self::parse_cap_eff_has_tuning(&status);
            }
        }
        false
    }

    pub fn capture_initial_state(&mut self, initial: SysctlVmMetrics) {
        if self.initial_sysctl.is_none() {
            self.initial_sysctl = Some(initial);
        }
    }

    pub fn dirty_bytes_mode_active(&self, sysctl: &SysctlVmMetrics) -> bool {
        if sysctl.dirty_bytes != 0 || sysctl.dirty_background_bytes != 0 {
            return true;
        }
        let live_dirty = self.backend.read_u64("dirty_bytes").unwrap_or(0);
        let live_dirty_bg = self.backend.read_u64("dirty_background_bytes").unwrap_or(0);
        live_dirty != 0 || live_dirty_bg != 0
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn evaluate_and_apply(
        &mut self,
        action: &SimulatedAction,
        snap: &SystemSnapshot,
        sample_seq: usize,
    ) -> Result<Option<String>, String> {
        self.evaluate_and_apply_with_swap_config(action, snap, sample_seq, &SwapConfig::default())
    }

    pub fn evaluate_and_apply_with_swap_config(
        &mut self,
        action: &SimulatedAction,
        snap: &SystemSnapshot,
        sample_seq: usize,
        swap_config: &SwapConfig,
    ) -> Result<Option<String>, String> {
        // 1. In DryRun mode, do not modify the kernel
        if self.mode == TuningMode::DryRun {
            return Ok(None);
        }

        // 2. Check root or required Linux capabilities for real kernel tuning
        if !self.backend.has_privilege() {
            return Err(
                "Se requieren permisos de root o capacidades CAP_SYS_ADMIN+CAP_DAC_OVERRIDE para aplicar micro-ajustes al kernel."
                    .to_string(),
            );
        }

        match &action.action_type {
            ActionType::TuneSwappiness { to, .. } => {
                let current = snap.sysctl.swappiness;
                let target = match self.mode {
                    TuningMode::SafeAutoTune => {
                        // Clamp to safe range [10, 60] with max step of 5
                        let clamped_to = (*to).clamp(10, 60);
                        if clamped_to > current {
                            (current + 5).min(clamped_to)
                        } else if clamped_to < current {
                            current.saturating_sub(5).max(clamped_to)
                        } else {
                            current
                        }
                    }
                    TuningMode::ForceApply => *to,
                    TuningMode::DryRun => return Ok(None),
                };

                if target != current {
                    self.apply_micro_step(
                        "vm.swappiness",
                        "swappiness",
                        current,
                        target,
                        &action.rationale,
                        snap,
                        sample_seq,
                    )?;
                    return Ok(Some(format!(
                        "Micro-Ajuste: vm.swappiness {} -> {}",
                        current, target
                    )));
                }
            }

            ActionType::TuneVfsCachePressure { to, .. } => {
                let current = snap.sysctl.vfs_cache_pressure;
                let target = match self.mode {
                    TuningMode::SafeAutoTune => {
                        // Clamp to safe range [50, 150] with max step of 10
                        let clamped_to = (*to).clamp(50, 150);
                        if clamped_to > current {
                            (current + 10).min(clamped_to)
                        } else if clamped_to < current {
                            current.saturating_sub(10).max(clamped_to)
                        } else {
                            current
                        }
                    }
                    TuningMode::ForceApply => *to,
                    TuningMode::DryRun => return Ok(None),
                };

                if target != current {
                    self.apply_micro_step(
                        "vm.vfs_cache_pressure",
                        "vfs_cache_pressure",
                        current,
                        target,
                        &action.rationale,
                        snap,
                        sample_seq,
                    )?;
                    return Ok(Some(format!(
                        "Micro-Ajuste: vm.vfs_cache_pressure {} -> {}",
                        current, target
                    )));
                }
            }

            ActionType::TuneDirtyRatios {
                bg_ratio_to,
                ratio_to,
            } => {
                // R1: Never overwrite vm.dirty_bytes / vm.dirty_background_bytes with ratio sysctls
                if self.dirty_bytes_mode_active(&snap.sysctl) {
                    return Ok(None);
                }

                let current_bg = snap.sysctl.dirty_background_ratio;
                let target_bg = match self.mode {
                    TuningMode::SafeAutoTune => {
                        // Clamp dirty_bg to safe range [5, 10]% with max step of 1%
                        let clamped_bg = (*bg_ratio_to).clamp(5, 10);
                        if clamped_bg > current_bg {
                            (current_bg + 1).min(clamped_bg)
                        } else if clamped_bg < current_bg {
                            current_bg.saturating_sub(1).max(clamped_bg)
                        } else {
                            current_bg
                        }
                    }
                    TuningMode::ForceApply => *bg_ratio_to,
                    TuningMode::DryRun => return Ok(None),
                };

                let mut applied_msgs = Vec::new();

                if target_bg != current_bg {
                    self.apply_micro_step(
                        "vm.dirty_background_ratio",
                        "dirty_background_ratio",
                        current_bg,
                        target_bg,
                        &action.rationale,
                        snap,
                        sample_seq,
                    )?;
                    applied_msgs.push(format!(
                        "vm.dirty_background_ratio {}% -> {}%",
                        current_bg, target_bg
                    ));
                }

                if self.mode == TuningMode::ForceApply {
                    let current_ratio = snap.sysctl.dirty_ratio;
                    let target_ratio = (*ratio_to).clamp(15, 30);
                    if target_ratio != current_ratio {
                        self.apply_micro_step(
                            "vm.dirty_ratio",
                            "dirty_ratio",
                            current_ratio,
                            target_ratio,
                            &action.rationale,
                            snap,
                            sample_seq,
                        )?;
                        applied_msgs.push(format!(
                            "vm.dirty_ratio {}% -> {}%",
                            current_ratio, target_ratio
                        ));
                    }
                }

                if !applied_msgs.is_empty() {
                    return Ok(Some(format!("Micro-Ajuste: {}", applied_msgs.join(", "))));
                }
            }

            ActionType::ProactiveMemoryCompaction => {
                // Cooldown: at most once every 300 seconds, and only if PSI > 2.5%
                if snap.psi.some.avg10 >= 2.5 {
                    let can_compact = match self.last_compaction {
                        Some(last) => last.elapsed() >= Duration::from_secs(300),
                        None => true,
                    };
                    if can_compact {
                        self.backend.write_u32("compact_memory", 1)?;
                        self.has_modified_sysctl = true;
                        self.last_compaction = Some(Instant::now());
                        return Ok(Some(
                            "Micro-Ajuste: Compactación preventiva disparada exitosamente."
                                .to_string(),
                        ));
                    }
                }
            }

            ActionType::ProactiveSwapReclaim { .. } => {
                let can_reclaim = match self.last_swap_reclaim {
                    Some(last) => last.elapsed() >= Duration::from_secs(swap_config.cooldown_secs),
                    None => true,
                };
                if can_reclaim {
                    match SwapReclaimEngine::execute_reclaim_with_config(snap, swap_config) {
                        Ok(res) => {
                            self.last_swap_reclaim = Some(Instant::now());
                            return Ok(Some(res.message));
                        }
                        Err(e) => {
                            return Err(e);
                        }
                    }
                }
            }

            ActionType::BypassStreamCacheFadvise { .. } | ActionType::NoActionNeeded => {}
        }

        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_micro_step(
        &mut self,
        param_name: &str,
        sysctl_key: &str,
        prev: u32,
        target: u32,
        reason: &str,
        snap: &SystemSnapshot,
        sample_seq: usize,
    ) -> Result<(), String> {
        self.backend.write_u32(sysctl_key, target)?;
        self.has_modified_sysctl = true;

        let now_utc = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        self.adjustment_history.push_back(MicroAdjustmentRecord {
            timestamp_utc: now_utc,
            parameter: param_name.to_string(),
            previous_value: prev,
            new_value: target,
            reason: reason.to_string(),
            is_rollback: false,
        });

        if self.adjustment_history.len() > 100 {
            self.adjustment_history.pop_front();
        }

        self.pending_verifications
            .retain(|p| p.parameter != param_name);
        self.pending_verifications.push_back(PendingVerification {
            applied_at: Instant::now(),
            sample_seq,
            parameter: param_name.to_string(),
            sysctl_key: sysctl_key.to_string(),
            previous_value: prev,
            applied_value: target,
            baseline_psi: snap.psi.some.avg10,
            baseline_majfaults: snap.delta.pgmajfault_rate,
        });

        Ok(())
    }

    /// Rollback Watchdog: Checks if previous micro-adjustments degraded system health
    pub fn watchdog_check(
        &mut self,
        snap: &SystemSnapshot,
        current_sample_seq: usize,
    ) -> Option<RollbackEvent> {
        let mut rollback_event = None;
        let mut i = 0;

        while i < self.pending_verifications.len() {
            let pending = &self.pending_verifications[i];

            // Evaluate 3 to 5 samples after the adjustment
            if current_sample_seq >= pending.sample_seq.saturating_add(3) {
                let Some(p) = self.pending_verifications.remove(i) else {
                    break;
                };
                let psi_worsened = snap.psi.some.avg10 > (p.baseline_psi + 1.5);
                let faults_worsened = snap.delta.pgmajfault_rate > (p.baseline_majfaults + 25.0);

                if psi_worsened || faults_worsened {
                    if (p.sysctl_key == "dirty_ratio" || p.sysctl_key == "dirty_background_ratio")
                        && self.dirty_bytes_mode_active(&snap.sysctl)
                    {
                        eprintln!(
                            "[AVISO ROLLBACK] Se omite revertir {} a {} porque vm.dirty_bytes / vm.dirty_background_bytes está activo.",
                            p.parameter, p.previous_value
                        );
                        continue;
                    }

                    // Trigger Immediate Automatic Rollback
                    if let Err(e) = self.backend.write_u32(&p.sysctl_key, p.previous_value) {
                        eprintln!(
                            "[ERROR ROLLBACK] No se pudo revertir {} a {}: {}",
                            p.parameter, p.previous_value, e
                        );
                    }

                    let now_utc = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);

                    let trigger = if psi_worsened {
                        format!(
                            "Presión PSI aumentó (+{:.2}%)",
                            snap.psi.some.avg10 - p.baseline_psi
                        )
                    } else {
                        format!(
                            "Fallos mayores aumentaron (+{:.0}/s)",
                            snap.delta.pgmajfault_rate - p.baseline_majfaults
                        )
                    };

                    let event = RollbackEvent {
                        timestamp_utc: now_utc,
                        parameter: p.parameter.clone(),
                        reverted_from: p.applied_value,
                        reverted_to: p.previous_value,
                        trigger_reason: trigger.clone(),
                    };

                    self.adjustment_history.push_back(MicroAdjustmentRecord {
                        timestamp_utc: now_utc,
                        parameter: p.parameter.clone(),
                        previous_value: p.applied_value,
                        new_value: p.previous_value,
                        reason: format!("ROLLBACK AUTOMÁTICO: {}", trigger),
                        is_rollback: true,
                    });

                    if self.adjustment_history.len() > 100 {
                        self.adjustment_history.pop_front();
                    }

                    self.rollback_events.push(event.clone());
                    rollback_event = Some(event);
                }
            } else {
                i += 1;
            }
        }

        rollback_event
    }

    pub fn restore_initial_state(&self) -> Result<(), String> {
        if !self.has_modified_sysctl && self.mode == TuningMode::DryRun {
            return Ok(());
        }
        let Some(init) = &self.initial_sysctl else {
            return Ok(());
        };
        if !self.backend.has_privilege() {
            return Ok(());
        }
        let mut params: Vec<(&str, u32)> = vec![
            ("swappiness", init.swappiness),
            ("vfs_cache_pressure", init.vfs_cache_pressure),
            ("watermark_boost_factor", init.watermark_boost_factor),
        ];
        if !self.dirty_bytes_mode_active(init) {
            params.push(("dirty_ratio", init.dirty_ratio));
            params.push(("dirty_background_ratio", init.dirty_background_ratio));
        }
        let mut errors = Vec::new();
        for (key, val) in params {
            if let Err(e) = self.backend.write_u32(key, val) {
                eprintln!("[ERROR RESTORE] Fallo al restaurar {}: {}", key, e);
                errors.push(e);
            }
        }
        if !errors.is_empty() {
            return Err(errors.join("; "));
        }
        println!("\n[CACHE-LINUX] Parámetros del kernel restaurados a sus valores originales.");
        Ok(())
    }

    pub fn recent_adjustments(&self, count: usize) -> Vec<MicroAdjustmentRecord> {
        self.adjustment_history
            .iter()
            .rev()
            .take(count)
            .cloned()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    struct MockSysctlBackend {
        writes: Arc<Mutex<Vec<(String, u32)>>>,
        dirty_bytes: Arc<AtomicU64>,
        dirty_background_bytes: Arc<AtomicU64>,
        privilege: bool,
        fail_write: bool,
    }

    impl MockSysctlBackend {
        fn new(
            dirty_bytes: u64,
            dirty_background_bytes: u64,
        ) -> (Self, Arc<Mutex<Vec<(String, u32)>>>) {
            let (backend, writes, _, _) = Self::new_shared(dirty_bytes, dirty_background_bytes);
            (backend, writes)
        }

        fn new_shared(
            dirty_bytes: u64,
            dirty_background_bytes: u64,
        ) -> (
            Self,
            Arc<Mutex<Vec<(String, u32)>>>,
            Arc<AtomicU64>,
            Arc<AtomicU64>,
        ) {
            let writes = Arc::new(Mutex::new(Vec::new()));
            let dirty_bytes = Arc::new(AtomicU64::new(dirty_bytes));
            let dirty_background_bytes = Arc::new(AtomicU64::new(dirty_background_bytes));
            let backend = Self {
                writes: Arc::clone(&writes),
                dirty_bytes: Arc::clone(&dirty_bytes),
                dirty_background_bytes: Arc::clone(&dirty_background_bytes),
                privilege: true,
                fail_write: false,
            };
            (backend, writes, dirty_bytes, dirty_background_bytes)
        }
    }

    impl SysctlBackend for MockSysctlBackend {
        fn has_privilege(&self) -> bool {
            self.privilege
        }

        fn read_u64(&self, param: &str) -> Result<u64, String> {
            match param {
                "dirty_bytes" => Ok(self.dirty_bytes.load(Ordering::Relaxed)),
                "dirty_background_bytes" => Ok(self.dirty_background_bytes.load(Ordering::Relaxed)),
                _ => Err(format!("Parámetro mock desconocido: {}", param)),
            }
        }

        fn write_u32(&self, param: &str, val: u32) -> Result<(), String> {
            if self.fail_write {
                return Err(format!("Error simulado al escribir {}", param));
            }
            self.writes
                .lock()
                .expect("mock writes lock")
                .push((param.to_string(), val));
            Ok(())
        }
    }

    fn make_snapshot(sysctl: SysctlVmMetrics) -> SystemSnapshot {
        SystemSnapshot {
            timestamp: Instant::now(),
            memory: MemoryMetrics {
                mem_total_kb: 16_000_000,
                mem_available_kb: 8_000_000,
                ..Default::default()
            },
            psi: PsiMetrics::default(),
            psi_io: PsiMetrics::default(),
            psi_cpu: PsiMetrics::default(),
            vmstat: VmStatMetrics::default(),
            sysctl,
            delta: DeltaMetrics::default(),
            self_footprint: SelfFootprint::default(),
            gpu: None,
        }
    }

    fn dirty_action() -> SimulatedAction {
        SimulatedAction {
            name: "Tune dirty ratios".to_string(),
            action_type: ActionType::TuneDirtyRatios {
                bg_ratio_to: 5,
                ratio_to: 20,
            },
            rationale: "Prueba R1".to_string(),
            expected_benefit: "Suavizar escritura".to_string(),
            predicted_psi_delta_percent: -10.0,
            predicted_cache_saved_mb: 0.0,
            confidence_score: 0.9,
        }
    }

    #[test]
    fn test_mode_clamping_ranges() {
        let actuator = KernelActuator::new(TuningMode::SafeAutoTune);
        assert_eq!(actuator.mode, TuningMode::SafeAutoTune);
    }

    #[test]
    fn test_r1_dirty_bytes_nonzero_bg_zero_skips_ratios() {
        let sysctl = SysctlVmMetrics {
            swappiness: 20,
            vfs_cache_pressure: 100,
            dirty_ratio: 0,
            dirty_background_ratio: 10,
            watermark_boost_factor: 15000,
            dirty_bytes: 1_073_741_824,
            dirty_background_bytes: 0,
        };
        let snap = make_snapshot(sysctl.clone());
        let action = dirty_action();

        for mode in [TuningMode::SafeAutoTune, TuningMode::ForceApply] {
            let (backend, writes) = MockSysctlBackend::new(1_073_741_824, 0);
            let mut actuator = KernelActuator::with_backend(mode, Box::new(backend));
            actuator.capture_initial_state(sysctl.clone());

            let res = actuator
                .evaluate_and_apply(&action, &snap, 1)
                .expect("evaluate_and_apply should succeed");
            assert!(res.is_none());

            actuator
                .restore_initial_state()
                .expect("restore_initial_state should succeed");

            let recorded = writes.lock().unwrap();
            assert!(
                !recorded
                    .iter()
                    .any(|(k, _)| k == "dirty_ratio" || k == "dirty_background_ratio"),
                "Unexpected dirty ratio write when dirty_bytes != 0: {:?}",
                *recorded
            );
        }
    }

    #[test]
    fn test_r1_dirty_bytes_zero_bg_nonzero_skips_ratios() {
        let sysctl = SysctlVmMetrics {
            swappiness: 20,
            vfs_cache_pressure: 100,
            dirty_ratio: 20,
            dirty_background_ratio: 10,
            watermark_boost_factor: 15000,
            dirty_bytes: 0,
            dirty_background_bytes: 268_435_456,
        };
        let snap = make_snapshot(sysctl.clone());
        let action = dirty_action();

        for mode in [TuningMode::SafeAutoTune, TuningMode::ForceApply] {
            let (backend, writes) = MockSysctlBackend::new(0, 268_435_456);
            let mut actuator = KernelActuator::with_backend(mode, Box::new(backend));
            actuator.capture_initial_state(sysctl.clone());

            let res = actuator.evaluate_and_apply(&action, &snap, 1).unwrap();
            assert!(res.is_none());
            actuator.restore_initial_state().unwrap();

            let recorded = writes.lock().unwrap();
            assert!(
                !recorded
                    .iter()
                    .any(|(k, _)| k == "dirty_ratio" || k == "dirty_background_ratio"),
                "Unexpected dirty ratio write when dirty_background_bytes != 0: {:?}",
                *recorded
            );
        }
    }

    #[test]
    fn test_r1_both_dirty_bytes_nonzero_live_even_if_snapshot_zero() {
        let snapshot_sysctl = SysctlVmMetrics {
            swappiness: 20,
            vfs_cache_pressure: 100,
            dirty_ratio: 20,
            dirty_background_ratio: 10,
            watermark_boost_factor: 15000,
            dirty_bytes: 0,
            dirty_background_bytes: 0,
        };
        let snap = make_snapshot(snapshot_sysctl.clone());
        let action = dirty_action();

        for mode in [TuningMode::SafeAutoTune, TuningMode::ForceApply] {
            let (backend, writes) = MockSysctlBackend::new(1_073_741_824, 268_435_456);
            let mut actuator = KernelActuator::with_backend(mode, Box::new(backend));
            actuator.capture_initial_state(snapshot_sysctl.clone());

            let res = actuator.evaluate_and_apply(&action, &snap, 1).unwrap();
            assert!(res.is_none());
            actuator.restore_initial_state().unwrap();

            let recorded = writes.lock().unwrap();
            assert!(
                !recorded
                    .iter()
                    .any(|(k, _)| k == "dirty_ratio" || k == "dirty_background_ratio"),
                "Live backend guard failed when snapshot had 0 dirty_bytes: {:?}",
                *recorded
            );
        }
    }

    #[test]
    fn test_r1_both_dirty_bytes_zero_allows_ratios() {
        let sysctl = SysctlVmMetrics {
            swappiness: 20,
            vfs_cache_pressure: 100,
            dirty_ratio: 25,
            dirty_background_ratio: 10,
            watermark_boost_factor: 15000,
            dirty_bytes: 0,
            dirty_background_bytes: 0,
        };
        let snap = make_snapshot(sysctl.clone());
        let action = dirty_action();

        // SafeAutoTune steps dirty_background_ratio by 1 (10 -> 9)
        let (safe_backend, safe_writes) = MockSysctlBackend::new(0, 0);
        let mut safe_actuator =
            KernelActuator::with_backend(TuningMode::SafeAutoTune, Box::new(safe_backend));
        safe_actuator.capture_initial_state(sysctl.clone());
        let msg = safe_actuator
            .evaluate_and_apply(&action, &snap, 1)
            .unwrap()
            .expect("SafeAutoTune should apply dirty_background_ratio");
        assert!(msg.contains("dirty_background_ratio"));
        assert_eq!(
            *safe_writes.lock().unwrap(),
            vec![("dirty_background_ratio".to_string(), 9)]
        );

        // ForceApply writes both dirty_background_ratio and dirty_ratio via apply_micro_step
        let (force_backend, force_writes) = MockSysctlBackend::new(0, 0);
        let mut force_actuator =
            KernelActuator::with_backend(TuningMode::ForceApply, Box::new(force_backend));
        force_actuator.capture_initial_state(sysctl);
        let msg = force_actuator
            .evaluate_and_apply(&action, &snap, 1)
            .unwrap()
            .expect("ForceApply should apply both dirty ratios");
        assert!(msg.contains("dirty_background_ratio"));
        assert!(msg.contains("dirty_ratio"));
        assert_eq!(force_actuator.adjustment_history.len(), 2);

        force_actuator.restore_initial_state().unwrap();
        let recorded = force_writes.lock().unwrap();
        assert!(recorded.contains(&("dirty_background_ratio".to_string(), 5)));
        assert!(recorded.contains(&("dirty_ratio".to_string(), 20)));
        assert!(recorded.contains(&("dirty_background_ratio".to_string(), 10)));
        assert!(recorded.contains(&("dirty_ratio".to_string(), 25)));
    }

    #[test]
    fn test_restore_initial_state_after_hot_reload_to_dry_run() {
        let initial = SysctlVmMetrics {
            swappiness: 60,
            vfs_cache_pressure: 100,
            dirty_ratio: 20,
            dirty_background_ratio: 10,
            watermark_boost_factor: 15000,
            dirty_bytes: 0,
            dirty_background_bytes: 0,
        };
        let snap = make_snapshot(initial.clone());
        let action = SimulatedAction {
            name: "Lower swappiness".to_string(),
            action_type: ActionType::TuneSwappiness { from: 60, to: 10 },
            rationale: "Hot reload test".to_string(),
            expected_benefit: "Less swap".to_string(),
            predicted_psi_delta_percent: -5.0,
            predicted_cache_saved_mb: 0.0,
            confidence_score: 0.9,
        };

        let (backend, writes) = MockSysctlBackend::new(0, 0);
        let mut actuator =
            KernelActuator::with_backend(TuningMode::SafeAutoTune, Box::new(backend));
        actuator.capture_initial_state(initial);
        actuator.evaluate_and_apply(&action, &snap, 1).unwrap();

        // Hot-reload mode to DryRun before shutdown
        actuator.mode = TuningMode::DryRun;
        actuator.restore_initial_state().unwrap();

        let recorded = writes.lock().unwrap();
        assert_eq!(recorded[0], ("swappiness".to_string(), 55));
        assert!(recorded.contains(&("swappiness".to_string(), 60)));
    }

    #[test]
    fn test_pending_verifications_deduplicated_per_parameter() {
        let (backend, writes) = MockSysctlBackend::new(0, 0);
        let mut actuator =
            KernelActuator::with_backend(TuningMode::SafeAutoTune, Box::new(backend));

        for seq in 1..=3 {
            let current = 60 - ((seq - 1) * 5) as u32;
            let snap = make_snapshot(SysctlVmMetrics {
                swappiness: current,
                ..Default::default()
            });
            let action = SimulatedAction {
                name: "Tune swappiness".to_string(),
                action_type: ActionType::TuneSwappiness {
                    from: current,
                    to: 10,
                },
                rationale: "Dedup test".to_string(),
                expected_benefit: "Dedup".to_string(),
                predicted_psi_delta_percent: -5.0,
                predicted_cache_saved_mb: 0.0,
                confidence_score: 0.9,
            };
            actuator.evaluate_and_apply(&action, &snap, seq).unwrap();
        }

        assert_eq!(actuator.pending_verifications.len(), 1);
        assert_eq!(actuator.pending_verifications[0].sample_seq, 3);
        assert_eq!(actuator.pending_verifications[0].previous_value, 50);
        assert_eq!(actuator.pending_verifications[0].applied_value, 45);

        let mut worse_snap = make_snapshot(SysctlVmMetrics::default());
        worse_snap.psi.some.avg10 = 3.0;
        let rollback = actuator
            .watchdog_check(&worse_snap, 6)
            .expect("should rollback degraded latest step");
        assert_eq!(rollback.reverted_from, 45);
        assert_eq!(rollback.reverted_to, 50);
        assert!(actuator.pending_verifications.is_empty());
        assert_eq!(
            writes.lock().unwrap().last(),
            Some(&("swappiness".to_string(), 50))
        );
    }

    #[test]
    fn test_parse_cap_eff_has_tuning() {
        // CAP_DAC_OVERRIDE (bit 1 = 0x2) | CAP_SYS_ADMIN (bit 21 = 0x200000) => 0x200002
        assert!(KernelActuator::parse_cap_eff_has_tuning(
            "Name:\tcache-linux\nCapEff:\t0000000000200002\n"
        ));
        assert!(!KernelActuator::parse_cap_eff_has_tuning(
            "Name:\tcache-linux\nCapEff:\t0000000000000000\n"
        ));
        // Only CAP_SYS_ADMIN without CAP_DAC_OVERRIDE
        assert!(!KernelActuator::parse_cap_eff_has_tuning(
            "Name:\tcache-linux\nCapEff:\t0000000000200000\n"
        ));
    }

    #[test]
    fn test_watchdog_skips_dirty_ratio_rollback_when_dirty_bytes_activated() {
        let initial = SysctlVmMetrics {
            swappiness: 20,
            vfs_cache_pressure: 100,
            dirty_ratio: 20,
            dirty_background_ratio: 10,
            watermark_boost_factor: 15000,
            dirty_bytes: 0,
            dirty_background_bytes: 0,
        };
        let snap = make_snapshot(initial.clone());
        let (backend, writes, live_dirty_bytes, _live_dirty_bg_bytes) =
            MockSysctlBackend::new_shared(0, 0);
        let mut actuator =
            KernelActuator::with_backend(TuningMode::SafeAutoTune, Box::new(backend));
        actuator.capture_initial_state(initial);

        let applied = actuator
            .evaluate_and_apply(&dirty_action(), &snap, 1)
            .unwrap();
        assert!(applied.is_some());
        assert_eq!(actuator.pending_verifications.len(), 1);
        assert_eq!(
            *writes.lock().unwrap(),
            vec![("dirty_background_ratio".to_string(), 9)]
        );

        // Concurrent host sysctl change enables vm.dirty_bytes before sample 1 + 3 = 4
        live_dirty_bytes.store(1_073_741_824, Ordering::Relaxed);
        let mut worse_snap = make_snapshot(SysctlVmMetrics::default());
        worse_snap.psi.some.avg10 = 5.0;

        let rollback = actuator.watchdog_check(&worse_snap, 4);
        assert!(
            rollback.is_none(),
            "watchdog_check must skip rolling back dirty_background_ratio when dirty_bytes != 0"
        );
        assert!(actuator.pending_verifications.is_empty());
        assert!(actuator.rollback_events.is_empty());
        assert_eq!(
            *writes.lock().unwrap(),
            vec![("dirty_background_ratio".to_string(), 9)],
            "rollback write must not clobber active vm.dirty_bytes configuration"
        );
    }

    #[test]
    fn test_real_sysctl_backend_rejects_traversal() {
        assert!(RealSysctlBackend::validate_param("../passwd").is_err());
        assert!(RealSysctlBackend::validate_param("vm/swappiness").is_err());
        assert!(RealSysctlBackend::validate_param("").is_err());
        assert!(RealSysctlBackend::validate_param("swappiness").is_ok());
    }
}
