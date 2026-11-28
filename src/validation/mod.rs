use crate::classifier::WorkloadType;
use crate::simulation::{ActionType, SimulationReport};
use crate::telemetry::SystemSnapshot;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionRecord {
    pub sample_id: usize,
    pub expected_event: String,
    pub action_simulated: String,
    pub initial_psi: f64,
    pub initial_cached_mb: f64,
    pub initial_dirty_mb: f64,
    pub target_workload: WorkloadType,
    pub verified: bool,
    pub was_correct: bool,
    pub verification_notes: String,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ValidationStats {
    pub total_predictions: usize,
    pub verified_predictions: usize,
    pub accurate_predictions: usize,
    pub accuracy_percentage: f64,
}

pub struct PredictionValidator {
    pending_predictions: Vec<PredictionRecord>,
    history: Vec<PredictionRecord>,
    sample_counter: usize,
    stats: ValidationStats,
}

impl PredictionValidator {
    pub fn new() -> Self {
        Self {
            pending_predictions: Vec::new(),
            history: Vec::new(),
            sample_counter: 0,
            stats: ValidationStats::default(),
        }
    }

    pub fn register_simulation(&mut self, snap: &SystemSnapshot, report: &SimulationReport) {
        self.sample_counter += 1;

        for action in &report.proposed_actions {
            if matches!(action.action_type, ActionType::NoActionNeeded) {
                continue;
            }

            let record = PredictionRecord {
                sample_id: self.sample_counter,
                expected_event: action.expected_benefit.clone(),
                action_simulated: action.name.clone(),
                initial_psi: snap.psi.some.avg10,
                initial_cached_mb: snap.memory.cached_kb as f64 / 1024.0,
                initial_dirty_mb: snap.memory.dirty_kb as f64 / 1024.0,
                target_workload: report.current_workload.primary_type.clone(),
                verified: false,
                was_correct: false,
                verification_notes: "Pendiente de verificación con siguientes muestras..."
                    .to_string(),
            };

            self.pending_predictions.push(record);
            self.stats.total_predictions += 1;
        }
    }

    pub fn verify_against_current(&mut self, snap: &SystemSnapshot) {
        let current_sample = self.sample_counter;
        let mut i = 0;

        let curr_dirty_mb = snap.memory.dirty_kb as f64 / 1024.0;
        let curr_psi = snap.psi.some.avg10;
        let curr_cached_mb = snap.memory.cached_kb as f64 / 1024.0;

        while i < self.pending_predictions.len() {
            if current_sample >= self.pending_predictions[i].sample_id.saturating_add(20) {
                // Expired prediction (verification window elapsed before verification ran)
                let mut expired = self.pending_predictions.remove(i);
                expired.verified = true;
                expired.was_correct = false;
                expired.verification_notes =
                    "Caducada: La carga de trabajo cambió antes de alcanzar la ventana de verificación."
                        .to_string();
                self.stats.verified_predictions += 1;
                self.history.push(expired);
                if self.history.len() > 500 {
                    self.history.remove(0);
                }
            } else if current_sample >= self.pending_predictions[i].sample_id.saturating_add(3) {
                // Verify predictions after at least 3 samples
                let mut pred = self.pending_predictions.remove(i);
                pred.verified = true;

                match pred.target_workload {
                    WorkloadType::HeavyWriteIO => {
                        // Prediction: dirty pages would trigger flush or grow under sustained writes
                        if curr_dirty_mb < pred.initial_dirty_mb
                            || snap.delta.pgpgout_rate > 50.0
                            || (curr_dirty_mb - pred.initial_dirty_mb) > 5.0
                            || snap.delta.dirty_delta_kb_s / 1024.0 > 5.0
                        {
                            pred.was_correct = true;
                            pred.verification_notes =
                                "Confirmado: Flush de I/O o crecimiento de páginas sucias validado."
                                    .to_string();
                        } else {
                            pred.was_correct = false;
                            pred.verification_notes =
                                "No confirmado: No se observó flush ni flujo sostenido de escrituras."
                                    .to_string();
                        }
                    }

                    WorkloadType::StreamingReadCachePollution => {
                        let cache_growth = curr_cached_mb - pred.initial_cached_mb;
                        if cache_growth > 5.0 || snap.delta.cached_delta_kb_s / 1024.0 > 10.0 {
                            pred.was_correct = true;
                            pred.verification_notes = format!(
                                "Confirmado: Desplazamiento de caché en curso ({:+.1} MB).",
                                cache_growth
                            );
                        } else {
                            pred.was_correct = false;
                            pred.verification_notes =
                                "No confirmado: Flujo de lectura secuencial cesó sin crecimiento de caché."
                                    .to_string();
                        }
                    }

                    WorkloadType::MemoryStallPSI | WorkloadType::ActiveSwapping => {
                        let active_swap =
                            matches!(pred.target_workload, WorkloadType::ActiveSwapping)
                                && (snap.delta.pswpin_rate > 5.0 || snap.delta.pswpout_rate > 10.0);
                        if curr_psi >= 1.0 || snap.delta.pgmajfault_rate > 5.0 || active_swap {
                            pred.was_correct = true;
                            pred.verification_notes = format!(
                                "Confirmado: Presión PSI ({:.1}%) / paging activo justificó intervención.",
                                curr_psi
                            );
                        } else {
                            pred.was_correct = false;
                            pred.verification_notes =
                                "Presión remitió espontáneamente sin intervención.".to_string();
                        }
                    }

                    WorkloadType::HeavyDiskStallIO => {
                        if snap.psi_io.some.avg10 > 5.0 || snap.delta.pgpgout_rate > 30.0 {
                            pred.was_correct = true;
                            pred.verification_notes =
                                "Confirmado: Presión de I/O en disco sostenida justificó intervención."
                                    .to_string();
                        } else {
                            pred.was_correct = false;
                            pred.verification_notes =
                                "No confirmado: Presión de I/O en disco remitió sin saturación sostenida."
                                    .to_string();
                        }
                    }

                    WorkloadType::MemoryFragmentationStall => {
                        if snap.delta.compact_stall_rate > 0.0 {
                            pred.was_correct = true;
                            pred.verification_notes =
                                "Confirmado: Compactación de memoria fragmentada validada."
                                    .to_string();
                        } else {
                            pred.was_correct = false;
                            pred.verification_notes =
                                "No confirmado: No persistieron estancamientos de compactación."
                                    .to_string();
                        }
                    }

                    WorkloadType::MetadataHeavyChurn => {
                        if snap.memory.slab_kb > (snap.memory.mem_total_kb / 4)
                            || snap.psi_io.some.avg10 > 1.0
                        {
                            pred.was_correct = true;
                            pred.verification_notes =
                                "Confirmado: Churn elevado de metadatos Slab/Dentry validado."
                                    .to_string();
                        } else {
                            pred.was_correct = false;
                            pred.verification_notes =
                                "No confirmado: Presión de metadatos Slab remitió.".to_string();
                        }
                    }

                    WorkloadType::CompilationOrMemorySurge => {
                        if snap.delta.anon_delta_kb_s / 1024.0 > 10.0
                            || snap.psi_cpu.some.avg10 > 10.0
                        {
                            pred.was_correct = true;
                            pred.verification_notes =
                                "Confirmado: Ráfaga de compilación / asignación anónima validada."
                                    .to_string();
                        } else {
                            pred.was_correct = false;
                            pred.verification_notes =
                                "No confirmado: Ráfaga de CPU/memoria cesó antes de la ventana."
                                    .to_string();
                        }
                    }

                    WorkloadType::IdleOrSmooth => {
                        pred.was_correct = curr_psi < 2.0;
                        pred.verification_notes = if pred.was_correct {
                            "Sistema permaneció estable.".to_string()
                        } else {
                            format!(
                                "No confirmado: PSI subió a {:.1}% tras estado en reposo.",
                                curr_psi
                            )
                        };
                    }
                }

                if pred.was_correct {
                    self.stats.accurate_predictions += 1;
                }
                self.stats.verified_predictions += 1;
                self.history.push(pred);

                // Cap history to 500 records to prevent long-term memory growth
                if self.history.len() > 500 {
                    self.history.remove(0);
                }
            } else {
                i += 1;
            }
        }

        if self.stats.verified_predictions > 0 {
            self.stats.accuracy_percentage = (self.stats.accurate_predictions as f64
                / self.stats.verified_predictions as f64)
                * 100.0;
        }
    }

    pub fn stats(&self) -> &ValidationStats {
        &self.stats
    }

    pub fn recent_history(&self, count: usize) -> &[PredictionRecord] {
        let len = self.history.len();
        if len <= count {
            &self.history[..]
        } else {
            &self.history[len - count..]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classifier::WorkloadClassification;
    use crate::simulation::SimulatedAction;
    use crate::telemetry::*;
    use std::time::Instant;

    fn make_snap(psi_some: f64, dirty_kb: u64, cached_kb: u64) -> SystemSnapshot {
        SystemSnapshot {
            timestamp: Instant::now(),
            memory: MemoryMetrics {
                mem_total_kb: 16_000_000,
                mem_free_kb: 4_000_000,
                mem_available_kb: 8_000_000,
                cached_kb,
                dirty_kb,
                ..Default::default()
            },
            psi: PsiMetrics {
                some: PsiLine {
                    avg10: psi_some,
                    ..Default::default()
                },
                full: PsiLine::default(),
            },
            psi_io: PsiMetrics::default(),
            psi_cpu: PsiMetrics::default(),
            vmstat: VmStatMetrics::default(),
            sysctl: SysctlVmMetrics::default(),
            delta: DeltaMetrics::default(),
            self_footprint: SelfFootprint::default(),
            gpu: None,
        }
    }

    fn make_report(workload: WorkloadType, action_type: ActionType) -> SimulationReport {
        SimulationReport {
            timestamp_sec: 1.0,
            current_workload: WorkloadClassification {
                primary_type: workload,
                severity: 5,
                reason: "test".to_string(),
                psi_warning: false,
                cache_health_score: 80.0,
            },
            proposed_actions: vec![SimulatedAction {
                name: "test action".to_string(),
                action_type,
                rationale: "test".to_string(),
                expected_benefit: "test benefit".to_string(),
                predicted_psi_delta_percent: -10.0,
                predicted_cache_saved_mb: 0.0,
                confidence_score: 0.9,
            }],
            summary: "test".to_string(),
        }
    }

    #[test]
    fn test_validation_correct_prediction() {
        let mut validator = PredictionValidator::new();
        let snap1 = make_snap(5.0, 10_000, 1_000_000);
        let report1 = make_report(
            WorkloadType::MemoryStallPSI,
            ActionType::TuneSwappiness { from: 60, to: 10 },
        );
        validator.register_simulation(&snap1, &report1); // sample_id = 1

        let idle_report = make_report(WorkloadType::IdleOrSmooth, ActionType::NoActionNeeded);
        for _ in 0..3 {
            validator.register_simulation(&snap1, &idle_report); // reaches sample 4
        }

        let verify_snap = make_snap(4.5, 10_000, 1_000_000);
        validator.verify_against_current(&verify_snap);

        assert_eq!(validator.stats().verified_predictions, 1);
        assert_eq!(validator.stats().accurate_predictions, 1);
        assert!((validator.stats().accuracy_percentage - 100.0).abs() < 1e-6);
        assert!(validator.recent_history(1)[0].was_correct);
    }

    #[test]
    fn test_validation_incorrect_predictions() {
        let mut validator = PredictionValidator::new();
        let snap1 = make_snap(0.2, 10_240, 1_024_000);
        let r_write = make_report(
            WorkloadType::HeavyWriteIO,
            ActionType::TuneDirtyRatios {
                bg_ratio_to: 5,
                ratio_to: 10,
            },
        );
        let r_stream = make_report(
            WorkloadType::StreamingReadCachePollution,
            ActionType::BypassStreamCacheFadvise { stream_mb: 100.0 },
        );
        validator.register_simulation(&snap1, &r_write); // sample 1
        validator.register_simulation(&snap1, &r_stream); // sample 2

        let idle_report = make_report(WorkloadType::IdleOrSmooth, ActionType::NoActionNeeded);
        for _ in 0..3 {
            validator.register_simulation(&snap1, &idle_report); // reaches sample 5
        }

        // Calm snapshot: dirty unchanged, cached unchanged, pgpgout_rate == 0
        let calm_snap = make_snap(0.1, 10_240, 1_024_000);
        validator.verify_against_current(&calm_snap);

        assert_eq!(validator.stats().verified_predictions, 2);
        assert_eq!(validator.stats().accurate_predictions, 0);
        assert!((validator.stats().accuracy_percentage - 0.0).abs() < 1e-6);
        let hist = validator.recent_history(2);
        assert_eq!(hist.len(), 2);
        assert!(!hist[0].was_correct);
        assert!(!hist[1].was_correct);
    }

    #[test]
    fn test_validation_expired_prediction() {
        let mut validator = PredictionValidator::new();
        let snap1 = make_snap(2.0, 20_000, 1_000_000);
        let report1 = make_report(
            WorkloadType::HeavyWriteIO,
            ActionType::TuneDirtyRatios {
                bg_ratio_to: 5,
                ratio_to: 10,
            },
        );
        validator.register_simulation(&snap1, &report1); // sample 1

        let idle_report = make_report(WorkloadType::IdleOrSmooth, ActionType::NoActionNeeded);
        for _ in 0..20 {
            validator.register_simulation(&snap1, &idle_report); // reaches sample 21 (>= 1 + 20)
        }

        validator.verify_against_current(&snap1);

        assert_eq!(validator.stats().verified_predictions, 1);
        assert_eq!(validator.stats().accurate_predictions, 0);
        assert!((validator.stats().accuracy_percentage - 0.0).abs() < 1e-6);
        let hist = validator.recent_history(1);
        assert_eq!(hist.len(), 1);
        assert!(hist[0].verified);
        assert!(!hist[0].was_correct);
        assert!(hist[0].verification_notes.contains("Caducada"));
    }
}
