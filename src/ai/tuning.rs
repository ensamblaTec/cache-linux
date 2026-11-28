#![allow(dead_code)]

use crate::ai::tcn::{Activation, MemoryTcnModel};
use crate::backtest::BacktestEngine;
use std::path::Path;
use std::time::Instant;

pub struct HyperparameterCandidate {
    pub lr: f64,
    pub weight_decay: f64,
    pub activation: Activation,
    pub val_loss: f64,
    pub train_loss: f64,
    pub score_pct: f64,
}

pub struct AiHyperparameterTuner;

impl AiHyperparameterTuner {
    pub fn run_auto_ml(storage_dir: &Path, trials: usize) -> Result<(), String> {
        if trials == 0 {
            return Err("El número de ensayos (trials) para Auto-ML debe ser >= 1.".to_string());
        }

        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("\x1B[1;37m  🎛️  CACHE-LINUX | MOTOR DE AUTO-ML & SINTONIZACIÓN DE HIPERPARÁMETROS TCN\x1B[0m");
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "  📂 Dataset Histórico:      \x1B[1;36m{:?}\x1B[0m",
            storage_dir
        );
        println!(
            "  🧪 Ensayos de Búsqueda:    \x1B[1;33m{} combinaciones de hiperparámetros\x1B[0m",
            trials
        );
        println!("  🎯 Métrica Objetivo:       \x1B[1;32mPinball Quantile Validation Loss (P10/P50/P90)\x1B[0m");
        println!("\x1B[1;36m------------------------------------------------------------------------------------------\x1B[0m");

        let start = Instant::now();
        let report = BacktestEngine::analyze_directory(storage_dir, None)
            .map_err(|e| format!("Error al cargar dataset para tuning: {}", e))?;

        let total_samples = report.feature_tensors.len();
        if total_samples < 50 {
            return Err(format!(
                "Dataset insuficiente para Auto-ML (Se requieren >= 50 muestras, encontradas: {}).",
                total_samples
            ));
        }

        println!(
            "  📊 Tensores de Entrenamiento: \x1B[1;32m{} filas\x1B[0m (Time-series train/val split)",
            total_samples
        );
        println!(
            "\n\x1B[1;37m[EVALUANDO CONFIGURACIONES DE HIPERPARÁMETROS EN PARALELO/SERIE]\x1B[0m\n"
        );

        let lrs = [0.001, 0.003, 0.005, 0.008, 0.01];
        let decays = [1e-6, 1e-5, 1e-4];
        let activations = [Activation::Mish, Activation::Tanh, Activation::ReLU];

        let mut results: Vec<HyperparameterCandidate> = Vec::new();
        let mut trial_count = 0;

        for lr in &lrs {
            for decay in &decays {
                for act in &activations {
                    trial_count += 1;
                    if trial_count > trials {
                        break;
                    }

                    // Train short 12-epoch validation trial
                    let candidate = Self::evaluate_trial(
                        &report.feature_tensors,
                        *lr,
                        *decay,
                        act.clone(),
                        12,
                    )?;
                    let act_name = match act {
                        Activation::Mish => "Mish",
                        Activation::Tanh => "Tanh",
                        Activation::ReLU => "ReLU",
                        Activation::Linear => "Linear",
                    };

                    println!(
                        "  [Ensayo #{:>2}/{}] LR: {:<6.4} | L2: {:<7.1e} | Act: {:<4} ──> Val Loss: \x1B[1;36m{:.6}\x1B[0m | Convergencia: \x1B[1;32m{:.2}%\x1B[0m",
                        trial_count,
                        trials,
                        lr,
                        decay,
                        act_name,
                        candidate.val_loss,
                        candidate.score_pct
                    );

                    results.push(candidate);
                }
                if trial_count >= trials {
                    break;
                }
            }
            if trial_count >= trials {
                break;
            }
        }

        // Sort by lowest validation loss
        results.sort_by(|a, b| {
            a.val_loss
                .partial_cmp(&b.val_loss)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let best = results
            .first()
            .ok_or_else(|| "No se pudo completar ningún ensayo de Auto-ML.".to_string())?;
        let best_act = match best.activation {
            Activation::Mish => "Mish (Swish-like Smooth Non-Linearity)",
            Activation::Tanh => "Tanh (Zero-Centered Sigmoidal)",
            Activation::ReLU => "ReLU (Rectified Linear Unit)",
            Activation::Linear => "Linear",
        };

        let elapsed = start.elapsed().as_secs_f64();

        println!("\n\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "\x1B[1;32m  ✓ RESULTADO ÓPTIMO DE AUTO-ML (TOPOLOGÍA Y HIPERPARÁMETROS GANADORES) EN {:.2}s\x1B[0m",
            elapsed
        );
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "  • Learning Rate Óptimo:         \x1B[1;33m{:.4}\x1B[0m",
            best.lr
        );
        println!(
            "  • Decaimiento L2 Regularizado:  \x1B[1;33m{:.1e}\x1B[0m",
            best.weight_decay
        );
        println!(
            "  • Función de Activación:        \x1B[1;36m{}\x1B[0m",
            best_act
        );
        println!(
            "  • Pérdida Mínima de Cuantiles:  \x1B[1;32m{:.6}\x1B[0m (Pinball Loss P10/P50/P90)",
            best.val_loss
        );
        println!(
            "  • Score de Precisión Global:    \x1B[1;32m{:.2}%\x1B[0m",
            best.score_pct
        );
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");

        Ok(())
    }

    fn evaluate_trial(
        features: &[Vec<f64>],
        lr: f64,
        weight_decay: f64,
        activation: Activation,
        epochs: usize,
    ) -> Result<HyperparameterCandidate, String> {
        let total = features.len();
        if total < 10 {
            return Err(format!(
                "Se requieren al menos 10 muestras para evaluar un ensayo (encontradas: {}).",
                total
            ));
        }
        if features
            .iter()
            .any(|r| r.len() < crate::ai::tcn::NUM_FEATURES)
        {
            return Err(format!(
                "Todas las muestras deben contener al menos {} características.",
                crate::ai::tcn::NUM_FEATURES
            ));
        }
        if epochs == 0
            || !lr.is_finite()
            || lr <= 0.0
            || !weight_decay.is_finite()
            || weight_decay < 0.0
        {
            return Err(
                "Parámetros de ensayo inválidos (epochs >= 1, lr > 0 y weight_decay >= 0)."
                    .to_string(),
            );
        }

        let split_idx = ((total as f64 * 0.85) as usize).clamp(1, total - 1);
        let (feature_mins, feature_maxs) = crate::ai::compute_feature_bounds(features);

        let mut model = MemoryTcnModel::new();
        model.feature_mins = feature_mins.clone();
        model.feature_maxs = feature_maxs.clone();
        model.layer1.activation = activation.clone();
        model.layer2.activation = activation.clone();
        model.layer3.activation = activation.clone();

        const TAUS: [f64; 6] = [0.10, 0.50, 0.90, 0.10, 0.50, 0.90];
        const TARGET_MAP: [usize; 6] = [0, 0, 0, 1, 1, 1];

        let mut x_train = Vec::with_capacity(split_idx);
        let mut y_train = Vec::with_capacity(split_idx);
        let mut x_val = Vec::with_capacity(total - split_idx);
        let mut y_val = Vec::with_capacity(total - split_idx);

        for i in 0..total {
            let feat = &features[i];
            let norm_feat = crate::ai::normalize_feature_row(feat, &feature_mins, &feature_maxs);

            let p15 = if i + 7 < total {
                features[i + 7][4] / 10.0
            } else {
                feat[4] / 10.0
            };
            let p30 = if i + 15 < total {
                features[i + 15][4] / 10.0
            } else {
                p15
            };

            if i < split_idx {
                x_train.push(norm_feat);
                y_train.push(vec![p15, p30]);
            } else {
                x_val.push(norm_feat);
                y_val.push(vec![p15, p30]);
            }
        }

        let batch_size = 64.min(x_train.len());
        let num_batches = (x_train.len() + batch_size - 1) / batch_size;
        let mut step = 0;
        let mut final_train_loss = 0.0;

        for epoch in 1..=epochs {
            let mut epoch_loss = 0.0;
            let current_lr = lr * (1.0 - (epoch as f64 / epochs as f64) * 0.5);

            for b in 0..num_batches {
                let s = b * batch_size;
                let e = (s + batch_size).min(x_train.len());
                let b_len = e - s;
                if b_len == 0 {
                    continue;
                }

                let mut gw_out = vec![
                    vec![0.0; model.output_layer.in_features];
                    model.output_layer.out_features
                ];
                let mut gb_out = vec![0.0; model.output_layer.out_features];
                let mut gw_3 = vec![vec![0.0; model.layer3.in_features]; model.layer3.out_features];
                let mut gb_3 = vec![0.0; model.layer3.out_features];
                let mut gw_2 = vec![vec![0.0; model.layer2.in_features]; model.layer2.out_features];
                let mut gb_2 = vec![0.0; model.layer2.out_features];
                let mut gw_1 = vec![vec![0.0; model.layer1.in_features]; model.layer1.out_features];
                let mut gb_1 = vec![0.0; model.layer1.out_features];

                for i in s..e {
                    let x = &x_train[i];
                    let y = &y_train[i];

                    let (z1, a1) = model.layer1.forward_with_preact(x);
                    let (z2, a2) = model.layer2.forward_with_preact(&a1);
                    let (z3, a3) = model.layer3.forward_with_preact(&a2);
                    let (z_out, out) = model.output_layer.forward_with_preact(&a3);

                    let mut delta_out = [0.0; 6];
                    for k in 0..6 {
                        let target = y[TARGET_MAP[k]];
                        let tau = TAUS[k];
                        let diff = target - out[k];
                        let loss = if diff >= 0.0 {
                            tau * diff
                        } else {
                            (tau - 1.0) * diff
                        };
                        epoch_loss += loss;

                        let smooth_sign = (diff * 20.0).tanh();
                        let d_pred = 0.5 * (1.0 - smooth_sign) - tau;
                        delta_out[k] = d_pred * model.output_layer.activation.derivative(z_out[k]);
                        gb_out[k] += delta_out[k];
                        for j in 0..model.output_layer.in_features {
                            gw_out[k][j] += delta_out[k] * a3[j];
                        }
                    }

                    // Backprop Layer 3
                    let mut delta_3 = vec![0.0; model.layer3.out_features];
                    for j in 0..model.layer3.out_features {
                        let mut sum_down = 0.0;
                        for k in 0..model.output_layer.out_features {
                            sum_down += delta_out[k] * model.output_layer.weights[k][j];
                        }
                        delta_3[j] = sum_down * model.layer3.activation.derivative(z3[j]);
                        gb_3[j] += delta_3[j];
                        for m in 0..model.layer3.in_features {
                            gw_3[j][m] += delta_3[j] * a2[m];
                        }
                    }

                    // Backprop Layer 2
                    let mut delta_2 = vec![0.0; model.layer2.out_features];
                    for m in 0..model.layer2.out_features {
                        let mut sum_down = 0.0;
                        for j in 0..model.layer3.out_features {
                            sum_down += delta_3[j] * model.layer3.weights[j][m];
                        }
                        delta_2[m] = sum_down * model.layer2.activation.derivative(z2[m]);
                        gb_2[m] += delta_2[m];
                        for n in 0..model.layer2.in_features {
                            gw_2[m][n] += delta_2[m] * a1[n];
                        }
                    }

                    // Backprop Layer 1
                    for n in 0..model.layer1.out_features {
                        let mut sum_down = 0.0;
                        for m in 0..model.layer2.out_features {
                            sum_down += delta_2[m] * model.layer2.weights[m][n];
                        }
                        let delta_1 = sum_down * model.layer1.activation.derivative(z1[n]);
                        gb_1[n] += delta_1;
                        for g in 0..model.layer1.in_features {
                            gw_1[n][g] += delta_1 * x[g];
                        }
                    }
                }

                let inv_b = 1.0 / b_len as f64;
                for row in gw_out.iter_mut() {
                    for val in row.iter_mut() {
                        *val *= inv_b;
                    }
                }
                for val in gb_out.iter_mut() {
                    *val *= inv_b;
                }
                for row in gw_3.iter_mut() {
                    for val in row.iter_mut() {
                        *val *= inv_b;
                    }
                }
                for val in gb_3.iter_mut() {
                    *val *= inv_b;
                }
                for row in gw_2.iter_mut() {
                    for val in row.iter_mut() {
                        *val *= inv_b;
                    }
                }
                for val in gb_2.iter_mut() {
                    *val *= inv_b;
                }
                for row in gw_1.iter_mut() {
                    for val in row.iter_mut() {
                        *val *= inv_b;
                    }
                }
                for val in gb_1.iter_mut() {
                    *val *= inv_b;
                }

                step += 1;
                model.output_layer.apply_adam_step(
                    &gw_out,
                    &gb_out,
                    current_lr,
                    0.9,
                    0.999,
                    1e-8,
                    weight_decay,
                    step,
                );
                model.layer3.apply_adam_step(
                    &gw_3,
                    &gb_3,
                    current_lr,
                    0.9,
                    0.999,
                    1e-8,
                    weight_decay,
                    step,
                );
                model.layer2.apply_adam_step(
                    &gw_2,
                    &gb_2,
                    current_lr,
                    0.9,
                    0.999,
                    1e-8,
                    weight_decay,
                    step,
                );
                model.layer1.apply_adam_step(
                    &gw_1,
                    &gb_1,
                    current_lr,
                    0.9,
                    0.999,
                    1e-8,
                    weight_decay,
                    step,
                );
            }
            final_train_loss = epoch_loss / (x_train.len() * 6).max(1) as f64;
        }

        let mut val_loss = 0.0;
        for i in 0..x_val.len() {
            let out_q = model.predict_normalized_quantiles(&x_val[i]);
            for k in 0..6 {
                let target = y_val[i][TARGET_MAP[k]];
                let tau = TAUS[k];
                let diff = target - out_q[k];
                let loss = if diff >= 0.0 {
                    tau * diff
                } else {
                    (tau - 1.0) * diff
                };
                val_loss += loss;
            }
        }
        val_loss /= (x_val.len() * 6).max(1) as f64;

        let score_pct = (1.0 / (1.0 + val_loss)) * 100.0;

        Ok(HyperparameterCandidate {
            lr,
            weight_decay,
            activation,
            val_loss,
            train_loss: final_train_loss,
            score_pct,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_run_auto_ml_trials_zero_is_safe() {
        let res = AiHyperparameterTuner::run_auto_ml(Path::new("."), 0);
        assert!(res.is_err());
    }

    #[test]
    fn test_evaluate_trial_guards_small_dataset_and_normalizes() {
        let empty: Vec<Vec<f64>> = Vec::new();
        assert!(
            AiHyperparameterTuner::evaluate_trial(&empty, 0.005, 1e-5, Activation::Mish, 4)
                .is_err()
        );

        let too_small = vec![vec![1.0; 18]; 9];
        assert!(AiHyperparameterTuner::evaluate_trial(
            &too_small,
            0.005,
            1e-5,
            Activation::Mish,
            4
        )
        .is_err());

        let mut features = Vec::new();
        for i in 0..12 {
            let mut row = vec![0.0; 18];
            row[0] = 40.0 + i as f64 * 2.0; // mem_used_pct
            row[1] = 2_000_000.0 + i as f64 * 200_000.0; // page_cache_kb (millions)
            row[4] = 0.5 + i as f64 * 0.2; // psi_raw
            row[6] = -500.0 + i as f64 * 100.0; // anon velocity (-500..600)
            features.push(row);
        }

        // Verify shared min-max normalization does not saturate large/negative values
        let (mins, maxs) = crate::ai::compute_feature_bounds(&features);
        let n0 = crate::ai::normalize_feature_row(&features[0], &mins, &maxs);
        let n5 = crate::ai::normalize_feature_row(&features[5], &mins, &maxs);
        let n11 = crate::ai::normalize_feature_row(&features[11], &mins, &maxs);
        assert!((n0[1] - 0.0).abs() < 1e-9);
        assert!(n5[1] > 0.1 && n5[1] < 0.9);
        assert!((n11[1] - 1.0).abs() < 1e-9);
        assert!((n0[6] - 0.0).abs() < 1e-9);
        assert!(n5[6] > 0.1 && n5[6] < 0.9);

        assert!(
            AiHyperparameterTuner::evaluate_trial(&features, 0.005, 1e-5, Activation::Mish, 0)
                .is_err()
        );
        assert!(
            AiHyperparameterTuner::evaluate_trial(&features, 0.0, 1e-5, Activation::Mish, 4)
                .is_err()
        );

        let candidate =
            AiHyperparameterTuner::evaluate_trial(&features, 0.005, 1e-5, Activation::Mish, 4)
                .expect("12 valid rows should succeed");
        assert!(candidate.val_loss.is_finite());
        assert!(candidate.train_loss.is_finite());
        assert!(candidate.score_pct.is_finite());
    }
}
