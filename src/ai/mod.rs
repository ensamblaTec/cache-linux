pub mod tcn;
pub mod tuning;

use crate::backtest::BacktestEngine;
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use tcn::{MemoryTcnModel, NUM_FEATURES};

pub(crate) fn compute_feature_bounds(tensors: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let mut feature_mins = vec![f64::INFINITY; NUM_FEATURES];
    let mut feature_maxs = vec![f64::NEG_INFINITY; NUM_FEATURES];

    for row in tensors {
        if row.len() < NUM_FEATURES {
            continue;
        }
        for j in 0..NUM_FEATURES {
            let val = row[j];
            if !val.is_finite() {
                continue;
            }
            if val < feature_mins[j] {
                feature_mins[j] = val;
            }
            if val > feature_maxs[j] {
                feature_maxs[j] = val;
            }
        }
    }

    for j in 0..NUM_FEATURES {
        if !feature_mins[j].is_finite() || !feature_maxs[j].is_finite() {
            feature_mins[j] = 0.0;
            feature_maxs[j] = 1.0;
        }
    }

    (feature_mins, feature_maxs)
}

pub(crate) fn normalize_feature_row(
    raw_feat: &[f64],
    feature_mins: &[f64],
    feature_maxs: &[f64],
) -> Vec<f64> {
    let mut norm_feat = vec![0.0; NUM_FEATURES];
    for j in 0..NUM_FEATURES {
        let min_v = feature_mins.get(j).copied().unwrap_or(0.0);
        let max_v = feature_maxs.get(j).copied().unwrap_or(1.0);
        let range = (max_v - min_v).max(1e-6);
        let raw_v = raw_feat
            .get(j)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(min_v);
        norm_feat[j] = ((raw_v - min_v) / range).clamp(0.0, 1.0);
    }
    norm_feat
}

pub struct MemoryAiTrainer;

impl MemoryAiTrainer {
    pub fn train(
        storage_dir: &Path,
        epochs: usize,
        learning_rate: f64,
        export_model_path: &Path,
    ) -> Result<MemoryTcnModel, String> {
        if epochs == 0 {
            return Err("El número de épocas debe ser >= 1.".to_string());
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err("La tasa de aprendizaje (lr) debe ser finita y > 0.".to_string());
        }

        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("\x1B[1;37m  🧠 CACHE-LINUX | ENTRENADOR DE RED NEURONAL TCN PARA PREDICCIÓN DE MEMORIA\x1B[0m");
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "  📂 Directorio del Dataset: \x1B[1;36m{:?}\x1B[0m",
            storage_dir
        );
        println!(
            "  ⚙️  Hiperparámetros: Épocas = \x1B[1;33m{}\x1B[0m | Learning Rate Base (Adam) = \x1B[1;33m{}\x1B[0m",
            epochs, learning_rate
        );
        println!(
            "  🎯 Arquitectura: TCN Causal Deep Multi-Layer Backprop (Mish/Linear) + Cosine Decay"
        );

        let start = Instant::now();

        // 1. Load dataset from telemetry logs
        let report = BacktestEngine::analyze_directory(storage_dir, None)
            .map_err(|e| format!("Error al cargar dataset: {}", e))?;

        let total_samples = report.feature_tensors.len();
        if total_samples < 10 {
            return Err(format!(
                "Dataset insuficiente para entrenar (Se requieren al menos 10 muestras, encontradas: {}).",
                total_samples
            ));
        }
        if report
            .feature_tensors
            .iter()
            .any(|row| row.len() < NUM_FEATURES)
        {
            return Err(format!(
                "Todas las muestras deben contener al menos {} características.",
                NUM_FEATURES
            ));
        }

        println!(
            "  📊 Total de Muestras Cargadas: \x1B[1;32m{} filas de tensores (18 features)\x1B[0m",
            total_samples
        );

        // 2. Compute Min-Max Bounds for all 18 features across the dataset
        let (feature_mins, feature_maxs) = compute_feature_bounds(&report.feature_tensors);

        // 3. Build normalized training dataset (X_t -> Y_t)
        let mut x_train = Vec::new();
        let mut y_train = Vec::new();
        let mut x_val = Vec::new();
        let mut y_val = Vec::new();

        let split_idx = ((total_samples as f64 * 0.85) as usize).clamp(1, total_samples - 1);

        for i in 0..total_samples {
            let raw_feat = &report.feature_tensors[i];
            let norm_feat = normalize_feature_row(raw_feat, &feature_mins, &feature_maxs);

            let psi_current = raw_feat[4] / 10.0;
            let target_15s = if i + 7 < total_samples {
                report.feature_tensors[i + 7][4] / 10.0
            } else {
                psi_current
            };
            let target_30s = if i + 15 < total_samples {
                report.feature_tensors[i + 15][4] / 10.0
            } else {
                target_15s
            };

            if i < split_idx {
                x_train.push(norm_feat);
                y_train.push(vec![target_15s, target_30s]);
            } else {
                x_val.push(norm_feat);
                y_val.push(vec![target_15s, target_30s]);
            }
        }

        println!(
            "  Dividido en: \x1B[1;32m{} entrenamiento\x1B[0m / \x1B[1;33m{} validación\x1B[0m",
            x_train.len(),
            x_val.len()
        );
        println!("\n\x1B[1;33m[ENTRENAMIENTO] Optimizando con Mini-Batches, Decaimiento Cosine & Snapshotting...\x1B[0m");

        let mut model = MemoryTcnModel::new();
        model.feature_mins = feature_mins;
        model.feature_maxs = feature_maxs;

        let beta1 = 0.9;
        let beta2 = 0.999;
        let eps = 1e-8;
        let weight_decay = 1e-5; // L2 Regularization

        let mut best_val_loss = f64::INFINITY;
        let mut best_model_snapshot = model.clone();
        let mut final_train_loss = 0.0;
        let mut best_epoch = 1;

        let batch_size = 64.min(x_train.len());
        let num_batches = (x_train.len() + batch_size - 1) / batch_size;
        let mut step_count = 0;
        const TAUS: [f64; 6] = [0.10, 0.50, 0.90, 0.10, 0.50, 0.90];
        const TARGET_MAP: [usize; 6] = [0, 0, 0, 1, 1, 1];

        for epoch in 1..=epochs {
            // Cosine Annealing Learning Rate Schedule
            let progress = epoch as f64 / epochs as f64;
            let current_lr =
                (learning_rate * 0.5 * (1.0 + (progress * std::f64::consts::PI).cos())).max(1e-5);
            let mut epoch_loss = 0.0;

            for b in 0..num_batches {
                let start_idx = b * batch_size;
                let end_idx = (start_idx + batch_size).min(x_train.len());
                let actual_batch_len = end_idx - start_idx;
                if actual_batch_len == 0 {
                    continue;
                }

                // Gradients accumulators for all 4 layers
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

                for i in start_idx..end_idx {
                    let x = &x_train[i];
                    let y = &y_train[i];

                    // 1. Forward Pass with Pre-Activations
                    let (z1, a1) = model.layer1.forward_with_preact(x);
                    let (z2, a2) = model.layer2.forward_with_preact(&a1);
                    let (z3, a3) = model.layer3.forward_with_preact(&a2);
                    let (z_out, out) = model.output_layer.forward_with_preact(&a3);

                    // 2. Output Loss & Error with Pinball Quantile Loss
                    let mut delta_out = [0.0; 6];
                    for k in 0..6 {
                        let target = y[TARGET_MAP[k]];
                        let tau = TAUS[k];
                        let pred = out[k];
                        let diff = target - pred;
                        let loss = if diff >= 0.0 {
                            tau * diff
                        } else {
                            (tau - 1.0) * diff
                        };
                        epoch_loss += loss;

                        // Smooth Subgradient w.r.t prediction
                        let smooth_sign = (diff * 20.0).tanh();
                        let d_pred = 0.5 * (1.0 - smooth_sign) - tau;
                        delta_out[k] = d_pred * model.output_layer.activation.derivative(z_out[k]);
                        gb_out[k] += delta_out[k];
                        for j in 0..model.output_layer.in_features {
                            gw_out[k][j] += delta_out[k] * a3[j];
                        }
                    }

                    // 3. Backprop through Layer 3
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

                    // 4. Backprop through Layer 2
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

                    // 5. Backprop through Layer 1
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

                // Average gradients over batch
                let inv_b = 1.0 / actual_batch_len as f64;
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

                step_count += 1;
                model.output_layer.apply_adam_step(
                    &gw_out,
                    &gb_out,
                    current_lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    step_count,
                );
                model.layer3.apply_adam_step(
                    &gw_3,
                    &gb_3,
                    current_lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    step_count,
                );
                model.layer2.apply_adam_step(
                    &gw_2,
                    &gb_2,
                    current_lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    step_count,
                );
                model.layer1.apply_adam_step(
                    &gw_1,
                    &gb_1,
                    current_lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    step_count,
                );
            }

            final_train_loss = epoch_loss / (x_train.len() * 6).max(1) as f64;

            // Compute Validation loss across all 6 quantiles
            let mut val_loss = 0.0;
            if !x_val.is_empty() {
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
                val_loss /= (x_val.len() * 6) as f64;

                // Snapshot best generalizing model
                if val_loss < best_val_loss {
                    best_val_loss = val_loss;
                    best_epoch = epoch;
                    best_model_snapshot = model.clone();
                }
            }

            if epoch % (epochs / 10).max(1) == 0 || epoch == epochs {
                let acc_pct = (1.0 / (1.0 + final_train_loss)) * 100.0;
                print!(
                    "\r  Época [{:>3}/{:>3}] -> Train MSE: \x1B[1;32m{:.6}\x1B[0m | Val MSE: \x1B[1;36m{:.6}\x1B[0m | Precisión: \x1B[1;33m{:.2}%\x1B[0m",
                    epoch, epochs, final_train_loss, val_loss, acc_pct
                );
                let _ = std::io::stdout().flush();
            }
        }
        println!();

        // Use best generalizing model snapshot
        let mut final_model = best_model_snapshot;
        final_model.trained_epochs = epochs;
        final_model.final_train_loss = final_train_loss;
        final_model.final_val_loss = best_val_loss;

        // 4. Save best model weights
        final_model
            .save_to_file(export_model_path)
            .map_err(|e| format!("Error al exportar modelo: {}", e))?;

        let total_time = start.elapsed().as_secs_f64();
        println!("\n\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "  \x1B[1;32m✓ MODELO TCN ÓPTIMO GUARDADO (Snapshot Época #{}) EN {:.3}s\x1B[0m",
            best_epoch, total_time
        );
        println!(
            "  💾 Archivo de Pesos: \x1B[1;36m{:?}\x1B[0m",
            export_model_path
        );
        println!(
            "  🎯 Mejor Val MSE: \x1B[1;36m{:.6}\x1B[0m | Precisión de Convergencia: \x1B[1;32m{:.2}%\x1B[0m",
            best_val_loss,
            (1.0 / (1.0 + best_val_loss)) * 100.0
        );
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");

        Ok(final_model)
    }
}
