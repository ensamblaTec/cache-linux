use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

pub const NUM_FEATURES: usize = 18;
pub const NUM_QUANTILE_OUTPUTS: usize = 6;

/// Activation functions
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Activation {
    ReLU,
    Mish,
    Tanh,
    Linear,
}

impl Activation {
    #[inline]
    pub fn forward(&self, x: f64) -> f64 {
        match self {
            Activation::ReLU => x.max(0.0),
            Activation::Mish => {
                if x > 20.0 {
                    x
                } else if x < -20.0 {
                    0.0
                } else {
                    x * (1.0 + x.exp()).ln().tanh()
                }
            }
            Activation::Tanh => x.tanh(),
            Activation::Linear => x,
        }
    }

    #[inline]
    pub fn derivative(&self, x_preact: f64) -> f64 {
        match self {
            Activation::Linear => 1.0,
            Activation::ReLU => {
                if x_preact > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Activation::Tanh => {
                let t = x_preact.tanh();
                1.0 - t * t
            }
            Activation::Mish => {
                if x_preact > 20.0 {
                    1.0
                } else if x_preact < -20.0 {
                    0.0
                } else {
                    let ex = x_preact.exp();
                    let sp = (1.0 + ex).ln();
                    let tsp = sp.tanh();
                    let sig = 1.0 / (1.0 + (-x_preact).exp());
                    tsp + x_preact * sig * (1.0 - tsp * tsp)
                }
            }
        }
    }
}

/// Fully Connected Layer with Adam Momentum buffers
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenseLayer {
    pub in_features: usize,
    pub out_features: usize,
    pub weights: Vec<Vec<f64>>,
    pub biases: Vec<f64>,
    pub activation: Activation,
    #[serde(skip)]
    pub m_w: Vec<Vec<f64>>,
    #[serde(skip)]
    pub v_w: Vec<Vec<f64>>,
    #[serde(skip)]
    pub m_b: Vec<f64>,
    #[serde(skip)]
    pub v_b: Vec<f64>,
}

impl DenseLayer {
    pub fn new(in_features: usize, out_features: usize, activation: Activation, seed: u64) -> Self {
        // Xavier/He weight initialization
        let scale = (2.0 / in_features.max(1) as f64).sqrt();
        let mut weights = Vec::with_capacity(out_features);
        let mut rng_state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);

        for _ in 0..out_features {
            let mut row = Vec::with_capacity(in_features);
            for _ in 0..in_features {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let val = ((rng_state >> 32) as f64 / 4294967296.0) * 2.0 - 1.0;
                row.push(val * scale);
            }
            weights.push(row);
        }

        let biases = vec![0.0; out_features];
        let m_w = vec![vec![0.0; in_features]; out_features];
        let v_w = vec![vec![0.0; in_features]; out_features];
        let m_b = vec![0.0; out_features];
        let v_b = vec![0.0; out_features];

        Self {
            in_features,
            out_features,
            weights,
            biases,
            activation,
            m_w,
            v_w,
            m_b,
            v_b,
        }
    }

    pub fn validate(&self, name: &str) -> Result<(), String> {
        if self.in_features == 0 || self.out_features == 0 {
            return Err(format!(
                "{}: in_features ({}) and out_features ({}) must be >= 1",
                name, self.in_features, self.out_features
            ));
        }
        if self.weights.len() != self.out_features {
            return Err(format!(
                "{}: weights.len() ({}) != out_features ({})",
                name,
                self.weights.len(),
                self.out_features
            ));
        }
        if self.biases.len() != self.out_features {
            return Err(format!(
                "{}: biases.len() ({}) != out_features ({})",
                name,
                self.biases.len(),
                self.out_features
            ));
        }
        for (i, b) in self.biases.iter().enumerate() {
            if !b.is_finite() {
                return Err(format!("{}: biases[{}] is non-finite", name, i));
            }
        }
        for (i, row) in self.weights.iter().enumerate() {
            if row.len() != self.in_features {
                return Err(format!(
                    "{}: weights[{}].len() ({}) != in_features ({})",
                    name,
                    i,
                    row.len(),
                    self.in_features
                ));
            }
            for (j, w) in row.iter().enumerate() {
                if !w.is_finite() {
                    return Err(format!("{}: weights[{}][{}] is non-finite", name, i, j));
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn forward(&self, input: &[f64]) -> Vec<f64> {
        let rows = self
            .out_features
            .min(self.biases.len())
            .min(self.weights.len());
        let mut output = Vec::with_capacity(rows);
        for i in 0..rows {
            let row = &self.weights[i];
            let cols = self.in_features.min(row.len()).min(input.len());
            let mut sum = self.biases[i];
            for j in 0..cols {
                sum += row[j] * input[j];
            }
            output.push(self.activation.forward(sum));
        }
        output
    }

    /// Forward pass returning both pre-activation sums (z) and activations (a = f(z))
    #[inline]
    pub fn forward_with_preact(&self, input: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let rows = self
            .out_features
            .min(self.biases.len())
            .min(self.weights.len());
        let mut preacts = Vec::with_capacity(rows);
        let mut acts = Vec::with_capacity(rows);
        for i in 0..rows {
            let row = &self.weights[i];
            let cols = self.in_features.min(row.len()).min(input.len());
            let mut sum = self.biases[i];
            for j in 0..cols {
                sum += row[j] * input[j];
            }
            preacts.push(sum);
            acts.push(self.activation.forward(sum));
        }
        (preacts, acts)
    }

    /// Apply Adam optimizer step with L2 weight decay
    pub fn apply_adam_step(
        &mut self,
        grad_w: &[Vec<f64>],
        grad_b: &[f64],
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        step: usize,
    ) {
        let step_i32 = (step.max(1)) as i32;
        let beta1_t = beta1.powi(step_i32);
        let beta2_t = beta2.powi(step_i32);
        let inv_beta1_t = 1.0 / (1.0 - beta1_t).max(1e-8);
        let inv_beta2_t = 1.0 / (1.0 - beta2_t).max(1e-8);

        for o in 0..self.out_features {
            // Bias update
            let gb = grad_b[o];
            self.m_b[o] = beta1 * self.m_b[o] + (1.0 - beta1) * gb;
            self.v_b[o] = beta2 * self.v_b[o] + (1.0 - beta2) * gb * gb;
            let m_hat_b = self.m_b[o] * inv_beta1_t;
            let v_hat_b = self.v_b[o] * inv_beta2_t;
            self.biases[o] -= lr * m_hat_b / (v_hat_b.sqrt() + eps);

            // Weights update
            for j in 0..self.in_features {
                let gw = grad_w[o][j] + weight_decay * self.weights[o][j];
                self.m_w[o][j] = beta1 * self.m_w[o][j] + (1.0 - beta1) * gw;
                self.v_w[o][j] = beta2 * self.v_w[o][j] + (1.0 - beta2) * gw * gw;
                let m_hat_w = self.m_w[o][j] * inv_beta1_t;
                let v_hat_w = self.v_w[o][j] * inv_beta2_t;
                self.weights[o][j] -= lr * m_hat_w / (v_hat_w.sqrt() + eps);
            }
        }
    }
}

/// Quantile Prediction for a given future horizon
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantileHorizon {
    pub p10: f64,
    pub p50: f64,
    pub p90: f64,
}

/// Multi-Horizon Quantile Predictions (P10, P50 Median, P90 Worst Case)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TcnQuantilePrediction {
    pub horizon_15s: QuantileHorizon,
    pub horizon_30s: QuantileHorizon,
}

/// Temporal Convolutional Network (TCN) Memory Predictor with Embedded Normalization and Quantile Loss
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryTcnModel {
    pub feature_mins: Vec<f64>,
    pub feature_maxs: Vec<f64>,
    pub layer1: DenseLayer,
    pub layer2: DenseLayer,
    pub layer3: DenseLayer,
    pub output_layer: DenseLayer,
    pub trained_epochs: usize,
    pub final_train_loss: f64,
    pub final_val_loss: f64,
}

impl MemoryTcnModel {
    pub fn new() -> Self {
        Self {
            feature_mins: vec![0.0; NUM_FEATURES],
            feature_maxs: vec![1.0; NUM_FEATURES],
            // 18 normalized telemetry features in -> 32 -> 32 -> 16 -> 6 quantile targets (P10, P50, P90 for 15s & 30s)
            layer1: DenseLayer::new(NUM_FEATURES, 32, Activation::Mish, 42),
            layer2: DenseLayer::new(32, 32, Activation::Mish, 84),
            layer3: DenseLayer::new(32, 16, Activation::Mish, 126),
            output_layer: DenseLayer::new(16, NUM_QUANTILE_OUTPUTS, Activation::Linear, 168),
            trained_epochs: 0,
            final_train_loss: 0.0,
            final_val_loss: 0.0,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.feature_mins.len() != NUM_FEATURES {
            return Err(format!(
                "feature_mins.len() ({}) != {}",
                self.feature_mins.len(),
                NUM_FEATURES
            ));
        }
        if self.feature_maxs.len() != NUM_FEATURES {
            return Err(format!(
                "feature_maxs.len() ({}) != {}",
                self.feature_maxs.len(),
                NUM_FEATURES
            ));
        }
        for j in 0..NUM_FEATURES {
            if !self.feature_mins[j].is_finite() || !self.feature_maxs[j].is_finite() {
                return Err(format!(
                    "Non-finite normalization bound at feature index {}",
                    j
                ));
            }
            if self.feature_mins[j] > self.feature_maxs[j] {
                return Err(format!(
                    "feature_mins[{}] ({}) > feature_maxs[{}] ({})",
                    j, self.feature_mins[j], j, self.feature_maxs[j]
                ));
            }
        }

        let layers = [
            ("layer1", &self.layer1),
            ("layer2", &self.layer2),
            ("layer3", &self.layer3),
            ("output_layer", &self.output_layer),
        ];
        for (name, layer) in &layers {
            layer.validate(name)?;
        }

        if self.layer1.in_features != NUM_FEATURES {
            return Err(format!(
                "layer1.in_features ({}) != {}",
                self.layer1.in_features, NUM_FEATURES
            ));
        }
        if self.layer1.out_features != self.layer2.in_features {
            return Err(format!(
                "Chain mismatch: layer1.out_features ({}) != layer2.in_features ({})",
                self.layer1.out_features, self.layer2.in_features
            ));
        }
        if self.layer2.out_features != self.layer3.in_features {
            return Err(format!(
                "Chain mismatch: layer2.out_features ({}) != layer3.in_features ({})",
                self.layer2.out_features, self.layer3.in_features
            ));
        }
        if self.layer3.out_features != self.output_layer.in_features {
            return Err(format!(
                "Chain mismatch: layer3.out_features ({}) != output_layer.in_features ({})",
                self.layer3.out_features, self.output_layer.in_features
            ));
        }
        if self.output_layer.out_features < NUM_QUANTILE_OUTPUTS {
            return Err(format!(
                "output_layer.out_features ({}) < {}",
                self.output_layer.out_features, NUM_QUANTILE_OUTPUTS
            ));
        }
        Ok(())
    }

    fn zero_quantiles() -> TcnQuantilePrediction {
        TcnQuantilePrediction {
            horizon_15s: QuantileHorizon {
                p10: 0.0,
                p50: 0.0,
                p90: 0.0,
            },
            horizon_30s: QuantileHorizon {
                p10: 0.0,
                p50: 0.0,
                p90: 0.0,
            },
        }
    }

    /// Predicts median (P50) future pressure for backwards compatibility
    #[allow(dead_code)]
    pub fn predict(&self, raw_features: &[f64]) -> (f64, f64) {
        let quantiles = self.predict_quantiles(raw_features);
        (quantiles.horizon_15s.p50, quantiles.horizon_30s.p50)
    }

    /// Predicts full distribution quantiles: P10 (optimistic), P50 (median), P90 (worst-case bound)
    pub fn predict_quantiles(&self, raw_features: &[f64]) -> TcnQuantilePrediction {
        if raw_features.len() < NUM_FEATURES || self.validate().is_err() {
            return Self::zero_quantiles();
        }

        // Apply input normalization using model's learned bounds
        let mut norm_input = vec![0.0; NUM_FEATURES];
        for j in 0..NUM_FEATURES {
            let raw_val = if raw_features[j].is_finite() {
                raw_features[j]
            } else {
                self.feature_mins[j]
            };
            let range = (self.feature_maxs[j] - self.feature_mins[j]).max(1e-6);
            norm_input[j] = ((raw_val - self.feature_mins[j]) / range).clamp(-5.0, 5.0);
        }

        let h1 = self.layer1.forward(&norm_input);
        let h2 = self.layer2.forward(&h1);
        let h3 = self.layer3.forward(&h2);
        let out = self.output_layer.forward(&h3);

        if out.len() < NUM_QUANTILE_OUTPUTS
            || out[..NUM_QUANTILE_OUTPUTS].iter().any(|v| !v.is_finite())
        {
            return Self::zero_quantiles();
        }

        // Denormalize target percentage (scaled from [0, 1] to PSI %)
        let p10_15 = (out[0] * 10.0).max(0.0);
        let p50_15 = (out[1] * 10.0).max(p10_15);
        let p90_15 = (out[2] * 10.0).max(p50_15);

        let p10_30 = (out[3] * 10.0).max(0.0);
        let p50_30 = (out[4] * 10.0).max(p10_30);
        let p90_30 = (out[5] * 10.0).max(p50_30);

        if ![p10_15, p50_15, p90_15, p10_30, p50_30, p90_30]
            .iter()
            .all(|v| v.is_finite())
        {
            return Self::zero_quantiles();
        }

        TcnQuantilePrediction {
            horizon_15s: QuantileHorizon {
                p10: p10_15,
                p50: p50_15,
                p90: p90_15,
            },
            horizon_30s: QuantileHorizon {
                p10: p10_30,
                p50: p50_30,
                p90: p90_30,
            },
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub fn predict_normalized(&self, norm_input: &[f64]) -> (f64, f64) {
        if norm_input.len() < self.layer1.in_features || self.validate().is_err() {
            return (0.0, 0.0);
        }
        let h1 = self.layer1.forward(norm_input);
        let h2 = self.layer2.forward(&h1);
        let h3 = self.layer3.forward(&h2);
        let out = self.output_layer.forward(&h3);
        let p15 = out.get(1).copied().filter(|v| v.is_finite()).unwrap_or(0.0);
        let p30 = out.get(4).copied().filter(|v| v.is_finite()).unwrap_or(0.0);
        (p15, p30)
    }

    #[inline]
    pub fn predict_normalized_quantiles(&self, norm_input: &[f64]) -> Vec<f64> {
        if norm_input.len() < self.layer1.in_features || self.validate().is_err() {
            return vec![0.0; NUM_QUANTILE_OUTPUTS];
        }
        let h1 = self.layer1.forward(norm_input);
        let h2 = self.layer2.forward(&h1);
        let h3 = self.layer3.forward(&h2);
        let out = self.output_layer.forward(&h3);
        if out.len() < NUM_QUANTILE_OUTPUTS
            || out[..NUM_QUANTILE_OUTPUTS].iter().any(|v| !v.is_finite())
        {
            vec![0.0; NUM_QUANTILE_OUTPUTS]
        } else {
            out
        }
    }

    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        let mut file = File::create(path)?;
        file.write_all(json.as_bytes())?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> std::io::Result<Self> {
        let mut file = File::open(path)?;
        let mut json = String::new();
        file.read_to_string(&mut json)?;
        let mut model: Self = serde_json::from_str(&json)?;
        model
            .validate()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        model.layer1.m_w = vec![vec![0.0; model.layer1.in_features]; model.layer1.out_features];
        model.layer1.v_w = vec![vec![0.0; model.layer1.in_features]; model.layer1.out_features];
        model.layer1.m_b = vec![0.0; model.layer1.out_features];
        model.layer1.v_b = vec![0.0; model.layer1.out_features];

        model.layer2.m_w = vec![vec![0.0; model.layer2.in_features]; model.layer2.out_features];
        model.layer2.v_w = vec![vec![0.0; model.layer2.in_features]; model.layer2.out_features];
        model.layer2.m_b = vec![0.0; model.layer2.out_features];
        model.layer2.v_b = vec![0.0; model.layer2.out_features];

        model.layer3.m_w = vec![vec![0.0; model.layer3.in_features]; model.layer3.out_features];
        model.layer3.v_w = vec![vec![0.0; model.layer3.in_features]; model.layer3.out_features];
        model.layer3.m_b = vec![0.0; model.layer3.out_features];
        model.layer3.v_b = vec![0.0; model.layer3.out_features];

        model.output_layer.m_w =
            vec![vec![0.0; model.output_layer.in_features]; model.output_layer.out_features];
        model.output_layer.v_w =
            vec![vec![0.0; model.output_layer.in_features]; model.output_layer.out_features];
        model.output_layer.m_b = vec![0.0; model.output_layer.out_features];
        model.output_layer.v_b = vec![0.0; model.output_layer.out_features];
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

    fn unique_test_json_path(tag: &str) -> PathBuf {
        let seq = TEST_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "cache_linux_tcn_{}_{}_{}.json",
            tag,
            std::process::id(),
            seq
        ))
    }

    #[test]
    fn test_tcn_forward_and_derivatives() {
        let model = MemoryTcnModel::new();
        let sample = vec![50.0; 18];
        let (p15, p30) = model.predict(&sample);
        assert!(p15 >= 0.0);
        assert!(p30 >= 0.0);

        let quantiles = model.predict_quantiles(&sample);
        assert!(quantiles.horizon_15s.p10 <= quantiles.horizon_15s.p50 + 1e-6);
        assert!(quantiles.horizon_15s.p50 <= quantiles.horizon_15s.p90 + 1e-6);
        assert!(quantiles.horizon_30s.p10 <= quantiles.horizon_30s.p50 + 1e-6);
        assert!(quantiles.horizon_30s.p50 <= quantiles.horizon_30s.p90 + 1e-6);

        let d_mish = Activation::Mish.derivative(1.0);
        assert!(d_mish > 0.0);
        let d_relu = Activation::ReLU.derivative(1.0);
        assert_eq!(d_relu, 1.0);
    }

    #[test]
    fn test_load_from_file_rejects_malformed_models() {
        let cases: [(&str, fn(&mut MemoryTcnModel)); 8] = [
            ("short_feature_mins", |m| {
                m.feature_mins.pop();
            }),
            ("bad_layer1_in", |m| {
                m.layer1.in_features = 17;
            }),
            ("chain_mismatch", |m| {
                m.layer2.in_features = 31;
            }),
            ("small_output", |m| {
                m.output_layer = DenseLayer::new(16, 4, Activation::Linear, 9);
            }),
            ("weights_len_mismatch", |m| {
                m.layer1.weights.pop();
            }),
            ("row_len_mismatch", |m| {
                m.layer1.weights[0].pop();
            }),
            ("biases_len_mismatch", |m| {
                m.layer2.biases.pop();
            }),
            ("inverted_bounds", |m| {
                m.feature_mins[0] = 10.0;
                m.feature_maxs[0] = 5.0;
            }),
        ];

        for (tag, mutator) in cases {
            let mut bad = MemoryTcnModel::new();
            mutator(&mut bad);
            let path = unique_test_json_path(tag);
            bad.save_to_file(&path).unwrap();
            let res = MemoryTcnModel::load_from_file(&path);
            let _ = fs::remove_file(&path);
            assert!(
                res.is_err(),
                "Expected load_from_file to reject malformed model case '{}'",
                tag
            );
            if let Err(err) = res {
                assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
            }
        }
    }

    #[test]
    fn test_load_from_file_accepts_valid_model_and_repo_json() {
        let model = MemoryTcnModel::new();
        let path = unique_test_json_path("valid_roundtrip");
        model.save_to_file(&path).unwrap();
        let loaded = MemoryTcnModel::load_from_file(&path).expect("Valid model should load");
        let _ = fs::remove_file(&path);
        assert!(loaded.validate().is_ok());

        let repo_json = Path::new("memory_tcn_model.json");
        if repo_json.exists() {
            let repo_model =
                MemoryTcnModel::load_from_file(repo_json).expect("Repo model JSON should validate");
            let q = repo_model.predict_quantiles(&[50.0; 18]);
            assert!(q.horizon_15s.p10.is_finite());
            assert!(q.horizon_15s.p50.is_finite());
            assert!(q.horizon_15s.p90.is_finite());
            assert!(q.horizon_15s.p10 <= q.horizon_15s.p50 + 1e-6);
            assert!(q.horizon_15s.p50 <= q.horizon_15s.p90 + 1e-6);
            assert!(q.horizon_30s.p10 <= q.horizon_30s.p50 + 1e-6);
            assert!(q.horizon_30s.p50 <= q.horizon_30s.p90 + 1e-6);
        }
    }

    #[test]
    fn test_malformed_in_memory_model_does_not_panic() {
        let mut model = MemoryTcnModel::new();
        model.layer1.weights.clear();
        model.feature_mins.pop();
        model.output_layer.out_features = 2;

        let mut features = vec![10.0; 18];
        features[0] = f64::NAN;
        let q = model.predict_quantiles(&features);
        assert!(q.horizon_15s.p10.is_finite());
        assert!(q.horizon_15s.p50.is_finite());
        assert!(q.horizon_15s.p90.is_finite());
        assert!(q.horizon_30s.p10.is_finite());

        let (p15, p30) = model.predict(&features);
        assert!(p15.is_finite() && p30.is_finite());

        let (np15, np30) = model.predict_normalized(&features);
        assert!(np15.is_finite() && np30.is_finite());

        let nq = model.predict_normalized_quantiles(&features);
        assert_eq!(nq.len(), NUM_QUANTILE_OUTPUTS);
        assert!(nq.iter().all(|v| v.is_finite()));

        // Also check NaN features against a valid model
        let valid = MemoryTcnModel::new();
        let q_nan = valid.predict_quantiles(&features);
        assert!(q_nan.horizon_15s.p50.is_finite());
        assert!(q_nan.horizon_30s.p90.is_finite());
    }

    #[test]
    fn test_predict_quantiles_overflow_returns_zero_quantiles() {
        let mut model = MemoryTcnModel::new();
        model.output_layer.biases[0] = f64::MAX / 2.0;
        let q = model.predict_quantiles(&[50.0; NUM_FEATURES]);
        assert_eq!(q.horizon_15s.p10, 0.0);
        assert_eq!(q.horizon_15s.p50, 0.0);
        assert_eq!(q.horizon_15s.p90, 0.0);
        assert_eq!(q.horizon_30s.p10, 0.0);
        assert_eq!(q.horizon_30s.p50, 0.0);
        assert_eq!(q.horizon_30s.p90, 0.0);
    }
}
