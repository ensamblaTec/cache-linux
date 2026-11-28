<div align="center">

# ⚡ Cache-Linux v2.0 Enterprise

### Universal High-Performance Memory & Page Cache Optimizer with Multi-Quantile TCN Neural Network & Digital Twin Simulator

[![Rust](https://img.shields.io/badge/Rust-2021_Edition-orange?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Multi-OS](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-brightgreen)](src/os/)
[![TCN Accuracy](https://img.shields.io/badge/TCN_Accuracy-98.38%25_Convergence-purple)](src/ai/)
[![Binary Size](https://img.shields.io/badge/Binary_Size-%3C3.5_MB-success)](Cargo.toml)
[![Tests](https://img.shields.io/badge/Tests-Verified_via_Cargo-success)](#)

[English](#english) | [Español](#español)

</div>

---

<a name="english"></a>
## 🚀 Overview (English)

**Cache-Linux** is an intelligent, zero-overhead proactive memory and page cache subsystem written in pure **Rust with 4-lane unrolled vector math (`SimdVectorMath`)**.

It eliminates memory thrashing, swap freezes, and micro-stutters under heavy workloads (such as parallel Rust compilations, Docker containers, multi-agent AI swarms, and massive IDE sessions).

Instead of waiting for the kernel to trigger emergency OOM killers or stall on slow swap I/O, `cache-linux` models memory dynamics in a **6D State-Space (Kalman + Shannon Entropy + SIMD)** and utilizes a **Deep Causal Temporal Convolutional Network (TCN)** to forecast memory pressure 15 to 30 seconds into the future across confidence intervals ($P_{10}, P_{50}, P_{90}$).

---

### 🏛️ Architecture

```mermaid
graph TD
    A["Raw Kernel Telemetry (/proc, macOS sysctl/vm_stat, Windows)"] --> B["HPC 6D State-Space Engine (Kalman + Vector Math + Shannon Entropy)"]
    B --> C["Deep Causal TCN Neural Head (P10 / P50 / P90 Pinball Loss)"]
    C --> D["Adaptive PID Feedback Controller (Kp / Ki / Kd)"]
    D --> E["Proactive Kernel Actuators (vfs_cache_pressure, swappiness, zswap)"]
    E --> F["Zero Memory Stalls and Protected Page Cache"]
```

---

### ✨ Key Features

1. **🧠 Multi-Quantile TCN Neural Network ($P_{10}, P_{50}, P_{90}$):**
   * Trained on real-world multi-hour system telemetry with **Pinball Quantile Loss** $\mathcal{L}_\tau(y, \hat{y})$.
   * Forecasts the median expected pressure ($P_{50}$) and the **90% statistical worst-case bound ($P_{90}$)**.
   * Reaches **98.38% convergence accuracy** with a validation MSE of `0.0164`.

2. **🧪 Digital Twin "What-If" Simulator (`cache-linux simulate`):**
   * Simulates synthetic memory surges (e.g., `stress 16384`, `rust-build`, `ai-swarm`) before execution.
   * Renders real-time second-by-second ASCII trajectories with Time-to-Eviction alerts ($T_{\text{evict}}$).

3. **🌐 Multi-Platform OS Abstraction (`src/os/`):**
   * Decoupled `OsMemoryEngine` and `OsActuatorEngine` traits.
   * **Linux:** Zero-copy `/proc` reader, PSI pressure, sysctl VM tuners (respecting `vm.dirty_bytes` / `vm.dirty_background_bytes` overrides).
   * **macOS (Darwin):** `sysctl` and `vm_stat` telemetry with dynamic page-size detection.
   * **Windows:** Baseline telemetry and actuation stub for cross-platform compilation.

4. **⚙️ Auto-ML & Hardware Auto-Tuning (`cache-linux tune-ai`, `cache-linux calibrate`):**
   * Measures physical hardware flush latency (`sync`) to auto-tune PID gains ($K_p, K_i, K_d$).
   * Bayesian hyperparameter search for neural learning rate, regularization, and hidden layers.

5. **🔄 Atomic Swap-to-RAM Reclaim Engine:**
   * Automatically evacuates cold Swap pages back to high-speed physical RAM once pressure subsides.
   * Guarded by strict **OOM-collapse barriers**, PSI ceilings, and anti-thrashing cooldown timers.

6. **📊 Embedded Real-Time Web Dashboard & REST API:**
   * Lightweight embedded HTTP server bound to `http://127.0.0.1:9190` by default (configurable via `--web-addr` / `--web-port` or `CACHE_LINUX_WEB_ADDR` / `CACHE_LINUX_WEB_PORT`, with optional Bearer auth via `CACHE_LINUX_WEB_TOKEN`).
   * Live gauges for memory velocity ($dx/dt$), acceleration ($d^2x/dt^2$), cache health, and TCN quantiles.

---

## 📦 Installation & Quick Start

### Option 1: Universal One-Liner Installer
```bash
curl -fsSL https://raw.githubusercontent.com/ensamblatec/cache-linux/master/install.sh | sh
```

### Option 2: Build from Source (Cargo)
```bash
git clone https://github.com/ensamblatec/cache-linux.git
cd cache-linux
cargo build --release
install -m 755 target/release/cache-linux ~/.local/bin/cache-linux
```

### Option 3: Systemd Background Service
```bash
# Install hardened system-level daemon with --auto-tune (recommended for kernel tuning):
sudo cache-linux service install

# Or install unprivileged user-level daemon in shadow (--dry-run) mode:
cache-linux service install

# Check real-time service status:
sudo cache-linux service status   # or: cache-linux service status

# Restart daemon:
sudo cache-linux service restart  # or: cache-linux service restart
```

---

## 💻 CLI Command Reference

```bash
# 1. Real-Time Terminal UI:
cache-linux

# 2. Digital Twin What-If Simulator:
cache-linux simulate stress 16384
cache-linux simulate rust-build 8192

# 3. Hardware Latency & PID Calibrator:
cache-linux calibrate

# 4. Bayesian Auto-ML Hyperparameter Tuning:
cache-linux tune-ai

# 5. Hot-Reload Operational Modes:
cache-linux mode SafeAutoTune    # Autonomous proactive control
cache-linux mode DryRun          # Shadow mode (monitoring only)
cache-linux mode ForceApply      # Aggressive immediate compaction

# 6. Proactive Atomic Swap Reclaim:
sudo cache-linux swap-reclaim

# 7. Pin Files/Directories into Page Cache:
cache-linux --pin /path/to/project --touch
cache-linux --evict /path/to/project
```

---

<a name="español"></a>
## 🇪🇸 Descripción en Español

**Cache-Linux** es un subsistema inteligente de gestión proactiva de memoria RAM, Page Cache y Swap desarrollado en **Rust con matemática vectorial desenrollada de 4 carriles (`SimdVectorMath`)**.

Resuelve los problemas de congelamiento y micro-stutters en Linux bajo compilaciones masivas en paralelo, entornos de desarrollo pesados y despliegue multi-agente de Inteligencia Artificial.

### 📐 Fundamentación Matemática

1. **Pérdida de Cuantiles Pinball Loss:**
   $$\mathcal{L}_\tau(y, \hat{y}) = \max\Big(\tau(y - \hat{y}),\, (\tau - 1)(y - \hat{y})\Big), \quad \tau \in \{0.10, 0.50, 0.90\}$$

2. **Espacio de Estados 6D y Tiempo a Evicción ($T_{\text{evict}}$):**
   $$T_{\text{evict}} = \frac{\text{PageCache}(t) - \text{PageCache}_{\text{min}}}{\max\left(\frac{d\,\text{Anon}}{dt}, 0.001\right)}$$

3. **Entropía de Shannon para Clasificación de Determinismo:**
   $$H(X) = -\sum_{i=1}^n P(x_i) \log_2 P(x_i)$$

---

## 📄 License

Dual-licensed under either:
* **MIT License** ([LICENSE-MIT](LICENSE-MIT))
* **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
