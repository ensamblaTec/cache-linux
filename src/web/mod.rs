use crate::actuator::swap::{SwapConfig, SwapReclaimEngine};
use crate::actuator::{KernelActuator, MicroAdjustmentRecord, TuningMode};
use crate::classifier::WorkloadClassification;
use crate::hpc::HpcEngineState;
use crate::preloader::CachePreloader;
use crate::simulation::SimulationReport;
use crate::storage::BucketStatus;
use crate::stress::{MemoryStressTester, StressConfig};
use crate::telemetry::SystemSnapshot;
use crate::validation::ValidationStats;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::thread;
use std::time::{Duration, Instant};

pub const DEFAULT_WEB_ADDR: &str = "127.0.0.1";
pub const DEFAULT_WEB_PORT: u16 = 9190;
pub const ENV_WEB_ADDR: &str = "CACHE_LINUX_WEB_ADDR";
pub const ENV_WEB_PORT: &str = "CACHE_LINUX_WEB_PORT";
pub const ENV_WEB_TOKEN: &str = "CACHE_LINUX_WEB_TOKEN";

const MAX_CONCURRENT_CONNECTIONS: usize = 32;
const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024;
const SOCKET_IO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_WEB_STRESS_MB: usize = 8192;
const MAX_WEB_STRESS_SECS: u64 = 60;

pub fn parse_bind_ip(raw: &str) -> Result<IpAddr, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("La dirección web no puede estar vacía".to_string());
    }
    if trimmed.eq_ignore_ascii_case("localhost") {
        return Ok(IpAddr::V4(Ipv4Addr::LOCALHOST));
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    unbracketed
        .parse::<IpAddr>()
        .map_err(|e| format!("Dirección IP inválida '{}': {}", raw, e))
}

pub fn client_connect_ip(bind_ip: IpAddr) -> IpAddr {
    match bind_ip {
        IpAddr::V4(v4) if v4.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(v6) if v6.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        other => other,
    }
}

pub fn resolve_web_endpoint_with(
    cli_addr: Option<&str>,
    cli_port: Option<u16>,
    env_addr: Option<&str>,
    env_port: Option<&str>,
) -> Result<(IpAddr, u16), String> {
    let raw_addr = cli_addr
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| env_addr.map(str::trim).filter(|s| !s.is_empty()))
        .unwrap_or(DEFAULT_WEB_ADDR);
    let ip = parse_bind_ip(raw_addr)?;

    let port = match cli_port {
        Some(p) => p,
        None => match env_port.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw_p) => raw_p
                .parse::<u16>()
                .map_err(|e| format!("Valor inválido para {}='{}': {}", ENV_WEB_PORT, raw_p, e))?,
            None => DEFAULT_WEB_PORT,
        },
    };
    Ok((ip, port))
}

pub fn resolve_web_endpoint(
    cli_addr: Option<&str>,
    cli_port: Option<u16>,
) -> Result<(IpAddr, u16), String> {
    let env_addr = std::env::var(ENV_WEB_ADDR).ok();
    let env_port = std::env::var(ENV_WEB_PORT).ok();
    resolve_web_endpoint_with(cli_addr, cli_port, env_addr.as_deref(), env_port.as_deref())
}

pub fn resolve_web_endpoint_from_env() -> (IpAddr, u16) {
    resolve_web_endpoint(None, None).unwrap_or((IpAddr::V4(Ipv4Addr::LOCALHOST), DEFAULT_WEB_PORT))
}

fn lock_read<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn lock_write<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct WebHistoryPoint {
    pub timestamp_sec: u64,
    pub used_ram_pct: f64,
    pub page_cache_mb: f64,
    pub anon_mb: f64,
    pub dirty_mb: f64,
    pub psi_some: f64,
    pub psi_filtered: f64,
    pub majfaults_per_sec: f64,
    pub cache_health_score: f64,
    pub anon_velocity_mb_s: f64,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct WebRecentPrediction {
    pub action: String,
    pub was_correct: bool,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct GpuInfo {
    pub name: String,
    pub vram_total_mb: u64,
    pub vram_used_mb: u64,
    pub cuda_version: String,
    pub is_available: bool,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct AppWebState {
    pub iteration: usize,
    pub dry_run: bool,
    pub tuning_mode: String,
    pub self_ram_mb: f64,
    pub mem_total_gb: f64,
    pub mem_used_gb: f64,
    pub mem_available_gb: f64,
    pub page_cache_gb: f64,
    pub anon_gb: f64,
    pub slab_gb: f64,
    pub dirty_mb: f64,
    pub dirty_rate_mb_s: f64,
    pub swap_total_gb: f64,
    pub swap_used_gb: f64,
    pub psi_some_avg10: f64,
    pub psi_some_avg60: f64,
    pub psi_some_avg300: f64,
    pub psi_full_avg10: f64,
    pub psi_io_some_avg10: f64,
    pub psi_cpu_some_avg10: f64,
    pub compact_stall_rate: f64,
    pub pgfault_rate: f64,
    pub pgmajfault_rate: f64,
    pub pswpin_rate: f64,
    pub pswpout_rate: f64,
    pub sysctl_swappiness: u32,
    pub sysctl_vfs_cache_pressure: u32,
    pub sysctl_dirty_ratio: u32,
    pub sysctl_dirty_bg_ratio: u32,
    #[serde(default)]
    pub sysctl_dirty_bytes: u64,
    #[serde(default)]
    pub sysctl_dirty_bg_bytes: u64,
    pub workload_type: String,
    pub workload_severity: u8,
    pub workload_reason: String,
    pub cache_health_score: f64,
    pub proposed_actions: Vec<WebAction>,
    pub validation_stats: ValidationStats,
    pub recent_verifications: Vec<WebRecentPrediction>,
    pub bucket: Option<WebBucketState>,
    // HPC Mathematical States
    pub hpc_psi_filtered: f64,
    pub hpc_dirty_rate_filtered: f64,
    pub hpc_anon_velocity_mb_s: f64,
    pub hpc_anon_accel_mb_s2: f64,
    pub hpc_pid_psi_signal: f64,
    pub hpc_pid_dirty_signal: f64,
    pub hpc_surge_risk: f64,
    pub simd_stability_score: f64,
    pub hpc_time_to_eviction_sec: f64,
    pub hpc_eviction_risk_score: f64,
    pub hpc_shannon_entropy: f64,
    pub hpc_entropy_pattern: String,
    // Safe Auto-Tune & Rollback States
    pub recent_micro_adjustments: Vec<MicroAdjustmentRecord>,
    pub rollback_count: usize,
    // AI & GPU Readiness
    pub gpu: GpuInfo,
    pub gpu_temperature_c: f64,
    pub gpu_utilization_pct: f64,
    pub ai_dataset_samples: usize,
    pub ai_predicted_psi_15s: Option<f64>,
    pub ai_predicted_psi_30s: Option<f64>,
    pub ai_predicted_psi_15s_p10: Option<f64>,
    pub ai_predicted_psi_15s_p90: Option<f64>,
    pub ai_predicted_psi_30s_p10: Option<f64>,
    pub ai_predicted_psi_30s_p90: Option<f64>,
    pub history: VecDeque<WebHistoryPoint>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct WebAction {
    pub name: String,
    pub rationale: String,
    pub expected_benefit: String,
    pub predicted_psi_delta_percent: f64,
    pub predicted_cache_saved_mb: f64,
    pub confidence_pct: f64,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct WebBucketState {
    pub bucket_id: usize,
    pub used_mb: f64,
    pub capacity_mb: f64,
    pub threshold_mb: f64,
    pub used_pct: f64,
    pub fill_rate_kb_s: f64,
    pub eta_to_rotation_sec: Option<f64>,
    pub total_compressed_mb: f64,
    pub max_compressed_mb: f64,
    pub total_rotations: usize,
    pub last_rotation_savings_pct: Option<f64>,
}

#[derive(Debug, Deserialize)]
pub struct PinRequest {
    pub path: String,
    pub touch: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct StressRequest {
    pub memory_mb: usize,
    pub duration_secs: u64,
}

#[derive(Clone)]
struct WebRuntimeContext {
    state: Arc<RwLock<AppWebState>>,
    tuning_mode: Arc<RwLock<TuningMode>>,
    swap_config: Arc<RwLock<SwapConfig>>,
    auth_token: Option<String>,
    stress_active: Arc<AtomicBool>,
    last_swap_reclaim: Arc<Mutex<Option<Instant>>>,
    bound_port: u16,
    has_privilege: fn() -> bool,
}

struct ConnectionGuard(Arc<AtomicUsize>);

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct StressActiveGuard(Arc<AtomicBool>);

impl Drop for StressActiveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

pub struct WebServer {
    state: Arc<RwLock<AppWebState>>,
    tuning_mode: Arc<RwLock<TuningMode>>,
    swap_config: Arc<RwLock<SwapConfig>>,
    auth_token: Option<String>,
    stress_active: Arc<AtomicBool>,
    last_swap_reclaim: Arc<Mutex<Option<Instant>>>,
}

impl WebServer {
    pub fn new(
        initial_mode: TuningMode,
    ) -> (
        Self,
        Arc<RwLock<AppWebState>>,
        Arc<RwLock<TuningMode>>,
        Arc<RwLock<SwapConfig>>,
    ) {
        let initial_state = AppWebState {
            tuning_mode: format!("{:?}", initial_mode),
            dry_run: initial_mode == TuningMode::DryRun,
            gpu: GpuInfo::default(),
            ..Default::default()
        };
        let state = Arc::new(RwLock::new(initial_state));
        let tuning_mode = Arc::new(RwLock::new(initial_mode));
        let swap_config = Arc::new(RwLock::new(SwapConfig::default()));
        let auth_token = std::env::var(ENV_WEB_TOKEN)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        (
            Self {
                state: state.clone(),
                tuning_mode: tuning_mode.clone(),
                swap_config: swap_config.clone(),
                auth_token,
                stress_active: Arc::new(AtomicBool::new(false)),
                last_swap_reclaim: Arc::new(Mutex::new(None)),
            },
            state,
            tuning_mode,
            swap_config,
        )
    }

    pub fn start(&self, bind_addr: &str, port: u16) {
        if port == 0 {
            return;
        }
        let ip = match parse_bind_ip(bind_addr) {
            Ok(ip) => ip,
            Err(e) => {
                eprintln!("\x1B[1;31m[AVISO WEB]\x1B[0m {}", e);
                return;
            }
        };

        let sock_addr = SocketAddr::new(ip, port);
        let ctx_template = WebRuntimeContext {
            state: self.state.clone(),
            tuning_mode: self.tuning_mode.clone(),
            swap_config: self.swap_config.clone(),
            auth_token: self.auth_token.clone(),
            stress_active: self.stress_active.clone(),
            last_swap_reclaim: self.last_swap_reclaim.clone(),
            bound_port: port,
            has_privilege: KernelActuator::has_kernel_tuning_privilege,
        };

        thread::spawn(move || {
            let listener = match TcpListener::bind(sock_addr) {
                Ok(l) => {
                    let display_addr = SocketAddr::new(client_connect_ip(ip), port);
                    println!(
                        "\x1B[1;32m[WEB DASHBOARD PRO]\x1B[0m Centro de control activo en \x1B[1;36mhttp://{}\x1B[0m",
                        display_addr
                    );
                    l
                }
                Err(e) => {
                    eprintln!(
                        "\x1B[1;31m[AVISO WEB]\x1B[0m No se pudo enlazar el servidor web en {}: {}",
                        sock_addr, e
                    );
                    return;
                }
            };

            let active_conns = Arc::new(AtomicUsize::new(0));

            for stream_res in listener.incoming() {
                let mut stream = match stream_res {
                    Ok(s) => s,
                    Err(_) => continue,
                };

                let prev = active_conns.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT_CONNECTIONS {
                    active_conns.fetch_sub(1, Ordering::AcqRel);
                    let _ = stream.set_read_timeout(Some(SOCKET_IO_TIMEOUT));
                    let _ = stream.set_write_timeout(Some(SOCKET_IO_TIMEOUT));
                    send_json_status(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        r#"{"success":false,"error":"Límite de conexiones concurrentes alcanzado"}"#,
                        None,
                        None,
                        port,
                    );
                    continue;
                }

                let ctx = ctx_template.clone();
                let guard = ConnectionGuard(active_conns.clone());
                thread::spawn(move || {
                    let _guard = guard;
                    let _ = stream.set_read_timeout(Some(SOCKET_IO_TIMEOUT));
                    let _ = stream.set_write_timeout(Some(SOCKET_IO_TIMEOUT));
                    handle_http_client(stream, ctx);
                });
            }
        });
    }

    pub fn update_state(
        state: &Arc<RwLock<AppWebState>>,
        snap: &SystemSnapshot,
        workload: &WorkloadClassification,
        simulation: &SimulationReport,
        stats: &ValidationStats,
        recent_verifications: &[crate::validation::PredictionRecord],
        bucket_status: Option<&BucketStatus>,
        hpc: Option<&HpcEngineState>,
        ai_predictions: Option<&crate::ai::tcn::TcnQuantilePrediction>,
        recent_adjustments: &[MicroAdjustmentRecord],
        rollback_count: usize,
        tuning_mode: TuningMode,
        iteration: usize,
    ) {
        let mut st = lock_write(state);
        st.iteration = iteration;
        st.ai_dataset_samples = iteration;
        st.ai_predicted_psi_15s = ai_predictions.map(|p| p.horizon_15s.p50);
        st.ai_predicted_psi_15s_p10 = ai_predictions.map(|p| p.horizon_15s.p10);
        st.ai_predicted_psi_15s_p90 = ai_predictions.map(|p| p.horizon_15s.p90);
        st.ai_predicted_psi_30s = ai_predictions.map(|p| p.horizon_30s.p50);
        st.ai_predicted_psi_30s_p10 = ai_predictions.map(|p| p.horizon_30s.p10);
        st.ai_predicted_psi_30s_p90 = ai_predictions.map(|p| p.horizon_30s.p90);
        st.dry_run = tuning_mode == TuningMode::DryRun;
        st.tuning_mode = format!("{:?}", tuning_mode);
        st.self_ram_mb = snap.self_footprint.resident_size_kb as f64 / 1024.0;
        st.mem_total_gb = snap.memory.mem_total_kb as f64 / 1024.0 / 1024.0;
        st.mem_used_gb = snap.memory.used_kb() as f64 / 1024.0 / 1024.0;
        st.mem_available_gb = snap.memory.mem_available_kb as f64 / 1024.0 / 1024.0;
        st.page_cache_gb = snap.memory.page_cache_kb() as f64 / 1024.0 / 1024.0;
        st.anon_gb = snap.memory.anon_pages_kb as f64 / 1024.0 / 1024.0;
        st.slab_gb = snap.memory.slab_kb as f64 / 1024.0 / 1024.0;
        st.dirty_mb = snap.memory.dirty_kb as f64 / 1024.0;
        st.dirty_rate_mb_s = snap.delta.dirty_delta_kb_s / 1024.0;
        st.swap_total_gb = snap.memory.swap_total_kb as f64 / 1024.0 / 1024.0;
        st.swap_used_gb = snap.memory.swap_used_kb() as f64 / 1024.0 / 1024.0;

        st.psi_some_avg10 = snap.psi.some.avg10;
        st.psi_some_avg60 = snap.psi.some.avg60;
        st.psi_some_avg300 = snap.psi.some.avg300;
        st.psi_full_avg10 = snap.psi.full.avg10;
        st.psi_io_some_avg10 = snap.psi_io.some.avg10;
        st.psi_cpu_some_avg10 = snap.psi_cpu.some.avg10;
        st.compact_stall_rate = snap.delta.compact_stall_rate;
        st.pgfault_rate = snap.delta.pgfault_rate;
        st.pgmajfault_rate = snap.delta.pgmajfault_rate;
        st.pswpin_rate = snap.delta.pswpin_rate;
        st.pswpout_rate = snap.delta.pswpout_rate;

        if let Some(g) = &snap.gpu {
            st.gpu.is_available = true;
            st.gpu.name = "NVIDIA GPU (NVML)".to_string();
            st.gpu.vram_used_mb = g.vram_used_mb as u64;
            st.gpu.vram_total_mb = g.vram_total_mb as u64;
            st.gpu.cuda_version.clear();
            st.gpu_utilization_pct = g.gpu_utilization_pct;
            st.gpu_temperature_c = g.temperature_c;
        } else {
            st.gpu = GpuInfo::default();
            st.gpu_utilization_pct = 0.0;
            st.gpu_temperature_c = 0.0;
        }

        st.sysctl_swappiness = snap.sysctl.swappiness;
        st.sysctl_vfs_cache_pressure = snap.sysctl.vfs_cache_pressure;
        st.sysctl_dirty_ratio = snap.sysctl.dirty_ratio;
        st.sysctl_dirty_bg_ratio = snap.sysctl.dirty_background_ratio;
        st.sysctl_dirty_bytes = snap.sysctl.dirty_bytes;
        st.sysctl_dirty_bg_bytes = snap.sysctl.dirty_background_bytes;

        st.workload_type = format!("{:?}", workload.primary_type);
        st.workload_severity = workload.severity;
        st.workload_reason = workload.reason.clone();
        st.cache_health_score = workload.cache_health_score;

        st.proposed_actions = simulation
            .proposed_actions
            .iter()
            .map(|a| WebAction {
                name: a.name.clone(),
                rationale: a.rationale.clone(),
                expected_benefit: a.expected_benefit.clone(),
                predicted_psi_delta_percent: a.predicted_psi_delta_percent,
                predicted_cache_saved_mb: a.predicted_cache_saved_mb,
                confidence_pct: a.confidence_score * 100.0,
            })
            .collect();

        st.validation_stats = stats.clone();
        st.recent_verifications = recent_verifications
            .iter()
            .map(|v| WebRecentPrediction {
                action: v.action_simulated.clone(),
                was_correct: v.was_correct,
                notes: v.verification_notes.clone(),
            })
            .collect();

        st.bucket = bucket_status.map(|b| WebBucketState {
            bucket_id: b.bucket_id,
            used_mb: b.used_bytes as f64 / 1024.0 / 1024.0,
            capacity_mb: b.capacity_bytes as f64 / 1024.0 / 1024.0,
            threshold_mb: (b.capacity_bytes as f64 * (b.threshold_pct / 100.0)) / 1024.0 / 1024.0,
            used_pct: b.used_pct,
            fill_rate_kb_s: b.fill_rate_kb_s,
            eta_to_rotation_sec: b.eta_to_rotation_sec,
            total_compressed_mb: b.total_compressed_bytes_on_disk as f64 / 1024.0 / 1024.0,
            max_compressed_mb: b.max_compressed_total_bytes as f64 / 1024.0 / 1024.0,
            total_rotations: b.total_rotations,
            last_rotation_savings_pct: b.last_rotation.as_ref().map(|r| r.compression_ratio_pct),
        });

        // HPC math state
        if let Some(h) = hpc {
            st.hpc_psi_filtered = h.psi_some_filtered;
            st.hpc_dirty_rate_filtered = h.dirty_rate_filtered_mb_s;
            st.hpc_anon_velocity_mb_s = h.anon_allocation_velocity_mb_s;
            st.hpc_anon_accel_mb_s2 = h.anon_allocation_acceleration_mb_s2;
            st.hpc_pid_psi_signal = h.pid_psi_control_signal;
            st.hpc_pid_dirty_signal = h.pid_dirty_control_signal;
            st.hpc_surge_risk = h.mathematical_workload_surge_risk;
            st.simd_stability_score = h.simd_vector_stability_score;
            st.hpc_time_to_eviction_sec = h.time_to_eviction_sec;
            st.hpc_eviction_risk_score = h.eviction_risk_score;
            st.hpc_shannon_entropy = h.shannon_entropy;
            st.hpc_entropy_pattern = format!("{:?}", h.entropy_pattern);
        }

        // Safe auto-tuning state
        st.recent_micro_adjustments = recent_adjustments.to_vec();
        st.rollback_count = rollback_count;

        // Append to time-series history
        let now_sec = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let pt = WebHistoryPoint {
            timestamp_sec: now_sec,
            used_ram_pct: snap.memory.used_percent(),
            page_cache_mb: snap.memory.page_cache_kb() as f64 / 1024.0,
            anon_mb: snap.memory.anon_pages_kb as f64 / 1024.0,
            dirty_mb: snap.memory.dirty_kb as f64 / 1024.0,
            psi_some: snap.psi.some.avg10,
            psi_filtered: hpc
                .map(|h| h.psi_some_filtered)
                .unwrap_or(snap.psi.some.avg10),
            majfaults_per_sec: snap.delta.pgmajfault_rate,
            cache_health_score: workload.cache_health_score,
            anon_velocity_mb_s: hpc.map(|h| h.anon_allocation_velocity_mb_s).unwrap_or(0.0),
        };

        st.history.push_back(pt);
        if st.history.len() > 60 {
            st.history.pop_front();
        }
    }
}

#[derive(Debug)]
struct HttpRequest {
    method: String,
    path: String,
    host: Option<String>,
    origin: Option<String>,
    sec_fetch_site: Option<String>,
    authorization: Option<String>,
    body: String,
}

#[derive(Debug, PartialEq, Eq)]
enum HttpParseError {
    Empty,
    BadRequest(String),
    PayloadTooLarge(String),
    Io(String),
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn read_http_request<R: Read>(reader: &mut R) -> Result<HttpRequest, HttpParseError> {
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 2048];
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            if pos > MAX_HTTP_HEADER_BYTES {
                return Err(HttpParseError::PayloadTooLarge(
                    "Cabeceras HTTP demasiado grandes".into(),
                ));
            }
            break pos;
        }
        if buf.len() > MAX_HTTP_HEADER_BYTES {
            return Err(HttpParseError::PayloadTooLarge(
                "Cabeceras HTTP demasiado grandes".into(),
            ));
        }
        match reader.read(&mut chunk) {
            Ok(0) if buf.is_empty() => return Err(HttpParseError::Empty),
            Ok(0) => {
                return Err(HttpParseError::BadRequest(
                    "Cabeceras HTTP incompletas".into(),
                ))
            }
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(HttpParseError::Io(e.to_string())),
        }
    };

    let header_bytes = &buf[..header_end];
    let header_str = std::str::from_utf8(header_bytes)
        .map_err(|_| HttpParseError::BadRequest("Cabeceras HTTP no UTF-8".into()))?;
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    if request_line.contains('\r') || request_line.contains('\n') {
        return Err(HttpParseError::BadRequest(
            "Línea de petición HTTP inválida".into(),
        ));
    }
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpParseError::BadRequest("Método HTTP ausente".into()))?
        .to_uppercase();
    let raw_target = parts
        .next()
        .ok_or_else(|| HttpParseError::BadRequest("Ruta HTTP ausente".into()))?;
    let _version = parts
        .next()
        .ok_or_else(|| HttpParseError::BadRequest("Versión HTTP ausente".into()))?;
    let path = raw_target.split('?').next().unwrap_or("/").to_string();

    let mut host = None;
    let mut origin = None;
    let mut sec_fetch_site = None;
    let mut authorization = None;
    let mut content_length_opt: Option<usize> = None;

    for line in lines {
        if line.contains('\r') || line.contains('\n') {
            return Err(HttpParseError::BadRequest(
                "Cabecera HTTP con salto de línea inválido".into(),
            ));
        }
        if let Some((name, val)) = line.split_once(':') {
            let key = name.trim().to_ascii_lowercase();
            let v = val.trim().to_string();
            match key.as_str() {
                "host" => host = Some(v),
                "origin" => origin = Some(v),
                "sec-fetch-site" => sec_fetch_site = Some(v),
                "authorization" => authorization = Some(v),
                "transfer-encoding" if v.to_ascii_lowercase().contains("chunked") => {
                    return Err(HttpParseError::BadRequest(
                        "Transfer-Encoding chunked no soportado".into(),
                    ));
                }
                "content-length" => {
                    let parsed = v.parse::<usize>().map_err(|_| {
                        HttpParseError::BadRequest("Content-Length inválido".into())
                    })?;
                    if parsed > MAX_HTTP_BODY_BYTES {
                        return Err(HttpParseError::PayloadTooLarge(format!(
                            "Cuerpo excede máximo de {} bytes",
                            MAX_HTTP_BODY_BYTES
                        )));
                    }
                    if let Some(prev) = content_length_opt {
                        if prev != parsed {
                            return Err(HttpParseError::BadRequest(
                                "Cabeceras Content-Length conflictivas".into(),
                            ));
                        }
                    }
                    content_length_opt = Some(parsed);
                }
                _ => {}
            }
        }
    }

    let content_length = content_length_opt.unwrap_or(0);
    let mut body_bytes = buf[(header_end + 4)..].to_vec();
    while body_bytes.len() < content_length {
        let remaining = content_length - body_bytes.len();
        let to_read = remaining.min(chunk.len());
        match reader.read(&mut chunk[..to_read]) {
            Ok(0) => return Err(HttpParseError::BadRequest("Cuerpo HTTP truncado".into())),
            Ok(n) => body_bytes.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(HttpParseError::Io(e.to_string())),
        }
    }
    body_bytes.truncate(content_length);
    let body = String::from_utf8(body_bytes)
        .map_err(|_| HttpParseError::BadRequest("Cuerpo HTTP no es UTF-8 válido".into()))?;

    Ok(HttpRequest {
        method,
        path,
        host,
        origin,
        sec_fetch_site,
        authorization,
        body,
    })
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn is_allowed_origin(origin: &str, host_header: Option<&str>, bound_port: u16) -> bool {
    let authority = if let Some(rest) = origin.strip_prefix("http://") {
        rest
    } else if let Some(rest) = origin.strip_prefix("https://") {
        rest
    } else {
        return false;
    };
    if authority.is_empty() || authority.contains(['/', '?', '#', '@']) {
        return false;
    }
    if let Some(host) = host_header {
        if authority.eq_ignore_ascii_case(host.trim()) {
            return true;
        }
    }

    let (hostname, port_opt) = if let Some(after_open) = authority.strip_prefix('[') {
        match after_open.split_once(']') {
            Some((h, "")) => (h, None),
            Some((h, rest)) => match rest.strip_prefix(':') {
                Some(p) => (h, Some(p)),
                None => return false,
            },
            None => return false,
        }
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        (h, Some(p))
    } else {
        (authority, None)
    };

    let is_loopback_name =
        hostname.eq_ignore_ascii_case("localhost") || hostname == "127.0.0.1" || hostname == "::1";
    let origin_port = match port_opt {
        Some(p) => match p.parse::<u16>() {
            Ok(n) => n,
            Err(_) => return false,
        },
        None => {
            if origin.starts_with("https://") {
                443
            } else {
                80
            }
        }
    };
    is_loopback_name && origin_port == bound_port
}

fn check_mutation_security(
    req: &HttpRequest,
    ctx: &WebRuntimeContext,
) -> Result<(), (u16, &'static str, String)> {
    if let Some(sfs) = req.sec_fetch_site.as_deref() {
        if sfs.eq_ignore_ascii_case("cross-site") {
            return Err((403, "Forbidden", "Solicitud cross-site bloqueada".into()));
        }
    }
    if let Some(origin) = req.origin.as_deref() {
        if !is_allowed_origin(origin, req.host.as_deref(), ctx.bound_port) {
            return Err((403, "Forbidden", "Origin no permitido".into()));
        }
    }
    if let Some(expected_token) = ctx.auth_token.as_deref() {
        let provided = req
            .authorization
            .as_deref()
            .and_then(|v| {
                v.strip_prefix("Bearer ")
                    .or_else(|| v.strip_prefix("bearer "))
            })
            .unwrap_or("");
        if !constant_time_eq(provided.as_bytes(), expected_token.as_bytes()) {
            return Err((
                401,
                "Unauthorized",
                "Token Bearer inválido o ausente".into(),
            ));
        }
    }
    Ok(())
}

fn validate_preloader_path(raw: &str) -> Result<PathBuf, (u16, &'static str, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err((
            400,
            "Bad Request",
            "La ruta no puede estar vacía ni contener bytes NUL".into(),
        ));
    }

    let path = Path::new(trimmed);
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return Err((404, "Not Found", format!("La ruta no existe: {}", trimmed)));
        }
        Err(e) => {
            return Err((
                400,
                "Bad Request",
                format!("No se pudo inspeccionar '{}': {}", trimmed, e),
            ));
        }
    };

    if meta.file_type().is_symlink() {
        return Err((
            403,
            "Forbidden",
            format!("No se permiten enlaces simbólicos directos: {}", trimmed),
        ));
    }

    let canonical = std::fs::canonicalize(path).map_err(|e| {
        (
            400,
            "Bad Request",
            format!("No se pudo resolver la ruta '{}': {}", trimmed, e),
        )
    })?;

    for forbidden in ["/proc", "/sys", "/dev"] {
        if canonical.starts_with(forbidden) || path.starts_with(forbidden) {
            return Err((
                403,
                "Forbidden",
                format!(
                    "Ruta restringida del sistema no permitida en preloader: {}",
                    canonical.display()
                ),
            ));
        }
    }

    Ok(canonical)
}

fn parse_bool_str(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "on" | "yes" | "si" => Some(true),
        "false" | "0" | "off" | "no" => Some(false),
        _ => None,
    }
}

fn parse_tuning_mode_str(v: &str) -> Option<TuningMode> {
    match v.trim().to_ascii_lowercase().as_str() {
        "safeautotune" | "auto-tune" | "autotune" | "auto_tune" => Some(TuningMode::SafeAutoTune),
        "forceapply" | "apply" | "force" => Some(TuningMode::ForceApply),
        "dryrun" | "dry-run" | "dry_run" | "shadow" => Some(TuningMode::DryRun),
        _ => None,
    }
}

fn handle_http_client(mut stream: TcpStream, ctx: WebRuntimeContext) {
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(HttpParseError::Empty) => return,
        Err(HttpParseError::PayloadTooLarge(msg)) => {
            let err_json = serde_json::json!({ "success": false, "error": msg }).to_string();
            send_json_status(
                &mut stream,
                413,
                "Payload Too Large",
                &err_json,
                None,
                None,
                ctx.bound_port,
            );
            return;
        }
        Err(HttpParseError::BadRequest(msg)) => {
            let err_json = serde_json::json!({ "success": false, "error": msg }).to_string();
            send_json_status(
                &mut stream,
                400,
                "Bad Request",
                &err_json,
                None,
                None,
                ctx.bound_port,
            );
            return;
        }
        Err(HttpParseError::Io(_)) => return,
    };

    let req_origin = req.origin.as_deref();
    let req_host = req.host.as_deref();

    if req.method == "OPTIONS" {
        if let Some(orig) = req_origin {
            if !is_allowed_origin(orig, req_host, ctx.bound_port) {
                let err = serde_json::json!({ "success": false, "error": "Origin no permitido" })
                    .to_string();
                send_json_status(
                    &mut stream,
                    403,
                    "Forbidden",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
        }
        send_options_no_content(&mut stream, req_origin, req_host, ctx.bound_port);
        return;
    }

    match req.path.as_str() {
        "/" | "/index.html" => {
            if req.method != "GET" {
                let err = serde_json::json!({ "success": false, "error": "Método no permitido" })
                    .to_string();
                send_json_status(
                    &mut stream,
                    405,
                    "Method Not Allowed",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
            send_html_response(
                &mut stream,
                DASHBOARD_HTML,
                req_origin,
                req_host,
                ctx.bound_port,
            );
        }

        "/api/status" => {
            if req.method != "GET" {
                let err = serde_json::json!({ "success": false, "error": "Método no permitido" })
                    .to_string();
                send_json_status(
                    &mut stream,
                    405,
                    "Method Not Allowed",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
            let json_body = {
                let st = lock_read(&ctx.state);
                serde_json::to_string(&*st).unwrap_or_else(|_| "{}".to_string())
            };
            send_json_status(
                &mut stream,
                200,
                "OK",
                &json_body,
                req_origin,
                req_host,
                ctx.bound_port,
            );
        }

        "/api/config" | "/api/mode" => {
            if req.method == "GET" && req.path == "/api/config" {
                let current_mode = *lock_read(&ctx.tuning_mode);
                let current_swap_cfg = *lock_read(&ctx.swap_config);
                let (iteration, self_ram_mb, page_cache_gb) = {
                    let st = lock_read(&ctx.state);
                    (st.iteration, st.self_ram_mb, st.page_cache_gb)
                };
                let json = serde_json::json!({
                    "success": true,
                    "tuning_mode": format!("{:?}", current_mode),
                    "auto_tune": current_mode == TuningMode::SafeAutoTune,
                    "dry_run": current_mode == TuningMode::DryRun,
                    "force_apply": current_mode == TuningMode::ForceApply,
                    "swap_config": current_swap_cfg,
                    "iteration": iteration,
                    "self_ram_mb": self_ram_mb,
                    "page_cache_gb": page_cache_gb
                });
                send_json_status(
                    &mut stream,
                    200,
                    "OK",
                    &json.to_string(),
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }

            if req.method != "POST" {
                let err = serde_json::json!({ "success": false, "error": "Método no permitido" })
                    .to_string();
                send_json_status(
                    &mut stream,
                    405,
                    "Method Not Allowed",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }

            if let Err((code, reason, msg)) = check_mutation_security(&req, &ctx) {
                let err = serde_json::json!({ "success": false, "error": msg }).to_string();
                send_json_status(
                    &mut stream,
                    code,
                    reason,
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }

            let val = match serde_json::from_str::<serde_json::Value>(&req.body) {
                Ok(v) => v,
                Err(_) => {
                    let err = serde_json::json!({ "success": false, "error": "JSON inválido" })
                        .to_string();
                    send_json_status(
                        &mut stream,
                        400,
                        "Bad Request",
                        &err,
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                    return;
                }
            };

            let mut new_mode: Option<TuningMode> = None;
            let mut candidate_swap_cfg: Option<SwapConfig> = None;
            let mut msg = String::new();

            if let Some(m) = val.get("mode").and_then(|v| v.as_str()) {
                match parse_tuning_mode_str(m) {
                    Some(parsed_mode) => {
                        new_mode = Some(parsed_mode);
                        msg = match parsed_mode {
                            TuningMode::SafeAutoTune => {
                                "Modo cambiado a SafeAutoTune (Auto-Ajuste Supervisado)".to_string()
                            }
                            TuningMode::ForceApply => {
                                "Modo cambiado a ForceApply (Aplicación Directa)".to_string()
                            }
                            TuningMode::DryRun => {
                                "Modo cambiado a DryRun (Modo Sombra / Simulación)".to_string()
                            }
                        };
                    }
                    None => {
                        let err = serde_json::json!({
                            "success": false,
                            "error": format!(
                                "Modo '{}' inválido. Usa SafeAutoTune, DryRun o ForceApply",
                                m
                            )
                        })
                        .to_string();
                        send_json_status(
                            &mut stream,
                            400,
                            "Bad Request",
                            &err,
                            req_origin,
                            req_host,
                            ctx.bound_port,
                        );
                        return;
                    }
                }
            } else if let Some(at) = val
                .get("auto_tune")
                .or_else(|| val.get("auto-tune"))
                .and_then(|v| v.as_bool())
            {
                if at {
                    new_mode = Some(TuningMode::SafeAutoTune);
                    msg = "Auto-Tune activado (SafeAutoTune)".to_string();
                } else {
                    new_mode = Some(TuningMode::DryRun);
                    msg = "Auto-Tune desactivado (DryRun)".to_string();
                }
            } else if let (Some(k), Some(v)) = (
                val.get("key").and_then(|x| x.as_str()),
                val.get("value").and_then(|x| x.as_str()),
            ) {
                let k_lower = k.trim().to_ascii_lowercase();
                if k_lower == "auto_tune" || k_lower == "auto-tune" || k_lower == "autotune" {
                    match parse_bool_str(v) {
                        Some(true) => {
                            new_mode = Some(TuningMode::SafeAutoTune);
                            msg = "Auto-Tune activado (SafeAutoTune)".to_string();
                        }
                        Some(false) => {
                            new_mode = Some(TuningMode::DryRun);
                            msg = "Auto-Tune desactivado (DryRun)".to_string();
                        }
                        None => {
                            let err = serde_json::json!({
                                "success": false,
                                "error": format!("Valor booleano inválido '{}' para auto_tune", v)
                            })
                            .to_string();
                            send_json_status(
                                &mut stream,
                                400,
                                "Bad Request",
                                &err,
                                req_origin,
                                req_host,
                                ctx.bound_port,
                            );
                            return;
                        }
                    }
                } else if k_lower == "mode" {
                    match parse_tuning_mode_str(v) {
                        Some(parsed_mode) => {
                            new_mode = Some(parsed_mode);
                            msg = format!("Modo cambiado a {:?}", parsed_mode);
                        }
                        None => {
                            let err = serde_json::json!({
                                "success": false,
                                "error": format!(
                                    "Modo '{}' inválido. Usa SafeAutoTune, DryRun o ForceApply",
                                    v
                                )
                            })
                            .to_string();
                            send_json_status(
                                &mut stream,
                                400,
                                "Bad Request",
                                &err,
                                req_origin,
                                req_host,
                                ctx.bound_port,
                            );
                            return;
                        }
                    }
                } else {
                    let mut cfg = *lock_read(&ctx.swap_config);
                    let parsed_ok = if k_lower.contains("swap_margin_ratio")
                        || k_lower == "safety_margin_ratio"
                        || k_lower == "margin_ratio"
                    {
                        if let Ok(ratio) = v.trim().parse::<f64>() {
                            cfg.safety_margin_ratio = ratio;
                            msg = format!(
                                "Ratio de margen de seguridad de Swap configurado en {:.2}%",
                                ratio * 100.0
                            );
                            true
                        } else {
                            false
                        }
                    } else if k_lower.contains("swap_margin_mb")
                        || k_lower == "safety_margin_mb"
                        || k_lower.contains("swap_margin")
                        || k_lower == "margin_mb"
                    {
                        if let Ok(mb) = v.trim().parse::<f64>() {
                            cfg.safety_margin_mb = mb;
                            msg =
                                format!("Margen de seguridad de Swap configurado en {:.0} MB", mb);
                            true
                        } else {
                            false
                        }
                    } else if k_lower.contains("max_psi_io") || k_lower.contains("swap_max_psi_io")
                    {
                        if let Ok(psi) = v.trim().parse::<f64>() {
                            cfg.max_psi_io = psi;
                            msg = format!("Límite de PSI I/O para Swap configurado en {:.1}%", psi);
                            true
                        } else {
                            false
                        }
                    } else if k_lower.contains("max_psi_mem")
                        || k_lower.contains("swap_max_psi_mem")
                    {
                        if let Ok(psi) = v.trim().parse::<f64>() {
                            cfg.max_psi_memory = psi;
                            msg = format!(
                                "Límite de PSI Memoria para Swap configurado en {:.1}%",
                                psi
                            );
                            true
                        } else {
                            false
                        }
                    } else if k_lower == "min_swap_trigger_mb" {
                        if let Ok(mb) = v.trim().parse::<f64>() {
                            cfg.min_swap_trigger_mb = mb;
                            msg = format!("Umbral mínimo de Swap configurado en {:.1} MB", mb);
                            true
                        } else {
                            false
                        }
                    } else if k_lower == "cooldown_secs" {
                        if let Ok(secs) = v.trim().parse::<u64>() {
                            cfg.cooldown_secs = secs;
                            msg = format!("Cooldown de Swap configurado en {}s", secs);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    if !parsed_ok {
                        let err = serde_json::json!({
                            "success": false,
                            "error": format!("Parámetro o valor inválido: {}={}", k, v)
                        })
                        .to_string();
                        send_json_status(
                            &mut stream,
                            400,
                            "Bad Request",
                            &err,
                            req_origin,
                            req_host,
                            ctx.bound_port,
                        );
                        return;
                    }

                    if let Err(validation_err) = cfg.validate() {
                        let err = serde_json::json!({
                            "success": false,
                            "error": format!("Configuración Swap inválida: {}", validation_err)
                        })
                        .to_string();
                        send_json_status(
                            &mut stream,
                            400,
                            "Bad Request",
                            &err,
                            req_origin,
                            req_host,
                            ctx.bound_port,
                        );
                        return;
                    }
                    candidate_swap_cfg = Some(cfg);
                }
            } else {
                let err = serde_json::json!({
                    "success": false,
                    "error": "Parámetro no reconocido. Prueba con: auto_tune=true/false, mode=SafeAutoTune, swap_margin_mb=1024, swap_max_psi_io=8.0"
                })
                .to_string();
                send_json_status(
                    &mut stream,
                    400,
                    "Bad Request",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }

            if let Some(mode) = new_mode {
                if matches!(mode, TuningMode::SafeAutoTune | TuningMode::ForceApply)
                    && !(ctx.has_privilege)()
                {
                    let err = serde_json::json!({
                        "success": false,
                        "error": "SafeAutoTune/ForceApply requiere privilegios de root o capacidades del kernel (CAP_SYS_ADMIN + CAP_DAC_OVERRIDE)"
                    })
                    .to_string();
                    send_json_status(
                        &mut stream,
                        403,
                        "Forbidden",
                        &err,
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                    return;
                }
                *lock_write(&ctx.tuning_mode) = mode;
                let mut st = lock_write(&ctx.state);
                st.tuning_mode = format!("{:?}", mode);
                st.dry_run = mode == TuningMode::DryRun;
            }

            if let Some(cfg) = candidate_swap_cfg {
                *lock_write(&ctx.swap_config) = cfg;
            }

            let mode = *lock_read(&ctx.tuning_mode);
            let cfg = *lock_read(&ctx.swap_config);
            let resp = serde_json::json!({
                "success": true,
                "message": msg,
                "tuning_mode": format!("{:?}", mode),
                "auto_tune": mode == TuningMode::SafeAutoTune,
                "dry_run": mode == TuningMode::DryRun,
                "swap_config": cfg
            });
            send_json_status(
                &mut stream,
                200,
                "OK",
                &resp.to_string(),
                req_origin,
                req_host,
                ctx.bound_port,
            );
        }

        "/api/swap-safety" => {
            if req.method != "GET" {
                let err = serde_json::json!({ "success": false, "error": "Método no permitido" })
                    .to_string();
                send_json_status(
                    &mut stream,
                    405,
                    "Method Not Allowed",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
            let mut proc_reader = crate::telemetry::proc_reader::ProcReader::new();
            let snap = proc_reader.take_snapshot(None);
            let cfg = *lock_read(&ctx.swap_config);
            let report = SwapReclaimEngine::evaluate_safety_with_config(&snap, &cfg);
            let json = serde_json::to_string(&report).unwrap_or_else(|_| "{}".to_string());
            send_json_status(
                &mut stream,
                200,
                "OK",
                &json,
                req_origin,
                req_host,
                ctx.bound_port,
            );
        }

        "/api/swap-reclaim" => {
            if req.method != "POST" {
                let err = serde_json::json!({ "success": false, "error": "Método no permitido" })
                    .to_string();
                send_json_status(
                    &mut stream,
                    405,
                    "Method Not Allowed",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
            if let Err((code, reason, msg)) = check_mutation_security(&req, &ctx) {
                let err = serde_json::json!({ "success": false, "error": msg }).to_string();
                send_json_status(
                    &mut stream,
                    code,
                    reason,
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
            if !(ctx.has_privilege)() {
                let err = serde_json::json!({
                    "success": false,
                    "error": "swap-reclaim requiere privilegios de root o CAP_SYS_ADMIN"
                })
                .to_string();
                send_json_status(
                    &mut stream,
                    403,
                    "Forbidden",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }

            let cfg = *lock_read(&ctx.swap_config);
            let mut last_guard = ctx
                .last_swap_reclaim
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(last) = *last_guard {
                let cooldown = Duration::from_secs(cfg.cooldown_secs);
                let elapsed = last.elapsed();
                if elapsed < cooldown {
                    let remaining = (cooldown - elapsed).as_secs().max(1);
                    let err = serde_json::json!({
                        "success": false,
                        "error": format!(
                            "Cooldown de swap-reclaim activo. Espera {}s antes de reintentar.",
                            remaining
                        )
                    })
                    .to_string();
                    send_json_status(
                        &mut stream,
                        429,
                        "Too Many Requests",
                        &err,
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                    return;
                }
            }

            let mut proc_reader = crate::telemetry::proc_reader::ProcReader::new();
            let snap = proc_reader.take_snapshot(None);
            match SwapReclaimEngine::execute_reclaim_with_config(&snap, &cfg) {
                Ok(res) => {
                    *last_guard = Some(Instant::now());
                    let json = serde_json::json!({
                        "success": true,
                        "message": res.message,
                        "reclaimed_mb": res.reclaimed_swap_mb,
                        "elapsed_ms": res.elapsed_ms
                    });
                    send_json_status(
                        &mut stream,
                        200,
                        "OK",
                        &json.to_string(),
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                }
                Err(e) => {
                    let json = serde_json::json!({
                        "success": false,
                        "error": e
                    });
                    send_json_status(
                        &mut stream,
                        422,
                        "Unprocessable Entity",
                        &json.to_string(),
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                }
            }
        }

        "/api/pin" => {
            if req.method != "POST" {
                let err = serde_json::json!({ "success": false, "error": "Método no permitido" })
                    .to_string();
                send_json_status(
                    &mut stream,
                    405,
                    "Method Not Allowed",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
            if let Err((code, reason, msg)) = check_mutation_security(&req, &ctx) {
                let err = serde_json::json!({ "success": false, "error": msg }).to_string();
                send_json_status(
                    &mut stream,
                    code,
                    reason,
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
            let pin_req = match serde_json::from_str::<PinRequest>(&req.body) {
                Ok(r) => r,
                Err(_) => {
                    let err = serde_json::json!({
                        "success": false,
                        "error": "JSON inválido para /api/pin"
                    })
                    .to_string();
                    send_json_status(
                        &mut stream,
                        400,
                        "Bad Request",
                        &err,
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                    return;
                }
            };
            let validated_path = match validate_preloader_path(&pin_req.path) {
                Ok(p) => p,
                Err((code, reason, msg)) => {
                    let err = serde_json::json!({ "success": false, "error": msg }).to_string();
                    send_json_status(
                        &mut stream,
                        code,
                        reason,
                        &err,
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                    return;
                }
            };
            match CachePreloader::pin_path(&validated_path, pin_req.touch.unwrap_or(true)) {
                Ok(r) => {
                    let json = serde_json::json!({
                        "success": true,
                        "files_pinned": r.files_pinned,
                        "mb_pinned": r.total_bytes_pinned as f64 / 1024.0 / 1024.0,
                        "elapsed_ms": r.elapsed_ms
                    });
                    send_json_status(
                        &mut stream,
                        200,
                        "OK",
                        &json.to_string(),
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                }
                Err(e) => {
                    let json = serde_json::json!({ "success": false, "error": e });
                    send_json_status(
                        &mut stream,
                        422,
                        "Unprocessable Entity",
                        &json.to_string(),
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                }
            }
        }

        "/api/evict" => {
            if req.method != "POST" {
                let err = serde_json::json!({ "success": false, "error": "Método no permitido" })
                    .to_string();
                send_json_status(
                    &mut stream,
                    405,
                    "Method Not Allowed",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
            if let Err((code, reason, msg)) = check_mutation_security(&req, &ctx) {
                let err = serde_json::json!({ "success": false, "error": msg }).to_string();
                send_json_status(
                    &mut stream,
                    code,
                    reason,
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
            let evict_req = match serde_json::from_str::<PinRequest>(&req.body) {
                Ok(r) => r,
                Err(_) => {
                    let err = serde_json::json!({
                        "success": false,
                        "error": "JSON inválido para /api/evict"
                    })
                    .to_string();
                    send_json_status(
                        &mut stream,
                        400,
                        "Bad Request",
                        &err,
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                    return;
                }
            };
            let validated_path = match validate_preloader_path(&evict_req.path) {
                Ok(p) => p,
                Err((code, reason, msg)) => {
                    let err = serde_json::json!({ "success": false, "error": msg }).to_string();
                    send_json_status(
                        &mut stream,
                        code,
                        reason,
                        &err,
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                    return;
                }
            };
            match CachePreloader::evict_path(&validated_path) {
                Ok(r) => {
                    let json = serde_json::json!({
                        "success": true,
                        "files_evicted": r.files_evicted,
                        "mb_evicted": r.total_bytes_evicted as f64 / 1024.0 / 1024.0,
                        "elapsed_ms": r.elapsed_ms
                    });
                    send_json_status(
                        &mut stream,
                        200,
                        "OK",
                        &json.to_string(),
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                }
                Err(e) => {
                    let json = serde_json::json!({ "success": false, "error": e });
                    send_json_status(
                        &mut stream,
                        422,
                        "Unprocessable Entity",
                        &json.to_string(),
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                }
            }
        }

        "/api/stress" => {
            if req.method != "POST" {
                let err = serde_json::json!({ "success": false, "error": "Método no permitido" })
                    .to_string();
                send_json_status(
                    &mut stream,
                    405,
                    "Method Not Allowed",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
            if let Err((code, reason, msg)) = check_mutation_security(&req, &ctx) {
                let err = serde_json::json!({ "success": false, "error": msg }).to_string();
                send_json_status(
                    &mut stream,
                    code,
                    reason,
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }
            let stress_req = match serde_json::from_str::<StressRequest>(&req.body) {
                Ok(r) => r,
                Err(_) => {
                    let err = serde_json::json!({
                        "success": false,
                        "error": "JSON inválido para /api/stress"
                    })
                    .to_string();
                    send_json_status(
                        &mut stream,
                        400,
                        "Bad Request",
                        &err,
                        req_origin,
                        req_host,
                        ctx.bound_port,
                    );
                    return;
                }
            };

            let mem_total_gb = lock_read(&ctx.state).mem_total_gb;
            let dynamic_cap_mb = if mem_total_gb > 0.0 {
                ((mem_total_gb * 1024.0) * 0.75)
                    .floor()
                    .clamp(1.0, MAX_WEB_STRESS_MB as f64) as usize
            } else {
                MAX_WEB_STRESS_MB
            };
            let max_allowed_mb = MAX_WEB_STRESS_MB.min(dynamic_cap_mb);

            if stress_req.memory_mb == 0
                || stress_req.memory_mb > max_allowed_mb
                || stress_req.duration_secs == 0
                || stress_req.duration_secs > MAX_WEB_STRESS_SECS
            {
                let err = serde_json::json!({
                    "success": false,
                    "error": format!(
                        "Parámetros de estrés fuera de rango (memory_mb: 1..={}, duration_secs: 1..={})",
                        max_allowed_mb, MAX_WEB_STRESS_SECS
                    )
                })
                .to_string();
                send_json_status(
                    &mut stream,
                    400,
                    "Bad Request",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }

            if ctx
                .stress_active
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                let err = serde_json::json!({
                    "success": false,
                    "error": "Ya hay una prueba de estrés activa en curso"
                })
                .to_string();
                send_json_status(
                    &mut stream,
                    409,
                    "Conflict",
                    &err,
                    req_origin,
                    req_host,
                    ctx.bound_port,
                );
                return;
            }

            let active_flag = ctx.stress_active.clone();
            let mem_mb = stress_req.memory_mb;
            let dur_secs = stress_req.duration_secs;
            thread::spawn(move || {
                let _guard = StressActiveGuard(active_flag);
                MemoryStressTester::run(&StressConfig {
                    memory_mb: mem_mb,
                    duration_secs: dur_secs,
                    write_dirty_files: true,
                });
            });

            let json = serde_json::json!({
                "success": true,
                "message": format!("Prueba de estrés de {} MB iniciada por {}s", mem_mb, dur_secs)
            });
            send_json_status(
                &mut stream,
                200,
                "OK",
                &json.to_string(),
                req_origin,
                req_host,
                ctx.bound_port,
            );
        }

        _ => {
            let err = serde_json::json!({
                "success": false,
                "error": format!("Ruta no encontrada: {}", req.path)
            })
            .to_string();
            send_json_status(
                &mut stream,
                404,
                "Not Found",
                &err,
                req_origin,
                req_host,
                ctx.bound_port,
            );
        }
    }
}

fn build_cors_headers(
    req_origin: Option<&str>,
    req_host: Option<&str>,
    bound_port: u16,
    is_preflight: bool,
) -> String {
    match req_origin {
        Some(orig) if is_allowed_origin(orig, req_host, bound_port) => {
            if is_preflight {
                format!(
                    "Access-Control-Allow-Origin: {}\r\nVary: Origin\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n",
                    orig
                )
            } else {
                format!("Access-Control-Allow-Origin: {}\r\nVary: Origin\r\n", orig)
            }
        }
        _ => String::new(),
    }
}

fn security_headers() -> &'static str {
    "X-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nCache-Control: no-store\r\nReferrer-Policy: no-referrer\r\nContent-Security-Policy: default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'\r\n"
}

fn send_options_no_content(
    stream: &mut TcpStream,
    req_origin: Option<&str>,
    req_host: Option<&str>,
    bound_port: u16,
) {
    let cors = build_cors_headers(req_origin, req_host, bound_port, true);
    let response = format!(
        "HTTP/1.1 204 No Content\r\n{}{}Content-Length: 0\r\nConnection: close\r\n\r\n",
        security_headers(),
        cors
    );
    let _ = stream.write_all(response.as_bytes());
}

fn send_html_response(
    stream: &mut TcpStream,
    html_content: &str,
    req_origin: Option<&str>,
    req_host: Option<&str>,
    bound_port: u16,
) {
    let cors = build_cors_headers(req_origin, req_host, bound_port, false);
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n{}{}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        security_headers(),
        cors,
        html_content.len(),
        html_content
    );
    let _ = stream.write_all(response.as_bytes());
}

fn send_json_status(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    json_body: &str,
    req_origin: Option<&str>,
    req_host: Option<&str>,
    bound_port: u16,
) {
    let cors = build_cors_headers(req_origin, req_host, bound_port, false);
    let response = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\n{}{}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        status_code,
        status_text,
        security_headers(),
        cors,
        json_body.len(),
        json_body
    );
    let _ = stream.write_all(response.as_bytes());
}

const DASHBOARD_HTML: &str = r#"<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Cache-Linux | Mission Control & AI Memory Lab</title>
  <style>
    :root {
      --bg: #070b14;
      --card-bg: #0f172a;
      --card-border: #1e293b;
      --accent: #38bdf8;
      --accent-glow: rgba(56, 189, 248, 0.15);
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --green: #10b981;
      --yellow: #f59e0b;
      --red: #ef4444;
      --purple: #818cf8;
      --ai-accent: #c084fc;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
    body { background-color: var(--bg); color: var(--text); padding: 18px; line-height: 1.5; }
    .container { max-width: 1400px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; padding-bottom: 16px; border-bottom: 1px solid var(--card-border); margin-bottom: 20px; }
    .title-box h1 { font-size: 1.8rem; font-weight: 900; background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .nav-tabs { display: flex; gap: 8px; margin-bottom: 20px; border-bottom: 1px solid var(--card-border); padding-bottom: 10px; }
    .tab-btn { background: transparent; border: 1px solid transparent; color: var(--text-muted); padding: 8px 16px; border-radius: 8px; font-size: 0.9rem; font-weight: 600; cursor: pointer; transition: all 0.2s ease; }
    .tab-btn:hover { color: var(--text); background: rgba(255,255,255,0.05); }
    .tab-btn.active { color: var(--accent); background: var(--card-bg); border-color: var(--card-border); border-bottom: 2px solid var(--accent); }
    .badge { padding: 4px 10px; border-radius: 9999px; font-size: 0.75rem; font-weight: 700; }
    .badge-cyan { background: rgba(56, 189, 248, 0.15); color: var(--accent); border: 1px solid var(--accent); }
    .badge-green { background: rgba(16, 185, 129, 0.15); color: var(--green); border: 1px solid var(--green); }
    .badge-red { background: rgba(239, 68, 68, 0.15); color: var(--red); border: 1px solid var(--red); }
    .badge-ai { background: rgba(192, 132, 252, 0.15); color: var(--ai-accent); border: 1px solid var(--ai-accent); }
    .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 16px; margin-bottom: 20px; }
    .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(350px, 1fr)); gap: 16px; margin-bottom: 20px; }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }
    @media (max-width: 900px) { .grid-2, .grid-3 { grid-template-columns: 1fr; } }
    .card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 12px; padding: 18px; position: relative; }
    .card h3 { font-size: 0.9rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 10px; display: flex; justify-content: space-between; }
    .val-large { font-size: 1.8rem; font-weight: 800; color: var(--text); }
    .val-sub { font-size: 0.85rem; color: var(--text-muted); margin-top: 4px; }
    .progress-bar-bg { background: #1e293b; height: 8px; border-radius: 4px; overflow: hidden; margin-top: 10px; }
    .progress-fill { height: 100%; border-radius: 4px; transition: width 0.4s ease; }
    .fill-green { background: linear-gradient(90deg, #10b981, #34d399); }
    .fill-blue { background: linear-gradient(90deg, #38bdf8, #60a5fa); }
    .fill-purple { background: linear-gradient(90deg, #818cf8, #c084fc); }
    .fill-yellow { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
    .fill-red { background: linear-gradient(90deg, #ef4444, #f87171); }
    .btn { background: linear-gradient(90deg, #38bdf8, #818cf8); color: #000; border: none; padding: 8px 16px; border-radius: 6px; font-weight: 700; font-size: 0.85rem; cursor: pointer; transition: opacity 0.2s; }
    .btn:hover { opacity: 0.9; }
    .btn-outline { background: transparent; color: var(--accent); border: 1px solid var(--accent); }
    .btn-red { background: linear-gradient(90deg, #ef4444, #f87171); color: #fff; }
    .input-text { background: #070b14; border: 1px solid var(--card-border); color: var(--text); padding: 8px 12px; border-radius: 6px; width: 100%; font-size: 0.9rem; }
    .input-text:focus { outline: none; border-color: var(--accent); }
    .metric-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; margin-top: 10px; }
    .metric-table td { padding: 6px 0; border-bottom: 1px solid rgba(255,255,255,0.05); }
    .metric-table td:last-child { text-align: right; font-weight: 700; color: var(--text); }
    .pulse-dot { display: inline-block; width: 8px; height: 8px; background: var(--green); border-radius: 50%; margin-right: 6px; box-shadow: 0 0 10px var(--green); animation: pulse 1.5s infinite; }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
    canvas { width: 100%; height: 180px; }
    .tab-content { display: none; }
    .tab-content.active { display: block; }
    .action-card { background: rgba(15, 23, 42, 0.6); border: 1px solid var(--card-border); border-left: 4px solid var(--accent); padding: 12px; border-radius: 8px; margin-bottom: 10px; font-size: 0.85rem; }
    .action-header { display: flex; justify-content: space-between; font-weight: 700; color: var(--text); margin-bottom: 4px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="title-box">
        <h1>🦀 CACHE-LINUX MISSION CONTROL</h1>
        <p style="color: var(--text-muted); font-size: 0.85rem; margin-top: 4px;">
          <span class="pulse-dot"></span> Motor de Telemetría Zero-Alloc • HPC Kalman & PID • TCN AI Lab
        </p>
      </div>
      <div style="display: flex; gap: 8px; align-items: center; flex-wrap: wrap;">
        <span class="badge badge-cyan" id="modeBadge">CARGANDO...</span>
        <div style="display: inline-flex; background: #1e293b; border-radius: 6px; padding: 2px; gap: 4px;">
          <button id="btnModeDry" class="btn" style="padding: 4px 8px; font-size: 0.75rem; background: transparent; color: var(--text);" onclick="setMode('DryRun')">🛡️ Sombra</button>
          <button id="btnModeAuto" class="btn" style="padding: 4px 8px; font-size: 0.75rem; background: transparent; color: var(--text);" onclick="setMode('SafeAutoTune')">⚡ Auto-Tune</button>
          <button id="btnModeForce" class="btn" style="padding: 4px 8px; font-size: 0.75rem; background: transparent; color: var(--text);" onclick="setMode('ForceApply')">🚀 Forzar</button>
        </div>
        <span class="badge badge-ai" id="gpuBadge">GPU: No detectada</span>
        <span style="color: var(--text-muted); font-size: 0.8rem;" id="processRam">RAM: -- MB</span>
      </div>
    </header>
    <div id="modeError" style="display: none; color: var(--red); font-size: 0.85rem; margin-bottom: 12px; font-weight: 600;"></div>

    <!-- Navigation Tabs -->
    <div class="nav-tabs">
      <button class="tab-btn active" onclick="switchTab('overview', this)">📊 Panel General</button>
      <button class="tab-btn" onclick="switchTab('hpc', this)">🔬 HPC & Control PID</button>
      <button class="tab-btn" onclick="switchTab('preloader', this)">📌 Preloader & Estrés</button>
      <button class="tab-btn" onclick="switchTab('ai', this)">🧠 Laboratorio de IA (TCN)</button>
      <button class="tab-btn" onclick="switchTab('storage', this)">💾 Almacén & Buckets</button>
    </div>

    <!-- TAB 1: OVERVIEW -->
    <div id="tab-overview" class="tab-content active">
      <div class="grid-4">
        <div class="card">
          <h3>Memoria RAM Total <span id="ramTotal">-- GB</span></h3>
          <div class="val-large" id="ramUsedPct">--%</div>
          <div class="val-sub" id="ramDetails">En uso: -- GB | Libre: -- GB</div>
          <div class="progress-bar-bg"><div class="progress-fill fill-blue" id="ramProgress" style="width: 0%;"></div></div>
        </div>

        <div class="card">
          <h3>Page Cache & Dentry <span style="color: var(--accent);" id="pageCacheGb">-- GB</span></h3>
          <div class="val-large" id="cacheHealth">--/100</div>
          <div class="val-sub">Salud de Caché (Kalman Filtrado)</div>
          <div class="progress-bar-bg"><div class="progress-fill fill-green" id="cacheHealthProgress" style="width: 0%;"></div></div>
        </div>

        <div class="card">
          <h3>Presión PSI (Kalman) <span id="psiBadge" style="color: var(--green);">Normal</span></h3>
          <div class="val-large" id="psiFiltered">--%</div>
          <div class="val-sub" id="psiSub">Crudo: --% | Riesgo de Spike: --%</div>
          <div class="progress-bar-bg"><div class="progress-fill fill-yellow" id="psiProgress" style="width: 0%;"></div></div>
        </div>

        <div class="card">
          <h3>Dataset RL & Bucket <span id="bucketId">#0001</span></h3>
          <div class="val-large" id="bucketUsed">-- MB</div>
          <div class="val-sub" id="bucketEta">Auto-Zip al 90% (921.6 MB)</div>
          <div class="progress-bar-bg"><div class="progress-fill fill-purple" id="bucketProgress" style="width: 0%;"></div></div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>Evolución de RAM y Page Cache en Vivo</h3>
          <canvas id="chartMemory"></canvas>
        </div>
        <div class="card">
          <h3>Presión PSI (Filtro de Kalman vs Crudo)</h3>
          <canvas id="chartPsi"></canvas>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>Predicciones del Simulador Digital (Gemelo de Kernel)</h3>
          <div id="actionsContainer" style="margin-top: 10px;">
            <p style="color: var(--text-muted); font-size: 0.85rem;">Evaluando cargas de trabajo...</p>
          </div>
        </div>
        <div class="card">
          <h3>Diagnóstico de Carga & Precisión</h3>
          <table class="metric-table">
            <tr><td>Carga Detectada</td><td id="diagType" style="color: var(--accent);">--</td></tr>
            <tr><td>vm.swappiness</td><td id="swappiness">--</td></tr>
            <tr><td>vm.vfs_cache_pressure</td><td id="vfsCache">--</td></tr>
            <tr><td>Páginas Sucias (Dirty RAM)</td><td id="dirtyMb">-- MB</td></tr>
            <tr><td>Precisión de Auto-Auditoría</td><td id="validationAcc" style="color: var(--green);">--%</td></tr>
          </table>
        </div>
      </div>
    </div>

    <!-- TAB 2: HPC MATHEMATICS -->
    <div id="tab-hpc" class="tab-content">
      <div class="grid-2">
        <div class="card">
          <h3>🔬 Ecuaciones Diferenciales de Demanda de RAM</h3>
          <table class="metric-table">
            <tr><td>Velocidad de Asignación (dx/dt)</td><td id="hpcAnonVel">-- MB/s</td></tr>
            <tr><td>Aceleración de Memoria (d²x/dt²)</td><td id="hpcAnonAcc">-- MB/s²</td></tr>
            <tr><td>Señal de Control PID (Presión PSI)</td><td id="pidPsi" style="color: var(--yellow);">--</td></tr>
            <tr><td>Señal de Control PID (Dirty Flushing)</td><td id="pidDirty" style="color: var(--yellow);">--</td></tr>
            <tr><td>Probabilidad Matemática de Spike / OOM</td><td id="surgeRisk" style="color: var(--green);">--%</td></tr>
          </table>
        </div>
        <div class="card">
          <h3>Velocidad Instantánea de Memoria (MB/s)</h3>
          <canvas id="chartVelocity"></canvas>
        </div>
      </div>
    </div>

    <!-- TAB 3: PRELOADER & STRESS -->
    <div id="tab-preloader" class="tab-content">
      <div class="grid-2">
        <div class="card">
          <h3>📌 Fijador de Aplicaciones en Page Cache (posix_fadvise)</h3>
          <p style="color: var(--text-muted); font-size: 0.85rem; margin-bottom: 12px;">
            Precarga carpetas de código o binarios en RAM física para apertura inmediata:
          </p>
          <div style="display: flex; gap: 8px; margin-bottom: 10px;">
            <input type="text" id="pinInput" class="input-text" placeholder="Ej: ./src o /usr/bin/firefox" value="./src">
            <button class="btn" onclick="executePin()">Fijar en RAM</button>
            <button class="btn btn-outline" onclick="executeEvict()">Desalojar</button>
          </div>
          <div id="pinResult" style="font-size: 0.85rem; color: var(--accent); margin-top: 8px;"></div>
        </div>

        <div class="card">
          <h3>💥 Disparador de Prueba de Estrés de Memoria</h3>
          <p style="color: var(--text-muted); font-size: 0.85rem; margin-bottom: 12px;">
            Inyecta una ráfaga controlada para probar la respuesta de Kalman y los reguladores PID:
          </p>
          <div style="display: flex; gap: 8px; align-items: center;">
            <button class="btn btn-red" onclick="executeStress(1024, 6)">⚡ Inyectar 1 GB (6s)</button>
            <button class="btn btn-red" onclick="executeStress(2048, 8)">⚡ Inyectar 2 GB (8s)</button>
          </div>
          <div id="stressResult" style="font-size: 0.85rem; color: var(--yellow); margin-top: 10px;"></div>
        </div>

        <div class="card" style="grid-column: span 2; margin-top: 5px;">
          <h3>🔄 Reclamador Proactivo de Swap a RAM Física (Zero-Disk Paging)</h3>
          <p style="color: var(--text-muted); font-size: 0.85rem; margin-bottom: 12px;">
            Evacúa de forma segura las páginas del Swap a la memoria RAM física para reducir latencias de disco.
          </p>
          <div style="display: flex; gap: 12px; align-items: center; flex-wrap: wrap;">
            <button class="btn" style="background: linear-gradient(90deg, #10b981, #38bdf8); color: #000;" onclick="executeSwapReclaim()">🔄 Reclamar Swap a RAM Ahora</button>
            <span id="swapSafetyBadge" class="badge badge-green">VERIFICANDO SEGURIDAD...</span>
          </div>
          <div id="swapReclaimResult" style="font-size: 0.85rem; margin-top: 10px;"></div>
        </div>
      </div>
    </div>

    <!-- TAB 4: AI & GPU LAB -->
    <div id="tab-ai" class="tab-content">
      <div class="grid-2">
        <div class="card">
          <h3>🧠 Motor de Inteligencia Artificial (TCN & GPU)</h3>
          <table class="metric-table">
            <tr><td>Dispositivo GPU Detectado</td><td id="gpuName" style="color: var(--ai-accent);">--</td></tr>
            <tr><td>Memoria de Video (VRAM)</td><td id="gpuVram">--</td></tr>
            <tr><td>Arquitectura de Deep Learning</td><td style="color: var(--accent);">Red Temporal Convolucional (TCN)</td></tr>
            <tr><td>Motor de Inferencia en Rust</td><td style="color: var(--ai-accent);">TCN Quantile Engine (Rust)</td></tr>
            <tr><td>Dataset de Tensores en Disco</td><td id="datasetCount" style="color: var(--green);">-- muestras</td></tr>
            <tr><td>Ejecución CLI</td><td style="color: var(--yellow);">cache-linux --train-ai</td></tr>
          </table>
          <div style="margin-top: 15px;">
            <button class="btn" style="background: linear-gradient(90deg, #818cf8, #c084fc); color: #000;" onclick="alert('Usa: cache-linux --train-ai para entrenar la red TCN con las muestras acumuladas.')">🚀 Info de Entrenamiento TCN</button>
          </div>
        </div>

        <div class="card">
          <h3>📐 Arquitectura del Modelo TCN para Predicción de Memoria</h3>
          <p style="color: var(--text-muted); font-size: 0.85rem; line-height: 1.6;">
            • <strong>Input:</strong> Tensor $X \in \mathbb{R}^{B \times 30 \times 18}$ (Ventana de 30s con 18 features numéricas)<br>
            • <strong>Capa 1:</strong> Convolución 1D Causal con Dilatación (Receptive Field = 60s)<br>
            • <strong>Bloques Residuales:</strong> 3 capas con normalización y activación Mish<br>
            • <strong>Head de Salida 1:</strong> Pronóstico continuo de presión PSI a $+15s$ y $+30s$ ($P_{10}/P_{50}/P_{90}$)<br>
            • <strong>Head de Salida 2:</strong> Política de control supervisada con Watchdog de Rollback
          </p>
        </div>
      </div>
    </div>

    <!-- TAB 5: STORAGE & BUCKETS -->
    <div id="tab-storage" class="tab-content">
      <div class="grid-2">
        <div class="card">
          <h3>💾 Estado de Buckets & Compresión Gzip</h3>
          <table class="metric-table">
            <tr><td>Bucket Activo</td><td id="stBucketId">#0001</td></tr>
            <tr><td>Ocupación del Bucket</td><td id="stBucketUsed">-- MB / 1024 MB</td></tr>
            <tr><td>Umbral de Auto-Compresión</td><td style="color: var(--yellow);">90% (921.6 MB)</td></tr>
            <tr><td>Total Comprimido (.gz) en Disco</td><td id="stTotalGz">-- MB / 1024 MB Máx</td></tr>
            <tr><td>Política de Almacenamiento</td><td style="color: var(--green);">Estrictamente 1 bucket sin comprimir</td></tr>
          </table>
        </div>
        <div class="card">
          <h3>🛡️ Auto-Tuning Supervisado & Rollback Watchdog</h3>
          <div id="tuneHistoryContainer" style="margin-top: 10px; font-size: 0.85rem; color: var(--text-muted);">
            Monitoreando micro-ajustes y rollbacks automáticos...
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    function escapeHtml(value) {
      return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    function switchTab(name, btn) {
      document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      if (btn) btn.classList.add('active');
    }

    async function executePin() {
      const p = document.getElementById('pinInput').value;
      const resEl = document.getElementById('pinResult');
      resEl.textContent = "Fijando en RAM...";
      try {
        const res = await fetch('/api/pin', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({path: p, touch: true})
        });
        const data = await res.json();
        if (data.success) {
          resEl.textContent = `✓ Fijados ${data.files_pinned} archivos (${data.mb_pinned.toFixed(2)} MB) en ${data.elapsed_ms.toFixed(2)} ms.`;
          resEl.style.color = 'var(--green)';
        } else {
          resEl.textContent = "Error: " + (data.error || "Fallo al fijar ruta");
          resEl.style.color = 'var(--red)';
        }
      } catch (e) { resEl.textContent = "Error de conexión"; resEl.style.color = 'var(--red)'; }
    }

    async function executeEvict() {
      const p = document.getElementById('pinInput').value;
      const resEl = document.getElementById('pinResult');
      resEl.textContent = "Desalojando...";
      try {
        const res = await fetch('/api/evict', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({path: p})
        });
        const data = await res.json();
        if (data.success) {
          resEl.textContent = `✓ Desalojados ${data.files_evicted} archivos (${data.mb_evicted.toFixed(2)} MB) del Page Cache.`;
          resEl.style.color = 'var(--accent)';
        } else {
          resEl.textContent = "Error: " + (data.error || "Fallo al desalojar ruta");
          resEl.style.color = 'var(--red)';
        }
      } catch (e) { resEl.textContent = "Error de conexión"; resEl.style.color = 'var(--red)'; }
    }

    function updateModeUI(mode) {
      const badge = document.getElementById('modeBadge');
      const btnDry = document.getElementById('btnModeDry');
      const btnAuto = document.getElementById('btnModeAuto');
      const btnForce = document.getElementById('btnModeForce');

      if (btnDry) { btnDry.style.background = 'transparent'; btnDry.style.color = 'var(--text)'; }
      if (btnAuto) { btnAuto.style.background = 'transparent'; btnAuto.style.color = 'var(--text)'; }
      if (btnForce) { btnForce.style.background = 'transparent'; btnForce.style.color = 'var(--text)'; }

      if (mode === 'SafeAutoTune') {
        badge.textContent = '⚡ SAFE AUTO-TUNE';
        badge.className = 'badge badge-green';
        if (btnAuto) { btnAuto.style.background = 'var(--green)'; btnAuto.style.color = '#000'; btnAuto.style.fontWeight = 'bold'; }
      } else if (mode === 'ForceApply') {
        badge.textContent = '🚀 FORZAR APLICACIÓN';
        badge.className = 'badge badge-red';
        if (btnForce) { btnForce.style.background = 'var(--red)'; btnForce.style.color = '#fff'; btnForce.style.fontWeight = 'bold'; }
      } else {
        badge.textContent = '🛡️ MODO SOMBRA';
        badge.className = 'badge badge-cyan';
        if (btnDry) { btnDry.style.background = 'var(--accent)'; btnDry.style.color = '#000'; btnDry.style.fontWeight = 'bold'; }
      }
    }

    async function setMode(newMode) {
      const errEl = document.getElementById('modeError');
      if (errEl) { errEl.style.display = 'none'; errEl.textContent = ''; }
      try {
        const res = await fetch('/api/mode', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: newMode })
        });
        const data = await res.json();
        if (data.success) {
          updateModeUI(data.tuning_mode);
        } else if (errEl) {
          errEl.textContent = 'Error cambiando modo: ' + (data.error || `HTTP ${res.status}`);
          errEl.style.display = 'block';
        }
      } catch (e) {
        if (errEl) {
          errEl.textContent = 'Error de conexión al cambiar modo.';
          errEl.style.display = 'block';
        }
      }
    }

    async function executeStress(mb, duration) {
      const resEl = document.getElementById('stressResult');
      resEl.textContent = `💥 Inyectando ${mb} MB de carga por ${duration}s...`;
      resEl.style.color = 'var(--yellow)';
      try {
        const res = await fetch('/api/stress', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({memory_mb: mb, duration_secs: duration})
        });
        const data = await res.json();
        if (data.success) {
          resEl.textContent = data.message;
          resEl.style.color = 'var(--green)';
        } else {
          resEl.textContent = 'Error: ' + (data.error || data.message || `HTTP ${res.status}`);
          resEl.style.color = 'var(--red)';
        }
      } catch (e) { resEl.textContent = "Error al lanzar estrés"; resEl.style.color = 'var(--red)'; }
    }

    async function checkSwapSafety() {
      try {
        const res = await fetch('/api/swap-safety');
        if (!res.ok) return;
        const d = await res.json();
        const badge = document.getElementById('swapSafetyBadge');
        if (badge) {
          if (d.is_safe) {
            badge.className = "badge badge-green";
            badge.textContent = `✓ SEGURO (${(d.swap_used_mb/1024).toFixed(1)} GB en Swap • +${(d.remaining_headroom_mb/1024).toFixed(1)} GB holgura)`;
          } else {
            badge.className = "badge badge-red";
            badge.textContent = `⚠️ NO RECOMENDADO (${d.reason})`;
          }
        }
      } catch (e) {}
    }

    async function executeSwapReclaim() {
      const resEl = document.getElementById('swapReclaimResult');
      resEl.textContent = "🔄 Evacuando páginas de Swap hacia la memoria RAM física...";
      resEl.style.color = "var(--yellow)";
      try {
        const res = await fetch('/api/swap-reclaim', { method: 'POST' });
        const data = await res.json();
        if (data.success) {
          resEl.textContent = `${data.message} (${data.elapsed_ms.toFixed(0)} ms)`;
          resEl.style.color = "var(--green)";
          checkSwapSafety();
        } else {
          resEl.textContent = "Error: " + (data.error || "Fallo en la reclamación");
          resEl.style.color = "var(--red)";
        }
      } catch (e) {
        resEl.textContent = "Error de conexión al reclamar swap.";
        resEl.style.color = "var(--red)";
      }
    }

    async function updateDashboard() {
      try {
        const res = await fetch('/api/status');
        if (!res.ok) return;
        const data = await res.json();

        updateModeUI(data.tuning_mode || (data.dry_run ? 'DryRun' : 'SafeAutoTune'));
        checkSwapSafety();

        const gpuBadge = document.getElementById('gpuBadge');
        const gpuName = document.getElementById('gpuName');
        const gpuVram = document.getElementById('gpuVram');
        if (data.gpu && data.gpu.is_available) {
          if (gpuBadge) gpuBadge.textContent = `GPU: ${data.gpu_utilization_pct.toFixed(0)}% (${data.gpu_temperature_c.toFixed(0)}°C)`;
          if (gpuName) gpuName.textContent = data.gpu.name || 'NVIDIA GPU';
          if (gpuVram) gpuVram.textContent = `${data.gpu.vram_used_mb} / ${data.gpu.vram_total_mb} MB`;
        } else {
          if (gpuBadge) gpuBadge.textContent = 'GPU: No detectada';
          if (gpuName) gpuName.textContent = 'No disponible (CPU)';
          if (gpuVram) gpuVram.textContent = '--';
        }

        document.getElementById('ramTotal').textContent = data.mem_total_gb.toFixed(1) + ' GB';
        const ramPct = data.mem_total_gb > 0 ? Math.min(Math.max((data.mem_used_gb / data.mem_total_gb) * 100, 0), 100) : 0;
        document.getElementById('ramUsedPct').textContent = ramPct.toFixed(1) + '%';
        document.getElementById('ramDetails').textContent = `En uso: ${data.mem_used_gb.toFixed(2)} GB | Disponible: ${data.mem_available_gb.toFixed(2)} GB`;
        document.getElementById('ramProgress').style.width = ramPct.toFixed(1) + '%';

        document.getElementById('pageCacheGb').textContent = data.page_cache_gb.toFixed(2) + ' GB';
        document.getElementById('cacheHealth').textContent = data.cache_health_score.toFixed(1) + '/100';
        const healthPct = Math.min(Math.max(data.cache_health_score, 0), 100);
        document.getElementById('cacheHealthProgress').style.width = healthPct.toFixed(1) + '%';

        const psiFilt = (data.hpc_psi_filtered !== undefined) ? data.hpc_psi_filtered : data.psi_some_avg10;
        document.getElementById('psiFiltered').textContent = psiFilt.toFixed(2) + '%';
        document.getElementById('psiSub').textContent = `Crudo: ${data.psi_some_avg10.toFixed(2)}% | Riesgo: ${(data.hpc_surge_risk * 100).toFixed(0)}%`;
        document.getElementById('psiProgress').style.width = Math.min(Math.max(psiFilt * 15, 0), 100) + '%';

        if (data.bucket) {
          const bId = '#' + String(data.bucket.bucket_id).padStart(4, '0');
          document.getElementById('bucketId').textContent = bId;
          document.getElementById('stBucketId').textContent = bId;
          document.getElementById('bucketUsed').textContent = data.bucket.used_mb.toFixed(2) + ' MB';
          document.getElementById('stBucketUsed').textContent = `${data.bucket.used_mb.toFixed(2)} MB / ${data.bucket.capacity_mb.toFixed(0)} MB`;
          const bucketFill = Math.min(Math.max((data.bucket.used_pct / 0.90), 0), 100);
          document.getElementById('bucketProgress').style.width = bucketFill.toFixed(1) + '%';
          const eta = data.bucket.eta_to_rotation_sec ? `${(data.bucket.eta_to_rotation_sec/60).toFixed(1)} min` : 'Calculando...';
          document.getElementById('bucketEta').textContent = `${data.bucket.used_pct.toFixed(2)}% (ETA 90%: ${eta})`;
          document.getElementById('stTotalGz').textContent = `${data.bucket.total_compressed_mb.toFixed(2)} MB / ${data.bucket.max_compressed_mb.toFixed(0)} MB`;
        }

        document.getElementById('processRam').textContent = `RAM: ${data.self_ram_mb.toFixed(2)} MB`;
        document.getElementById('diagType').textContent = data.workload_type;
        document.getElementById('swappiness').textContent = data.sysctl_swappiness;
        document.getElementById('vfsCache').textContent = data.sysctl_vfs_cache_pressure;
        document.getElementById('dirtyMb').textContent = `${data.dirty_mb.toFixed(1)} MB (${data.dirty_rate_mb_s >= 0 ? '+' : ''}${data.dirty_rate_mb_s.toFixed(1)} MB/s)`;
        document.getElementById('validationAcc').textContent = `${data.validation_stats.accuracy_percentage.toFixed(1)}% (${data.validation_stats.accurate_predictions}/${data.validation_stats.verified_predictions})`;

        // HPC Metrics
        document.getElementById('hpcAnonVel').textContent = `${data.hpc_anon_velocity_mb_s >= 0 ? '+' : ''}${data.hpc_anon_velocity_mb_s.toFixed(2)} MB/s`;
        document.getElementById('hpcAnonAcc').textContent = `${data.hpc_anon_accel_mb_s2 >= 0 ? '+' : ''}${data.hpc_anon_accel_mb_s2.toFixed(2)} MB/s²`;
        document.getElementById('pidPsi').textContent = data.hpc_pid_psi_signal.toFixed(2);
        document.getElementById('pidDirty').textContent = data.hpc_pid_dirty_signal.toFixed(2);
        document.getElementById('surgeRisk').textContent = `${(data.hpc_surge_risk * 100).toFixed(1)}%`;
        document.getElementById('datasetCount').textContent = `${data.ai_dataset_samples} tuplas (St, At, Rt)`;

        // Actions
        const actEl = document.getElementById('actionsContainer');
        if (data.proposed_actions && data.proposed_actions.length > 0) {
          actEl.innerHTML = data.proposed_actions.map(a => `
            <div class="action-card">
              <div class="action-header">
                <span>${escapeHtml(a.name)}</span>
                <span style="color: var(--green);">${Number(a.confidence_pct || 0).toFixed(0)}% Confianza</span>
              </div>
              <div style="color: var(--text-muted);">${escapeHtml(a.rationale)}</div>
              <div style="color: var(--accent); margin-top: 4px; font-weight: 600;">Ganancia esperada: ${escapeHtml(a.expected_benefit)}</div>
            </div>
          `).join('');
        } else {
          actEl.innerHTML = '<p style="color: var(--text-muted); font-size: 0.85rem;">Sistema estable: sin acciones pendientes.</p>';
        }

        if (data.history) {
          const totalMemMb = data.mem_total_gb > 0 ? data.mem_total_gb * 1024 : 0;
          const cacheSeries = totalMemMb > 0 ? data.history.map(h => (h.page_cache_mb / totalMemMb) * 100) : data.history.map(() => 0);
          drawCanvas('chartMemory', data.history.map(h => h.used_ram_pct), cacheSeries, '#38bdf8', '#10b981', '% RAM Usada', '% Page Cache');
          drawCanvas('chartPsi', data.history.map(h => h.psi_some * 15), data.history.map(h => (h.psi_filtered || h.psi_some) * 15), '#f59e0b', '#818cf8', 'PSI Crudo x15', 'Kalman x15');
          drawCanvas('chartVelocity', data.history.map(h => Math.max(Math.min((h.anon_velocity_mb_s + 200) / 4, 100), 0)), data.history.map(h => h.used_ram_pct), '#c084fc', '#38bdf8', 'Velocidad dx/dt', '% RAM');
        }
      } catch (e) { console.error(e); }
    }

    function drawCanvas(id, data1, data2, color1, color2, label1, label2) {
      const cvs = document.getElementById(id);
      if (!cvs) return;
      const ctx = cvs.getContext('2d');
      cvs.width = cvs.clientWidth;
      cvs.height = cvs.clientHeight;
      const w = cvs.width;
      const h = cvs.height;
      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = '#1e293b';
      ctx.lineWidth = 1;
      for (let y = 0; y < h; y += 40) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }

      const drawLine = (data, col) => {
        if (data.length < 2) return;
        ctx.strokeStyle = col;
        ctx.lineWidth = 2;
        ctx.beginPath();
        const step = w / (data.length - 1);
        data.forEach((val, i) => {
          const y = h - (Math.min(Math.max(val, 0), 100) / 100) * (h - 20) - 10;
          const x = i * step;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      };

      drawLine(data1, color1);
      drawLine(data2, color2);

      ctx.font = '11px sans-serif';
      ctx.fillStyle = color1;
      ctx.fillText(`■ ${label1}`, 10, 15);
      ctx.fillStyle = color2;
      ctx.fillText(`■ ${label2}`, 110, 15);
    }

    setInterval(updateDashboard, 1500);
    updateDashboard();
  </script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct ChunkedReader<'a> {
        data: &'a [u8],
        pos: usize,
        chunk_size: usize,
    }

    impl<'a> Read for ChunkedReader<'a> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = (self.data.len() - self.pos)
                .min(self.chunk_size)
                .min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    fn always_false() -> bool {
        false
    }

    fn always_true() -> bool {
        true
    }

    fn test_ctx(
        auth_token: Option<&str>,
        bound_port: u16,
        has_privilege: fn() -> bool,
    ) -> WebRuntimeContext {
        let (_, state, tuning_mode, swap_config) = WebServer::new(TuningMode::DryRun);
        WebRuntimeContext {
            state,
            tuning_mode,
            swap_config,
            auth_token: auth_token.map(str::to_string),
            stress_active: Arc::new(AtomicBool::new(false)),
            last_swap_reclaim: Arc::new(Mutex::new(None)),
            bound_port,
            has_privilege,
        }
    }

    fn send_raw_request(ctx: WebRuntimeContext, raw: &[u8]) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut ctx = ctx;
        ctx.bound_port = addr.port();

        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            handle_http_client(stream, ctx);
        });

        let mut client = TcpStream::connect(addr).unwrap();
        client.write_all(raw).unwrap();
        let _ = client.shutdown(std::net::Shutdown::Write);
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        server.join().unwrap();
        resp
    }

    #[test]
    fn test_default_web_endpoint_avoids_9090() {
        assert_ne!(DEFAULT_WEB_PORT, 9090);
        assert_eq!(DEFAULT_WEB_PORT, 9190);
        assert_eq!(DEFAULT_WEB_ADDR, "127.0.0.1");
        assert_eq!(
            resolve_web_endpoint_with(None, None, None, None),
            Ok((IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), 9190))
        );
    }

    #[test]
    fn test_web_endpoint_cli_and_env_precedence() {
        let res_env = resolve_web_endpoint_with(None, None, Some("[::1]"), Some("9250")).unwrap();
        assert_eq!(res_env, (IpAddr::V6(Ipv6Addr::LOCALHOST), 9250));

        let res_cli =
            resolve_web_endpoint_with(Some("127.0.0.2"), Some(9300), Some("::1"), Some("9250"))
                .unwrap();
        assert_eq!(res_cli, (IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2)), 9300));

        let res_err = resolve_web_endpoint_with(None, None, None, Some("not_a_port"));
        assert!(res_err.is_err());

        let res_disabled = resolve_web_endpoint_with(None, Some(0), None, Some("9250")).unwrap();
        assert_eq!(res_disabled.1, 0);
    }

    #[test]
    fn test_http_parser_split_packets_and_query_strip() {
        let body = r#"{"mode":"DryRun"}"#;
        let raw = format!(
            "POST /api/mode?foo=bar HTTP/1.1\r\nHost: 127.0.0.1:9190\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut reader = ChunkedReader {
            data: raw.as_bytes(),
            pos: 0,
            chunk_size: 5,
        };
        let req = read_http_request(&mut reader).unwrap();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/api/mode");
        assert_eq!(req.body, body);
    }

    #[test]
    fn test_http_parser_oversized_body_rejected() {
        let raw = format!(
            "POST /api/mode HTTP/1.1\r\nHost: 127.0.0.1:9190\r\nContent-Length: {}\r\n\r\n",
            MAX_HTTP_BODY_BYTES + 100
        );
        let mut cursor = Cursor::new(raw.as_bytes());
        let err = read_http_request(&mut cursor).unwrap_err();
        assert!(matches!(err, HttpParseError::PayloadTooLarge(_)));
    }

    #[test]
    fn test_http_malformed_json_returns_400() {
        for path in ["/api/pin", "/api/stress"] {
            let ctx = test_ctx(None, 9190, always_false);
            let raw = format!(
                "POST {} HTTP/1.1\r\nHost: 127.0.0.1:9190\r\nContent-Length: 4\r\n\r\n{{bad",
                path
            );
            let resp = send_raw_request(ctx, raw.as_bytes());
            assert!(resp.starts_with("HTTP/1.1 400 Bad Request"));
            assert!(resp.contains(r#""success":false"#));
        }
    }

    #[test]
    fn test_http_disallowed_origin_returns_403_and_no_wildcard_cors() {
        for bad_origin in ["https://evil.com", "http://localhost:3000"] {
            let ctx = test_ctx(None, 9190, always_true);
            let body = r#"{"mode":"DryRun"}"#;
            let raw = format!(
                "POST /api/mode HTTP/1.1\r\nHost: 127.0.0.1:9190\r\nOrigin: {}\r\nContent-Length: {}\r\n\r\n{}",
                bad_origin,
                body.len(),
                body
            );
            let resp = send_raw_request(ctx, raw.as_bytes());
            assert!(resp.starts_with("HTTP/1.1 403 Forbidden"));
        }

        let ctx_get = test_ctx(None, 9190, always_false);
        let resp_get = send_raw_request(
            ctx_get,
            b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:9190\r\n\r\n",
        );
        assert!(resp_get.starts_with("HTTP/1.1 200 OK"));
        assert!(!resp_get.contains("Access-Control-Allow-Origin: *"));
        assert!(resp_get.contains("X-Content-Type-Options: nosniff"));
        assert!(resp_get.contains("X-Frame-Options: DENY"));
    }

    #[test]
    fn test_http_token_auth_and_swap_reclaim_privilege() {
        let body = r#"{"mode":"DryRun"}"#;
        let ctx_no_tok = test_ctx(Some("secret"), 9190, always_true);
        let raw_missing = format!(
            "POST /api/mode HTTP/1.1\r\nHost: 127.0.0.1:9190\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let resp_missing = send_raw_request(ctx_no_tok, raw_missing.as_bytes());
        assert!(resp_missing.starts_with("HTTP/1.1 401 Unauthorized"));

        let ctx_wrong_tok = test_ctx(Some("secret"), 9190, always_true);
        let raw_wrong = format!(
            "POST /api/mode HTTP/1.1\r\nHost: 127.0.0.1:9190\r\nAuthorization: Bearer wrong\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let resp_wrong = send_raw_request(ctx_wrong_tok, raw_wrong.as_bytes());
        assert!(resp_wrong.starts_with("HTTP/1.1 401 Unauthorized"));

        let ctx_ok_tok = test_ctx(Some("secret"), 9190, always_true);
        let raw_ok = format!(
            "POST /api/mode HTTP/1.1\r\nHost: 127.0.0.1:9190\r\nAuthorization: Bearer secret\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let resp_ok = send_raw_request(ctx_ok_tok, raw_ok.as_bytes());
        assert!(resp_ok.starts_with("HTTP/1.1 200 OK"));

        let ctx_unpriv = test_ctx(None, 9190, always_false);
        let resp_reclaim = send_raw_request(
            ctx_unpriv,
            b"POST /api/swap-reclaim HTTP/1.1\r\nHost: 127.0.0.1:9190\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(resp_reclaim.starts_with("HTTP/1.1 403 Forbidden"));
    }

    #[test]
    fn test_http_post_config_validates_swap_config() {
        for bad_val in ["-50", "NaN"] {
            let ctx = test_ctx(None, 9190, always_false);
            let default_margin = lock_read(&ctx.swap_config).safety_margin_mb;
            let swap_cfg_ref = ctx.swap_config.clone();
            let body = serde_json::json!({
                "key": "swap_margin_mb",
                "value": bad_val
            })
            .to_string();
            let raw = format!(
                "POST /api/config HTTP/1.1\r\nHost: 127.0.0.1:9190\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let resp = send_raw_request(ctx, raw.as_bytes());
            assert!(resp.starts_with("HTTP/1.1 400 Bad Request"));
            assert!(
                (lock_read(&swap_cfg_ref).safety_margin_mb - default_margin).abs() < f64::EPSILON
            );
        }
    }

    #[test]
    fn test_http_parser_rejects_bare_cr_or_lf_in_headers() {
        for raw in [
            b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:9190\nX-Injected: 1\r\n\r\n".as_slice(),
            b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:9190\rX-Injected: 1\r\n\r\n".as_slice(),
            b"GET /api/status HTTP/1.1\nHost: 127.0.0.1:9190\r\n\r\n".as_slice(),
        ] {
            let mut cursor = Cursor::new(raw);
            let err = read_http_request(&mut cursor).unwrap_err();
            assert!(matches!(err, HttpParseError::BadRequest(_)));
        }
    }

    #[test]
    fn test_gpu_default_not_fake_rtx5060() {
        let (_, state, _, _) = WebServer::new(TuningMode::DryRun);
        let st = lock_read(&state);
        assert!(!st.gpu.is_available);
        assert!(st.gpu.name.is_empty());
    }
}
