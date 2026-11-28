#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::field_reassign_with_default,
    clippy::manual_flatten,
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::unnecessary_map_or
)]

mod actuator;
mod ai;
mod backtest;
mod classifier;
mod cli;
mod hpc;
mod os;
mod preloader;
mod simulation;
mod storage;
mod stress;
mod telemetry;
mod ui;
mod validation;
mod web;

use clap::Parser;
use std::fs::File;
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use actuator::{KernelActuator, TuningMode};
use backtest::BacktestEngine;
use classifier::Classifier;
use cli::CliArgs;
use hpc::HpcMemoryEstimator;
use preloader::CachePreloader;
use simulation::SimulationEngine;
use storage::{BucketConfig, BucketManager};
use stress::{MemoryStressTester, StressConfig};
use telemetry::proc_reader::ProcReader;
use ui::Dashboard;
use validation::PredictionValidator;
use web::WebServer;

fn resolve_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn main() {
    let raw_args: Vec<String> = std::env::args().collect();
    if raw_args.len() > 1 && (raw_args[1] == "help" || raw_args[1] == "ayuda") {
        print_custom_help();
        return;
    }

    if handle_remote_control(&raw_args) {
        return;
    }

    let args = CliArgs::parse();

    if let Some(pin_path) = &args.pin {
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "\x1B[1;37m  📌 CACHE-LINUX | PRELOADER DE PAGE CACHE (POSIX_FADV_WILLNEED)\x1B[0m"
        );
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "  Fijando ruta en memoria RAM de alta velocidad: \x1B[1;36m{}\x1B[0m",
            pin_path
        );
        match CachePreloader::pin_path(Path::new(pin_path), args.touch) {
            Ok(res) => {
                println!(
                    "  \x1B[1;32m✓ Fijados {} archivos ({:.2} MB) en el Page Cache en {:.2} ms.\x1B[0m",
                    res.files_pinned,
                    res.total_bytes_pinned as f64 / 1024.0 / 1024.0,
                    res.elapsed_ms
                );
            }
            Err(e) => {
                eprintln!("\x1B[1;31m[ERROR PRELOADER]\x1B[0m {}", e);
            }
        }
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
        return;
    }

    if let Some(evict_path) = &args.evict {
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "\x1B[1;37m  🧹 CACHE-LINUX | DESALOJO DE PAGE CACHE (POSIX_FADV_DONTNEED)\x1B[0m"
        );
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!(
            "  Desalojando ruta del Page Cache: \x1B[1;36m{}\x1B[0m",
            evict_path
        );
        match CachePreloader::evict_path(Path::new(evict_path)) {
            Ok(res) => {
                println!(
                    "  \x1B[1;32m✓ Desalojados {} archivos ({:.2} MB) del Page Cache en {:.2} ms.\x1B[0m",
                    res.files_evicted,
                    res.total_bytes_evicted as f64 / 1024.0 / 1024.0,
                    res.elapsed_ms
                );
            }
            Err(e) => {
                eprintln!("\x1B[1;31m[ERROR PRELOADER]\x1B[0m {}", e);
            }
        }
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
        return;
    }

    if args.stress {
        let config = StressConfig {
            memory_mb: args.stress_mb,
            duration_secs: args.stress_duration,
            write_dirty_files: true,
        };
        MemoryStressTester::run(&config);
        return;
    }

    if args.train_ai {
        let storage_dir = PathBuf::from(&args.storage_dir);
        let model_path = PathBuf::from(&args.model_path);
        if let Err(e) = ai::MemoryAiTrainer::train(&storage_dir, args.epochs, args.lr, &model_path)
        {
            eprintln!("\x1B[1;31m[ERROR ENTRENADOR IA]\x1B[0m {}", e);
        }
        return;
    }

    if args.simulate {
        let model_file = PathBuf::from(&args.model_path);
        let user_model =
            resolve_home_dir().map(|h| h.join(".local/share/cache-linux/memory_tcn_model.json"));
        let tcn_model = user_model
            .as_deref()
            .and_then(|p| ai::tcn::MemoryTcnModel::load_from_file(p).ok())
            .or_else(|| ai::tcn::MemoryTcnModel::load_from_file(&model_file).ok());

        let sim_cfg = simulation::whatif::WhatIfConfig {
            workload_name: args.simulate_workload.clone(),
            surge_mb: args.simulate_surge_mb,
            duration_s: args.simulate_duration,
            simulated_threads: args.simulate_threads,
        };
        simulation::whatif::WhatIfSimulator::run(&sim_cfg, tcn_model.as_ref());
        return;
    }

    if args.tune_ai {
        let storage_dir = PathBuf::from(&args.storage_dir);
        if let Err(e) =
            ai::tuning::AiHyperparameterTuner::run_auto_ml(&storage_dir, args.tune_trials)
        {
            eprintln!("\x1B[1;31m[ERROR AUTO-ML]\x1B[0m {}", e);
        }
        return;
    }

    if args.tune_system {
        actuator::tuning::SystemHardwareCalibrator::calibrate();
        return;
    }

    if args.validate_storage {
        storage::run_storage_lifecycle_validation();
        return;
    }

    if args.backtest {
        let storage_dir = PathBuf::from(&args.storage_dir);
        let export_csv_path = args.export_csv.as_ref().map(PathBuf::from);
        match BacktestEngine::analyze_directory(&storage_dir, export_csv_path.as_deref()) {
            Ok(report) => {
                BacktestEngine::render_report(&report, &storage_dir);
                if let Some(csv_p) = &args.export_csv {
                    println!(
                        "[BACKTEST] Dataset de entrenamiento exportado a CSV en: {}",
                        csv_p
                    );
                }
            }
            Err(e) => {
                eprintln!(
                    "\x1B[1;31m[ERROR BACKTEST]\x1B[0m Fallo al analizar directorio de telemetría: {}",
                    e
                );
            }
        }
        return;
    }

    let tuning_mode = if args.dry_run {
        TuningMode::DryRun
    } else if args.apply {
        TuningMode::ForceApply
    } else if args.auto_tune {
        TuningMode::SafeAutoTune
    } else {
        TuningMode::DryRun
    };

    let (web_ip, web_port) =
        match web::resolve_web_endpoint(args.web_addr.as_deref(), args.web_port) {
            Ok(ep) => ep,
            Err(e) => {
                eprintln!("\x1B[1;31m[ERROR WEB CONFIG]\x1B[0m {}", e);
                std::process::exit(2);
            }
        };

    let interval_secs = args.interval.max(1);
    if args.interval == 0 {
        eprintln!("[AVISO] --interval=0 ajustado al mínimo seguro de 1s.");
    }

    let mut proc_reader = ProcReader::new();
    let mut validator = PredictionValidator::new();
    let mut actuator = KernelActuator::new(tuning_mode);
    let mut hpc_estimator = HpcMemoryEstimator::new();

    // Load Deep Learning TCN Model if trained
    let model_file = PathBuf::from(&args.model_path);
    let tcn_model = ai::tcn::MemoryTcnModel::load_from_file(&model_file).ok();
    if tcn_model.is_some() {
        println!(
            "\x1B[1;35m[AI TCN INFERENCE]\x1B[0m Modelo de Deep Learning cargado exitosamente desde {:?}",
            model_file
        );
    }

    // Initial warm-up snapshot
    let initial_snap = proc_reader.take_snapshot(None);
    actuator.capture_initial_state(initial_snap.sysctl.clone());

    // Initialize Storage Bucket Manager (1024 MB limit with 90% auto-compression)
    let mut bucket_mgr = if !args.no_storage {
        let bucket_bytes = args
            .bucket_size_mb
            .max(1)
            .checked_mul(1024 * 1024)
            .unwrap_or(1024 * 1024 * 1024);
        let storage_config = BucketConfig {
            capacity_bytes: bucket_bytes,
            rotation_threshold_ratio: 0.90, // 90% threshold
            storage_dir: PathBuf::from(&args.storage_dir),
            max_compressed_total_bytes: 1024 * 1024 * 1024, // 1 GB max cumulative .gz archives
            max_compressed_buckets: 100,
        };
        match BucketManager::new(storage_config) {
            Ok(mgr) => Some(mgr),
            Err(e) => {
                eprintln!(
                    "[AVISO] No se pudo inicializar el gestor de almacenamiento: {}",
                    e
                );
                None
            }
        }
    } else {
        None
    };

    // Initialize Embedded Web Dashboard Server & Shared Dynamic Mode
    let (web_server, web_state, tuning_mode_arc, swap_config_arc) = WebServer::new(tuning_mode);
    if web_port > 0 {
        web_server.start(&web_ip.to_string(), web_port);
    }

    // Safe cache stream test generator if requested
    if args.test_stream {
        thread::spawn(|| {
            let mut data = vec![0u8; 64 * 1024 * 1024]; // 64 MB chunk
            for _ in 0..10 {
                thread::sleep(Duration::from_millis(800));
                for byte in data.iter_mut() {
                    *byte = byte.wrapping_add(1);
                }
            }
        });
    }

    if args.snapshot {
        // Sleep 1 second to calculate real delta
        thread::sleep(Duration::from_secs(1));
        let snap = proc_reader.take_snapshot(Some(&initial_snap));
        let classification = Classifier::classify(&snap);
        let simulation = SimulationEngine::evaluate(&snap, &classification);
        let hpc_state = hpc_estimator.process(&snap, classification.cache_health_score);
        validator.register_simulation(&snap, &simulation);

        if let Some(mgr) = bucket_mgr.as_mut() {
            let _ = mgr.record_sample(&snap, &classification, &simulation, Some(&hpc_state));
        }

        let bucket_status = bucket_mgr.as_ref().map(|m| m.status());

        WebServer::update_state(
            &web_state,
            &snap,
            &classification,
            &simulation,
            validator.stats(),
            validator.recent_history(5),
            bucket_status.as_ref(),
            Some(&hpc_state),
            None,
            &actuator.recent_adjustments(5),
            actuator.rollback_events.len(),
            tuning_mode,
            1,
        );

        Dashboard::render(
            &snap,
            &simulation,
            &validator,
            bucket_status.as_ref(),
            Some(&hpc_state),
            tuning_mode == TuningMode::DryRun,
            1,
        );
        return;
    }

    // Ctrl-C signal handling
    let running = Arc::new(AtomicBool::new(true));
    let r = running.clone();

    if let Err(e) = ctrlc::set_handler(move || {
        r.store(false, Ordering::SeqCst);
    }) {
        eprintln!(
            "[AVISO] No se pudo registrar el manejador de señales Ctrl-C: {}",
            e
        );
    }

    // Loop
    let mut prev_snap = Some(initial_snap);
    let mut iteration = 0;
    let mut snapshots_log = Vec::new();

    // Give 500ms before first render
    thread::sleep(Duration::from_millis(500));

    if args.daemon {
        println!("[CACHE-LINUX DAEMON] Ejecutándose en segundo plano...");
        println!("  └─ Modo de Operación: {:?}", tuning_mode);
        println!("  └─ Motor HPC Matemático: Filtro de Kalman & Control PID ACTIVO");
        println!(
            "  └─ Telemetría & Simulación: ACTIVA (cada {}s)",
            interval_secs
        );
        println!("  └─ Almacenamiento: 1024 MB por bucket (Auto-Zip 90%)");
        if web_port > 0 {
            let display_addr = SocketAddr::new(web::client_connect_ip(web_ip), web_port);
            println!("  └─ Web Dashboard: http://{}", display_addr);
        }
    }

    while running.load(Ordering::SeqCst) {
        iteration += 1;
        let snap = proc_reader.take_snapshot(prev_snap.as_ref());
        let classification = Classifier::classify(&snap);
        let simulation = SimulationEngine::evaluate(&snap, &classification);
        let hpc_state = hpc_estimator.process(&snap, classification.cache_health_score);

        // 1. Rollback Watchdog Check
        if let Some(rollback) = actuator.watchdog_check(&snap, iteration) {
            eprintln!(
                "\x1B[1;31m[ROLLBACK WATCHDOG]\x1B[0m Parámetro '{}' revertido a {} (Causa: {})",
                rollback.parameter, rollback.reverted_to, rollback.trigger_reason
            );
        }

        // 2. Self-Auditing of previous predictions against ground truth
        validator.verify_against_current(&snap);
        validator.register_simulation(&snap, &simulation);

        // 3. Record sample in 1024MB storage bucket with 90% auto-compression check & HPC RL tuples
        let rotation_event = if let Some(mgr) = bucket_mgr.as_mut() {
            match mgr.record_sample(&snap, &classification, &simulation, Some(&hpc_state)) {
                Ok(ev) => ev,
                Err(e) => {
                    eprintln!("[AVISO STORAGE] Error registrando muestra: {}", e);
                    None
                }
            }
        } else {
            None
        };

        let current_mode = *tuning_mode_arc
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let current_swap_cfg = *swap_config_arc
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        actuator.mode = current_mode;

        // 4. Safe Auto-Tuner & Kernel Actuator
        if current_mode != TuningMode::DryRun {
            for action in &simulation.proposed_actions {
                if let Err(e) = actuator.evaluate_and_apply_with_swap_config(
                    action,
                    &snap,
                    iteration,
                    &current_swap_cfg,
                ) {
                    eprintln!("[AVISO ACTUADOR] {}", e);
                }
            }
        }

        let bucket_status = bucket_mgr.as_ref().map(|m| m.status());

        // 5. Evaluate Neural Network TCN Forecast (+15s, +30s)
        let ai_predictions = tcn_model.as_ref().map(|m| {
            let feat_vec = vec![
                snap.memory.used_percent(),
                snap.memory.page_cache_kb() as f64,
                snap.memory.anon_pages_kb as f64,
                snap.memory.dirty_kb as f64,
                snap.psi.some.avg10,
                hpc_state.psi_some_filtered,
                hpc_state.anon_allocation_velocity_mb_s,
                hpc_state.anon_allocation_acceleration_mb_s2,
                hpc_state.pid_psi_control_signal,
                hpc_state.pid_dirty_control_signal,
                hpc_state.mathematical_workload_surge_risk,
                classification.cache_health_score,
                snap.psi_io.some.avg10,
                snap.psi_cpu.some.avg10,
                snap.delta.compact_stall_rate,
                snap.gpu.as_ref().map(|g| g.vram_used_mb).unwrap_or(0.0),
                0.0,
                simulation.proposed_actions.len() as f64,
            ];
            m.predict_quantiles(&feat_vec)
        });

        // 6. Update shared web server state
        WebServer::update_state(
            &web_state,
            &snap,
            &classification,
            &simulation,
            validator.stats(),
            validator.recent_history(5),
            bucket_status.as_ref(),
            Some(&hpc_state),
            ai_predictions.as_ref(),
            &actuator.recent_adjustments(5),
            actuator.rollback_events.len(),
            current_mode,
            iteration,
        );

        if !args.daemon {
            Dashboard::render(
                &snap,
                &simulation,
                &validator,
                bucket_status.as_ref(),
                Some(&hpc_state),
                current_mode == TuningMode::DryRun,
                iteration,
            );
        } else if let Some(rot) = rotation_event {
            println!(
                "[STORAGE ROTATION] Bucket #{:04} -> Comprimido a {:.2} KB ({:.1}% ahorro)",
                rot.bucket_id,
                rot.compressed_bytes as f64 / 1024.0,
                rot.compression_ratio_pct
            );
        }

        if args.export_json.is_some() {
            snapshots_log.push(serde_json::json!({
                "sample": iteration,
                "memory_used_pct": snap.memory.used_percent(),
                "page_cache_mb": snap.memory.page_cache_kb() / 1024,
                "psi_some_avg10": snap.psi.some.avg10,
                "psi_filtered": hpc_state.psi_some_filtered,
                "workload": format!("{:?}", classification.primary_type),
                "proposed_actions": simulation.proposed_actions.len(),
            }));
        }

        prev_snap = Some(snap);

        // Sleep in small increments so Ctrl-C responds immediately
        for _ in 0..interval_secs.saturating_mul(10) {
            if !running.load(Ordering::SeqCst) {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    // Flush and close active storage bucket
    if let Some(mut mgr) = bucket_mgr {
        if let Err(e) = mgr.flush_and_close() {
            eprintln!("[AVISO STORAGE] Error al cerrar bucket: {}", e);
        }
    }

    // Restore sysctl state on exit
    if let Err(e) = actuator.restore_initial_state() {
        eprintln!("[AVISO ACTUADOR] Error al restaurar sysctl inicial: {}", e);
    }

    if let Some(export_path) = args.export_json {
        match serde_json::to_string_pretty(&snapshots_log) {
            Ok(json_data) => match File::create(&export_path) {
                Ok(mut f) => {
                    if let Err(e) = f.write_all(json_data.as_bytes()) {
                        eprintln!("[ERROR EXPORT] Error escribiendo {}: {}", export_path, e);
                    } else {
                        println!(
                            "\n[CACHE-LINUX] Registro exportado exitosamente a {}",
                            export_path
                        );
                    }
                }
                Err(e) => {
                    eprintln!("[ERROR EXPORT] No se pudo crear {}: {}", export_path, e);
                }
            },
            Err(e) => {
                eprintln!("[ERROR EXPORT] Error serializando registro JSON: {}", e);
            }
        }
    }

    println!("\n[CACHE-LINUX] Proceso finalizado correctamente.");
}

fn print_custom_help() {
    println!("\x1B[1;36m==========================================================================================\x1B[0m");
    println!("\x1B[1;37m  🦀 CACHE-LINUX | CENTRO DE AYUDA Y GUÍA DE COMANDOS\x1B[0m");
    println!("\x1B[1;36m==========================================================================================\x1B[0m");
    println!("  Optimizador y Simulador Autónomo de RAM, Page Cache & Deep Learning para Linux");
    println!("\x1B[1;36m==========================================================================================\x1B[0m");
    println!("\n\x1B[1;33m🚀 COMANDOS PRINCIPALES:\x1B[0m\n");
    println!("  \x1B[1;32m1. CONFIGURACIÓN DINÁMICA EN CALIENTE (HOT-RELOAD):\x1B[0m");
    println!("     \x1B[1;36mcache-linux conf auto-tune=true\x1B[0m     Activa el modo SafeAutoTune en el daemon.");
    println!("     \x1B[1;36mcache-linux conf auto-tune=false\x1B[0m    Desactiva el auto-ajuste y pasa a modo sombra.");
    println!("     \x1B[1;36mcache-linux mode SafeAutoTune\x1B[0m       Cambia el modo directamente (SafeAutoTune/DryRun/ForceApply).");
    println!("     \x1B[1;36mcache-linux conf\x1B[0m                    Consulta la configuración y estado actual del daemon.");
    println!("     \x1B[1;36mcache-linux status\x1B[0m                  Muestra el resumen de telemetría y salud del daemon en vivo.");
    println!();
    println!("  \x1B[1;32m2. MONITOREO Y CENTRO DE CONTROL:\x1B[0m");
    println!("     \x1B[1;36mcache-linux\x1B[0m                         Inicia el panel interactivo en la terminal.");
    println!("     \x1B[1;36mcache-linux --daemon &\x1B[0m              Inicia el servicio en segundo plano (Web en 127.0.0.1:9190).");
    println!("     \x1B[1;36mcache-linux --web-addr 127.0.0.1 --web-port 9200\x1B[0m  Configura IP y puerto del Centro de Control Web.");
    println!("     \x1B[1;36mcache-linux --snapshot\x1B[0m              Toma una fotografía instantánea del sistema y sale.");
    println!();
    println!("  \x1B[1;32m3. PRECARGA Y GESTIÓN DE PAGE CACHE & SWAP:\x1B[0m
     \x1B[1;36mcache-linux swap-reclaim\x1B[0m            Evacúa y reclama proactivamente la Swap a memoria RAM física (0ms).
     \x1B[1;36mcache-linux --pin <ruta>\x1B[0m            Precarga una carpeta o archivo en RAM (posix_fadvise).
     \x1B[1;36mcache-linux --pin <ruta> --touch\x1B[0m    Precarga y toca físicamente las páginas (0 microsegundos).
     \x1B[1;36mcache-linux --evict <ruta>\x1B[0m          Desaloja limpiamente una ruta del Page Cache.
");
    println!();
    println!("  \x1B[1;32m4. PRUEBAS DE ESTRÉS Y RENDIMIENTO:\x1B[0m");
    println!("     \x1B[1;36mcache-linux --stress\x1B[0m                Inyecta ráfaga de 2 GB de memoria por 10s.");
    println!("     \x1B[1;36mcache-linux --stress --stress-mb 4096 --stress-duration 15\x1B[0m");
    println!("                                         Inyecta 4 GB de memoria por 15 segundos.");
    println!();
    println!("  \x1B[1;32m5. INTELIGENCIA ARTIFICIAL, CUANTILES & AUTO-ML (TCN):\x1B[0m");
    println!("     \x1B[1;36mcache-linux --train-ai\x1B[0m              Entrena la red TCN con pérdida Pinball (P10/P50/P90).");
    println!("     \x1B[1;36mcache-linux tune-ai\x1B[0m                 Ejecuta Auto-ML bayesiano para optimizar hiperparámetros.");
    println!("     \x1B[1;36mcache-linux tune-ai 20\x1B[0m              Evalúa 20 combinaciones óptimas de LR, L2 y Activaciones.");
    println!("     \x1B[1;36mcache-linux --backtest\x1B[0m              Audita y clasifica las cargas históricas del dataset (18 canales).");
    println!("     \x1B[1;36mcache-linux --backtest --export-csv datos.csv\x1B[0m");
    println!("                                         Exporta la matriz de 18 tensores a CSV.");
    println!();
    println!("  \x1B[1;32m6. SIMULADOR DIGITAL INTERACTIVO 'WHAT-IF':\x1B[0m");
    println!("     \x1B[1;36mcache-linux simulate\x1B[0m                Simula una compilación pesada de 4 GB por 30s.");
    println!("     \x1B[1;36mcache-linux simulate rust-build 8192\x1B[0m Simula una ráfaga de 8 GB proyectando RAM y Page Cache.");
    println!("     \x1B[1;36mcache-linux simulate video-render 12288\x1B[0m Simula renderizado de video 4K masivo.");
    println!();
    println!("  \x1B[1;32m7. CALIBRACIÓN DE HARDWARE & AUTO-AJUSTE SEGURO:\x1B[0m
     \x1B[1;36mcache-linux calibrate\x1B[0m               Mide latencia de almacenamiento y calcula Kp/Ki/Kd óptimos.
     \x1B[1;36msudo cache-linux --auto-tune\x1B[0m        Aplica micro-ajustes supervisados con rollback automático.
     \x1B[1;36mcache-linux conf auto-tune=true\x1B[0m     Activa o desactiva auto-tune en caliente.
     \x1B[1;36mcache-linux conf swap_margin_mb=1024\x1B[0m  Configura margen de seguridad de Swap en MB.

  \x1B[1;32m8. GESTOR DE SERVICIO SYSTEMD (BACKGROUND DAEMON):\x1B[0m
     \x1B[1;36msudo cache-linux service install\x1B[0m    Instala el servicio del sistema hardened con --auto-tune.
     \x1B[1;36mcache-linux service install\x1B[0m         Instala el servicio de usuario en modo sombra (--dry-run).
     \x1B[1;36mcache-linux service uninstall\x1B[0m       Detiene y desinstala el servicio systemd.
     \x1B[1;36mcache-linux service restart\x1B[0m         Reinicia el servicio del daemon.
     \x1B[1;36mcache-linux service status\x1B[0m          Muestra el estado del servicio en systemd.
     \x1B[1;36mcache-linux service stop/start\x1B[0m      Detiene o inicia manualmente el servicio.
");
    println!();
    println!("\x1B[1;33m🛠️ OPCIONES GENERALES Y VARIABLES DE ENTORNO:\x1B[0m");
    println!("     \x1B[1;37m--interval <SEG>\x1B[0m                    Intervalo de muestreo en segundos (por defecto: 2s).");
    println!("     \x1B[1;37m--storage-dir <DIR>\x1B[0m                 Directorio de los buckets de datos (por defecto: ./telemetry_data).");
    println!("     \x1B[1;37m--bucket-size-mb <MB>\x1B[0m               Límite por bucket antes de auto-comprimir (por defecto: 1024 MB).");
    println!("     \x1B[1;37m--no-storage\x1B[0m                        Desactiva la escritura de telemetría en disco.");
    println!("     \x1B[1;37m--web-addr <ADDR> / --web-port <P>\x1B[0m  Endpoint HTTP (env: CACHE_LINUX_WEB_ADDR, CACHE_LINUX_WEB_PORT).");
    println!("     \x1B[1;37mCACHE_LINUX_WEB_TOKEN\x1B[0m               Token Bearer opcional para mutaciones HTTP POST.");
    println!();
    println!("\x1B[1;33m🌐 ACCESO WEB:\x1B[0m");
    println!("     Abre tu navegador en \x1B[1;36mhttp://127.0.0.1:9190\x1B[0m mientras el daemon esté activo.");
    println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedRemoteArgs {
    web_addr: Option<String>,
    web_port: Option<u16>,
    positionals: Vec<String>,
}

fn is_remote_verb(cmd: &str) -> bool {
    matches!(
        cmd,
        "conf"
            | "config"
            | "set"
            | "mode"
            | "swap-reclaim"
            | "reclaim-swap"
            | "flush-swap"
            | "status"
            | "estado"
            | "service"
            | "servicio"
            | "simulate"
            | "simular"
            | "tune-ai"
            | "auto-ml"
            | "tune-system"
            | "calibrate"
            | "calibrar"
    )
}

fn parse_remote_args(raw_args: &[String]) -> Result<ParsedRemoteArgs, String> {
    let mut web_addr = None;
    let mut web_port = None;
    let mut positionals = Vec::new();
    let mut iter = raw_args.iter().skip(1);

    while let Some(arg) = iter.next() {
        if let Some(val) = arg.strip_prefix("--web-addr=") {
            web_addr = Some(val.to_string());
        } else if arg == "--web-addr" {
            let val = iter
                .next()
                .ok_or_else(|| "Falta el valor para --web-addr".to_string())?;
            web_addr = Some(val.clone());
        } else if let Some(val) = arg.strip_prefix("--web-port=") {
            let parsed = val
                .parse::<u16>()
                .map_err(|e| format!("Puerto inválido en --web-port='{}': {}", val, e))?;
            web_port = Some(parsed);
        } else if arg == "--web-port" {
            let val = iter
                .next()
                .ok_or_else(|| "Falta el valor para --web-port".to_string())?;
            let parsed = val
                .parse::<u16>()
                .map_err(|e| format!("Puerto inválido en --web-port='{}': {}", val, e))?;
            web_port = Some(parsed);
        } else {
            positionals.push(arg.clone());
        }
    }

    Ok(ParsedRemoteArgs {
        web_addr,
        web_port,
        positionals,
    })
}

fn quote_systemd_arg(arg: &str) -> String {
    let mut escaped = String::with_capacity(arg.len() + 2);
    escaped.push('"');
    for ch in arg.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '$' => escaped.push_str("$$"),
            _ => escaped.push(ch),
        }
    }
    escaped.push('"');
    escaped
}

fn root_service_protect_home(exe_path: &str) -> &'static str {
    if exe_path.starts_with("/home/") || exe_path.starts_with("/root/") {
        "read-only"
    } else {
        "yes"
    }
}

fn run_systemctl(is_root: bool, args: &[&str]) -> Result<(), String> {
    let mut cmd = std::process::Command::new("systemctl");
    if !is_root {
        cmd.arg("--user");
    }
    let status = cmd
        .args(args)
        .status()
        .map_err(|e| format!("No se pudo ejecutar systemctl {}: {}", args.join(" "), e))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "systemctl {} falló con código {:?}",
            args.join(" "),
            status.code()
        ))
    }
}

fn send_daemon_http(
    addr: IpAddr,
    port: u16,
    method: &str,
    path: &str,
    body_json: Option<&str>,
) -> Result<serde_json::Value, String> {
    if port == 0 {
        return Err("El servidor web está desactivado (--web-port=0)".to_string());
    }
    let connect_addr = SocketAddr::new(web::client_connect_ip(addr), port);
    let mut stream =
        std::net::TcpStream::connect_timeout(&connect_addr, Duration::from_millis(1500)).map_err(
            |e| {
                format!(
                    "No se pudo conectar con el daemon en {}: {}",
                    connect_addr, e
                )
            },
        )?;

    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));

    let auth_header = std::env::var(web::ENV_WEB_TOKEN)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|t| format!("Authorization: Bearer {}\r\n", t))
        .unwrap_or_default();

    let body = body_json.unwrap_or("");
    let request = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\n{}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        method, path, connect_addr, auth_header, body.len(), body
    );

    stream
        .write_all(request.as_bytes())
        .map_err(|e| format!("Error al enviar solicitud: {}", e))?;
    stream
        .flush()
        .map_err(|e| format!("Error al vaciar stream: {}", e))?;

    let mut response_bytes = Vec::new();
    stream
        .read_to_end(&mut response_bytes)
        .map_err(|e| format!("Error al leer respuesta: {}", e))?;

    let resp_str = String::from_utf8_lossy(&response_bytes);
    if let Some(pos) = resp_str.find("\r\n\r\n") {
        let body_str = &resp_str[pos + 4..];
        serde_json::from_str::<serde_json::Value>(body_str)
            .map_err(|e| format!("Respuesta JSON inválida: {}", e))
    } else {
        Err("Respuesta HTTP no válida".to_string())
    }
}

fn handle_remote_control(raw_args: &[String]) -> bool {
    let parsed = match parse_remote_args(raw_args) {
        Ok(p) => p,
        Err(e) => {
            if raw_args.iter().skip(1).any(|a| is_remote_verb(a)) {
                eprintln!("\x1B[1;31m[ERROR CLI]\x1B[0m {}", e);
                return true;
            }
            return false;
        }
    };

    let Some(cmd) = parsed.positionals.first().map(String::as_str) else {
        return false;
    };
    if !is_remote_verb(cmd) {
        return false;
    }

    let (web_ip, web_port) =
        match web::resolve_web_endpoint(parsed.web_addr.as_deref(), parsed.web_port) {
            Ok(ep) => ep,
            Err(e) => {
                eprintln!("\x1B[1;31m[ERROR WEB CONFIG]\x1B[0m {}", e);
                return true;
            }
        };
    let display_url = format!(
        "http://{}",
        SocketAddr::new(web::client_connect_ip(web_ip), web_port)
    );

    if cmd == "conf" || cmd == "config" || cmd == "set" {
        let sub_arg = parsed.positionals.get(1).map(String::as_str);
        if sub_arg.is_none() || sub_arg == Some("get") || sub_arg == Some("status") {
            // Query current config
            println!("\x1B[1;36m==========================================================================================\x1B[0m");
            println!(
                "\x1B[1;37m  ⚙️  CACHE-LINUX | CONFIGURACIÓN DINÁMICA DEL DAEMON EN VIVO\x1B[0m"
            );
            println!("\x1B[1;36m==========================================================================================\x1B[0m");
            match send_daemon_http(web_ip, web_port, "GET", "/api/config", None) {
                Ok(json) => {
                    let mode = json["tuning_mode"].as_str().unwrap_or("Desconocido");
                    let auto_tune = json["auto_tune"].as_bool().unwrap_or(false);
                    let dry_run = json["dry_run"].as_bool().unwrap_or(true);
                    let it = json["iteration"].as_u64().unwrap_or(0);
                    let ram = json["self_ram_mb"].as_f64().unwrap_or(0.0);
                    let cache = json["page_cache_gb"].as_f64().unwrap_or(0.0);
                    let swap_cfg = &json["swap_config"];
                    let swap_margin_mb = swap_cfg["safety_margin_mb"].as_f64().unwrap_or(1536.0);
                    let swap_ratio = swap_cfg["safety_margin_ratio"].as_f64().unwrap_or(0.15);
                    let swap_psi_io = swap_cfg["max_psi_io"].as_f64().unwrap_or(7.5);

                    println!("  • Modo de Operación Activo:  \x1B[1;32m{}\x1B[0m", mode);
                    println!(
                        "  • Auto-Tune Habilitado:      \x1B[1;33m{}\x1B[0m",
                        if auto_tune {
                            "true (SafeAutoTune)"
                        } else {
                            "false"
                        }
                    );
                    println!(
                        "  • Modo Sombra (Dry Run):     \x1B[1;37m{}\x1B[0m",
                        dry_run
                    );
                    println!("  • Muestra / Iteración:       #{}", it);
                    println!("  • Consumo RAM del Daemon:    {:.2} MB", ram);
                    println!("  • Page Cache Protegido:      {:.2} GB", cache);
                    println!(
                        "  • Margen Seguridad Swap:     \x1B[1;36m{:.0} MB (o {:.1}% RAM Total)\x1B[0m",
                        swap_margin_mb, swap_ratio * 100.0
                    );
                    println!(
                        "  • Límite PSI I/O Swap:       \x1B[1;36m{:.1}%\x1B[0m",
                        swap_psi_io
                    );
                    println!(
                        "  • Panel Web Dashboard:       \x1B[1;36m{}\x1B[0m",
                        display_url
                    );
                    println!("\x1B[1;36m------------------------------------------------------------------------------------------\x1B[0m");
                    println!("  💡 Comandos rápidos para modificar en caliente:");
                    println!("     \x1B[1;33mcache-linux conf auto-tune=true\x1B[0m       (Activa Auto-Ajuste seguro)");
                    println!("     \x1B[1;33mcache-linux conf swap_margin_mb=1024\x1B[0m  (Personaliza margen de Swap)");
                    println!("     \x1B[1;33mcache-linux conf swap_max_psi_io=8.0\x1B[0m  (Ajusta tolerancia de I/O)");
                    println!("     \x1B[1;33mcache-linux swap-reclaim\x1B[0m              (Evacúa Swap a RAM física)");
                }
                Err(e) => {
                    eprintln!(
                        "\x1B[1;31m[ERROR]\x1B[0m No se pudo comunicar con el daemon: {}",
                        e
                    );
                    eprintln!("  Asegúrate de que el daemon esté activo (sistema o usuario): \x1B[1;36msystemctl status cache-linux.service\x1B[0m");
                }
            }
            println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
            return true;
        }

        // We have key=value or mode
        let arg = &parsed.positionals[1];
        let (key, value) = if let Some((k, v)) = arg.split_once('=') {
            (k.trim(), v.trim())
        } else if parsed.positionals.len() >= 3 {
            (parsed.positionals[1].trim(), parsed.positionals[2].trim())
        } else {
            ("mode", arg.trim())
        };

        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("\x1B[1;37m  ⚙️  CACHE-LINUX | APLICANDO CAMBIO EN CALIENTE (HOT-RELOAD)\x1B[0m");
        println!("\x1B[1;36m==========================================================================================\x1B[0m");

        let body = serde_json::json!({
            "key": key,
            "value": value
        })
        .to_string();

        match send_daemon_http(web_ip, web_port, "POST", "/api/config", Some(&body)) {
            Ok(resp) => {
                if resp["success"].as_bool().unwrap_or(false) {
                    println!(
                        "  \x1B[1;32m✓ {}\x1B[0m",
                        resp["message"]
                            .as_str()
                            .unwrap_or("Configuración actualizada")
                    );
                    println!("  • Parámetro:       \x1B[1;33m{}={}\x1B[0m", key, value);
                    println!(
                        "  • Modo Resultante: \x1B[1;32m{}\x1B[0m",
                        resp["tuning_mode"].as_str().unwrap_or("")
                    );
                    println!(
                        "  • Auto-Tune:       \x1B[1;37m{}\x1B[0m",
                        resp["auto_tune"].as_bool().unwrap_or(false)
                    );
                } else {
                    eprintln!(
                        "  \x1B[1;31m✗ Error:\x1B[0m {}",
                        resp["error"].as_str().unwrap_or("Fallo al aplicar")
                    );
                }
            }
            Err(e) => {
                eprintln!(
                    "  \x1B[1;31m✗ No se pudo conectar con el daemon en ejecución:\x1B[0m {}",
                    e
                );
                eprintln!("  Para iniciar el daemon: \x1B[1;36msystemctl --user start cache-linux.service\x1B[0m (o \x1B[1;36msudo systemctl start cache-linux.service\x1B[0m)");
            }
        }
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
        return true;
    }

    if cmd == "mode" {
        let Some(target_mode) = parsed.positionals.get(1) else {
            eprintln!("Uso: cache-linux mode <SafeAutoTune | DryRun | ForceApply>");
            return true;
        };
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("\x1B[1;37m  ⚡ CACHE-LINUX | CAMBIO DE MODO EN CALIENTE\x1B[0m");
        println!("\x1B[1;36m==========================================================================================\x1B[0m");

        let body = serde_json::json!({
            "mode": target_mode
        })
        .to_string();

        match send_daemon_http(web_ip, web_port, "POST", "/api/mode", Some(&body)) {
            Ok(resp) => {
                if resp["success"].as_bool().unwrap_or(false) {
                    println!(
                        "  \x1B[1;32m✓ {}\x1B[0m",
                        resp["message"].as_str().unwrap_or("Modo actualizado")
                    );
                    println!(
                        "  • Modo Activo: \x1B[1;32m{}\x1B[0m",
                        resp["tuning_mode"].as_str().unwrap_or("")
                    );
                } else {
                    eprintln!(
                        "  \x1B[1;31m✗ Error:\x1B[0m {}",
                        resp["error"].as_str().unwrap_or("Modo inválido")
                    );
                }
            }
            Err(e) => {
                eprintln!(
                    "  \x1B[1;31m✗ No se pudo conectar con el daemon:\x1B[0m {}",
                    e
                );
            }
        }
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
        return true;
    }

    if cmd == "swap-reclaim" || cmd == "reclaim-swap" || cmd == "flush-swap" {
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("\x1B[1;37m  🔄 CACHE-LINUX | RECLAMACIÓN PROACTIVA DE SWAP A MEMORIA RAM FÍSICA\x1B[0m");
        println!("\x1B[1;36m==========================================================================================\x1B[0m");

        // Try via running daemon first
        if let Ok(resp) = send_daemon_http(web_ip, web_port, "POST", "/api/swap-reclaim", None) {
            if resp["success"].as_bool().unwrap_or(false) {
                println!(
                    "  \x1B[1;32m{}\x1B[0m",
                    resp["message"]
                        .as_str()
                        .unwrap_or("Swap reclamada exitosamente.")
                );
                println!(
                    "  • Tiempo de Operación: \x1B[1;36m{:.2} ms\x1B[0m",
                    resp["elapsed_ms"].as_f64().unwrap_or(0.0)
                );
            } else {
                eprintln!(
                    "  \x1B[1;31m✗ Error:\x1B[0m {}",
                    resp["error"].as_str().unwrap_or("Fallo en la operación.")
                );
            }
        } else {
            // Local direct execution
            let mut proc_reader = ProcReader::new();
            let snap = proc_reader.take_snapshot(None);
            let safety = actuator::swap::SwapReclaimEngine::evaluate_safety(&snap);
            if !safety.is_safe {
                eprintln!(
                    "  \x1B[1;31m✗ Guardarraíl de seguridad denegado:\x1B[0m {}",
                    safety.reason
                );
                println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
                return true;
            }

            if !actuator::KernelActuator::has_kernel_tuning_privilege() {
                eprintln!("  \x1B[1;31m✗ Se requieren privilegios de administrador (sudo o CAP_SYS_ADMIN) para ejecutar swapoff/swapon:\x1B[0m");
                eprintln!("     \x1B[1;33msudo cache-linux swap-reclaim\x1B[0m");
                println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
                return true;
            }

            match actuator::swap::SwapReclaimEngine::execute_reclaim(&snap) {
                Ok(res) => {
                    println!("  \x1B[1;32m{}\x1B[0m", res.message);
                    println!(
                        "  • Tiempo de Operación: \x1B[1;36m{:.2} ms\x1B[0m",
                        res.elapsed_ms
                    );
                }
                Err(e) => {
                    eprintln!("  \x1B[1;31m✗ Error al ejecutar:\x1B[0m {}", e);
                }
            }
        }

        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
        return true;
    }

    if cmd == "status" || cmd == "estado" {
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("\x1B[1;37m  📊 CACHE-LINUX | ESTADO DEL DAEMON EN VIVO\x1B[0m");
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        match send_daemon_http(web_ip, web_port, "GET", "/api/status", None) {
            Ok(d) => {
                println!(
                    "  • Iteración / Muestra:      #{}",
                    d["iteration"].as_u64().unwrap_or(0)
                );
                println!(
                    "  • Modo de Operación:        \x1B[1;32m{}\x1B[0m",
                    d["tuning_mode"].as_str().unwrap_or("")
                );
                println!(
                    "  • Carga Diagnosticada:      \x1B[1;33m{}\x1B[0m",
                    d["workload_type"].as_str().unwrap_or("")
                );
                println!(
                    "  • Salud del Page Cache:     \x1B[1;32m{:.1}/100\x1B[0m",
                    d["cache_health_score"].as_f64().unwrap_or(0.0)
                );
                println!(
                    "  • RAM en Uso / Total:       {:.2} / {:.2} GB",
                    d["mem_used_gb"].as_f64().unwrap_or(0.0),
                    d["mem_total_gb"].as_f64().unwrap_or(0.0)
                );
                println!(
                    "  • Page Cache:               \x1B[1;36m{:.2} GB\x1B[0m",
                    d["page_cache_gb"].as_f64().unwrap_or(0.0)
                );
                println!(
                    "  • Presión PSI (Memory/IO):  Memory: {:.2}% | I/O: {:.2}%",
                    d["psi_some_avg10"].as_f64().unwrap_or(0.0),
                    d["psi_io_some_avg10"].as_f64().unwrap_or(0.0)
                );
                println!(
                    "  • Rollbacks de Seguridad:   {}",
                    d["rollback_count"].as_u64().unwrap_or(0)
                );
                println!(
                    "  • Huella RAM del Daemon:    {:.2} MB",
                    d["self_ram_mb"].as_f64().unwrap_or(0.0)
                );
            }
            Err(e) => {
                eprintln!(
                    "  \x1B[1;31m✗ Daemon no responde en {}\x1B[0m: {}",
                    display_url, e
                );
            }
        }
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
        return true;
    }

    if cmd == "service" || cmd == "servicio" {
        let action = parsed
            .positionals
            .get(1)
            .map(String::as_str)
            .unwrap_or("status");
        println!("\x1B[1;36m==========================================================================================\x1B[0m");
        println!("\x1B[1;37m  🛠️  CACHE-LINUX | GESTOR AUTOMÁTICO DE SERVICIO SYSTEMD\x1B[0m");
        println!("\x1B[1;36m==========================================================================================\x1B[0m");

        let is_root = actuator::KernelActuator::is_root();
        let (systemd_dir, data_dir) = if is_root {
            (
                PathBuf::from("/etc/systemd/system"),
                PathBuf::from("/var/lib/cache-linux"),
            )
        } else {
            let Some(home) = resolve_home_dir() else {
                eprintln!("  \x1B[1;31m✗ Variable de entorno HOME no definida; no se puede gestionar el servicio de usuario.\x1B[0m");
                println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
                return true;
            };
            (
                home.join(".config").join("systemd").join("user"),
                home.join(".local").join("share").join("cache-linux"),
            )
        };
        let service_path = systemd_dir.join("cache-linux.service");
        let telemetry_dir = data_dir.join("telemetry");
        let model_path = data_dir.join("memory_tcn_model.json");

        match action {
            "install" | "instalar" => {
                let current_exe = match std::env::current_exe() {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!(
                            "  \x1B[1;31m✗ No se pudo determinar la ruta del ejecutable actual: {}\x1B[0m",
                            e
                        );
                        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
                        return true;
                    }
                };

                if let Err(e) = std::fs::create_dir_all(&systemd_dir) {
                    eprintln!(
                        "  \x1B[1;31m✗ Error creando {}: {}\x1B[0m",
                        systemd_dir.display(),
                        e
                    );
                    println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
                    return true;
                }
                if let Err(e) = std::fs::create_dir_all(&telemetry_dir) {
                    eprintln!(
                        "  \x1B[1;31m✗ Error creando {}: {}\x1B[0m",
                        telemetry_dir.display(),
                        e
                    );
                    println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
                    return true;
                }

                let exe_str = current_exe.to_string_lossy();
                let protect_home = root_service_protect_home(&exe_str);
                let exe_q = quote_systemd_arg(&exe_str);
                let data_dir_raw = data_dir.to_string_lossy().replace(['\n', '\r'], "");
                let telem_q = quote_systemd_arg(&telemetry_dir.to_string_lossy());
                let model_q = quote_systemd_arg(&model_path.to_string_lossy());

                let unit_content = if is_root {
                    format!(
                        "[Unit]\nDescription=Cache-Linux: Autonomous Memory & Page Cache Optimizer\nAfter=network.target\n\n[Service]\nType=simple\nWorkingDirectory={data_dir}\nStateDirectory=cache-linux\nExecStart={exe} --daemon --auto-tune --storage-dir {telem} --model-path {model}\nRestart=always\nRestartSec=5\nLimitNOFILE=65535\nStandardOutput=journal\nStandardError=journal\nCapabilityBoundingSet=CAP_SYS_ADMIN CAP_DAC_OVERRIDE\nNoNewPrivileges=yes\nProtectSystem=strict\nProtectHome={protect_home}\nPrivateTmp=yes\nProtectKernelModules=yes\nProtectKernelLogs=yes\nProtectControlGroups=yes\nLockPersonality=yes\nRestrictRealtime=yes\nRestrictSUIDSGID=yes\nRestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX\nReadWritePaths=/proc/sys/vm /var/lib/cache-linux\n\n[Install]\nWantedBy=multi-user.target\n",
                        data_dir = data_dir_raw,
                        exe = exe_q,
                        telem = telem_q,
                        model = model_q,
                        protect_home = protect_home,
                    )
                } else {
                    format!(
                        "[Unit]\nDescription=Cache-Linux Autonomous Memory Optimizer Daemon (Shadow Mode)\nAfter=network.target\n\n[Service]\nType=simple\nWorkingDirectory={data_dir}\nExecStart={exe} --daemon --dry-run --storage-dir {telem} --model-path {model}\nRestart=always\nRestartSec=5\nLimitNOFILE=65535\nStandardOutput=journal\nStandardError=journal\n\n[Install]\nWantedBy=default.target\n",
                        data_dir = data_dir_raw,
                        exe = exe_q,
                        telem = telem_q,
                        model = model_q,
                    )
                };

                if let Err(e) = std::fs::write(&service_path, unit_content) {
                    eprintln!(
                        "  \x1B[1;31m✗ No se pudo escribir en {}: {}\x1B[0m",
                        service_path.display(),
                        e
                    );
                } else if let Err(e) = run_systemctl(is_root, &["daemon-reload"]) {
                    eprintln!("  \x1B[1;31m✗ Error recargando systemd: {}\x1B[0m", e);
                } else if let Err(e) =
                    run_systemctl(is_root, &["enable", "--now", "cache-linux.service"])
                {
                    eprintln!(
                        "  \x1B[1;31m✗ Archivo creado en {} pero falló enable/start: {}\x1B[0m",
                        service_path.display(),
                        e
                    );
                } else {
                    println!("  \x1B[1;32m✓ Servicio instalado y activado exitosamente:\x1B[0m");
                    println!(
                        "  • Unidad creada en:      \x1B[1;36m{}\x1B[0m",
                        service_path.display()
                    );
                    println!(
                        "  • Binario configurado:   \x1B[1;36m{}\x1B[0m",
                        current_exe.display()
                    );
                    if is_root {
                        println!(
                            "  • Modo por defecto:      \x1B[1;33m--daemon --auto-tune (sistema hardened)\x1B[0m"
                        );
                    } else {
                        println!(
                            "  • Modo por defecto:      \x1B[1;33m--daemon --dry-run (usuario sin privilegios)\x1B[0m"
                        );
                        println!(
                            "  • Nota de permisos:      Para auto-ajuste del kernel ejecuta \x1B[1;36msudo cache-linux service install\x1B[0m"
                        );
                    }
                    println!(
                        "  • Panel Web activo en:   \x1B[1;32m{}\x1B[0m",
                        display_url
                    );
                }
            }
            "uninstall" | "desinstalar" => {
                let mut errs = Vec::new();
                if let Err(e) = run_systemctl(is_root, &["stop", "cache-linux.service"]) {
                    errs.push(e);
                }
                if let Err(e) = run_systemctl(is_root, &["disable", "cache-linux.service"]) {
                    errs.push(e);
                }
                match std::fs::remove_file(&service_path) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => errs.push(format!(
                        "Error eliminando {}: {}",
                        service_path.display(),
                        e
                    )),
                }
                if let Err(e) = run_systemctl(is_root, &["daemon-reload"]) {
                    errs.push(e);
                }
                if errs.is_empty() {
                    println!(
                        "  \x1B[1;32m✓ Servicio desinstalado y detenido correctamente ({}).\x1B[0m",
                        service_path.display()
                    );
                } else {
                    eprintln!(
                        "  \x1B[1;33m⚠ Desinstalación completada con avisos:\x1B[0m {}",
                        errs.join("; ")
                    );
                }
            }
            "restart" | "reiniciar" => {
                match run_systemctl(is_root, &["restart", "cache-linux.service"]) {
                    Ok(()) => println!("  \x1B[1;32m✓ Servicio reiniciado exitosamente.\x1B[0m"),
                    Err(e) => eprintln!("  \x1B[1;31m✗ {}\x1B[0m", e),
                }
            }
            "stop" | "detener" => match run_systemctl(is_root, &["stop", "cache-linux.service"]) {
                Ok(()) => println!("  \x1B[1;32m✓ Servicio detenido exitosamente.\x1B[0m"),
                Err(e) => eprintln!("  \x1B[1;31m✗ {}\x1B[0m", e),
            },
            "start" | "iniciar" => {
                match run_systemctl(is_root, &["start", "cache-linux.service"]) {
                    Ok(()) => println!("  \x1B[1;32m✓ Servicio iniciado exitosamente.\x1B[0m"),
                    Err(e) => eprintln!("  \x1B[1;31m✗ {}\x1B[0m", e),
                }
            }
            _ => {
                if let Err(e) = run_systemctl(is_root, &["status", "cache-linux.service"]) {
                    eprintln!("  \x1B[1;33m[ESTADO SYSTEMD]\x1B[0m {}", e);
                }
            }
        }
        println!("\x1B[1;36m==========================================================================================\x1B[0m\n");
        return true;
    }

    if cmd == "simulate" || cmd == "simular" {
        let workload = parsed
            .positionals
            .get(1)
            .cloned()
            .unwrap_or_else(|| "rust-build".to_string());
        let surge_mb = parsed
            .positionals
            .get(2)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4096);

        let user_model =
            resolve_home_dir().map(|h| h.join(".local/share/cache-linux/memory_tcn_model.json"));
        let tcn_model = user_model
            .as_deref()
            .and_then(|p| ai::tcn::MemoryTcnModel::load_from_file(p).ok())
            .or_else(|| {
                ai::tcn::MemoryTcnModel::load_from_file(Path::new("memory_tcn_model.json")).ok()
            });

        let sim_cfg = simulation::whatif::WhatIfConfig {
            workload_name: workload,
            surge_mb,
            duration_s: 30,
            simulated_threads: 16,
        };
        simulation::whatif::WhatIfSimulator::run(&sim_cfg, tcn_model.as_ref());
        return true;
    }

    if cmd == "tune-ai" || cmd == "auto-ml" {
        let trials = parsed
            .positionals
            .get(1)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(15);
        let storage_dir = resolve_home_dir()
            .map(|h| h.join(".local/share/cache-linux/telemetry"))
            .unwrap_or_else(|| PathBuf::from("./telemetry_data"));
        if let Err(e) = ai::tuning::AiHyperparameterTuner::run_auto_ml(&storage_dir, trials) {
            eprintln!("\x1B[1;31m[ERROR AUTO-ML]\x1B[0m {}", e);
        }
        return true;
    }

    if cmd == "tune-system" || cmd == "calibrate" || cmd == "calibrar" {
        actuator::tuning::SystemHardwareCalibrator::calibrate();
        return true;
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_remote_args_parses_web_port_and_addr_before_and_after_cmd() {
        let after = [
            "cache-linux",
            "status",
            "--web-port",
            "9210",
            "--web-addr",
            "::1",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect::<Vec<_>>();
        let parsed_after = parse_remote_args(&after).unwrap();
        assert_eq!(parsed_after.web_port, Some(9210));
        assert_eq!(parsed_after.web_addr.as_deref(), Some("::1"));
        assert_eq!(parsed_after.positionals, vec!["status"]);

        let before = ["cache-linux", "--web-port=9210", "conf", "auto-tune=true"]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        let parsed_before = parse_remote_args(&before).unwrap();
        assert_eq!(parsed_before.web_port, Some(9210));
        assert_eq!(parsed_before.web_addr, None);
        assert_eq!(parsed_before.positionals, vec!["conf", "auto-tune=true"]);
    }

    #[test]
    fn test_quote_systemd_arg_handles_spaces_and_specials() {
        assert_eq!(
            quote_systemd_arg("/opt/my apps/$bin/cache\"linux\\v2"),
            r#""/opt/my apps/$$bin/cache\"linux\\v2""#
        );
    }

    #[test]
    fn test_root_service_protect_home() {
        assert_eq!(
            root_service_protect_home("/home/alice/.local/bin/cache-linux"),
            "read-only"
        );
        assert_eq!(
            root_service_protect_home("/root/.local/bin/cache-linux"),
            "read-only"
        );
        assert_eq!(
            root_service_protect_home("/usr/local/bin/cache-linux"),
            "yes"
        );
    }
}
