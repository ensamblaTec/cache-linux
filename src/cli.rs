use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "cache-linux",
    author = "Ensamblatec",
    version = env!("CARGO_PKG_VERSION"),
    about = "Optimizador y Simulador Digital de RAM y Page Cache para Linux en Rust",
    after_help = "Ejecuta 'cache-linux help' para la guía rápida y subcomandos en vivo (status, conf, mode, swap-reclaim, service)."
)]
pub struct CliArgs {
    /// Intervalo de muestreo en segundos
    #[arg(short, long, default_value_t = 2)]
    pub interval: u64,

    /// Forzar modo sombra / simulación (comportamiento por defecto si no se indica --auto-tune ni --apply)
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,

    /// Activar Modo de Auto-Ajuste Seguro Supervisado (aplica micro-ajustes acotados con rollback automático)
    #[arg(long, default_value_t = false)]
    pub auto_tune: bool,

    /// Aplicar optimizaciones reales en caliente al kernel (requiere sudo)
    #[arg(long, default_value_t = false)]
    pub apply: bool,

    /// Tomar un solo análisis instantáneo y salir
    #[arg(short, long, default_value_t = false)]
    pub snapshot: bool,

    /// Exportar el historial de telemetría y predicciones a un archivo JSON
    #[arg(long)]
    pub export_json: Option<String>,

    /// Ejecutar una prueba de estrés segura para validar la detección de contaminación de caché
    #[arg(long, default_value_t = false)]
    pub test_stream: bool,

    /// Tamaño límite del bucket/bloque de almacenamiento en Megabytes (por defecto: 1024 MB)
    #[arg(long, default_value_t = 1024)]
    pub bucket_size_mb: u64,

    /// Directorio para almacenar los buckets de telemetría y comprimidos
    #[arg(long, default_value = "./telemetry_data")]
    pub storage_dir: String,

    /// Desactivar el gestor de almacenamiento en disco / buckets
    #[arg(long, default_value_t = false)]
    pub no_storage: bool,

    /// Precargar y fijar archivo o directorio en Page Cache (RAM de alta velocidad)
    #[arg(long)]
    pub pin: Option<String>,

    /// Desalojar limpiamente archivo o directorio del Page Cache (POSIX_FADV_DONTNEED)
    #[arg(long)]
    pub evict: Option<String>,

    /// Tocar físicamente cada página de 4KB al fijar en RAM para residencia inmediata
    #[arg(long, default_value_t = false)]
    pub touch: bool,

    /// Ejecutar prueba de estrés de memoria controlada para validar la respuesta del motor en vivo
    #[arg(long, default_value_t = false)]
    pub stress: bool,

    /// Cantidad de memoria a inyectar en la prueba de estrés en MB (por defecto: 2048 MB = 2 GB)
    #[arg(long, default_value_t = 2048)]
    pub stress_mb: usize,

    /// Duración en segundos para sostener la prueba de estrés (por defecto: 10)
    #[arg(long, default_value_t = 10)]
    pub stress_duration: u64,

    /// Ejecutar análisis retrospectivo (Backtesting) sobre el dataset histórico de telemetría
    #[arg(long, default_value_t = false)]
    pub backtest: bool,

    /// Entrenar red neuronal TCN (Deep Learning) sobre el dataset de telemetría acumulado
    #[arg(long, default_value_t = false)]
    pub train_ai: bool,

    /// Número de épocas para el entrenamiento de la red neuronal (por defecto: 50)
    #[arg(long, default_value_t = 50)]
    pub epochs: usize,

    /// Tasa de aprendizaje (Learning Rate) para el optimizador Adam (por defecto: 0.005)
    #[arg(long, default_value_t = 0.005)]
    pub lr: f64,

    /// Ruta para exportar o cargar los pesos del modelo TCN
    #[arg(long, default_value = "memory_tcn_model.json")]
    pub model_path: String,

    /// Ruta del archivo CSV donde exportar el dataset de matrices para entrenamiento de IA/GPU
    #[arg(long)]
    pub export_csv: Option<String>,

    /// Ejecutar validación completa del ciclo de vida de almacenamiento (rotación 90%, compresión y límite 1GB)
    #[arg(long, default_value_t = false)]
    pub validate_storage: bool,

    /// Dirección de escucha del dashboard web (por defecto: 127.0.0.1, o env CACHE_LINUX_WEB_ADDR)
    #[arg(long, value_name = "ADDR")]
    pub web_addr: Option<String>,

    /// Puerto del dashboard web integrado (por defecto: 9190, usa 0 para desactivar, o env CACHE_LINUX_WEB_PORT)
    #[arg(long, value_name = "PORT")]
    pub web_port: Option<u16>,

    /// Ejecutar en modo daemon silencioso (sin refrescar terminal ANSI, ideal para segundo plano)
    #[arg(long, default_value_t = false)]
    pub daemon: bool,

    /// Ejecutar simulador digital interactivo 'What-If'
    #[arg(long, default_value_t = false)]
    pub simulate: bool,

    /// Tipo de carga de trabajo a simular (rust-build, video-render, db-surge, memory-leak)
    #[arg(long, default_value = "rust-build")]
    pub simulate_workload: String,

    /// Cantidad de RAM a simular en MB (por defecto: 4096 MB)
    #[arg(long, default_value_t = 4096)]
    pub simulate_surge_mb: usize,

    /// Duración de la simulación What-If en segundos (por defecto: 30)
    #[arg(long, default_value_t = 30)]
    pub simulate_duration: usize,

    /// Hilos de cómputo concurrentes para la simulación
    #[arg(long, default_value_t = 16)]
    pub simulate_threads: usize,

    /// Ejecutar optimizador Auto-ML de hiperparámetros para la red TCN
    #[arg(long, default_value_t = false)]
    pub tune_ai: bool,

    /// Número de ensayos para la búsqueda de hiperparámetros (por defecto: 15)
    #[arg(long, default_value_t = 15)]
    pub tune_trials: usize,

    /// Ejecutar calibración y diagnóstico de parámetros óptimos de hardware y kernel
    #[arg(long, default_value_t = false)]
    pub tune_system: bool,
}
