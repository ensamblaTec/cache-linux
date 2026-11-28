use std::collections::HashSet;
use std::fs;
#[cfg(any(target_os = "linux", test))]
use std::fs::File;
use std::io;
#[cfg(target_os = "linux")]
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::time::Instant;

const MAX_TRAVERSAL_DEPTH: usize = 64;

#[cfg(target_os = "linux")]
const POSIX_FADV_WILLNEED: i32 = 3;
#[cfg(all(target_os = "linux", not(target_arch = "s390x")))]
const POSIX_FADV_DONTNEED: i32 = 4;
#[cfg(all(target_os = "linux", target_arch = "s390x"))]
const POSIX_FADV_DONTNEED: i32 = 6;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

#[derive(Debug, Clone, Default)]
pub struct PreloadResult {
    pub files_pinned: usize,
    pub total_bytes_pinned: u64,
    pub elapsed_ms: f64,
    #[allow(dead_code)]
    pub paths_processed: Vec<PathBuf>,
}

#[derive(Debug, Clone, Default)]
pub struct EvictResult {
    pub files_evicted: usize,
    pub total_bytes_evicted: u64,
    pub elapsed_ms: f64,
}

pub struct CachePreloader;

impl CachePreloader {
    pub fn pin_path(target: &Path, touch_pages: bool) -> Result<PreloadResult, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (target, touch_pages);
            Err("CachePreloader (posix_fadvise) no está soportado en esta plataforma.".to_string())
        }

        #[cfg(target_os = "linux")]
        {
            if fs::symlink_metadata(target).is_err() {
                return Err(format!("La ruta especificada no existe: {:?}", target));
            }

            let start = Instant::now();
            let mut result = PreloadResult::default();

            let files = Self::collect_files(target)?;
            for file_path in &files {
                match Self::pin_single_file(file_path, touch_pages) {
                    Ok(bytes) => {
                        result.files_pinned += 1;
                        result.total_bytes_pinned += bytes;
                        result.paths_processed.push(file_path.clone());
                    }
                    Err(e) => {
                        eprintln!("[AVISO PRELOADER] No se pudo fijar {:?}: {}", file_path, e);
                    }
                }
            }

            result.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            Ok(result)
        }
    }

    pub fn evict_path(target: &Path) -> Result<EvictResult, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = target;
            Err("CachePreloader (posix_fadvise) no está soportado en esta plataforma.".to_string())
        }

        #[cfg(target_os = "linux")]
        {
            if fs::symlink_metadata(target).is_err() {
                return Err(format!("La ruta especificada no existe: {:?}", target));
            }

            let start = Instant::now();
            let mut result = EvictResult::default();

            let files = Self::collect_files(target)?;
            for file_path in &files {
                match Self::evict_single_file(file_path) {
                    Ok(bytes) => {
                        result.files_evicted += 1;
                        result.total_bytes_evicted += bytes;
                    }
                    Err(e) => {
                        eprintln!(
                            "[AVISO PRELOADER] No se pudo desalojar {:?}: {}",
                            file_path, e
                        );
                    }
                }
            }

            result.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            Ok(result)
        }
    }

    #[allow(dead_code)]
    fn pin_single_file(path: &Path, touch: bool) -> io::Result<u64> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (path, touch);
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "posix_fadvise no soportado en esta plataforma",
            ))
        }

        #[cfg(target_os = "linux")]
        {
            let mut file = File::open(path)?;
            let metadata = file.metadata()?;
            let len = metadata.len();
            if len == 0 {
                return Ok(0);
            }

            let len_i64 = i64::try_from(len).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, "Archivo excede i64::MAX")
            })?;

            let fd = file.as_raw_fd();
            let ret = unsafe { posix_fadvise(fd, 0, len_i64, POSIX_FADV_WILLNEED) };
            if ret != 0 {
                return Err(io::Error::from_raw_os_error(ret));
            }

            if touch {
                // Touch every 4 KB page to guarantee physical residence in RAM
                let mut buf = [0u8; 4096];
                loop {
                    let n = file.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                }
            }

            Ok(len)
        }
    }

    #[allow(dead_code)]
    fn evict_single_file(path: &Path) -> io::Result<u64> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = path;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "posix_fadvise no soportado en esta plataforma",
            ))
        }

        #[cfg(target_os = "linux")]
        {
            let file = File::open(path)?;
            let metadata = file.metadata()?;
            let len = metadata.len();
            if len == 0 {
                return Ok(0);
            }

            let len_i64 = i64::try_from(len).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, "Archivo excede i64::MAX")
            })?;

            let fd = file.as_raw_fd();
            let ret = unsafe { posix_fadvise(fd, 0, len_i64, POSIX_FADV_DONTNEED) };
            if ret != 0 {
                return Err(io::Error::from_raw_os_error(ret));
            }

            Ok(len)
        }
    }

    #[cfg(unix)]
    #[allow(dead_code)]
    fn collect_files(target: &Path) -> Result<Vec<PathBuf>, String> {
        let meta = fs::symlink_metadata(target)
            .map_err(|e| format!("No se pudo inspeccionar {:?}: {}", target, e))?;
        if meta.file_type().is_symlink() {
            return Err(format!("No se permiten enlaces simbólicos: {:?}", target));
        }

        let mut files = Vec::new();
        if meta.file_type().is_file() {
            files.push(target.to_path_buf());
            return Ok(files);
        }

        if meta.file_type().is_dir() {
            let mut visited_dirs = HashSet::new();
            visited_dirs.insert((meta.dev(), meta.ino()));
            Self::visit_dir_recursive_unix(target, &mut files, 0, &mut visited_dirs)
                .map_err(|e| format!("Error al recorrer directorio {:?}: {}", target, e))?;
        }

        Ok(files)
    }

    #[cfg(unix)]
    #[allow(dead_code)]
    fn visit_dir_recursive_unix(
        dir: &Path,
        files: &mut Vec<PathBuf>,
        depth: usize,
        visited_dirs: &mut HashSet<(u64, u64)>,
    ) -> io::Result<()> {
        if depth >= MAX_TRAVERSAL_DEPTH {
            return Ok(());
        }
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.filter_map(|e| e.ok()) {
                let path = entry.path();
                let meta = match fs::symlink_metadata(&path) {
                    Ok(m) => m,
                    Err(_) => continue,
                };
                let ft = meta.file_type();
                if ft.is_symlink() {
                    continue;
                }
                if ft.is_file() {
                    files.push(path);
                } else if ft.is_dir() && visited_dirs.insert((meta.dev(), meta.ino())) {
                    let _ = Self::visit_dir_recursive_unix(&path, files, depth + 1, visited_dirs);
                }
            }
        }
        Ok(())
    }

    #[cfg(not(unix))]
    #[allow(dead_code)]
    fn collect_files(target: &Path) -> Result<Vec<PathBuf>, String> {
        let meta = fs::symlink_metadata(target)
            .map_err(|e| format!("No se pudo inspeccionar {:?}: {}", target, e))?;
        if meta.file_type().is_symlink() {
            return Err(format!("No se permiten enlaces simbólicos: {:?}", target));
        }

        let mut files = Vec::new();
        if meta.file_type().is_file() {
            files.push(target.to_path_buf());
            return Ok(files);
        }

        if meta.file_type().is_dir() {
            let mut visited_dirs = HashSet::new();
            if let Ok(canon) = fs::canonicalize(target) {
                visited_dirs.insert(canon);
            }
            Self::visit_dir_recursive_non_unix(target, &mut files, 0, &mut visited_dirs)
                .map_err(|e| format!("Error al recorrer directorio {:?}: {}", target, e))?;
        }

        Ok(files)
    }

    #[cfg(not(unix))]
    #[allow(dead_code)]
    fn visit_dir_recursive_non_unix(
        dir: &Path,
        files: &mut Vec<PathBuf>,
        depth: usize,
        visited_dirs: &mut HashSet<PathBuf>,
    ) -> io::Result<()> {
        if depth >= MAX_TRAVERSAL_DEPTH {
            return Ok(());
        }
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.filter_map(|e| e.ok()) {
                let path = entry.path();
                let meta = match fs::symlink_metadata(&path) {
                    Ok(m) => m,
                    Err(_) => continue,
                };
                let ft = meta.file_type();
                if ft.is_symlink() {
                    continue;
                }
                if ft.is_file() {
                    files.push(path);
                } else if ft.is_dir()
                    && fs::canonicalize(&path)
                        .ok()
                        .is_some_and(|canon| visited_dirs.insert(canon))
                {
                    let _ =
                        Self::visit_dir_recursive_non_unix(&path, files, depth + 1, visited_dirs);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "cache_linux_preloader_{}_{}_{}",
            label,
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn test_collect_files_ignores_symlink_cycles() {
        let root = unique_temp_dir("cycle");
        let sub = root.join("sub");
        fs::create_dir_all(&sub).expect("create test dirs");
        let real_file = sub.join("data.bin");
        fs::write(&real_file, b"hello cache").expect("write test file");

        #[cfg(unix)]
        std::os::unix::fs::symlink(&root, sub.join("loop")).expect("create cyclic symlink");

        let files = CachePreloader::collect_files(&root).expect("collect_files should succeed");
        assert_eq!(files, vec![real_file]);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_collect_files_respects_max_depth() {
        let root = unique_temp_dir("depth");
        let mut cur = root.clone();
        for i in 0..68 {
            cur = cur.join(format!("d{}", i));
        }
        fs::create_dir_all(&cur).expect("create deep directory chain");
        let deep_file = cur.join("too_deep.bin");
        fs::write(&deep_file, b"deep").expect("write deep file");

        let shallow_file = root.join("shallow.bin");
        fs::write(&shallow_file, b"shallow").expect("write shallow file");

        let files = CachePreloader::collect_files(&root).expect("collect_files should terminate");
        assert!(files.contains(&shallow_file));
        assert!(!files.contains(&deep_file));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_pin_and_evict_regular_file() {
        let root = unique_temp_dir("pin_evict");
        fs::create_dir_all(&root).expect("create temp dir");
        let file_path = root.join("payload.bin");
        {
            let mut f = File::create(&file_path).expect("create payload");
            f.write_all(&[0xABu8; 8192]).expect("write 8KB");
        }

        let pin_res = CachePreloader::pin_path(&file_path, true);
        let evict_res = CachePreloader::evict_path(&file_path);

        #[cfg(target_os = "linux")]
        {
            let p = pin_res.expect("pin_path should succeed on Linux");
            assert_eq!(p.files_pinned, 1);
            assert_eq!(p.total_bytes_pinned, 8192);
            assert_eq!(p.paths_processed, vec![file_path]);

            let e = evict_res.expect("evict_path should succeed on Linux");
            assert_eq!(e.files_evicted, 1);
            assert_eq!(e.total_bytes_evicted, 8192);
        }

        #[cfg(not(target_os = "linux"))]
        {
            assert!(pin_res.is_err());
            assert!(evict_res.is_err());
        }

        let _ = fs::remove_dir_all(&root);
    }
}
