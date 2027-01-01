//! Finding the GPU library and NVIDIA's cuBLAS, and fetching cuBLAS once.
//!
//! cuBLAS is about 500 MB, so no package carries it. It is looked for in ATSE_CUBLAS_DIR, next to the engine, in the folder
//! [`prepare`] writes to, and last where the system looks. Nothing is ever downloaded unless the program calls [`prepare`].

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use sha2::{Digest, Sha256};

use crate::{Error, Result};

/// NVIDIA's own package on the Python index: address, bytes, SHA-256. The file is refused when it is not exactly this one.
#[cfg(all(windows, target_arch = "x86_64"))]
const PACKAGE: Option<(&str, u64, &str)> = Some((
    "https://files.pythonhosted.org/packages/a9/c8/1cffcc871945b15f841dc38b0667cc9c47581e355765f6a334e5718bdf5f/nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl",
    382_714_188,
    "d588500dea1bbb55139862456cfb9d869c984ffd408a28f04351a47f19eec3b0",
));
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PACKAGE: Option<(&str, u64, &str)> = Some((
    "https://files.pythonhosted.org/packages/04/00/2e4c5fea10635a4c722f5d6e6b854ab6846ece521c0f78c6fe873a84e937/nvidia_cublas-13.11.0.59-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl",
    401_110_711,
    "f174229685d908a1c98313d1ac6c9acb7e5072d6c8c3830c237deb8ea3789ad8",
));
#[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "linux", target_arch = "x86_64"))))]
const PACKAGE: Option<(&str, u64, &str)> = None;

/// The files' names start and end like this; cuBLAS needs the first one, so it is loaded first.
#[cfg(windows)]
const PARTS: [(&str, &str); 2] = [("cublasLt64_13", ".dll"), ("cublas64_13", ".dll")];
#[cfg(not(windows))]
const PARTS: [(&str, &str); 2] = [("libcublasLt.so.13", ""), ("libcublas.so.13", "")];

static ENGINE_DIR: OnceLock<PathBuf> = OnceLock::new();
static DONE: AtomicU64 = AtomicU64::new(0);

/// The GPU library lies in `dir`, unless ATSE_CUDA_LIB names another.
pub fn use_libraries_in(dir: &Path) {
    let _ = ENGINE_DIR.set(dir.to_path_buf());
    let lib = dir.join(if cfg!(windows) { "atse_cuda.dll" } else { "libatse_cuda.so" });
    if std::env::var_os("ATSE_CUDA_LIB").is_none() && lib.is_file() {
        std::env::set_var("ATSE_CUDA_LIB", &lib);
    }
}

/// Where [`prepare`] keeps cuBLAS: ~/.atse/lib.
fn own_folder() -> Option<PathBuf> {
    let home = std::env::var_os("USERPROFILE").filter(|_| cfg!(windows)).or_else(|| std::env::var_os("HOME"))?;
    Some(Path::new(&home).join(".atse").join("lib"))
}

/// Both files of cuBLAS in `dir`, the one to load first first.
fn both_in(dir: &Path) -> Option<[PathBuf; 2]> {
    let names: Vec<String> = fs::read_dir(dir).ok()?.flatten().filter_map(|e| e.file_name().into_string().ok()).collect();
    let find = |(start, end): (&str, &str)| {
        // on Linux the same library has several names (links): the shortest
        let n = names.iter().filter(|n| n.starts_with(start) && n.ends_with(end)).min_by_key(|n| n.len())?;
        Some(dir.join(n))
    };
    Some([find(PARTS[0])?, find(PARTS[1])?])
}

fn found() -> Option<[PathBuf; 2]> {
    let named = std::env::var_os("ATSE_CUBLAS_DIR").map(PathBuf::from);
    [named, ENGINE_DIR.get().cloned(), own_folder()].into_iter().flatten().find_map(|d| both_in(&d))
}

/// The GPU library, ready to use.
pub(crate) fn gpu() -> Result<Arc<atse_cuda::Cuda>> {
    // its first failure is remembered for the whole program, so look for cuBLAS before the first try
    static LOADED: Mutex<bool> = Mutex::new(false);
    let mut loaded = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
    if !*loaded {
        let files = found();
        if let Some(files) = &files {
            files.iter().try_for_each(|f| load(f))?;
        } else if !in_system() {
            return Err(Error::engine(
                "NVIDIA's cuBLAS is not on this computer. Call prepare() once (about 380 MB from NVIDIA's package), run \
                 `atse-engine prepare`, or set ATSE_CUBLAS_DIR to a folder that holds it",
            ));
        }
        *loaded = true;
    }
    drop(loaded);
    atse_cuda::Cuda::load().map_err(Error::engine)
}

/// Load by full path and keep: the GPU library asks for it by name and then gets this one.
fn load(path: &Path) -> Result<()> {
    let bad = |e: libloading::Error| Error::engine(format!("cannot load {}: {e}", path.display()));
    // SAFETY: NVIDIA's own library; its initialization has no requirements. It is never unloaded.
    unsafe {
        #[cfg(windows)]
        let lib = {
            use libloading::os::windows::{Library, LOAD_WITH_ALTERED_SEARCH_PATH};
            Library::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH).map_err(bad)?
        };
        #[cfg(not(windows))]
        let lib = {
            use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
            Library::open(Some(path), RTLD_NOW | RTLD_GLOBAL).map_err(bad)?
        };
        std::mem::forget(lib);
    }
    Ok(())
}

/// The system finds cuBLAS by itself (a CUDA toolkit is installed), or the GPU library has it next to it.
fn in_system() -> bool {
    let beside = std::env::var_os("ATSE_CUDA_LIB").map(PathBuf::from).and_then(|p| both_in(p.parent()?));
    if let Some(files) = beside {
        return files.iter().all(|f| load(f).is_ok());
    }
    let names = if cfg!(windows) { ["cublasLt64_13.dll", "cublas64_13.dll"] } else { ["libcublasLt.so.13", "libcublas.so.13"] };
    // SAFETY: as in `load`.
    names.iter().all(|n| unsafe { libloading::Library::new(n) }.map(std::mem::forget).is_ok())
}

/// How much of the download [`prepare`] has done: 0-100.
pub fn prepare_progress() -> u32 {
    let total = PACKAGE.map_or(1, |p| p.1);
    (DONE.load(Ordering::Relaxed).min(total) * 100 / total) as u32
}

/// Make sure cuBLAS is there: fetches it from NVIDIA's package, once per user, to ~/.atse/lib. Returns at once when it is there.
/// NVIDIA's terms for cuBLAS apply; they are written next to it.
pub fn prepare() -> Result<()> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    if found().is_some() {
        DONE.store(u64::MAX, Ordering::Relaxed);
        return Ok(());
    }
    let (url, size, sha) = PACKAGE.ok_or_else(|| Error::engine("there is no cuBLAS for this kind of computer"))?;
    let dir = own_folder().ok_or_else(|| Error::engine("this user has no home folder: set ATSE_CUBLAS_DIR"))?;
    let bad = |e: std::io::Error| Error::engine(format!("{}: {e}", dir.display()));
    fs::create_dir_all(&dir).map_err(bad)?;
    // a name of its own: another program may be fetching at the same moment
    let part = dir.join(format!("cublas-{}.part", std::process::id()));
    let done = fetch(url, size, sha, &part).and_then(|()| unpack(&part, &dir));
    let _ = fs::remove_file(&part);
    done?;
    match both_in(&dir) {
        Some(_) => Ok(()),
        None => Err(Error::engine("NVIDIA's package did not hold cuBLAS")),
    }
}

fn fetch(url: &str, size: u64, sha: &str, to: &Path) -> Result<()> {
    let bad = |e: String| Error::engine(format!("cannot fetch cuBLAS: {e}"));
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(20))
        .timeout_read(std::time::Duration::from_secs(60))
        .try_proxy_from_env(true)
        .build();
    let mut from = agent.get(url).call().map_err(|e| bad(e.to_string()))?.into_reader().take(size + 1);
    let (mut file, mut hash, mut buf, mut n) = (File::create(to).map_err(|e| bad(e.to_string()))?, Sha256::new(), vec![0; 1 << 20], 0u64);
    DONE.store(0, Ordering::Relaxed);
    loop {
        let got = from.read(&mut buf).map_err(|e| bad(e.to_string()))?;
        if got == 0 {
            break;
        }
        hash.update(&buf[..got]);
        file.write_all(&buf[..got]).map_err(|e| bad(e.to_string()))?;
        n += got as u64;
        DONE.store(n, Ordering::Relaxed);
    }
    if n != size || format!("{:x}", hash.finalize()) != sha {
        return Err(bad("the file is not complete or not the expected one; nothing was installed".into()));
    }
    Ok(())
}

/// The two libraries and NVIDIA's license out of the package, each complete before it gets its name.
fn unpack(package: &Path, dir: &Path) -> Result<()> {
    let bad = |e: String| Error::engine(format!("cannot unpack cuBLAS: {e}"));
    let mut zip = zip::ZipArchive::new(File::open(package).map_err(|e| bad(e.to_string()))?).map_err(|e| bad(e.to_string()))?;
    for i in 0..zip.len() {
        let mut f = zip.by_index(i).map_err(|e| bad(e.to_string()))?;
        let name = f.name().rsplit('/').next().unwrap_or_default().to_string();
        let library = PARTS.iter().any(|(start, end)| name.starts_with(start) && name.ends_with(end));
        let license = name.eq_ignore_ascii_case("license.txt") || name.eq_ignore_ascii_case("license");
        if !library && !license {
            continue;
        }
        let name = if license { "NVIDIA-cuBLAS-LICENSE.txt".to_string() } else { name };
        let part = dir.join(format!("{name}-{}.part", std::process::id()));
        let written = File::create(&part).and_then(|mut to| std::io::copy(&mut f, &mut to)).map(drop);
        // another program may have put it there meanwhile, and be using it
        let placed = written.and_then(|()| fs::rename(&part, dir.join(&name)).or_else(|e| if dir.join(&name).is_file() { Ok(()) } else { Err(e) }));
        let _ = fs::remove_file(&part);
        placed.map_err(|e| bad(e.to_string()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_only_what_is_needed() {
        let dir = std::env::temp_dir().join(format!("atse-cublas-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let package = dir.join("p.whl");
        let mut z = zip::ZipWriter::new(File::create(&package).unwrap());
        let names: Vec<String> = PARTS.iter().map(|(a, b)| format!("{a}{b}")).collect();
        for n in [&format!("nvidia/cu13/bin/{}", names[0]), &format!("nvidia/cu13/bin/{}", names[1]), "../../outside.dll", "x.dist-info/License.txt"] {
            z.start_file(n.to_string(), zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(n.as_bytes()).unwrap();
        }
        z.finish().unwrap();
        assert!(both_in(&dir).is_none());
        unpack(&package, &dir).unwrap();
        assert_eq!(both_in(&dir).unwrap(), [dir.join(&names[0]), dir.join(&names[1])]);
        assert!(dir.join("NVIDIA-cuBLAS-LICENSE.txt").is_file());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 4);
        // no address answers here: nothing may be left behind as if it were complete
        let part = dir.join("n.part");
        assert!(fetch("http://127.0.0.1:9/none", 1, "00", &part).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }
}
