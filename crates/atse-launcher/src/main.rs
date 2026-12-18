//! ATSE Local's desktop executable (2026-12-18): `ATSE.exe` on Windows, `ATSE.app/Contents/MacOS/ATSE` on macOS,
//! `atse-app` on Linux. It finds the Python environment ATSE was installed into and starts the app in it:
//!
//!   ATSE                          the desktop app (its own window; the browser when there is no window toolkit)
//!   ATSE --port 8800 --browser    the app on http://127.0.0.1:8800 in the web browser
//!   ATSE --port 8800 --no-open    only serve it on http://127.0.0.1:8800 (open it from any browser on this PC)
//!   ATSE atse://open?model=...    what the OS runs for an atse:// link (the app asks before downloading)
//!
//! Python is looked for: $ATSE_PYTHON; atse-python.txt next to this file (or in ../Resources: the macOS bundle);
//! then, going up from this file, a virtual environment (pyvenv.cfg) at
//! Scripts/pythonw.exe | bin/python3, also inside venv/ or .venv/ (the installers put this file next to venv/);
//! then the installers' default folder (%LOCALAPPDATA%\atse, $ATSE_INSTALL_DIR or ~/.local/share/atse).
//! The standard library only: no dependencies.
#![cfg_attr(windows, windows_subsystem = "windows")]

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(windows)]
const PY: &[&str] = &["Scripts/pythonw.exe", "venv/Scripts/pythonw.exe", ".venv/Scripts/pythonw.exe"];
#[cfg(not(windows))]
const PY: &[&str] = &["bin/python3", "venv/bin/python3", ".venv/bin/python3"];

/// `p` is the interpreter of a virtual environment (its pyvenv.cfg two levels up), so /usr/bin/python3 never counts.
fn in_venv(p: &Path) -> bool {
    p.is_file() && p.parent().and_then(Path::parent).is_some_and(|root| root.join("pyvenv.cfg").is_file())
}

fn default_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = env::var_os("ATSE_INSTALL_DIR") {
        v.push(PathBuf::from(d));
    }
    #[cfg(windows)]
    if let Some(d) = env::var_os("LOCALAPPDATA") {
        v.push(PathBuf::from(d).join("atse"));
    }
    #[cfg(not(windows))]
    if let Some(h) = env::var_os("HOME") {
        v.push(PathBuf::from(h).join(".local/share/atse"));
    }
    v
}

pub fn find_python(exe: &Path) -> Option<PathBuf> {
    if let Some(p) = env::var_os("ATSE_PYTHON").map(PathBuf::from) {
        if p.is_file() {
            return Some(p);
        }
    }
    // `atse desktop install` writes the environment's python next to a copied program (the macOS app bundle in
    // ~/Applications cannot find it by going up): atse-python.txt beside it, or in ../Resources for a bundle
    if let Some(dir) = exe.parent() {
        for f in [dir.join("atse-python.txt"), dir.join("../Resources/atse-python.txt")] {
            if let Ok(t) = std::fs::read_to_string(&f) {
                let p = PathBuf::from(t.trim());
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    let bases = exe.ancestors().skip(1).take(8).map(Path::to_path_buf).chain(default_dirs());
    for base in bases {
        for rel in PY {
            let c = base.join(rel);
            if in_venv(&c) {
                return Some(c);
            }
        }
    }
    None
}

/// The command-line arguments after the program name -> the arguments after `python -m atse_local`.
pub fn app_args(args: &[String]) -> Vec<String> {
    // macOS Finder used to add -psn_0_12345; drop it
    let args: Vec<String> = args.iter().filter(|a| !a.starts_with("-psn_")).cloned().collect();
    if let Some(url) = args.first().filter(|a| a.to_ascii_lowercase().starts_with("atse:")) {
        return vec!["open-url".into(), url.clone()];
    }
    let mut v = vec!["app".to_string()];
    v.extend(args);
    v
}

#[cfg(windows)]
fn log_path() -> Option<PathBuf> {
    let home = env::var_os("ATSE_HOME").map(PathBuf::from).or_else(|| {
        env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(|h| PathBuf::from(h).join(".atse"))
    })?;
    let d = home.join("logs");
    std::fs::create_dir_all(&d).ok()?;
    Some(d.join("app-launch.log"))
}

#[cfg(windows)]
fn alert(msg: &str) {
    #[link(name = "user32")]
    extern "system" {
        fn MessageBoxW(hwnd: *mut core::ffi::c_void, text: *const u16, caption: *const u16, kind: u32) -> i32;
    }
    let w = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
    let (t, c) = (w(msg), w("ATSE"));
    // SAFETY: both strings are NUL-terminated UTF-16 that live across the call; MB_OK | MB_ICONERROR
    unsafe { MessageBoxW(std::ptr::null_mut(), t.as_ptr(), c.as_ptr(), 0x10) };
}

#[cfg(not(windows))]
fn alert(msg: &str) {
    eprintln!("ATSE: {msg}");
    // started from a desktop (no terminal): show it too, with whatever the system has
    let shown = if cfg!(target_os = "macos") {
        let m = msg.replace('\\', "\\\\").replace('"', "\\\"");
        Command::new("osascript").args(["-e", &format!("display alert \"ATSE\" message \"{m}\" as critical")]).status()
    } else {
        Command::new("zenity").args(["--error", "--title=ATSE", "--text", msg]).status()
            .or_else(|_| Command::new("notify-send").args(["ATSE", msg]).status())
    };
    let _ = shown;
}

const NOT_FOUND: &str = "ATSE's Python environment was not found next to this program or in the install folder. \
Reinstall ATSE with the desktop app (Windows: install.ps1 -App; Linux / macOS: install.sh --app), or set \
ATSE_PYTHON to the environment's python.";

fn main() {
    let exe = env::current_exe().map(|p| p.canonicalize().unwrap_or(p)).unwrap_or_default();
    let Some(py) = find_python(&exe) else {
        alert(NOT_FOUND);
        std::process::exit(2);
    };
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cmd = Command::new(&py);
    cmd.arg("-m").arg("atse_local").args(app_args(&args));
    run(cmd, &py);
}

#[cfg(not(windows))]
fn run(mut cmd: Command, py: &Path) {
    use std::os::unix::process::CommandExt;
    // replace this process: the terminal (if any) keeps the app's output and Ctrl+C
    let e = cmd.exec();
    alert(&format!("could not start {}: {e}", py.display()));
    std::process::exit(1);
}

#[cfg(windows)]
fn run(mut cmd: Command, py: &Path) {
    use std::io::Read;
    // no console here (GUI program): the app's messages go to a log, shown if it stops at once
    let log = log_path();
    if let Some(l) = log.as_ref().and_then(|p| std::fs::File::create(p).ok()) {
        if let Ok(l2) = l.try_clone() {
            cmd.stdout(l).stderr(l2);
        }
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            alert(&format!("could not start {}: {e}", py.display()));
            std::process::exit(1);
        }
    };
    // an app that dies in its first seconds (broken install, missing package) is reported, not silent
    for _ in 0..150 {                                 // 15 s: the window toolkit starts after the server
        std::thread::sleep(std::time::Duration::from_millis(100));
        if let Ok(Some(st)) = child.try_wait() {
            if !st.success() {
                let mut tail = String::new();
                if let Some(mut f) = log.as_ref().and_then(|p| std::fs::File::open(p).ok()) {
                    let _ = f.read_to_string(&mut tail);
                }
                let tail: String = tail.lines().rev().take(12).collect::<Vec<_>>().into_iter().rev()
                    .collect::<Vec<_>>().join("\n");
                alert(&format!("ATSE stopped ({st}).\n\n{tail}"));
                std::process::exit(1);
            }
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_map_to_the_app_or_a_link() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(app_args(&[]), s(&["app"]));
        assert_eq!(app_args(&s(&["--port", "8800", "--no-open"])), s(&["app", "--port", "8800", "--no-open"]));
        assert_eq!(app_args(&s(&["ATSE://open?model=a/b"])), s(&["open-url", "ATSE://open?model=a/b"]));
        assert_eq!(app_args(&s(&["-psn_0_123"])), s(&["app"]));
    }

    #[test]
    fn finds_the_venv_next_to_the_program_and_not_a_system_python() {
        let t = env::temp_dir().join(format!("atse-launcher-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&t);
        let py = t.join("venv").join(PY[0]);
        std::fs::create_dir_all(py.parent().unwrap()).unwrap();
        std::fs::write(&py, b"").unwrap();
        let exe = t.join("bin").join("atse-app");
        assert_eq!(find_python(&exe), None.or_else(|| default_dirs_hit()), "no pyvenv.cfg: not a venv");
        std::fs::write(t.join("venv").join("pyvenv.cfg"), b"home = x\n").unwrap();
        assert_eq!(find_python(&exe), Some(py.clone()));
        // the macOS bundle inside the install folder: ATSE.app/Contents/MacOS/ATSE
        assert_eq!(find_python(&t.join("ATSE.app/Contents/MacOS/ATSE")), Some(py));
        let _ = std::fs::remove_dir_all(&t);
    }

    /// what find_python returns on this machine when nothing is next to the program (an installed ATSE)
    fn default_dirs_hit() -> Option<PathBuf> {
        if env::var_os("ATSE_PYTHON").is_some() {
            return env::var_os("ATSE_PYTHON").map(PathBuf::from).filter(|p| p.is_file());
        }
        default_dirs().into_iter().flat_map(|b| PY.iter().map(move |r| b.join(r))).find(|c| in_venv(c))
    }
}
