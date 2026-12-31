//! Windows: embed the ATSE icon and version information in ATSE.exe (rc.exe from the Windows SDK, linked as a .res;
//! no build dependencies). Elsewhere nothing: macOS takes the icon from the app bundle, Linux from the .desktop file.
use std::env;
use std::path::PathBuf;

fn main() {
    let ico = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("../../python/atse_local/app/static/atse.ico");
    println!("cargo:rerun-if-changed={}", ico.display());
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let Some(rc) = find_rc() else {
        println!("cargo:warning=rc.exe (Windows SDK) not found: ATSE.exe builds without its icon");
        return;
    };
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ver = env::var("CARGO_PKG_VERSION").unwrap();
    let nums: Vec<u32> = ver.split(|c: char| !c.is_ascii_digit()).filter_map(|x| x.parse().ok()).take(3).collect();
    let (a, b, c) = (nums.first().copied().unwrap_or(0), nums.get(1).copied().unwrap_or(0), nums.get(2).copied().unwrap_or(0));
    let ico_s = ico.canonicalize().unwrap_or(ico).display().to_string().replace('\\', "\\\\")
        .trim_start_matches("\\\\\\\\?\\\\").to_string();
    let rc_src = format!(r#"1 ICON "{ico_s}"
1 VERSIONINFO
FILEVERSION {a},{b},{c},0
PRODUCTVERSION {a},{b},{c},0
FILEOS 0x40004
FILETYPE 0x1
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904b0"
    BEGIN
      VALUE "CompanyName", "ATSE"
      VALUE "FileDescription", "ATSE Local"
      VALUE "FileVersion", "{ver}"
      VALUE "InternalName", "ATSE"
      VALUE "LegalCopyright", "Copyright (c) 2026 The ATSE authors, MIT License"
      VALUE "OriginalFilename", "ATSE.exe"
      VALUE "ProductName", "ATSE Local"
      VALUE "ProductVersion", "{ver}"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
"#);
    let src = out.join("atse.rc");
    let res = out.join("atse.res");
    std::fs::write(&src, rc_src).unwrap();
    let st = std::process::Command::new(&rc).arg("/nologo").arg("/fo").arg(&res).arg(&src).status();
    match st {
        Ok(s) if s.success() => println!("cargo:rustc-link-arg-bins={}", res.display()),
        _ => println!("cargo:warning=rc.exe failed: ATSE.exe builds without its icon"),
    }
}

fn find_rc() -> Option<PathBuf> {
    if let Some(p) = env::var_os("RC").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(p);
    }
    let root = PathBuf::from(env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".into()))
        .join(r"Windows Kits\10\bin");
    let mut vers: Vec<PathBuf> = std::fs::read_dir(&root).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.join(r"x64\rc.exe").is_file()).collect();
    vers.sort();
    vers.pop().map(|v| v.join(r"x64\rc.exe"))
}
