//! The C interface (include/atse_engine.h). No panic may cross into the caller's language: each function catches it.

use std::cell::RefCell;
use std::ffi::{c_char, c_int, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, Once, PoisonError};
use std::time::Duration;

use atse_engine_core::{devices, use_libraries_in, Error, Kind, Model, Options, Piece, Request, Result, Stream};

pub struct AtseModel(Model);

pub struct AtseStream {
    stream: Stream,
    /// what atse_next gave last
    text: Mutex<CString>,
}

thread_local! {
    static LAST: RefCell<CString> = RefCell::new(CString::default());
}

/// Text for C. The models can write a zero byte, which would cut the text: it is left out.
fn cstring(s: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| CString::new(s.replace('\0', "")).expect("no zero byte left"))
}

fn fail(e: &Error) -> c_int {
    LAST.with(|l| *l.borrow_mut() = cstring(&e.message));
    match e.kind {
        Kind::Invalid => -1,
        Kind::License => -2,
        Kind::Busy => -3,
        Kind::Engine => -4,
    }
}

fn guard<T>(f: impl FnOnce() -> Result<T>) -> std::result::Result<T, c_int> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r.map_err(|e| fail(&e)),
        Err(p) => {
            let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            Err(fail(&Error::new(Kind::Engine, format!("internal error: {}", why.unwrap_or_default()))))
        }
    }
}

fn string_or_null(r: std::result::Result<String, c_int>) -> *mut c_char {
    r.map_or(std::ptr::null_mut(), |s| cstring(&s).into_raw())
}

fn invalid(m: &str) -> Error {
    Error::new(Kind::Invalid, m)
}

/// # Safety
/// `p` is null or a zero-ended text that stays unchanged during the call.
unsafe fn text<'a>(p: *const c_char, what: &str) -> Result<&'a str> {
    if p.is_null() {
        return Err(invalid(&format!("{what} is NULL")));
    }
    CStr::from_ptr(p).to_str().map_err(|_| invalid(&format!("{what} is not UTF-8")))
}

/// # Safety
/// `p` is null or an object of this library that has not been freed.
unsafe fn object<'a, T>(p: *const T, what: &str) -> Result<&'a T> {
    p.as_ref().ok_or_else(|| invalid(&format!("{what} is NULL")))
}

/// The folder of this library.
#[cfg(windows)]
fn own_folder() -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    extern "system" {
        fn GetModuleHandleExW(flags: u32, name: *const u16, module: *mut *mut std::ffi::c_void) -> i32;
        fn GetModuleFileNameW(module: *mut std::ffi::c_void, name: *mut u16, size: u32) -> u32;
    }
    const FROM_ADDRESS_UNCHANGED: u32 = 0x4 | 0x2;
    let (mut module, mut name) = (std::ptr::null_mut(), vec![0u16; 32768]);
    // SAFETY: with FROM_ADDRESS the "name" is an address inside the module; the buffer is as long as the size given.
    let n = unsafe {
        if GetModuleHandleExW(FROM_ADDRESS_UNCHANGED, own_folder as *const () as *const u16, &mut module) == 0 {
            return None;
        }
        GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) as usize
    };
    let path = PathBuf::from(std::ffi::OsString::from_wide(&name[..n]));
    path.parent().map(Path::to_path_buf)
}

#[cfg(not(windows))]
fn own_folder() -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    // SAFETY: dladdr fills `info` for an address of this library; its name stays valid while the library is loaded.
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(own_folder as *const () as *const _, &mut info) == 0 || info.dli_fname.is_null() {
            return None;
        }
        Path::new(std::ffi::OsStr::from_bytes(CStr::from_ptr(info.dli_fname).to_bytes())).parent().map(Path::to_path_buf)
    }
}

fn find_libraries() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        if let Some(d) = own_folder() {
            use_libraries_in(&d);
        }
    });
}

#[no_mangle]
pub extern "C" fn atse_engine_abi() -> u32 {
    1
}

#[no_mangle]
pub extern "C" fn atse_engine_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// See atse_engine.h.
#[no_mangle]
pub extern "C" fn atse_prepare() -> c_int {
    guard(|| {
        find_libraries();
        atse_engine_core::prepare()
    })
    .map_or_else(|e| e, |()| 0)
}

/// See atse_engine.h.
#[no_mangle]
pub extern "C" fn atse_prepare_progress() -> c_int {
    atse_engine_core::prepare_progress() as c_int
}

/// Valid until the next failing call on this thread.
#[no_mangle]
pub extern "C" fn atse_last_error() -> *const c_char {
    LAST.with(|l| l.borrow().as_ptr())
}

/// # Safety
/// `text` came from this library and is given back once.
#[no_mangle]
pub unsafe extern "C" fn atse_free(text: *mut c_char) {
    if !text.is_null() {
        drop(CString::from_raw(text));
    }
}

#[no_mangle]
pub extern "C" fn atse_devices() -> *mut c_char {
    string_or_null(guard(|| {
        find_libraries();
        Ok(devices()?.to_string())
    }))
}

/// # Safety
/// See atse_engine.h.
#[no_mangle]
pub unsafe extern "C" fn atse_load(path: *const c_char, options: *const c_char, model: *mut *mut AtseModel) -> c_int {
    let r = guard(|| {
        let out = model.as_mut().ok_or_else(|| invalid("model is NULL"))?;
        *out = std::ptr::null_mut();
        let opts = if options.is_null() {
            Options::default()
        } else {
            serde_json::from_str(text(options, "options")?).map_err(|e| invalid(&format!("options: {e}")))?
        };
        find_libraries();
        *out = Box::into_raw(Box::new(AtseModel(Model::load(Path::new(text(path, "path")?), opts)?)));
        Ok(())
    });
    r.err().unwrap_or(0)
}

/// # Safety
/// See atse_engine.h.
#[no_mangle]
pub unsafe extern "C" fn atse_model_free(model: *mut AtseModel) {
    if !model.is_null() {
        let _ = guard(|| {
            drop(Box::from_raw(model));
            Ok(())
        });
    }
}

/// # Safety
/// See atse_engine.h.
#[no_mangle]
pub unsafe extern "C" fn atse_info(model: *const AtseModel) -> *mut c_char {
    string_or_null(guard(|| Ok(object(model, "model")?.0.info().to_string())))
}

/// # Safety
/// See atse_engine.h.
#[no_mangle]
pub unsafe extern "C" fn atse_tokenize(model: *const AtseModel, t: *const c_char, ids: *mut u32, room: usize) -> i64 {
    let r = guard(|| {
        let all = object(model, "model")?.0.tokenize(text(t, "text")?)?;
        if !ids.is_null() {
            std::ptr::copy_nonoverlapping(all.as_ptr(), ids, all.len().min(room));
        }
        Ok(all.len() as i64)
    });
    r.unwrap_or_else(i64::from)
}

/// # Safety
/// See atse_engine.h.
#[no_mangle]
pub unsafe extern "C" fn atse_detokenize(model: *const AtseModel, ids: *const u32, count: usize) -> *mut c_char {
    string_or_null(guard(|| {
        let m = object(model, "model")?;
        if count == 0 {
            return Ok(String::new());
        }
        if ids.is_null() {
            return Err(invalid("ids is NULL"));
        }
        Ok(m.0.detokenize(std::slice::from_raw_parts(ids, count)))
    }))
}

/// # Safety
/// See atse_engine.h.
#[no_mangle]
pub unsafe extern "C" fn atse_send(model: *const AtseModel, request: *const c_char, stream: *mut *mut AtseStream) -> c_int {
    let r = guard(|| {
        let out = stream.as_mut().ok_or_else(|| invalid("stream is NULL"))?;
        *out = std::ptr::null_mut();
        let stream = object(model, "model")?.0.send(&Request::from_json(text(request, "request")?)?)?;
        *out = Box::into_raw(Box::new(AtseStream { stream, text: Mutex::default() }));
        Ok(())
    });
    r.err().unwrap_or(0)
}

/// # Safety
/// See atse_engine.h.
#[no_mangle]
pub unsafe extern "C" fn atse_next(stream: *mut AtseStream, timeout_ms: i32, t: *mut *const c_char) -> c_int {
    let r = guard(|| {
        let s = object(stream.cast_const(), "stream")?;
        let out = t.as_mut().ok_or_else(|| invalid("text is NULL"))?;
        *out = c"".as_ptr();
        let (kind, piece) = match s.stream.next(u64::try_from(timeout_ms).ok().map(Duration::from_millis))? {
            Piece::End => return Ok(0),
            Piece::Waiting => return Ok(3),
            Piece::Text(p) => (1, p),
            Piece::Thinking(p) => (2, p),
        };
        let mut kept = s.text.lock().unwrap_or_else(PoisonError::into_inner);
        *kept = cstring(&piece);
        *out = kept.as_ptr();
        Ok(kind)
    });
    r.unwrap_or_else(|e| e)
}

/// # Safety
/// See atse_engine.h.
#[no_mangle]
pub unsafe extern "C" fn atse_result(stream: *const AtseStream) -> *mut c_char {
    string_or_null(guard(|| {
        let r = object(stream, "stream")?.stream.result();
        Ok(r.ok_or_else(|| invalid("the answer is not complete"))?.to_string())
    }))
}

/// # Safety
/// See atse_engine.h.
#[no_mangle]
pub unsafe extern "C" fn atse_cancel(stream: *const AtseStream) {
    if let Some(s) = stream.as_ref() {
        s.stream.cancel();
    }
}

/// # Safety
/// See atse_engine.h.
#[no_mangle]
pub unsafe extern "C" fn atse_stream_free(stream: *mut AtseStream) {
    if !stream.is_null() {
        let _ = guard(|| {
            drop(Box::from_raw(stream));
            Ok(())
        });
    }
}
