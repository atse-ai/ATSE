//! Run `.atse` language models on an NVIDIA card.
//!
//! ```no_run
//! use atse_engine::{Model, Options, Piece};
//! use serde_json::json;
//!
//! # fn main() -> atse_engine::Result<()> {
//! let model = Model::load("model.atse", &Options { parallel: 2, ..Options::default() })?;
//! let mut answer = model.send(&json!({"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 200}))?;
//! for piece in &mut answer {
//!     if let Piece::Text(t) = piece? {
//!         print!("{t}");
//!     }
//! }
//! println!("\n{}", answer.result().unwrap_or_default());
//! # Ok(())
//! # }
//! ```
//!
//! The engine is a separate file, `atse_engine.dll` (Windows) or `libatse_engine.so` (Linux), with the GPU library next to it:
//! download it from <https://github.com/atse-ai/ATSE/releases> (atse-engine-rust-*.zip, folder `native`). It is looked for at
//! [`use_library`], then at the `ATSE_ENGINE_LIB` variable, next to the program, in `~/.atse/engine`, and where the system looks.
//! Free up to 8 requests at once.

use std::ffi::{c_char, c_int, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use serde::Serialize;
pub use serde_json::Value;

/// The C interface this version was written for (ATSE_ENGINE_ABI in atse_engine.h).
const ABI: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The request or an option is wrong: trying again does not help.
    Invalid,
    /// More requests at once than the free version allows (8).
    License,
    /// Too many requests are waiting: try again later.
    Busy,
    /// The model, the card or the engine failed, or the engine's library was not found.
    Engine,
}

#[derive(Debug, Clone)]
pub struct Error {
    pub kind: Kind,
    pub message: String,
}

impl Error {
    fn new(kind: Kind, message: impl Into<String>) -> Error {
        Error { kind, message: message.into() }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

enum RawModel {}
enum RawStream {}

/// The functions of atse_engine.h.
struct Api {
    version: unsafe extern "C" fn() -> *const c_char,
    last_error: unsafe extern "C" fn() -> *const c_char,
    free: unsafe extern "C" fn(*mut c_char),
    devices: unsafe extern "C" fn() -> *mut c_char,
    prepare: unsafe extern "C" fn() -> c_int,
    prepare_progress: unsafe extern "C" fn() -> c_int,
    load: unsafe extern "C" fn(*const c_char, *const c_char, *mut *mut RawModel) -> c_int,
    model_free: unsafe extern "C" fn(*mut RawModel),
    info: unsafe extern "C" fn(*const RawModel) -> *mut c_char,
    tokenize: unsafe extern "C" fn(*const RawModel, *const c_char, *mut u32, usize) -> i64,
    detokenize: unsafe extern "C" fn(*const RawModel, *const u32, usize) -> *mut c_char,
    send: unsafe extern "C" fn(*const RawModel, *const c_char, *mut *mut RawStream) -> c_int,
    next: unsafe extern "C" fn(*mut RawStream, i32, *mut *const c_char) -> c_int,
    result: unsafe extern "C" fn(*const RawStream) -> *mut c_char,
    cancel: unsafe extern "C" fn(*const RawStream),
    stream_free: unsafe extern "C" fn(*mut RawStream),
}

static CHOSEN: OnceLock<PathBuf> = OnceLock::new();
static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();

/// Use the engine library at `path`. Only before the first use of the engine; returns false when it is too late.
pub fn use_library(path: impl Into<PathBuf>) -> bool {
    API.get().is_none() && CHOSEN.set(path.into()).is_ok()
}

fn api() -> Result<&'static Api> {
    API.get_or_init(open).as_ref().map_err(|e| Error::new(Kind::Engine, e.clone()))
}

fn open() -> std::result::Result<Api, String> {
    let name = if cfg!(windows) { "atse_engine.dll" } else { "libatse_engine.so" };
    let named = CHOSEN.get().cloned().or_else(|| std::env::var_os("ATSE_ENGINE_LIB").map(PathBuf::from));
    let path = named.unwrap_or_else(|| {
        let beside = std::env::current_exe().ok().and_then(|e| Some(e.parent()?.join(name)));
        let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
        let own = home.map(|h| h.join(".atse").join("engine").join(name));
        [beside, own].into_iter().flatten().find(|p| p.is_file()).unwrap_or_else(|| name.into())
    });
    // SAFETY: the engine's library; its initialization has no requirements. The types below are those of atse_engine.h, checked
    // by the ABI number first. The library is never unloaded, so the functions stay valid.
    unsafe {
        let lib = libloading::Library::new(&path)
            .map_err(|e| format!("cannot load the engine ({}): {e}. Set ATSE_ENGINE_LIB to its path.", path.display()))?;
        macro_rules! get {
            ($name:literal) => {
                *lib.get($name).map_err(|e| format!("{} is not the ATSE engine: {e}", path.display()))?
            };
        }
        let abi: unsafe extern "C" fn() -> u32 = get!(b"atse_engine_abi\0");
        if abi() != ABI {
            return Err(format!("{} has interface {}, this program needs {ABI}", path.display(), abi()));
        }
        let api = Api {
            version: get!(b"atse_engine_version\0"),
            last_error: get!(b"atse_last_error\0"),
            free: get!(b"atse_free\0"),
            devices: get!(b"atse_devices\0"),
            prepare: get!(b"atse_prepare\0"),
            prepare_progress: get!(b"atse_prepare_progress\0"),
            load: get!(b"atse_load\0"),
            model_free: get!(b"atse_model_free\0"),
            info: get!(b"atse_info\0"),
            tokenize: get!(b"atse_tokenize\0"),
            detokenize: get!(b"atse_detokenize\0"),
            send: get!(b"atse_send\0"),
            next: get!(b"atse_next\0"),
            result: get!(b"atse_result\0"),
            cancel: get!(b"atse_cancel\0"),
            stream_free: get!(b"atse_stream_free\0"),
        };
        std::mem::forget(lib);
        Ok(api)
    }
}

impl Api {
    /// What the last call on this thread failed with.
    fn error(&self, code: i64) -> Error {
        let kind = match code {
            -1 => Kind::Invalid,
            -2 => Kind::License,
            -3 => Kind::Busy,
            _ => Kind::Engine,
        };
        // SAFETY: never null, ends with a zero byte, valid until the next failing call on this thread.
        Error::new(kind, unsafe { CStr::from_ptr((self.last_error)()) }.to_string_lossy())
    }

    fn check(&self, code: i64) -> Result<i64> {
        if code < 0 {
            Err(self.error(code))
        } else {
            Ok(code)
        }
    }

    /// Take over a text the engine returned; None = it returned NULL.
    fn take(&self, p: *mut c_char) -> Option<String> {
        if p.is_null() {
            return None;
        }
        // SAFETY: a text of the engine, given back exactly once.
        unsafe {
            let s = CStr::from_ptr(p).to_string_lossy().into_owned();
            (self.free)(p);
            Some(s)
        }
    }
}

fn c(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::new(Kind::Invalid, "the text contains a zero byte"))
}

fn json(v: &impl Serialize) -> Result<CString> {
    c(&serde_json::to_string(v).map_err(|e| Error::new(Kind::Invalid, e.to_string()))?)
}

fn parse(s: &str) -> Result<Value> {
    serde_json::from_str(s).map_err(|e| Error::new(Kind::Engine, e.to_string()))
}

/// The version of the engine's library.
pub fn version() -> Result<String> {
    // SAFETY: a constant text.
    Ok(unsafe { CStr::from_ptr((api()?.version)()) }.to_string_lossy().into_owned())
}

/// Fetch NVIDIA's cuBLAS, which the engine needs and no package carries (about 380 MB), once per user to `~/.atse/lib`. Returns
/// at once when it is there already. Nothing else in this library uses the network. NVIDIA's terms apply.
pub fn prepare() -> Result<()> {
    let a = api()?;
    // SAFETY: no arguments.
    a.check(unsafe { (a.prepare)() }.into()).map(drop)
}

/// How much of [`prepare`] is done, 0-100, for another thread.
pub fn prepare_progress() -> Result<u32> {
    // SAFETY: no arguments.
    Ok(unsafe { (api()?.prepare_progress)() } as u32)
}

/// The NVIDIA cards: `[{"index": 0, "name": "...", "memory": bytes, "free_memory": bytes, ...}]`.
pub fn devices() -> Result<Value> {
    let a = api()?;
    // SAFETY: no arguments.
    parse(&a.take(unsafe { (a.devices)() }).ok_or_else(|| a.error(-4))?)
}

#[derive(Debug, Clone, Serialize)]
pub struct Options {
    /// Which card, as [`devices`] lists them.
    pub device: i32,
    /// Tokens a conversation can have, prompt and answer together (0 = 8192, or the model's own limit when smaller).
    pub context: usize,
    /// Requests generating at the same time (1-32). More need more memory on the card.
    pub parallel: usize,
    /// Requests that may wait; one more fails with [`Kind::Busy`].
    pub queue: usize,
    /// Beginnings of prompts kept, so the next turn of a chat is read faster.
    pub prefix_cache: usize,
    /// Guess up to this many tokens ahead (0-3) while one request runs; same answers. Only models made with a draft head.
    pub drafts: usize,
    /// About 1 GB less on the card for models with a large vocabulary.
    pub embedding_in_ram: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options { device: 0, context: 0, parallel: 1, queue: 64, prefix_cache: 8, drafts: 0, embedding_in_ram: false }
    }
}

struct ModelPtr(*mut RawModel, &'static Api);

// SAFETY: the engine allows every call from any thread, also at the same time (atse_engine.h); freed once, by Drop.
unsafe impl Send for ModelPtr {}
unsafe impl Sync for ModelPtr {}

impl Drop for ModelPtr {
    fn drop(&mut self) {
        // SAFETY: the last owner; no other call can be using it.
        unsafe { (self.1.model_free)(self.0) }
    }
}

/// A loaded model. Cheap to clone; usable from any number of threads. The card's memory is free again after the last clone and
/// the last [`Stream`] are gone.
#[derive(Clone)]
pub struct Model(Arc<ModelPtr>);

impl Model {
    /// Takes seconds: call it once and keep the model.
    pub fn load(path: impl AsRef<Path>, options: &Options) -> Result<Model> {
        let a = api()?;
        let path = path.as_ref().to_str().ok_or_else(|| Error::new(Kind::Invalid, "the path is not UTF-8"))?;
        let (path, options, mut m) = (c(path)?, json(options)?, null_mut());
        // SAFETY: zero-ended texts and a place for the result, all alive during the call.
        a.check(unsafe { (a.load)(path.as_ptr(), options.as_ptr(), &mut m) }.into())?;
        Ok(Model(Arc::new(ModelPtr(m, a))))
    }

    /// Context, memory and so on.
    pub fn info(&self) -> Result<Value> {
        let ModelPtr(m, a) = &*self.0;
        // SAFETY: the model is alive.
        parse(&a.take(unsafe { (a.info)(*m) }).ok_or_else(|| a.error(-4))?)
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let ModelPtr(m, a) = &*self.0;
        let (c_text, mut ids) = (c(text)?, vec![0u32; text.len() + 16]);
        loop {
            // SAFETY: `ids` has the room given.
            let n = a.check(unsafe { (a.tokenize)(*m, c_text.as_ptr(), ids.as_mut_ptr(), ids.len()) })? as usize;
            let fits = n <= ids.len();
            ids.resize(n, 0);
            if fits {
                return Ok(ids);
            }
        }
    }

    pub fn detokenize(&self, ids: &[u32]) -> Result<String> {
        let ModelPtr(m, a) = &*self.0;
        // SAFETY: `ids` is alive and as long as said.
        a.take(unsafe { (a.detokenize)(*m, ids.as_ptr(), ids.len()) }).ok_or_else(|| a.error(-4))
    }

    /// Start a request and return at once. `request` is what OpenAI's chat completions take, as `serde_json::json!` or a struct of
    /// yours: "messages" or "prompt", and optionally "max_tokens", "temperature", "top_p", "top_k", "min_p", "presence_penalty",
    /// "seed", "stop", "tools", "thinking", "thinking_budget", "reasoning_effort".
    pub fn send(&self, request: &impl Serialize) -> Result<Stream> {
        let ModelPtr(m, a) = &*self.0;
        let (request, mut s) = (json(request)?, null_mut());
        // SAFETY: as in `load`.
        a.check(unsafe { (a.send)(*m, request.as_ptr(), &mut s) }.into())?;
        Ok(Stream { ptr: Arc::new(StreamPtr(s, a)), ended: false, _model: self.clone() })
    }

    /// Send a request and wait for the whole answer.
    pub fn complete(&self, request: &impl Serialize) -> Result<Answer> {
        let mut stream = self.send(request)?;
        let (mut text, mut thinking) = (String::new(), String::new());
        for piece in &mut stream {
            match piece? {
                Piece::Text(t) => text.push_str(&t),
                Piece::Thinking(t) => thinking.push_str(&t),
            }
        }
        Ok(Answer { text, thinking, result: stream.result().unwrap_or_default() })
    }
}

/// A whole answer.
#[derive(Debug, Clone)]
pub struct Answer {
    pub text: String,
    /// What the model thought before it answered (models that can).
    pub thinking: String,
    /// `{"finish_reason": "stop" | "length" | "cancelled", "usage": {...}, "timings": {...}}`
    pub result: Value,
}

/// The next part of an answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Text(String),
    Thinking(String),
}

struct StreamPtr(*mut RawStream, &'static Api);

// SAFETY: as for ModelPtr. Only `Stream` reads (it needs `&mut`), so the text of `atse_next` is copied before the next one.
unsafe impl Send for StreamPtr {}
unsafe impl Sync for StreamPtr {}

impl Drop for StreamPtr {
    fn drop(&mut self) {
        // SAFETY: the last owner.
        unsafe { (self.1.stream_free)(self.0) }
    }
}

/// An answer on its way: an iterator of [`Piece`]s that ends with the answer. Dropping it cancels the request.
pub struct Stream {
    ptr: Arc<StreamPtr>,
    ended: bool,
    _model: Model,
}

impl Stream {
    /// The next part, or None when nothing came within `timeout` or the answer is complete ([`Stream::ended`] tells which).
    pub fn next_within(&mut self, timeout: Duration) -> Result<Option<Piece>> {
        self.read(timeout.as_millis().min(i32::MAX as u128) as i32)
    }

    fn read(&mut self, timeout_ms: i32) -> Result<Option<Piece>> {
        if self.ended {
            return Ok(None);
        }
        let (StreamPtr(s, a), mut text) = (&*self.ptr, null());
        // SAFETY: the stream is alive; `text` is copied below, before another call can replace it.
        let kind = unsafe { (a.next)(*s, timeout_ms, &mut text) };
        if kind <= 0 {
            self.ended = true;
        }
        a.check(kind.into())?;
        // SAFETY: after ATSE_TEXT and ATSE_THINKING, `text` is a zero-ended text.
        let copy = || unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned();
        Ok(match kind {
            1 => Some(Piece::Text(copy())),
            2 => Some(Piece::Thinking(copy())),
            _ => None,
        })
    }

    pub fn ended(&self) -> bool {
        self.ended
    }

    /// After the end: `{"finish_reason": ..., "usage": {...}, "timings": {...}}`.
    pub fn result(&self) -> Option<Value> {
        let StreamPtr(s, a) = &*self.ptr;
        // SAFETY: the stream is alive.
        a.take(unsafe { (a.result)(*s) }).and_then(|t| serde_json::from_str(&t).ok())
    }

    /// Something another thread can keep to end this request early.
    pub fn canceller(&self) -> Canceller {
        Canceller(self.ptr.clone())
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // a Canceller may keep the request's object alive: end the request itself here
        self.canceller().cancel();
    }
}

impl Iterator for Stream {
    type Item = Result<Piece>;

    fn next(&mut self) -> Option<Result<Piece>> {
        self.read(-1).transpose()
    }
}

/// Ends a request early; its stream then reaches its end with "finish_reason": "cancelled".
#[derive(Clone)]
pub struct Canceller(Arc<StreamPtr>);

impl Canceller {
    pub fn cancel(&self) {
        let StreamPtr(s, a) = &*self.0;
        // SAFETY: the stream is alive; cancelling is allowed from any thread.
        unsafe { (a.cancel)(*s) }
    }
}
