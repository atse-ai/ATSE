//! What index.js needs from the engine; objects cross as JSON text. Node is never blocked by loading or waiting: loading runs on
//! Node's thread pool, and each request has a thread of its own that waits for the answer (the pool has only 4 threads, which
//! waiting requests would fill).

use atse_engine::{Canceller, Kind, Model, Options, Piece, Value};
use napi::bindgen_prelude::{AsyncTask, Uint32Array};
use napi::threadsafe_function::{ErrorStrategy, ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi::{Env, Error, Result, Task};
use napi_derive::napi;
use serde_json::json;

/// index.js turns "CODE: message" into an AtseError.
fn text(e: &atse_engine::Error) -> String {
    let code = match e.kind {
        Kind::Invalid => "ATSE_INVALID",
        Kind::License => "ATSE_LICENSE",
        Kind::Busy => "ATSE_BUSY",
        Kind::Engine => "ATSE_ENGINE",
    };
    format!("{code}: {}", e.message)
}

fn fail(e: atse_engine::Error) -> Error {
    Error::from_reason(text(&e))
}

/// Which engine library to use, before anything else is called.
#[napi]
pub fn use_library(path: String) -> bool {
    atse_engine::use_library(path)
}

#[napi]
pub fn version() -> Result<String> {
    atse_engine::version().map_err(fail)
}

#[napi]
pub fn devices() -> Result<String> {
    Ok(atse_engine::devices().map_err(fail)?.to_string())
}

pub struct PrepareTask;

impl Task for PrepareTask {
    type Output = ();
    type JsValue = ();

    fn compute(&mut self) -> Result<()> {
        atse_engine::prepare().map_err(fail)
    }

    fn resolve(&mut self, _: Env, _: ()) -> Result<()> {
        Ok(())
    }
}

#[napi]
pub fn prepare() -> AsyncTask<PrepareTask> {
    AsyncTask::new(PrepareTask)
}

#[napi]
pub fn prepare_progress() -> Result<u32> {
    atse_engine::prepare_progress().map_err(fail)
}

#[napi(object)]
pub struct LoadOptions {
    pub device: Option<i32>,
    pub context: Option<u32>,
    pub parallel: Option<u32>,
    pub queue: Option<u32>,
    pub prefix_cache: Option<u32>,
    pub drafts: Option<u32>,
    pub embedding_in_ram: Option<bool>,
}

pub struct LoadTask(String, Options);

impl Task for LoadTask {
    type Output = Model;
    type JsValue = NativeModel;

    fn compute(&mut self) -> Result<Model> {
        Model::load(&self.0, &self.1).map_err(fail)
    }

    fn resolve(&mut self, _: Env, m: Model) -> Result<NativeModel> {
        Ok(NativeModel(Some(m)))
    }
}

#[napi]
pub fn load(path: String, o: LoadOptions) -> AsyncTask<LoadTask> {
    let d = Options::default();
    let n = |v: Option<u32>, default: usize| v.map_or(default, |v| v as usize);
    let options = Options {
        device: o.device.unwrap_or(d.device),
        context: n(o.context, d.context),
        parallel: n(o.parallel, d.parallel),
        queue: n(o.queue, d.queue),
        prefix_cache: n(o.prefix_cache, d.prefix_cache),
        drafts: n(o.drafts, d.drafts),
        embedding_in_ram: o.embedding_in_ram.unwrap_or(d.embedding_in_ram),
    };
    AsyncTask::new(LoadTask(path, options))
}

#[napi]
pub struct NativeModel(Option<Model>);

#[napi]
impl NativeModel {
    fn model(&self) -> Result<&Model> {
        self.0.as_ref().ok_or_else(|| Error::from_reason("ATSE_INVALID: the model is closed"))
    }

    #[napi]
    pub fn info(&self) -> Result<String> {
        Ok(self.model()?.info().map_err(fail)?.to_string())
    }

    #[napi]
    pub fn tokenize(&self, text: String) -> Result<Uint32Array> {
        Ok(self.model()?.tokenize(&text).map_err(fail)?.into())
    }

    #[napi]
    pub fn detokenize(&self, ids: Uint32Array) -> Result<String> {
        self.model()?.detokenize(&ids).map_err(fail)
    }

    /// `on` gets JSON: {type: "text" | "thinking", text}, and last {type: "end", result} or {type: "error", message}.
    #[napi]
    pub fn send(&self, request: String, on: ThreadsafeFunction<String, ErrorStrategy::Fatal>) -> Result<NativeStream> {
        let request: Value = serde_json::from_str(&request).map_err(|e| Error::from_reason(format!("ATSE_INVALID: {e}")))?;
        let mut stream = self.model()?.send(&request).map_err(fail)?;
        let cancel = stream.canceller();
        let give = move |v: Value| {
            on.call(v.to_string(), ThreadsafeFunctionCallMode::NonBlocking);
        };
        let wait = move || {
            let mut last = None;
            for piece in &mut stream {
                match piece {
                    Ok(Piece::Text(t)) => give(json!({"type": "text", "text": t})),
                    Ok(Piece::Thinking(t)) => give(json!({"type": "thinking", "text": t})),
                    Err(e) => last = Some(json!({"type": "error", "message": text(&e)})),
                }
            }
            let last = last.unwrap_or_else(|| json!({"type": "end", "result": stream.result()}));
            // let go of the model before JS sees the end and perhaps closes it
            drop(stream);
            give(last);
        };
        std::thread::Builder::new().name("atse-stream".into()).spawn(wait).map_err(|e| Error::from_reason(format!("ATSE_ENGINE: {e}")))?;
        Ok(NativeStream(cancel))
    }

    /// Free the card's memory once the running requests have ended, without waiting for the garbage collector.
    #[napi]
    pub fn close(&mut self) {
        if let Some(m) = self.0.take() {
            // the last owner waits for the engine's thread: not on Node's thread
            std::thread::spawn(move || drop(m));
        }
    }
}

#[napi]
pub struct NativeStream(Canceller);

#[napi]
impl NativeStream {
    #[napi]
    pub fn cancel(&self) {
        self.0.cancel();
    }
}
