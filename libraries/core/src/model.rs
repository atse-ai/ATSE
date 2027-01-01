//! A loaded model. One thread owns the engine and serves every request (continuous batching, as BatchRunner in
//! python/atse_local/server/server.py); any number of threads may send requests and read their answers.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use atse_grammar::{Grammars, JsonAnswer};
use atse_runtime::{Engine, EngineOptions, Finish, GenParams, Sampling, Scheduler};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokenizers::Tokenizer;

use crate::text::{Marks, Splitter, Template};
use crate::{cublas, profile, Error, Kind, Request, Result, FREE_AT_ONCE};

/// Requests sent together arrive a moment apart; their prompts are read in one pass.
const GATHER: Duration = Duration::from_millis(2);

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    /// Card number, as `devices` lists them.
    pub device: i32,
    /// Tokens a conversation can have, prompt and answer together (0 = 8192, or the model's own limit when smaller).
    pub context: usize,
    /// Requests that generate at the same time (1-32). More need more memory on the card.
    pub parallel: usize,
    /// Requests that may wait for a place; one more is refused as busy.
    pub queue: usize,
    /// Beginnings of prompts kept on the card, so a conversation's next turn is read faster.
    pub prefix_cache: usize,
    /// Guess up to this many tokens ahead (0-3) while one request runs; same answers. Only models made with a draft head.
    pub drafts: usize,
    /// Keep the word table in the computer's memory: about 1 GB less on the card for models with a large vocabulary.
    pub embedding_in_ram: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options { device: 0, context: 0, parallel: 1, queue: 64, prefix_cache: 8, drafts: 0, embedding_in_ram: false }
    }
}

/// The next part of an answer.
#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    Text(String),
    Thinking(String),
    /// The answer is complete: [`Stream::result`].
    End,
    /// Nothing new within the time given.
    Waiting,
}

enum Msg {
    Piece(Piece),
    Done(Value),
    Failed(Error),
}

/// Counts a request from `submit` until it has ended, however it ends.
struct Place(Arc<AtomicUsize>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct Job {
    ids: Vec<u32>,
    sampling: Sampling,
    max_new: usize,
    stops: Vec<String>,
    thinking: bool,
    in_think: bool,
    budget: Option<usize>,
    tx: Sender<Msg>,
    cancel: Arc<AtomicBool>,
    queued: Instant,
    /// the answer's format; in force after the thinking
    format: Option<JsonAnswer>,
    _place: Place,
}

/// What both the callers (prompts) and the engine thread (answers) need.
struct Text {
    tokenizer: Tokenizer,
    template: Option<Template>,
    profile: Value,
    marks: Marks,
    think_start: String,
    /// closes the thinking block when its budget is used up
    force: Vec<u32>,
    /// tokens in the model's output layer
    vocab: usize,
    /// made when the first request asks for a format
    grammars: Mutex<Option<Grammars>>,
}

impl Text {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tokenizer.encode(text, false).map_err(Error::engine)?.get_ids().to_vec())
    }

    fn format(&self, schema: &str) -> Result<JsonAnswer> {
        let mut g = self.grammars.lock().unwrap_or_else(PoisonError::into_inner);
        if g.is_none() {
            let json = self.tokenizer.to_string(false).map_err(Error::engine)?;
            *g = Some(Grammars::new(&json, self.vocab, &self.marks.stop).map_err(Error::engine)?);
        }
        g.as_ref().expect("made above").schema(schema).map_err(|e| Error::invalid(format!("response_format: {e}")))
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids, true).unwrap_or_default()
    }
}

/// Requests at once of all models loaded by this program: the free limit counts them together.
static AT_ONCE: AtomicUsize = AtomicUsize::new(0);

struct Share(usize);

impl Share {
    fn take(n: usize) -> Result<Share> {
        let most = FREE_AT_ONCE;
        // made before the check, so whatever happens the drop gives it back
        let (share, total) = (Share(n), AT_ONCE.fetch_add(n, Ordering::AcqRel) + n);
        if total > most {
            let why = format!("up to {most} requests at once are free, all models of a program together; this would make {total}: that needs the paid version");
            return Err(Error::new(Kind::License, why));
        }
        Ok(share)
    }
}

impl Drop for Share {
    fn drop(&mut self) {
        AT_ONCE.fetch_sub(self.0, Ordering::AcqRel);
    }
}

pub struct Model {
    tx: Option<Sender<Job>>,
    thread: Option<JoinHandle<()>>,
    closing: Arc<AtomicBool>,
    text: Arc<Text>,
    pending: Arc<AtomicUsize>,
    limit: usize,
    context: usize,
    seed: AtomicU64,
    info: Value,
}

impl Model {
    /// Load an .atse file. Returns when the model is warm: the first request is as fast as the later ones.
    pub fn load(path: &Path, opts: Options) -> Result<Model> {
        if !(1..=32).contains(&opts.parallel) {
            return Err(Error::invalid("parallel must be 1-32"));
        }
        let share = Share::take(opts.parallel)?;
        if opts.drafts > 3 {
            return Err(Error::invalid("drafts must be 0-3"));
        }
        if !path.is_file() {
            return Err(Error::invalid(format!("{} does not exist", path.display())));
        }
        let cards = cublas::gpu()?.device_count().map_err(Error::engine)?;
        if !(0..cards).contains(&opts.device) {
            return Err(Error::invalid(format!("there is no card {}: this computer has {cards} (0 is the first)", opts.device)));
        }
        let (mut text, config) = read_texts(path)?;
        let native = config["max_position_embeddings"].as_u64().map(|n| n as usize);
        let context = if opts.context == 0 { native.unwrap_or(8192).min(8192) } else { opts.context };
        if context < 64 || native.is_some_and(|n| context > n) {
            return Err(Error::invalid(format!("context must be from 64 to {}", native.unwrap_or(usize::MAX))));
        }

        // the engine is made, used and dropped on its own thread
        let (tx, rx) = channel::<Job>();
        let (ready_tx, ready_rx) = channel::<Result<(Vec<u32>, usize, Value)>>();
        let (go_tx, go_rx) = channel::<Arc<Text>>();
        let closing = Arc::new(AtomicBool::new(false));
        let (file, o, shut) = (path.to_path_buf(), opts.clone(), closing.clone());
        let turn = text.tokenizer.token_to_id("<|im_start|>");
        let warm = text.encode("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n")?;
        let thread = std::thread::Builder::new().name("atse-engine".into()).spawn(move || {
            let _share = share;
            let (engine, sched) = match start(&file, &o, context, &config, &warm, turn) {
                Ok(x) => x,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let info = json!({
                "file": file.file_name().map(|n| n.to_string_lossy()), "context": context, "parallel": o.parallel, "device": o.device,
                "weight_bytes": engine.weight_bytes, "bytes_per_request": engine.seq_bytes(), "load_seconds": engine.load_seconds,
                "draft_head": engine.has_mtp(), "version": env!("CARGO_PKG_VERSION"),
            });
            let _ = ready_tx.send(Ok((engine.config.eos_token_ids.clone(), engine.vocab(), info)));
            if let Ok(text) = go_rx.recv() {
                Loop { engine, sched, text, rx, closing: shut, slots: o.parallel, waiting: VecDeque::new(), live: HashMap::new() }.run();
            }
        }).map_err(Error::engine)?;
        let (eos, vocab, mut info) = match ready_rx.recv() {
            Ok(Ok(x)) => x,
            Ok(Err(e)) => {
                let _ = thread.join();
                return Err(e);
            }
            Err(_) => {
                let _ = thread.join();
                return Err(Error::engine("the engine stopped while it loaded the model"));
            }
        };
        text.marks.stop.extend(eos);
        text.vocab = vocab;
        text.marks.stop.sort_unstable();
        text.marks.stop.dedup();
        info["thinking"] = text.profile["thinking"]["supported"].clone();
        info["chat"] = text.template.is_some().into();
        let text = Arc::new(text);
        let _ = go_tx.send(text.clone());
        Ok(Model {
            tx: Some(tx), thread: Some(thread), closing, text, pending: Arc::default(), limit: opts.parallel + opts.queue, context,
            seed: AtomicU64::new(1), info,
        })
    }

    pub fn info(&self) -> &Value {
        &self.info
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        self.text.encode(text)
    }

    pub fn detokenize(&self, ids: &[u32]) -> String {
        self.text.decode(ids)
    }

    /// Start a request. It runs until it ends, or until its [`Stream`] is cancelled or dropped.
    pub fn send(&self, req: &Request) -> Result<Stream> {
        let t = &self.text;
        let (thinking, budget) = req.thinking(&t.profile)?;
        let prompt = match (&req.prompt, &t.template) {
            (Some(_), _) if !req.messages.is_empty() => return Err(Error::invalid("give 'messages' or 'prompt', not both")),
            (Some(p), _) => p.clone(),
            (None, Some(tpl)) => tpl.render(&req.texts()?, req.tools.as_ref(), thinking)?,
            (None, None) => return Err(Error::invalid("this model has no chat template: use 'prompt'")),
        };
        let ids = t.encode(&prompt)?;
        if ids.is_empty() {
            return Err(Error::invalid("the prompt is empty"));
        }
        let room = self.context.saturating_sub(ids.len() + if thinking { t.force.len() } else { 0 });
        if room == 0 {
            return Err(Error::invalid(format!("the prompt has {} tokens; the context is {}", ids.len(), self.context)));
        }
        let max_new = req.max_tokens.unwrap_or(room).min(room);
        if max_new == 0 {
            return Err(Error::invalid("max_tokens must be at least 1"));
        }
        let format = req.schema()?.map(|s| t.format(&s)).transpose()?;
        let sampling = req.sampling(&t.profile, thinking, self.seed.fetch_add(1, Ordering::Relaxed))?;

        self.pending.fetch_add(1, Ordering::AcqRel);
        let place = Place(self.pending.clone());
        if self.pending.load(Ordering::Acquire) > self.limit {
            return Err(Error::new(Kind::Busy, "too many requests are waiting; try again shortly"));
        }
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let job = Job {
            in_think: thinking && prompt.trim_end().ends_with(&t.think_start), ids, sampling, max_new, stops: req.stops(), thinking,
            budget, tx, format, cancel: cancel.clone(), queued: Instant::now(), _place: place,
        };
        let gone = || Error::engine("the engine has stopped; load the model again");
        self.tx.as_ref().ok_or_else(gone)?.send(job).map_err(|_| gone())?;
        Ok(Stream { rx: Mutex::new(rx), cancel, end: Mutex::new(None) })
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        self.closing.store(true, Ordering::Release);
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// One answer on its way. Reading from several threads is safe (each piece goes to one of them); `cancel` works from any.
pub struct Stream {
    rx: Mutex<Receiver<Msg>>,
    cancel: Arc<AtomicBool>,
    end: Mutex<Option<Result<Value>>>,
}

impl Stream {
    /// The next piece; waits at most `timeout` (None = until there is one). After the end it returns `End` again.
    pub fn next(&self, timeout: Option<Duration>) -> Result<Piece> {
        let rx = self.rx.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(end) = &*self.end() {
            return end.as_ref().map(|_| Piece::End).map_err(Clone::clone);
        }
        let closed = || Msg::Failed(Error::engine("the model was closed"));
        let msg = match timeout {
            None => rx.recv().unwrap_or_else(|_| closed()),
            Some(t) => match rx.recv_timeout(t) {
                Ok(m) => m,
                Err(RecvTimeoutError::Timeout) => return Ok(Piece::Waiting),
                Err(RecvTimeoutError::Disconnected) => closed(),
            },
        };
        match msg {
            Msg::Piece(p) => Ok(p),
            Msg::Done(v) => {
                *self.end() = Some(Ok(v));
                Ok(Piece::End)
            }
            Msg::Failed(e) => {
                *self.end() = Some(Err(e.clone()));
                Err(e)
            }
        }
    }

    /// After the end: {"finish_reason": "stop" | "length" | "cancelled", "usage": {...}, "timings": {...}}.
    pub fn result(&self) -> Option<Value> {
        self.end().as_ref().and_then(|r| r.as_ref().ok().cloned())
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }

    fn end(&self) -> std::sync::MutexGuard<'_, Option<Result<Value>>> {
        self.end.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.cancel();
    }
}

// ---------------------------------------------------------------------------------------------------- loading
/// The tokenizer, template and chat settings inside the file, and the language model's config.
fn read_texts(path: &Path) -> Result<(Text, Value)> {
    let m = atse_shards::ShardedModel::open(path).map_err(Error::engine)?;
    let file = |name: &str| -> Result<Option<Vec<u8>>> {
        let key = format!("atse.file/{name}");
        m.shard_of(&key).map(|s| s.tensor_data(&key).map(|d| d.into_owned()).map_err(Error::engine)).transpose()
    };
    let parse = |name: &str| -> Result<Map<String, Value>> {
        file(name)?.map_or(Ok(Map::new()), |b| serde_json::from_slice(&b).map_err(|e| Error::engine(format!("{name}: {e}"))))
    };
    let config = parse("config.json")?;
    let config = config.get("text_config").cloned().unwrap_or(Value::Object(config));
    let tc = parse("tokenizer_config.json")?;
    let tokenizer = file("tokenizer.json")?.ok_or_else(|| Error::invalid("the model file holds no tokenizer.json"))?;
    let tokenizer = Tokenizer::from_bytes(tokenizer).map_err(Error::engine)?;
    let src = profile::template(file("chat_template.jinja")?, &tc);
    let profile = profile::read(src.as_deref().unwrap_or(""), file("atse_chat.json")?.as_deref())?;

    let mut t = Text { tokenizer, template: None, marks: Marks::default(), think_start: String::new(), force: Vec::new(), profile,
                       vocab: 0, grammars: Mutex::new(None) };
    let single = |t: &Text, s: &str| -> Option<u32> {
        t.tokenizer.token_to_id(s).or_else(|| t.encode(s).ok().filter(|ids| ids.len() == 1).map(|ids| ids[0]))
    };
    let th = t.profile["thinking"].clone();
    let mut switch = None;
    if th["supported"] == true {
        let s = |k: &str, d: &str| th[k].as_str().unwrap_or(d).to_string();
        t.think_start = s("start", "<think>");
        t.marks.think_start = single(&t, &t.think_start);
        t.marks.think_end = single(&t, &s("end", "</think>"));
        t.force = t.encode(th["force_close"].as_str().unwrap_or(""))?;
        switch = Some(s("template_switch", "enable_thinking"));
    }
    t.marks.stop = t.profile["stop"].as_array().into_iter().flatten().filter_map(|s| single(&t, s.as_str()?)).collect();
    if let Some(src) = src {
        // some files write the token as {"content": "<s>", ...}
        let bos = tc.get("bos_token").and_then(|b| b.as_str().or_else(|| b["content"].as_str())).unwrap_or("").to_string();
        t.template = Some(Template::new(&src, bos, switch)?);
    }
    Ok((t, config))
}

/// The GPU library reads some of these with C's getenv. On Windows that is a copy made when the program started, which
/// std::env::set_var does not change: only the C runtime's own function sets both.
fn default_env(k: &str, v: &str) {
    if std::env::var_os(k).is_some() {
        return;
    }
    #[cfg(windows)]
    {
        extern "C" {
            fn _putenv_s(name: *const std::ffi::c_char, value: *const std::ffi::c_char) -> i32;
        }
        let c = |s: &str| std::ffi::CString::new(s).expect("our own names and values");
        // SAFETY: two zero-terminated texts that live until the call returns; it copies them
        unsafe { _putenv_s(c(k).as_ptr(), c(v).as_ptr()) };
    }
    #[cfg(not(windows))]
    std::env::set_var(k, v);
}

/// Load and warm up the engine as the Python server does (_load in python/atse_local/server/server.py).
fn start(path: &Path, o: &Options, context: usize, config: &Value, warm: &[u32], turn: Option<u32>)
         -> Result<(Engine, Scheduler)> {
    // the engine's tested settings (BEST_DEFAULTS in python/atse/runtime.py); a value already set wins
    for (k, v) in [
        ("ATSE_DECODE", "q8"), ("ATSE_DECODE_ATTN", "split"), ("ATSE_DECODE_SMALL", "1"), ("ATSE_DECODE_FUSE", "1"),
        ("ATSE_B5_PLANAR", "1"), ("ATSE_DECODE_FUSE_MIXED", "1"), ("ATSE_DECODE_QKR", "1"), ("ATSE_PREFILL", "mmq"),
        ("ATSE_MMQ_WM", "2c"), ("ATSE_MMQ_RES", "5"), ("ATSE_MMQ_RES_ROLES", "gate,up"), ("ATSE_MMQ_RES_LOOP", "s"),
        ("ATSE_MMQ_ACTRES", "0"), ("ATSE_MMQ_ACTRES_ROLES", "down"), ("ATSE_MMQ_ACTRES_LAYERS", "0-7"),
    ] {
        default_env(k, v);
    }
    if o.drafts == 0 {
        default_env("ATSE_MTP", "0");
    }
    default_env("ATSE_VRAM_RESERVE_MIB", &(900 + 100 * o.parallel.min(16)).to_string());

    let num = |k: &str, d: u64| config[k].as_u64().unwrap_or(d) as usize;
    let heads = num("num_attention_heads", 16).max(1);
    let head_dim = num("head_dim", (num("hidden_size", 1024) / heads) as u64);
    let block = ((256usize << 20) / (heads * (2 * context + 2 * head_dim) * 4)).clamp(1, 64);
    let info = atse_cuda::Cuda::load().and_then(|c| c.device_info(o.device)).map_err(Error::engine)?;
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let mut chunks = if context >= 8192 { vec![2048, 512] } else { vec![512] };
    if context >= 8192 && num("num_experts", 0) > 0 && info.compute_capability.0 >= 8 && size > info.free_mem_bytes {
        chunks.insert(0, 4096);
    }
    let mut engine = None;
    for (i, &chunk) in chunks.iter().enumerate() {
        let opts = EngineOptions {
            device: o.device, max_tokens: context, prefill_chunk: chunk, attention_block: block, embedding_on_host: o.embedding_in_ram,
            ..EngineOptions::default()
        };
        match Engine::load(path, opts) {
            Ok(e) => {
                engine = Some(e);
                break;
            }
            Err(e) if i + 1 < chunks.len() && e.to_string().contains("out of device memory") => {}
            Err(e) => {
                return Err(Error::engine(format!("{e} ({}, {:.1} GiB free)", info.name, info.free_mem_bytes as f64 / (1u64 << 30) as f64)))
            }
        }
    }
    let mut engine = engine.expect("the last chunk size returns an engine or an error");

    let mut sched = Scheduler::new(engine.prefill_chunk(), o.parallel);
    if o.drafts > 0 {
        sched.set_spec(&mut engine, o.drafts, 1);
    }
    // every number of requests once (each has its own recorded steps), and a long prompt
    let long: Vec<u32> = warm.iter().copied().cycle().take(600.min(context / 2)).collect();
    for i in 0..o.parallel {
        let prompt = if i == 0 { long.clone() } else { warm.to_vec() };
        let params = GenParams {
            sampling: Sampling::Nucleus { temperature: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0, seed: 0 },
            max_new: i + 2, stop: Vec::new(), anti_loop: engine.anti_loop().clone(),
        };
        match sched.submit(&engine, prompt, params) {
            Ok(_) => {}
            Err(e) if i > 0 && no_room(&e) => break,        // the others will wait for a place
            Err(e) => return Err(Error::engine(e)),
        }
    }
    while sched.active() > 0 {
        sched.step(&mut engine).map_err(Error::engine)?;
    }
    sched.prefix_cap = o.prefix_cache;
    sched.turn_token = turn;
    engine.context().pool_trim().map_err(Error::engine)?;
    engine.moe_loans_set(true, false).map_err(Error::engine)?;
    Ok((engine, sched))
}

fn no_room(e: &atse_runtime::RuntimeError) -> bool {
    e.to_string().contains("not enough GPU memory")
}

// ---------------------------------------------------------------------------------------------------- the engine thread
struct Live {
    job: Job,
    split: Splitter,
    started: Instant,
    first: Option<Instant>,
    n: usize,
    cached: usize,
    forced_left: usize,
    in_think: bool,
    think_done: bool,
    think_tokens: usize,
}

struct Loop {
    // dropped in this order: the requests' caches before the engine they belong to
    sched: Scheduler,
    engine: Engine,
    text: Arc<Text>,
    rx: Receiver<Job>,
    closing: Arc<AtomicBool>,
    slots: usize,
    waiting: VecDeque<Job>,
    live: HashMap<u64, Live>,
}

impl Loop {
    fn run(mut self) {
        while self.gather() {
            self.admit();
            let gone: Vec<u64> = self.live.iter().filter(|(_, l)| l.job.cancel.load(Ordering::Acquire)).map(|(&id, _)| id).collect();
            for id in gone {
                self.sched.cancel(id);
                self.finish(id, "cancelled");
            }
            if self.live.is_empty() {
                continue;
            }
            match self.sched.step(&mut self.engine) {
                Ok(events) => {
                    for e in events {
                        if e.token.is_some_and(|t| !self.token(e.id, t)) {
                            self.sched.cancel(e.id);
                            self.finish(e.id, "stop");
                        } else if let Some(f) = e.finish {
                            self.finish(e.id, match f {
                                Finish::Stop => "stop",
                                Finish::Length => "length",
                                Finish::Cancelled => "cancelled",
                            });
                        }
                    }
                }
                // a failed step ends the requests in it, not the model
                Err(e) => {
                    for (id, l) in std::mem::take(&mut self.live) {
                        self.sched.cancel(id);
                        let _ = l.job.tx.send(Msg::Failed(Error::engine(&e)));
                    }
                }
            }
        }
    }

    /// Take in new requests; waits when there is nothing to do. False: the model is being closed.
    fn gather(&mut self) -> bool {
        if self.live.is_empty() && self.waiting.is_empty() {
            let Ok(j) = self.rx.recv() else { return false };
            self.waiting.push_back(j);
            let end = Instant::now() + GATHER;
            while let Ok(j) = self.rx.recv_timeout(end.saturating_duration_since(Instant::now())) {
                self.waiting.push_back(j);
            }
        }
        loop {
            match self.rx.try_recv() {
                Ok(j) => self.waiting.push_back(j),
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
        !self.closing.load(Ordering::Acquire)
    }

    fn admit(&mut self) {
        while self.live.len() < self.slots {
            let Some(mut job) = self.waiting.pop_front() else { return };
            if job.cancel.load(Ordering::Acquire) {
                let _ = job.tx.send(Msg::Done(json!({"finish_reason": "cancelled", "usage": {"prompt_tokens": job.ids.len(), "completion_tokens": 0}})));
                continue;
            }
            let params = GenParams {
                sampling: job.sampling, max_new: job.max_new, stop: self.text.marks.stop.clone(), anti_loop: self.engine.anti_loop().clone(),
            };
            match self.sched.submit(&self.engine, job.ids.clone(), params) {
                Ok(id) => {
                    if let Some(f) = job.format.take() {
                        self.sched.constrain(id, Box::new(f), self.text.marks.think_end.filter(|_| job.in_think));
                    }
                    let (split, cached) = (Splitter::new(job.in_think, job.stops.clone()), self.sched.cached(id).unwrap_or(0));
                    self.live.insert(id, Live {
                        in_think: job.in_think, job, split, started: Instant::now(), first: None, n: 0, cached, forced_left: 0,
                        think_done: false, think_tokens: 0,
                    });
                }
                Err(e) if no_room(&e) && !self.live.is_empty() => {
                    self.waiting.push_front(job);           // until a running request ends
                    return;
                }
                Err(e) => {
                    let _ = job.tx.send(Msg::Failed(Error::engine(e)));
                }
            }
        }
    }

    /// One new token of a request. False: its text has reached a stop text.
    fn token(&mut self, id: u64, tok: u32) -> bool {
        let Some(l) = self.live.get_mut(&id) else { return true };
        let (t, marks) = (&self.text, &self.text.marks);
        l.first.get_or_insert_with(Instant::now);
        l.n += 1;
        let forced = l.forced_left > 0;
        if forced {
            l.forced_left -= 1;
        } else if l.job.thinking {
            if l.in_think && Some(tok) == marks.think_end {
                (l.in_think, l.think_done) = (false, true);
            } else if l.in_think || (!l.think_done && Some(tok) == marks.think_start) {
                l.in_think = true;
                l.think_tokens += 1;
            }
            if l.in_think && l.job.budget.is_some_and(|b| l.think_tokens >= b) && !marks.stop.contains(&tok) && l.n < l.job.max_new
                && !t.force.is_empty() && self.sched.force(id, &t.force)
            {
                l.forced_left = t.force.len();
                (l.in_think, l.think_done) = (false, true);
            }
        }
        let mut out = Vec::new();
        l.split.push(tok, forced, marks, &|ids| t.decode(ids), &mut out);
        give(&l.job, out);
        !l.split.stopped
    }

    fn finish(&mut self, id: u64, reason: &str) {
        let Some(mut l) = self.live.remove(&id) else { return };
        let mut out = Vec::new();
        let t = &self.text;
        l.split.finish(&|ids| t.decode(ids), &mut out);
        give(&l.job, out);
        let ms = |a: Instant, b: Instant| (b.duration_since(a).as_secs_f64() * 1e4).round() / 10.0;
        let end = Instant::now();
        let first = l.first.unwrap_or(end);
        let wrote = end.duration_since(first).as_secs_f64();
        let _ = l.job.tx.send(Msg::Done(json!({
            "finish_reason": reason,
            "usage": {"prompt_tokens": l.job.ids.len(), "completion_tokens": l.n, "cached_tokens": l.cached, "thinking_tokens": l.think_tokens},
            "timings": {
                "queued_ms": ms(l.job.queued, l.started), "first_token_ms": ms(l.started, first),
                "tokens_per_second": if wrote > 0.0 && l.n > 1 { ((l.n - 1) as f64 / wrote * 10.0).round() / 10.0 } else { 0.0 },
            },
        })));
    }
}

fn give(job: &Job, out: Vec<(bool, String)>) {
    for (thinking, text) in out {
        // a reader that is gone has set `cancel`: the next turn of the loop ends the request
        let _ = job.tx.send(Msg::Piece(if thinking { Piece::Thinking(text) } else { Piece::Text(text) }));
    }
}
