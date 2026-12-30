//! `atse-anygpu`: run `.atse` models on any GPU (Vulkan / DX12 / Metal).

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use atse_anygpu::{gpu, Engine, Error, Options, Result, Sampling};
use tokenizers::Tokenizer;

const USAGE: &str = "\
atse-anygpu: ATSE models on any GPU (AMD, Intel, NVIDIA, Apple) through Vulkan / DX12 / Metal

USAGE:
  atse-anygpu devices                       list GPUs (index = --device)
  atse-anygpu info  <model>                 load the model, show formats and memory
  atse-anygpu run   <model> -p <prompt>     generate one reply
  atse-anygpu chat  <model>                 interactive chat (empty line or /quit ends)
  atse-anygpu score <model> --text <file>   perplexity over windows of --window tokens
  atse-anygpu bench <model>                 prefill and decode speed
  atse-anygpu selftest <model>              check the GPU kernels against the CPU reference decoders

  atse-anygpu worker <model>                engine process of ATSE Local (JSON lines on stdin / stdout)

OPTIONS:
  --backend <auto|vulkan|dx12|metal|gl>   graphics API (default auto: Vulkan, then DX12 / Metal)
  --device <i>                             adapter index from `devices` (default 0)
  --ctx <n>                                context length / KV-cache positions (default 4096)
  --chunk <n>                              prefill tokens per submission, at most (default 256; less on slow GPUs)
  --snapshots <n>                          state snapshots kept for chat reuse, hybrid models (worker; default 0)
  --json                                   `devices` as JSON
  -p, --prompt <text>                      prompt (run)
  --raw                                    no chat template (run)
  --print-ids                              print prompt and output token ids as JSON (run; no stop tokens)
  --think                                  let Qwen3 models think (default off: empty <think> block)
  --max-new <n>                            tokens to generate (default 512)
  --temp <t> --top-k <k> --top-p <p> --min-p <p> --seed <s>   sampling (default greedy)
  --text <file> --window <n> --windows <n> --dump-tokens <file.json>   score options (window 1024)
  --prompt-len <n> --gen <n>               bench options (default 512, 128)
";

struct Args {
    cmd: String,
    model: Option<PathBuf>,
    kv: Vec<(String, String)>,
    flags: Vec<String>,
}

impl Args {
    fn parse() -> Result<Args> {
        let mut it = std::env::args().skip(1);
        let cmd = it.next().unwrap_or_default();
        let (mut model, mut kv, mut flags) = (None, Vec::new(), Vec::new());
        let rest: Vec<String> = it.collect();
        let mut i = 0;
        while i < rest.len() {
            let a = &rest[i];
            if matches!(a.as_str(), "--raw" | "--think" | "--print-ids" | "--json") {
                flags.push(a.clone());
            } else if let Some(k) = a.strip_prefix("--").or_else(|| a.strip_prefix('-').filter(|s| s.len() == 1)) {
                let v = rest.get(i + 1).ok_or_else(|| Error::msg(format!("{a} needs a value")))?;
                kv.push((if k == "p" { "prompt".into() } else { k.to_string() }, v.clone()));
                i += 1;
            } else if model.is_none() {
                model = Some(PathBuf::from(a));
            } else {
                return Err(Error::msg(format!("unexpected argument '{a}'")));
            }
            i += 1;
        }
        Ok(Args { cmd, model, kv, flags })
    }

    fn get(&self, k: &str) -> Option<&str> {
        self.kv.iter().rev().find(|(a, _)| a == k).map(|(_, v)| v.as_str())
    }

    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T> {
        match self.get(k) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| Error::msg(format!("--{k}: bad value '{v}'"))),
        }
    }

    fn flag(&self, f: &str) -> bool {
        self.flags.iter().any(|x| x == f)
    }

    fn model(&self) -> Result<&PathBuf> {
        self.model.as_ref().ok_or_else(|| Error::msg("give the model path (.atse file, shard manifest or directory)"))
    }

    fn options(&self) -> Result<Options> {
        Ok(Options {
            max_tokens: self.num("ctx", 4096)?,
            prefill_chunk: self.num("chunk", 256)?,
            backend: self.get("backend").map(str::to_owned),
            device: self.get("device").map(|v| v.parse()).transpose().map_err(|_| Error::msg("--device: bad index"))?,
            rope_yarn: None,
            snapshots: self.num("snapshots", 0)?,
        })
    }

    fn sampling(&self) -> Result<Sampling> {
        Ok(Sampling {
            temperature: self.num("temp", 0.0)?,
            top_k: self.num("top-k", 0)?,
            top_p: self.num("top-p", 1.0)?,
            min_p: self.num("min-p", 0.0)?,
            seed: self.num("seed", 42)?,
        })
    }
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn load(a: &Args) -> Result<Engine> {
    let path = a.model()?;
    eprintln!("loading {} ...", path.display());
    let e = Engine::load(path, a.options()?)?;
    let i = &e.gpu.info;
    let (w, kv, work) = e.memory();
    eprintln!(
        "{} via {:?} ({:?}); loaded in {:.1} s; GPU memory: weights {:.0} MiB, KV cache {:.0} MiB ({} positions), work {:.0} MiB",
        i.name, i.backend, i.device_type, e.load_seconds, mib(w), mib(kv), e.opts.max_tokens, mib(work)
    );
    Ok(e)
}

fn mib(b: u64) -> f64 {
    b as f64 / (1u64 << 20) as f64
}

fn tokenizer(e: &Engine) -> Result<Tokenizer> {
    let bytes = e.file("tokenizer.json")?.ok_or_else(|| Error::msg("model has no embedded tokenizer.json"))?;
    Tokenizer::from_bytes(&bytes).map_err(|err| Error::msg(format!("tokenizer.json: {err}")))
}

fn encode(tk: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tk.encode(text, false).map_err(|e| Error::msg(format!("tokenize: {e}")))?.get_ids().to_vec())
}

/// ChatML (Qwen) turn when the tokenizer knows `<|im_start|>`; Qwen3 hybrid models get an empty think block unless
/// `think`. Other models: the text as is.
struct Template {
    chatml: bool,
    think_tokens: bool,
}

impl Template {
    fn new(tk: &Tokenizer) -> Template {
        Template { chatml: tk.token_to_id("<|im_start|>").is_some(), think_tokens: tk.token_to_id("<think>").is_some() }
    }

    fn user_turn(&self, msg: &str, think: bool) -> String {
        if !self.chatml {
            return msg.to_string();
        }
        let mut s = format!("<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n");
        if self.think_tokens && !think {
            s.push_str("<think>\n\n</think>\n\n");
        }
        s
    }

    fn end_turn(&self) -> &'static str {
        if self.chatml { "<|im_end|>\n" } else { "\n" }
    }
}

fn stop_tokens(e: &Engine, tk: &Tokenizer) -> Vec<u32> {
    let mut s = e.config.eos_token_ids.clone();
    for t in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"] {
        if let Some(id) = tk.token_to_id(t) {
            if !s.contains(&id) {
                s.push(id);
            }
        }
    }
    s
}

/// Prints decoded text as tokens arrive (whole UTF-8 characters only).
struct Streamer<'a> {
    tk: &'a Tokenizer,
    ids: Vec<u32>,
    printed: usize,
}

impl Streamer<'_> {
    fn push(&mut self, id: u32) {
        self.ids.push(id);
        if let Ok(text) = self.tk.decode(&self.ids, true) {
            if !text.ends_with('\u{FFFD}') && text.len() > self.printed && text.is_char_boundary(self.printed) {
                print!("{}", &text[self.printed..]);
                let _ = std::io::stdout().flush();
                self.printed = text.len();
            }
        }
    }
}

fn print_stats(st: &atse_anygpu::GenerateStats) {
    eprintln!(
        "\n[{} prompt tokens: {:.1} tok/s | {} new tokens: {:.1} tok/s]",
        st.prompt_tokens, st.prefill_tokens_per_s, st.new_tokens, st.decode_tokens_per_s
    );
}

fn real_main() -> Result<()> {
    let a = Args::parse()?;
    match a.cmd.as_str() {
        "devices" => {
            let list = gpu::list_adapters(a.get("backend"))?;
            if a.flag("--json") {
                let v: Vec<_> = list.iter().map(|d| serde_json::json!({"index": d.index, "name": d.name,
                    "backend": format!("{:?}", d.backend), "kind": format!("{:?}", d.kind), "driver": d.driver})).collect();
                println!("{}", serde_json::Value::from(v));
                return Ok(());
            }
            if list.is_empty() {
                println!("no GPU adapters found");
            }
            for d in list {
                println!("{}: {} [{:?}, {:?}] {}", d.index, d.name, d.backend, d.kind, d.driver);
            }
        }
        "info" => {
            let e = load(&a)?;
            let c = &e.config;
            println!("model: {:?}, {} layers, hidden {}, heads {} / kv {}, head_dim {}, vocab {}",
                     c.arch, c.layers, c.hidden, c.heads, c.kv_heads, c.head_dim, c.vocab);
            println!("weight formats on the GPU:");
            for (f, n) in e.formats() {
                println!("  {n:4} x {f}");
            }
        }
        "run" => {
            let mut e = load(&a)?;
            let tk = tokenizer(&e)?;
            let prompt = a.get("prompt").ok_or_else(|| Error::msg("run needs -p <prompt>"))?;
            let text = if a.flag("--raw") { prompt.to_string() } else { Template::new(&tk).user_turn(prompt, a.flag("--think")) };
            let ids = encode(&tk, &text)?;
            // --print-ids: exactly --max-new tokens (no stop tokens), then the ids as JSON (for engine comparisons)
            let stop = if a.flag("--print-ids") { Vec::new() } else { stop_tokens(&e, &tk) };
            let mut sm = Streamer { tk: &tk, ids: Vec::new(), printed: 0 };
            let (out, st) = e.generate(&ids, a.num("max-new", 512)?, &a.sampling()?, &stop, |t| {
                sm.push(t);
                true
            })?;
            println!();
            print_stats(&st);
            if a.flag("--print-ids") {
                println!("IDS {}", serde_json::json!({"prompt": ids, "out": out}));
            }
        }
        "chat" => {
            let mut e = load(&a)?;
            let tk = tokenizer(&e)?;
            let tpl = Template::new(&tk);
            let stop = stop_tokens(&e, &tk);
            let s = a.sampling()?;
            let max_new = a.num("max-new", 512)?;
            eprintln!("chat ready (context {} tokens). Empty line or /quit to end, /reset to clear.", e.opts.max_tokens);
            let stdin = std::io::stdin();
            loop {
                print!("\n> ");
                let _ = std::io::stdout().flush();
                let mut line = String::new();
                if stdin.lock().read_line(&mut line).map_err(|err| Error::msg(err.to_string()))? == 0 {
                    break;
                }
                let msg = line.trim();
                if msg.is_empty() || msg == "/quit" {
                    break;
                }
                if msg == "/reset" {
                    e.reset();
                    eprintln!("(history cleared)");
                    continue;
                }
                let ids = encode(&tk, &tpl.user_turn(msg, a.flag("--think")))?;
                if e.seq_len() + ids.len() + max_new + 8 > e.opts.max_tokens {
                    eprintln!("(context full: history cleared)");
                    e.reset();
                }
                let mut sm = Streamer { tk: &tk, ids: Vec::new(), printed: 0 };
                let (out, st) = e.generate(&ids, max_new, &s, &stop, |t| {
                    sm.push(t);
                    true
                })?;
                println!();
                print_stats(&st);
                // close the turn in the cache: the last generated token (not yet appended) and the end marker
                let mut tail = out.last().map(|&t| vec![t]).unwrap_or_default();
                if st.stopped {
                    tail.clear();
                }
                tail.extend(encode(&tk, tpl.end_turn())?);
                if e.seq_len() + tail.len() < e.opts.max_tokens {
                    e.prefill(&tail)?;
                }
            }
        }
        "score" => {
            let path = a.get("text").ok_or_else(|| Error::msg("score needs --text <file>"))?;
            let text = std::fs::read_to_string(path).map_err(|err| Error::msg(format!("{path}: {err}")))?;
            let win: usize = a.num("window", 1024)?;
            let mut opts = a.options()?;
            opts.max_tokens = opts.max_tokens.max(win);
            let e0 = Engine::load(a.model()?, opts);
            let mut e = e0?;
            eprintln!("{} via {:?}", e.gpu.info.name, e.gpu.info.backend);
            let tk = tokenizer(&e)?;
            let ids = encode(&tk, &text)?;
            let n_win = (ids.len() / win).min(a.num("windows", usize::MAX)?);
            if n_win == 0 {
                return Err(Error::msg(format!("text has {} tokens, fewer than one window of {win}", ids.len())));
            }
            let windows: Vec<&[u32]> = (0..n_win).map(|w| &ids[w * win..(w + 1) * win]).collect();
            if let Some(dump) = a.get("dump-tokens") {
                let js = serde_json::to_string(&windows).expect("json");
                std::fs::write(dump, js).map_err(|err| Error::msg(format!("{dump}: {err}")))?;
            }
            let t0 = Instant::now();
            let (mut sum, mut n) = (0f64, 0usize);
            for (wi, w) in windows.iter().enumerate() {
                let nll = e.score(w)?;
                let ws: f64 = nll.iter().sum();
                sum += ws;
                n += nll.len();
                eprintln!("window {wi}: ppl {:.4}", (ws / nll.len() as f64).exp());
            }
            let secs = t0.elapsed().as_secs_f64();
            println!("perplexity {:.4} over {n_win} windows x {win} tokens ({:.0} tok/s)", (sum / n as f64).exp(),
                     (n_win * win) as f64 / secs);
        }
        "bench" => {
            let mut e = load(&a)?;
            let plen: usize = a.num("prompt-len", 512)?;
            let gen: usize = a.num("gen", 128)?;
            // deterministic pseudo-text: ids spread over the vocabulary (no tokenizer needed)
            let vocab = e.config.vocab as u64;
            let prompt: Vec<u32> = (0..plen as u64).map(|i| ((i * 7919 + 13) % vocab.min(100_000)) as u32).collect();
            let s = Sampling::greedy();
            for round in 0..2 {
                e.reset();
                let (out, st) = e.generate(&prompt, gen, &s, &[], |_| true)?;
                eprintln!(
                    "round {round}: prefill {plen} tokens {:.3} s ({:.1} tok/s); decode {} tokens {:.1} tok/s",
                    st.prefill_s, st.prefill_tokens_per_s, out.len(), st.decode_tokens_per_s
                );
            }
        }
        "worker" => atse_anygpu::worker::run(a.model()?, a.options()?)?,
        "selftest" => {
            let path = a.model()?;
            let model = atse_shards::ShardedModel::open(path).map_err(|err| Error::msg(err.to_string()))?;
            let name = "atse.file/config.json";
            let cfg = model.shard_of(name).ok_or_else(|| Error::msg("no embedded config.json"))?
                .tensor_data(name).map_err(|err| Error::msg(err.to_string()))?;
            let cfg = atse_anygpu::ModelConfig::from_json(&String::from_utf8_lossy(&cfg))?;
            let g = gpu::Gpu::open(a.get("backend"), a.get("device").and_then(|d| d.parse().ok()))?;
            println!("{} via {:?} ({:?})", g.info.name, g.info.backend, g.info.device_type);
            let checks = if a.get("bench-tensor").is_some() { Vec::new() } else { atse_anygpu::selftest::run(&g, &model, &cfg)? };
            for c in &checks {
                println!("{:4} {:40} {:28} m={:3} rel_l2 {:.2e}", if c.pass { "ok" } else { "FAIL" }, c.tensor, c.format,
                         c.tokens, c.rel_l2);
            }
            if let Some(t) = a.get("bench-tensor") {
                for (m, gbs, us) in atse_anygpu::selftest::bench(&g, &model, t, 200)? {
                    println!("bench {t} m={m}: {us:.1} us per call, {gbs:.0} GB/s of weights");
                }
                return Ok(());
            }
            let bad = checks.iter().filter(|c| !c.pass).count();
            if bad > 0 {
                return Err(Error::msg(format!("{bad} of {} checks failed", checks.len())));
            }
            println!("all {} checks passed", checks.len());
        }
        "" | "help" | "-h" | "--help" => print!("{USAGE}"),
        other => return Err(Error::msg(format!("unknown command '{other}'\n\n{USAGE}"))),
    }
    Ok(())
}
