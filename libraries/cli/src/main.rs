//! atse-engine: run a model from the command line or a script, or serve it to programs in any language.
//! Written 2026-12-20, tested 12-21 on Windows.

mod serve;

use std::io::{IsTerminal, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use atse_engine::{devices, prepare, prepare_progress, version, Kind, Model, Options, Piece};
use clap::{Args, Parser, Subcommand};
use serde_json::{json, Map, Value};

type Any<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(name = "atse-engine", version, about = "Run .atse language models on an NVIDIA card")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Answer one question; without a question, chat (or read the question from a pipe)
    Run {
        #[command(flatten)]
        load: Load,
        question: Option<String>,
        #[command(flatten)]
        ask: Ask,
        /// Continue the text as it is, without the model's chat format
        #[arg(long)]
        raw: bool,
        /// Print one JSON object with the answer, instead of text as it comes
        #[arg(long)]
        json: bool,
        /// Add the text that comes through a pipe to the question
        #[arg(long)]
        stdin: bool,
        /// Also show what the model thinks (on stderr)
        #[arg(long)]
        show_thinking: bool,
    },
    /// Serve the model with OpenAI's interface, for programs in any language
    Serve {
        #[command(flatten)]
        load: Load,
        /// Address to listen on; other computers can reach 0.0.0.0, which needs --api-key
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8077)]
        port: u16,
        /// Programs must send it as "Authorization: Bearer KEY"
        #[arg(long, env = "ATSE_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        /// The model's name for the programs (default: the file's name)
        #[arg(long)]
        name: Option<String>,
    },
    /// Load the model and print its facts (JSON)
    Info {
        #[command(flatten)]
        load: Load,
    },
    /// Print the tokens of a text (JSON)
    Tokenize {
        #[command(flatten)]
        load: Load,
        text: String,
    },
    /// The NVIDIA cards (JSON)
    Devices,
    /// Fetch NVIDIA's cuBLAS once (about 380 MB, to .atse/lib in your user folder); the engine needs it
    Prepare,
}

#[derive(Args)]
struct Load {
    /// The .atse file
    model: PathBuf,
    #[arg(long, default_value_t = 0)]
    device: i32,
    /// Tokens a conversation can have, prompt and answer together (0 = 8192, or the model's own limit when smaller)
    #[arg(long, default_value_t = 0)]
    context: usize,
    /// Requests generating at the same time (1-32)
    #[arg(long, default_value_t = 1)]
    parallel: usize,
    /// Guess ahead 0-3 tokens while one request runs; same answers (models with a draft head)
    #[arg(long, default_value_t = 0)]
    drafts: usize,
    /// About 1 GB less on the card for models with a large vocabulary
    #[arg(long)]
    embedding_in_ram: bool,
}

impl Load {
    fn open(self) -> atse_engine::Result<Model> {
        let options = Options {
            device: self.device,
            context: self.context,
            parallel: self.parallel,
            drafts: self.drafts,
            embedding_in_ram: self.embedding_in_ram,
            ..Options::default()
        };
        Model::load(&self.model, &options)
    }
}

#[derive(Args)]
struct Ask {
    /// What the model should know or be, before the question
    #[arg(long)]
    system: Option<String>,
    #[arg(long)]
    max_tokens: Option<usize>,
    #[arg(long)]
    temperature: Option<f32>,
    #[arg(long)]
    top_p: Option<f32>,
    #[arg(long)]
    top_k: Option<usize>,
    #[arg(long)]
    seed: Option<u64>,
    /// End the answer before this text (may be repeated)
    #[arg(long)]
    stop: Vec<String>,
    /// Let the model think first: true or false (default: the model's own)
    #[arg(long)]
    thinking: Option<bool>,
}

impl Ask {
    fn request(&self) -> Map<String, Value> {
        let all = [
            ("max_tokens", json!(self.max_tokens)),
            ("temperature", json!(self.temperature)),
            ("top_p", json!(self.top_p)),
            ("top_k", json!(self.top_k)),
            ("seed", json!(self.seed)),
            ("stop", json!(self.stop)),
            ("thinking", json!(self.thinking)),
        ];
        all.into_iter().filter(|(_, v)| !v.is_null()).map(|(k, v)| (k.to_string(), v)).collect()
    }
}

fn main() -> ExitCode {
    match run(Cli::parse().command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("atse-engine: {e}");
            // a script can tell "wrong request" (2) and "more at once than is free" (3) from everything else (1)
            ExitCode::from(match e.downcast_ref::<atse_engine::Error>().map(|e| e.kind) {
                Some(Kind::Invalid) => 2,
                Some(Kind::License) => 3,
                _ => 1,
            })
        }
    }
}

fn run(command: Command) -> Any<()> {
    match command {
        Command::Devices => println!("{:#}", devices()?),
        Command::Prepare => {
            let work = std::thread::spawn(prepare);
            while !work.is_finished() {
                eprint!("\r{:3} %", prepare_progress()?);
                std::thread::sleep(std::time::Duration::from_millis(300));
            }
            eprintln!();
            work.join().map_err(|_| "the download stopped")??;
            println!("ready");
        }
        Command::Info { load } => {
            let mut info = load.open()?.info()?;
            info["engine"] = version()?.into();
            println!("{info:#}");
        }
        Command::Tokenize { load, text } => println!("{}", json!(load.open()?.tokenize(&text)?)),
        Command::Serve { load, host, port, api_key, name } => {
            let name = name.or_else(|| Some(load.model.file_stem()?.to_string_lossy().into_owned())).unwrap_or_default();
            serve::check(&host, api_key.as_deref())?;
            serve::run(load.open()?, &host, port, api_key, name)?;
        }
        Command::Run { load, question, ask, raw, json, stdin, show_thinking } => {
            let terminal = std::io::stdin().is_terminal();
            let mut piped = String::new();
            // only when asked to, or without a question: a program that starts this one may leave its input open for ever
            if stdin || (question.is_none() && !terminal) {
                std::io::stdin().read_to_string(&mut piped)?;
            }
            let question = match (question, Some(piped).filter(|s| !s.trim().is_empty())) {
                (Some(q), Some(p)) => Some(format!("{q}\n\n{p}")),
                (q, p) => q.or(p),
            };
            let Some(question) = question else {
                if raw || json || !terminal {
                    return Err("give a question".into());
                }
                return chat(&load.open()?, &ask, show_thinking);
            };
            let mut req = ask.request();
            if raw {
                if ask.system.is_some() {
                    return Err("--raw has no place for --system".into());
                }
                req.insert("prompt".into(), question.into());
            } else {
                let system = ask.system.iter().map(|s| json!({"role": "system", "content": s}));
                req.insert("messages".into(), system.chain([json!({"role": "user", "content": question})]).collect());
            }
            let model = load.open()?;
            if json {
                let a = model.complete(&req)?;
                let mut out = Map::from_iter([("text".to_string(), a.text.into()), ("thinking".to_string(), a.thinking.into())]);
                if let Value::Object(r) = a.result {
                    out.extend(r);
                }
                println!("{}", Value::Object(out));
            } else {
                show(&model, &req, show_thinking)?;
            }
        }
    }
    Ok(())
}

/// Print an answer as it comes, and return it.
fn show(model: &Model, req: &Map<String, Value>, show_thinking: bool) -> Any<String> {
    let mut answer = String::new();
    for piece in &mut model.send(req)? {
        match piece? {
            Piece::Text(t) => {
                print!("{t}");
                std::io::stdout().flush()?;
                answer.push_str(&t);
            }
            Piece::Thinking(t) if show_thinking => eprint!("{t}"),
            Piece::Thinking(_) => {}
        }
    }
    println!();
    Ok(answer)
}

fn chat(model: &Model, ask: &Ask, show_thinking: bool) -> Any<()> {
    let mut messages: Vec<Value> = ask.system.iter().map(|s| json!({"role": "system", "content": s})).collect();
    let start = messages.len();
    eprintln!("/new starts over, /bye ends");
    loop {
        eprint!("> ");
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line)? == 0 {
            return Ok(());
        }
        match line.trim() {
            "" => continue,
            "/bye" | "/exit" => return Ok(()),
            "/new" => {
                messages.truncate(start);
                continue;
            }
            q => messages.push(json!({"role": "user", "content": q})),
        }
        let mut req = ask.request();
        req.insert("messages".into(), messages.clone().into());
        match show(model, &req, show_thinking) {
            Ok(a) => messages.push(json!({"role": "assistant", "content": a})),
            // a conversation that has become too long, for example: the chat goes on without this question
            Err(e) => {
                eprintln!("{e}");
                messages.pop();
            }
        }
    }
}
