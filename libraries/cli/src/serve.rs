//! A small server with OpenAI's interface, for languages without a package of their own:
//! GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions.

use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use atse_engine::{Kind, Model, Piece, Stream};
use serde_json::{json, Map, Value};
use tiny_http::{Header, Method, Request, Response, Server};

use crate::Any;

const MAX_BODY: u64 = 32 << 20;
/// Requests handled at once: far more than the engine's places and queue.
const MAX_THREADS: usize = 256;
/// How often a silent stream sends a comment, which also shows whether the client is still there.
const ALIVE: Duration = Duration::from_secs(10);

struct Serving {
    model: Model,
    name: String,
    key: Option<String>,
    count: AtomicU64,
    started: u64,
}

struct Failure(u16, String);

impl From<atse_engine::Error> for Failure {
    fn from(e: atse_engine::Error) -> Failure {
        let code = match e.kind {
            Kind::Invalid => 400,
            Kind::License => 403,
            Kind::Busy => 429,
            Kind::Engine => 500,
        };
        Failure(code, e.message)
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Before the model is loaded: an address others can reach needs a key.
pub fn check(host: &str, key: Option<&str>) -> Any<()> {
    if key == Some("") {
        return Err("the API key is empty".into());
    }
    if key.is_none() && !matches!(host, "127.0.0.1" | "::1" | "localhost") {
        return Err(format!("{host} can be reached by other computers: give --api-key").into());
    }
    Ok(())
}

/// Counts a request until it is done, also if handling it panics.
struct Handling(Arc<AtomicUsize>);

impl Drop for Handling {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub fn run(model: Model, host: &str, port: u16, key: Option<String>, name: String) -> Any<()> {
    let server = Server::http((host, port)).map_err(|e| format!("cannot listen on {host}:{port}: {e}"))?;
    eprintln!("{name} is ready at http://{host}:{port}/v1");
    let s = Arc::new(Serving { model, name, key, count: AtomicU64::new(1), started: now() });
    let busy = Arc::new(AtomicUsize::new(0));
    for req in server.incoming_requests() {
        let before = busy.fetch_add(1, Ordering::AcqRel);
        let place = Handling(busy.clone());
        if before >= MAX_THREADS {
            refuse(req, Failure(503, "too many requests at once".into()));
            continue;
        }
        let s = s.clone();
        std::thread::spawn(move || {
            let _place = place;
            s.handle(req);
        });
    }
    Ok(())
}

fn reply(req: Request, code: u16, body: &Value) {
    let json = Header::from_bytes("Content-Type", "application/json").expect("a plain header");
    // an error means that the client has left
    let _ = req.respond(Response::from_string(body.to_string()).with_status_code(code).with_header(json));
}

fn refuse(req: Request, Failure(code, message): Failure) {
    let kind = match code {
        401 => "authentication_error",
        429 | 503 => "overloaded_error",
        500 => "server_error",
        _ => "invalid_request_error",
    };
    reply(req, code, &json!({"error": {"message": message, "type": kind, "code": code}}));
}

/// Takes the same time for every wrong key of the right length.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

/// What OpenAI's clients send but the engine does not need. Everything else it does not know is refused by the engine: a
/// setting must not be ignored silently.
fn clean(body: &mut Map<String, Value>) {
    const UNUSED: [&str; 8] = ["model", "stream", "stream_options", "user", "metadata", "store", "service_tier", "parallel_tool_calls"];
    body.retain(|k, v| {
        let neutral = match k.as_str() {
            "n" | "best_of" => v.as_i64() == Some(1),
            "logprobs" | "echo" => *v == false,
            "tool_choice" => v == "auto",
            "response_format" => v["type"] == "text",
            "logit_bias" => v.as_object().is_some_and(Map::is_empty),
            "frequency_penalty" => v.as_f64() == Some(0.0),
            k => UNUSED.contains(&k),
        };
        !neutral && !v.is_null()
    });
}

impl Serving {
    fn allowed(&self, req: &Request) -> Result<(), Failure> {
        let get = |name: &'static str| req.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str());
        if let Some(key) = &self.key {
            if !get("Authorization").and_then(|v| v.strip_prefix("Bearer ")).is_some_and(|k| same(k.trim(), key)) {
                return Err(Failure(401, "wrong or missing API key".into()));
            }
        } else if get("Origin").is_some() {
            // without a key, any web page open on this computer could otherwise use the model
            return Err(Failure(403, "web pages need an API key: start the server with --api-key".into()));
        }
        Ok(())
    }

    fn handle(&self, mut req: Request) {
        let path = req.url().split('?').next().unwrap_or_default().to_string();
        if path == "/health" {
            return reply(req, 200, &json!({"status": "ok"}));
        }
        if let Err(f) = self.allowed(&req) {
            return refuse(req, f);
        }
        let chat = match (req.method(), path.as_str()) {
            (Method::Get, "/v1/models") => {
                let one = json!({"id": self.name, "object": "model", "created": self.started, "owned_by": "local"});
                return reply(req, 200, &json!({"object": "list", "data": [one]}));
            }
            (Method::Post, "/v1/chat/completions") => true,
            (Method::Post, "/v1/completions") => false,
            _ => return refuse(req, Failure(404, format!("nothing at {path}"))),
        };
        let (stream, live, usage) = match self.start(&mut req, chat) {
            Ok(x) => x,
            Err(f) => return refuse(req, f),
        };
        let id = format!("{}-{}-{}", if chat { "chatcmpl" } else { "cmpl" }, self.started, self.count.fetch_add(1, Ordering::Relaxed));
        if live {
            // an error means that the client has left; the stream, dropped with this call, ends the request
            let _ = self.live(req.into_writer(), stream, chat, &id, usage);
        } else {
            self.whole(req, stream, chat, &id);
        }
    }

    /// Read the body and start the request: (its stream, send it piece by piece?, with the usage at the end?)
    fn start(&self, req: &mut Request, chat: bool) -> Result<(Stream, bool, bool), Failure> {
        let bad = |m: &str| Failure(400, m.to_string());
        let mut text = String::new();
        req.as_reader().take(MAX_BODY + 1).read_to_string(&mut text).map_err(|_| bad("the body is not UTF-8 text"))?;
        if text.len() as u64 > MAX_BODY {
            return Err(Failure(413, "the request is too large".into()));
        }
        let mut body: Map<String, Value> = serde_json::from_str(&text).map_err(|e| bad(&format!("not a JSON object: {e}")))?;
        let live = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let usage = body.get("stream_options").is_some_and(|o| o["include_usage"] == true);
        if body.contains_key(if chat { "prompt" } else { "messages" }) {
            return Err(bad("'messages' belong to /v1/chat/completions, 'prompt' to /v1/completions"));
        }
        clean(&mut body);
        Ok((self.model.send(&body)?, live, usage))
    }

    fn object(&self, chat: bool, id: &str, live: bool, choices: Value) -> Value {
        let kind = match (chat, live) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            _ => "text_completion",
        };
        json!({"id": id, "object": kind, "created": now(), "model": self.name, "choices": choices})
    }

    fn whole(&self, req: Request, mut stream: Stream, chat: bool, id: &str) {
        let (mut text, mut thinking) = (String::new(), String::new());
        for piece in &mut stream {
            match piece {
                Ok(Piece::Text(t)) => text.push_str(&t),
                Ok(Piece::Thinking(t)) => thinking.push_str(&t),
                Err(e) => return refuse(req, e.into()),
            }
        }
        let r = stream.result().unwrap_or_default();
        let mut choice = json!({"index": 0, "finish_reason": r["finish_reason"]});
        if chat {
            choice["message"] = json!({"role": "assistant", "content": text});
            if !thinking.is_empty() {
                choice["message"]["reasoning_content"] = thinking.into();
            }
        } else {
            choice["text"] = text.into();
        }
        let mut out = self.object(chat, id, false, json!([choice]));
        out["usage"] = usage_of(&r);
        out["timings"] = r["timings"].clone();
        reply(req, 200, &out);
    }

    /// Server-sent events. Written by hand: the library's own writer waits until it has 8 KB.
    fn live(&self, mut w: Box<dyn Write + Send>, mut stream: Stream, chat: bool, id: &str, usage: bool) -> std::io::Result<()> {
        w.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n")?;
        // one chunk; an empty one ends the answer
        let mut put = |s: &str| {
            w.write_all(format!("{:x}\r\n{s}\r\n", s.len()).as_bytes())?;
            w.flush()
        };
        let part = |delta: Value, finish: &Value| {
            let mut choice = json!({"index": 0, "finish_reason": finish});
            choice[if chat { "delta" } else { "text" }] = delta;
            format!("data: {}\n\n", self.object(chat, id, true, json!([choice])))
        };
        if chat {
            put(&part(json!({"role": "assistant", "content": ""}), &Value::Null))?;
        }
        while !stream.ended() {
            match stream.next_within(ALIVE) {
                Ok(Some(Piece::Text(t))) => put(&part(if chat { json!({"content": t}) } else { t.into() }, &Value::Null))?,
                Ok(Some(Piece::Thinking(t))) if chat => put(&part(json!({"reasoning_content": t}), &Value::Null))?,
                Ok(Some(Piece::Thinking(_))) => {}
                Ok(None) if stream.ended() => {}
                Ok(None) => put(": waiting\n\n")?,
                Err(e) => {
                    put(&format!("data: {}\n\n", json!({"error": {"message": e.message, "type": "server_error"}})))?;
                    return put("");
                }
            }
        }
        let r = stream.result().unwrap_or_default();
        put(&part(if chat { json!({}) } else { "".into() }, &r["finish_reason"]))?;
        if usage {
            let mut last = self.object(chat, id, true, json!([]));
            last["usage"] = usage_of(&r);
            put(&format!("data: {last}\n\n"))?;
        }
        put("data: [DONE]\n\n")?;
        put("")
    }
}

/// The engine's counts under OpenAI's names.
fn usage_of(r: &Value) -> Value {
    let n = |k: &str| r["usage"][k].as_u64().unwrap_or(0);
    json!({
        "prompt_tokens": n("prompt_tokens"), "completion_tokens": n("completion_tokens"),
        "total_tokens": n("prompt_tokens") + n("completion_tokens"),
        "prompt_tokens_details": {"cached_tokens": n("cached_tokens")},
        "completion_tokens_details": {"reasoning_tokens": n("thinking_tokens")},
    })
}
