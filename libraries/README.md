# ATSE in your own program

Run `.atse` language models on your own NVIDIA card, from Python, JavaScript, C, C++, Rust or C#. No server in between, no account, no telemetry.

**Free and open (MIT)**, also for companies, **for up to 8 requests answered at the same time** (all models of a program together; more may wait in line).

| You want | Install | Then, once |
|---|---|---|
| Python 3.9+ | `pip install atse-engine` | nothing |
| JavaScript / TypeScript (Node 18+) | `npm install atse-engine` | `npx atse-engine-prepare` |
| C# (.NET 8) | `dotnet add package AtseEngine` | `await Atse.PrepareAsync()` |
| Rust | `cargo add atse-engine`, and the files in `native/` of `atse-engine-rust-*.zip` in `~/.atse/engine` or next to your program | `atse_engine::prepare()` |
| C or C++17 | `atse-engine-c-*.zip`: `include/`, `lib/`; on Windows the files in `bin/` go next to your program | `atse_prepare()` |
| a command, or a local server for any other language | `atse-engine-cli-*.zip`: unpack, run `atse-engine` | `atse-engine prepare` |

The zip files are at [Releases](https://github.com/atse-ai/ATSE/releases).

**Needs:** Windows 10/11 or Linux (glibc 2.35 or newer), 64-bit, an NVIDIA card from GTX 16 / RTX 20 on, driver 580 or newer. No CUDA toolkit. AMD, Intel and Apple:
not in these packages yet; use the ATSE app, which has a server with OpenAI's interface.

**The step "once"** fetches NVIDIA's cuBLAS (about 380 MB) from NVIDIA's own package to `.atse/lib` in your user folder and checks it. With Python, pip does
this. It is the only thing here that uses the network, and only when you call it. Without a connection: set `ATSE_CUBLAS_DIR` to a folder that holds cuBLAS 13.

**A model:** any `.atse` file of [huggingface.co/atse-ai](https://huggingface.co/atse-ai), for example downloaded with the ATSE app.

## Command line

```
atse-engine prepare                                     once
atse-engine devices
atse-engine run model.atse "Why is the sky blue?"
atse-engine run model.atse                              chat
type report.txt | atse-engine run model.atse "Summarize this:" --stdin --json
atse-engine serve model.atse --parallel 4               http://127.0.0.1:8077/v1
```

`serve` has `/v1/chat/completions`, `/v1/completions` and `/v1/models`. Only programs on this computer reach it; `--host 0.0.0.0` opens it to the
network and requires `--api-key`. It speaks plain HTTP: put a proxy with HTTPS in front when it leaves a network you trust.
Exit codes: 0 done, 1 failed, 2 wrong request, 3 more than 8 requests at once.

## Python

```python
from atse_engine import Model

with Model("model.atse", parallel=4) as model:
    for piece in model.send(messages=[{"role": "user", "content": "Hello"}], max_tokens=200):
        if piece.kind == "text":
            print(piece.text, end="", flush=True)
    print(model.complete(prompt="Once upon a time", max_tokens=50).text)
```

In asyncio: `async for piece in model.send(...)`, `await model.acomplete(...)`.

## JavaScript / TypeScript

```js
import { Model } from 'atse-engine'

const model = await Model.load('model.atse', { parallel: 4 })
for await (const p of model.send({ messages: [{ role: 'user', content: 'Hello' }] })) if (p.type === 'text') process.stdout.write(p.text)
const { text, usage } = await model.complete({ prompt: 'Once upon a time', max_tokens: 50 })
```

## Rust

```rust
use atse_engine::{Model, Options, Piece};

let model = Model::load("model.atse", &Options { parallel: 4, ..Options::default() })?;
for piece in model.send(&serde_json::json!({"messages": [{"role": "user", "content": "Hello"}]}))? {
    if let Piece::Text(t) = piece? { print!("{t}"); }
}
```

## C and C++

`include/atse_engine.h` explains every function; `examples/chat.c` is a complete program. C++:

```cpp
atse::Model model("model.atse", R"({"parallel": 4})");
auto answer = model.send(R"({"messages": [{"role": "user", "content": "Hello"}]})");
while (auto piece = answer.next()) if (piece->kind == atse::Kind::text) std::cout << piece->text;
```

## C#

```csharp
using var model = new Model("model.atse", new ModelOptions { Parallel = 4 });
using var answer = model.Send(new { messages = new[] { new { role = "user", content = "Hello" } } });
await foreach (var piece in answer) if (!piece.Thinking) Console.Write(piece.Text);
```

## The same in every language

**Options when loading** (JavaScript writes them as `prefixCache`, C# as `PrefixCache`):

| Option | Default | |
|---|---|---|
| `device` | 0 | which card |
| `context` | 8192 | tokens a conversation can have, prompt and answer together |
| `parallel` | 1 | requests generating at the same time, up to 8; more need more memory on the card |
| `queue` | 64 | requests that may wait; one more fails as "busy" |
| `prefix_cache` | 8 | beginnings of prompts kept, so the next turn of a chat is read faster |
| `drafts` | 0 | 0-3 tokens guessed ahead while one request runs (models with a draft head) |
| `embedding_in_ram` | false | about 1 GB less on the card for models with a large vocabulary |

**Requests** use the names of OpenAI's chat completions: `messages`, or `prompt` for raw text; `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`,
`presence_penalty`, `seed`, `stop`, `tools`, `thinking`, `thinking_budget`, `reasoning_effort`, `response_format` (`{"type": "json_object"}`, optionally with `"schema"`, or `{"type": "json_schema", "json_schema": {"schema": ...}}`: the answer then follows the schema). What is left out gets the model's recommended value.
An unknown name is an error. Text only: no images. Calls of `tools` come back as text, as the model writes them.

**Results**, after the end: `finish_reason` (`stop`, `length`, `cancelled`), `usage` (tokens), `timings` (waiting, first token, tokens per second).

**Errors** are of four kinds: invalid (wrong request or option), license (more than 8 requests at once), busy (try again later), engine (model, card or engine).

**One model, many requests.** Load once, then send from any number of threads; up to `parallel` run together and the rest wait in order.

**Own place for the libraries:** `ATSE_ENGINE_LIB` = full path of `atse_engine.dll` / `libatse_engine.so`, with the GPU library next to it.

## Building the packages yourself

Build the GPU library (`scripts/build_cuda.ps1` or `scripts/build_linux.sh`), then `python libraries/pack.py build` and `python libraries/pack.py pack --out DIR`.
