# Using an ATSE model from your own program

Start a model with `atse-local serve MODEL.atse`. It then listens on this computer at `http://127.0.0.1:8080/v1` and speaks OpenAI's API, so OpenAI's own packages work with it. There is no password: do not open the port to other computers without
protection in front of it.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
answer = client.chat.completions.create(model="any", messages=[{"role": "user", "content": "What is the capital of France?"}])
print(answer.choices[0].message.content)
```

```js
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8080/v1", apiKey: "none" });
const answer = await client.chat.completions.create({ model: "any", messages: [{ role: "user", content: "What is the capital of France?" }] });
console.log(answer.choices[0].message.content);
```

One request runs at a time. For several at once start with `--parallel 4` (up to 8).

## What works

| Feature | Notes |
|---|---|
| `/v1/chat/completions` | streamed or not, `system` and `developer` messages, `stop`, `seed`, `temperature`, `top_p`, `presence_penalty`, `max_tokens` / `max_completion_tokens`, `n` up to 8 |
| `/v1/responses` | streamed or not. Nothing is stored: send the whole conversation as `input` each time |
| `/v1/completions` | continues a text without the chat form; one prompt per request, 16 tokens unless `max_tokens` says more |
| Tools (function calling) | `tools`, `tool_choice` (`auto`, `none`, `required` or one tool), `parallel_tool_calls: false`. With streaming, each call arrives whole. Whether a call makes sense depends on the model: small models make more mistakes |
| JSON answers | `response_format` with `json_object` or `json_schema`; the schema is enforced while the answer is written. With draft words on (`--mtp`) and one user at a time these answers are faster than plain ones without drafts; the text is the same. An answer cut off by the token limit is not complete JSON |
| Thinking | `reasoning_effort`; the thoughts come as `reasoning_content`. To switch it off: `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` |
| Pictures | inside the request as `data:image/...;base64,...`, with models that read pictures. Web addresses are not fetched |
| `/v1/models` | the loaded model |

## What does not

| Feature | What happens |
|---|---|
| `logprobs`, `logit_bias` | refused with error 400 |
| `frequency_penalty` | accepted, but has no effect |
| `seed` with a model split between card and RAM | the same seed can give another answer; at temperature 0 repeated answers were the same in our tests |
| Another model name | the loaded model answers |
| `previous_response_id`, background answers, hosted tools such as web search | refused with error 400 |
| Embeddings | refused with error 400: these models write text |
| Audio and video | refused with error 400 |

Errors have OpenAI's form, so the packages raise their usual exceptions: 400 for a request that cannot be served, 503 while the model loads or when too many requests wait.

Tested on 2026-12-27 on Windows with OpenAI's Python package 3.76.1 and its JavaScript package, on a 4B model and on Qwen4-35B-A3B.
