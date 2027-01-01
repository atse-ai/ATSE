/* ATSE engine: run .atse language models on an NVIDIA card from C, C++ or any language that can call C.
 *
 *   atse_model *m;
 *   if (atse_load("model.atse", "{\"parallel\": 2}", &m) != ATSE_OK) { puts(atse_last_error()); return 1; }
 *   atse_stream *s;
 *   const char *text;
 *   int kind;
 *   if (atse_send(m, "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}", &s) == ATSE_OK) {
 *       while ((kind = atse_next(s, -1, &text)) > ATSE_END)
 *           if (kind == ATSE_TEXT) fputs(text, stdout);
 *       if (kind < 0) puts(atse_last_error());
 *       atse_stream_free(s);
 *   }
 *   atse_model_free(m);
 *
 * Rules
 *   - Every text is UTF-8 and ends with a zero byte.
 *   - Functions may be called from any thread, also at the same time. Only the two _free functions need care: call them
 *     once, when no other call uses that object. A stream may outlive its model: it then ends with an error.
 *   - Every `char *` returned belongs to the caller: give it back with atse_free. `const char *` does not.
 *   - On failure a function returns a negative code (or NULL), and atse_last_error() tells why, for the calling thread.
 *   - Loading takes seconds. atse_next waits; the other functions return at once. */
#ifndef ATSE_ENGINE_H
#define ATSE_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define ATSE_API __declspec(dllimport)
#else
#define ATSE_API
#endif

/* Changes only when a function changes in a way that breaks programs built before. */
#define ATSE_ENGINE_ABI 1
ATSE_API uint32_t atse_engine_abi(void);

typedef struct atse_model atse_model;
typedef struct atse_stream atse_stream;

/* errors */
enum {
    ATSE_OK = 0,
    ATSE_E_INVALID = -1, /* the request or an option is wrong: trying again does not help */
    ATSE_E_LICENSE = -2, /* more requests at once than the free version allows (8) */
    ATSE_E_BUSY = -3,    /* too many requests are waiting: try again later */
    ATSE_E_ENGINE = -4   /* the model, the card or the engine failed */
};

/* what atse_next returns, besides errors */
enum {
    ATSE_END = 0,      /* the answer is complete */
    ATSE_TEXT = 1,     /* *text: the next part of the answer */
    ATSE_THINKING = 2, /* *text: the next part of what the model thinks before it answers */
    ATSE_WAITING = 3   /* nothing new within timeout_ms */
};

ATSE_API const char *atse_engine_version(void);
ATSE_API const char *atse_last_error(void);
ATSE_API void atse_free(char *text);

/* Fetch NVIDIA's cuBLAS, which the engine needs and no package carries (about 380 MB), once per user to ~/.atse/lib. Call it
 * before the first atse_devices or atse_load, or run `atse-engine prepare` once. Returns at once when cuBLAS is there already
 * (also in ATSE_CUBLAS_DIR or next to the engine). Nothing else in this library uses the network. NVIDIA's terms apply. */
ATSE_API int atse_prepare(void);
/* How much of it is done, 0-100: for another thread, while atse_prepare runs. */
ATSE_API int atse_prepare_progress(void);

/* The NVIDIA cards, as a JSON list: [{"index": 0, "name": "...", "memory": bytes, "free_memory": bytes, ...}] */
ATSE_API char *atse_devices(void);

/* Load a model file. `options`: NULL, or a JSON object with any of
 *   "device": 0               which card
 *   "context": 8192           tokens of a conversation, prompt and answer together
 *   "parallel": 1             requests generating at the same time, 1-32 (more need more memory on the card)
 *   "queue": 64               requests that may wait; one more gets ATSE_E_BUSY
 *   "prefix_cache": 8         beginnings of prompts kept, so the next turn of a chat is read faster
 *   "drafts": 0               0-3: guess ahead while one request runs; same answers (models with a draft head)
 *   "embedding_in_ram": false about 1 GB less on the card for models with a large vocabulary
 * Free up to 8 requests at once, all models of a program together. */
ATSE_API int atse_load(const char *path, const char *options, atse_model **model);
ATSE_API void atse_model_free(atse_model *model);

/* About the model, as a JSON object. */
ATSE_API char *atse_info(const atse_model *model);

/* Write the tokens of `text` to `ids` (at most `room`) and return how many there are; more than `room`: call again with
 * more room. Negative: an error. */
ATSE_API int64_t atse_tokenize(const atse_model *model, const char *text, uint32_t *ids, size_t room);
ATSE_API char *atse_detokenize(const atse_model *model, const uint32_t *ids, size_t count);

/* Start a request: the JSON of OpenAI's chat completions. "messages", or "prompt" (text continued as it is); and optionally
 * "max_tokens", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "seed", "stop", "tools", "thinking",
 * "thinking_budget", "reasoning_effort". An unknown name is an error. */
ATSE_API int atse_send(const atse_model *model, const char *request, atse_stream **stream);

/* The next part. Waits up to `timeout_ms` (-1 = as long as needed). *text is valid until the next atse_next on this stream, so
 * only one thread may read a stream. */
ATSE_API int atse_next(atse_stream *stream, int32_t timeout_ms, const char **text);

/* After ATSE_END: {"finish_reason": "stop" | "length" | "cancelled", "usage": {...}, "timings": {...}}. Before it: NULL. */
ATSE_API char *atse_result(const atse_stream *stream);

/* End a request early, from any thread; atse_next then reaches ATSE_END. Freeing a stream cancels it too. */
ATSE_API void atse_cancel(const atse_stream *stream);
ATSE_API void atse_stream_free(atse_stream *stream);

#ifdef __cplusplus
}
#endif
#endif
