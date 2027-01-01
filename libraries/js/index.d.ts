/** Run .atse language models on an NVIDIA card. */

export interface Device {
  index: number
  name: string
  /** bytes */
  memory: number
  free_memory: number
  compute_capability: string
}

export interface Options {
  /** Which card, as devices() lists them. */
  device?: number
  /** Tokens a conversation can have, prompt and answer together (default 8192, or the model's own limit when smaller). */
  context?: number
  /** Requests generating at the same time, 1-32 (default 1). More need more memory on the card. */
  parallel?: number
  /** Requests that may wait (default 64); one more fails with ATSE_BUSY. */
  queue?: number
  /** Beginnings of prompts kept (default 8), so the next turn of a chat is read faster. */
  prefixCache?: number
  /** Guess 0-3 tokens ahead while one request runs; same answers. Only models made with a draft head. */
  drafts?: number
  /** About 1 GB less on the card for models with a large vocabulary. */
  embeddingInRam?: boolean
}

export interface Message {
  role: 'system' | 'user' | 'assistant' | 'tool' | (string & {})
  content: string | { type: 'text'; text: string }[] | null
  [more: string]: unknown
}

/** As OpenAI's chat completions. Give `messages` or `prompt`; an unknown name is an error. */
export interface Request {
  messages?: Message[]
  /** Text the model continues as it is. */
  prompt?: string
  /** Given to the model; its calls come back as text. */
  tools?: unknown[]
  max_tokens?: number
  temperature?: number
  top_p?: number
  top_k?: number
  min_p?: number
  presence_penalty?: number
  seed?: number
  stop?: string | string[]
  /** Let the model think first (models that can). */
  thinking?: boolean
  /** Tokens it may think; -1 = no limit. */
  thinking_budget?: number
  reasoning_effort?: string
  response_format?: { type: "text" | "json_object" | "json_schema"; schema?: object; json_schema?: { name?: string; schema: object } }
}

export interface Result {
  finish_reason: 'stop' | 'length' | 'cancelled'
  usage: { prompt_tokens: number; completion_tokens: number; cached_tokens?: number; thinking_tokens?: number }
  timings?: { queued_ms: number; first_token_ms: number; tokens_per_second: number }
}

export interface Piece {
  type: 'text' | 'thinking'
  text: string
}

export interface SendOptions {
  /** Ends the request early; its stream then ends with finish_reason 'cancelled'. */
  signal?: AbortSignal
}

/** An answer on its way. Read it once, with `for await`; leaving the loop early cancels the request. */
export class Stream implements AsyncIterable<Piece> {
  private constructor()
  /** null until the answer is complete */
  readonly result: Result | null
  cancel(): void
  [Symbol.asyncIterator](): AsyncGenerator<Piece, void, undefined>
}

export class Model {
  private constructor()
  /** Takes seconds: call it once and keep the model. */
  static load(path: string, options?: Options): Promise<Model>
  readonly info: Record<string, unknown>
  tokenize(text: string): Uint32Array
  detokenize(ids: Iterable<number>): string
  /** Start a request and return at once; any number may run, and wait, at the same time. */
  send(request: Request, options?: SendOptions): Stream
  /** Send a request and wait for the whole answer. */
  complete(request: Request, options?: SendOptions): Promise<{ text: string; thinking: string } & Result>
  /** Free the card's memory once the running requests have ended. */
  close(): void
}

export class AtseError extends Error {
  /** INVALID: wrong request or option. LICENSE: more than the 8 requests at once that are free. BUSY: try again later. ENGINE: model, card or engine failed. */
  readonly code: 'ATSE_INVALID' | 'ATSE_LICENSE' | 'ATSE_BUSY' | 'ATSE_ENGINE'
}

/** Fetch NVIDIA's cuBLAS, which the engine needs and no package carries (about 380 MB), once per user to ~/.atse/lib. Returns at once
 * when it is there. Nothing else in this package uses the network. NVIDIA's terms apply. Also: `npx atse-engine-prepare`. */
export function prepare(onProgress?: (percent: number) => void): Promise<void>
export function devices(): Device[]
export function version(): string
