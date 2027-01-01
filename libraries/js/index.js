// The ATSE engine for Node.js. Types and explanations: index.d.ts.
import { createRequire } from 'node:module'
import { existsSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const system = `${process.platform}-${process.arch}`
const folder = new URL(`./native/${system}/`, import.meta.url)
const addon = fileURLToPath(new URL('atse_engine_node.node', folder))
if (!existsSync(addon)) throw new Error(`atse-engine has no files for ${system}: it runs on win32-x64 and linux-x64 with an NVIDIA card`)
const native = createRequire(import.meta.url)(addon)
const own = fileURLToPath(new URL(process.platform === 'win32' ? 'atse_engine.dll' : 'libatse_engine.so', folder))
if (!process.env.ATSE_ENGINE_LIB && existsSync(own)) native.useLibrary(own)

export class AtseError extends Error {
  constructor(code, message) {
    super(message)
    this.name = 'AtseError'
    this.code = code
  }
}

function error(e) {
  const m = /^(ATSE_[A-Z]+): ([^]*)$/.exec(e?.message ?? e)
  return m ? new AtseError(m[1], m[2]) : e
}

function call(f) {
  try {
    return f()
  } catch (e) {
    throw error(e)
  }
}

export const version = () => call(() => native.version())
export const devices = () => JSON.parse(call(() => native.devices()))

export async function prepare(onProgress) {
  const timer = onProgress && setInterval(() => onProgress(native.prepareProgress()), 300)
  try {
    await native.prepare()
  } catch (e) {
    throw error(e)
  } finally {
    clearInterval(timer)
  }
}

const OPTIONS = ['device', 'context', 'parallel', 'queue', 'prefixCache', 'drafts', 'embeddingInRam']

export class Model {
  #native

  constructor(n) {
    this.#native = n
  }

  static async load(path, options = {}) {
    const wrong = Object.keys(options).find((k) => !OPTIONS.includes(k))
    if (wrong) throw new AtseError('ATSE_INVALID', `unknown option '${wrong}'`)
    try {
      return new Model(await native.load(path, options))
    } catch (e) {
      throw error(e)
    }
  }

  get info() {
    return JSON.parse(call(() => this.#native.info()))
  }

  tokenize(text) {
    return call(() => this.#native.tokenize(text))
  }

  detokenize(ids) {
    return call(() => this.#native.detokenize(Uint32Array.from(ids)))
  }

  send(request, { signal } = {}) {
    signal?.throwIfAborted()
    return call(() => new Stream(this.#native, JSON.stringify(request), signal))
  }

  async complete(request, options) {
    const stream = this.send(request, options)
    let text = ''
    let thinking = ''
    for await (const p of stream) {
      if (p.type === 'text') text += p.text
      else thinking += p.text
    }
    return { text, thinking, ...stream.result }
  }

  close() {
    this.#native.close()
  }
}

export class Stream {
  result = null
  #native
  #pieces = []
  #over = false // nothing more will come
  #error = null
  #wake = null

  constructor(model, request, signal) {
    const stop = () => this.cancel()
    this.#native = model.send(request, (json) => {
      const p = JSON.parse(json)
      if (p.type === 'end') this.result = p.result
      else if (p.type === 'error') this.#error = error(p.message)
      else this.#pieces.push(p)
      if (p.type === 'end' || p.type === 'error') {
        this.#over = true
        signal?.removeEventListener('abort', stop)
      }
      this.#wake?.()
      this.#wake = null
    })
    signal?.addEventListener('abort', stop, { once: true })
  }

  cancel() {
    this.#native.cancel()
  }

  async *[Symbol.asyncIterator]() {
    try {
      for (;;) {
        if (this.#pieces.length) yield this.#pieces.shift()
        else if (this.#error) throw this.#error
        else if (this.#over) return
        else await new Promise((wake) => (this.#wake = wake))
      }
    } finally {
      // the caller left the loop early: the rest of the answer is not needed
      if (!this.#over) this.cancel()
    }
  }
}
