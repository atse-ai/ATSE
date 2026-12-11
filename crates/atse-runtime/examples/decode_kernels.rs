//! Gen 1 D1 / D2: per-kernel time of one Qwen3-8B single-token decode step, kernel by kernel, at the
//! engine's shapes, each op replayed from a captured CUDA graph (as the engine's decode does).
//! Synthetic SSF-G b4 (group 128) payloads; weight copies rotate so the stream is well above L2.
//!
//! `cargo run --release -p atse-runtime --example decode_kernels -- [device] [ctx_pos=576]`
//! (ATSE_NRA_KERNEL / ATSE_DECODE pick the GEMV variant, as in the engine; they must be in this
//! process's environment before it starts.)
//!
//! Prints one JSON line per op: µs per call (graph replay, median of 5), calls per token, and for
//! GEMVs the weight bytes and achieved GB/s; then the per-token sum and the per-node overhead of a
//! graph of tiny kernels.

use atse_cuda::{Context, Cuda, DView, NraSpec};

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// µs per call of `op(i)`, `reps` calls captured in one graph, replayed 5 times (+1 warm-up).
fn time_graph(ctx: &Context, reps: usize, op: &dyn Fn(usize) -> atse_cuda::Result<()>) -> Result<f32, Box<dyn std::error::Error>> {
    let g = ctx.capture(|| {
        for i in 0..reps {
            op(i)?;
        }
        Ok(())
    })?;
    g.launch()?;
    ctx.synchronize()?;
    let mut v = Vec::new();
    for _ in 0..5 {
        v.push(ctx.time_ms(|| g.launch())? * 1000.0 / reps as f32);
    }
    Ok(median(v))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let device: i32 = a.next().map(|s| s.parse()).transpose()?.unwrap_or(0);
    let pos: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(576);
    let cuda = Cuda::load()?;
    let ctx = cuda.context(device)?;
    let ev = |k: &str| std::env::var(k).unwrap_or_else(|_| "default".into());
    let variant = format!("NRA_KERNEL={} DECODE={} ATTN={} SMALL={} BITS={}", ev("ATSE_NRA_KERNEL"), ev("ATSE_DECODE"),
                          ev("ATSE_DECODE_ATTN"), ev("ATSE_DECODE_SMALL"), ev("ATSE_BENCH_BITS"));
    let variant = format!("{variant} PLANAR={}", ev("ATSE_B5_PLANAR"));
    let (h, heads, kvh, d, inter, vocab, layers) = (4096usize, 32usize, 8usize, 128usize, 12288usize, 151936usize, 36usize);
    let max_tokens = 2048usize;
    // ATSE_BENCH_BITS = 4 (default) | 5: code width of the synthetic SSF-G payloads
    let bits: u8 = std::env::var("ATSE_BENCH_BITS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let q = NraSpec { kind: 2, bits, group: 128 };
    let f = |n: usize| ctx.alloc((n * 4) as u64);
    let xv: Vec<f32> = (0..inter).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let x = ctx.upload_f32(&xv)?;
    let xc = f(inter)?;
    let y = f(vocab)?;
    let mut total = 0.0f64;
    let mut out = |name: &str, us: f32, per_token: usize, bytes: u64| {
        total += us as f64 * per_token as f64;
        let gbps = if bytes > 0 { bytes as f64 / us as f64 / 1e3 } else { 0.0 };
        println!("{}", serde_json::json!({"op": name, "us": us, "calls_per_token": per_token, "weight_bytes": bytes,
            "GBps": (gbps * 10.0).round() / 10.0, "variant": variant}));
    };
    // GEMVs: (name, rows, cols, calls per token)
    let gemvs = [("q", heads * d, h, layers), ("k", kvh * d, h, layers), ("v", kvh * d, h, layers), ("o", h, heads * d, layers),
                 ("gate", inter, h, layers), ("up", inter, h, layers), ("down", h, inter, layers), ("head", vocab, h, 1)];
    for (name, n, k, calls) in gemvs {
        let wb = q.word_bytes(n, k) as usize;
        // enough copies that one graph cycles through >= 256 MB (>> 48 MB L2)
        let copies = (256usize << 20).div_ceil(wb).clamp(1, 32);
        let words: Vec<u8> = (0..wb).map(|i| ((i.wrapping_mul(2654435761)) >> 13) as u8).collect();
        let mut aux = vec![1.0f32; q.aux_len(n, k)];
        for (i, v) in aux.iter_mut().enumerate() {
            *v = 0.5 + (i % 7) as f32 * 0.1;
        }
        // ATSE_B5_PLANAR=1 with b5: the engine's planar relayout (GPU kinds 9 / 10)
        let planar = bits == 5 && std::env::var("ATSE_B5_PLANAR").as_deref() == Ok("1");
        let words = if planar { atse_cuda::nra_b5_planar(&words, n, k) } else { words };
        let q = if planar { NraSpec { kind: q.kind + 8, ..q } } else { q };
        let ws: Vec<_> = (0..copies).map(|_| ctx.upload(&words)).collect::<Result<_, _>>()?;
        let ab = ctx.upload_f32(&aux)?;
        let xs = x.view().slice(0, (k * 4) as u64)?;
        let q8 = std::env::var("ATSE_DECODE").as_deref() == Ok("q8");
        if q8 && !ctx.nra_q8_supported(k, q) {
            return Err("ATSE_DECODE=q8 but the backend has no q8 symbols (set ATSE_CUDA_LIB to cuda/build_dev)".into());
        }
        let us = time_graph(&ctx, copies.max(8) * 4, &|i| {
            if q8 {
                // the engine's q8 path: quantize x * c once, then the int8 GEMV (both counted)
                ctx.nra_mmq_quant(xs, ab.view(), xc.view(), 1, n, k, q)?;
                ctx.nra_q8_gemv(xc.view(), ws[i % copies].view(), ab.view(), y.view(), n, k, q, 0, n)
            } else {
                ctx.nra_gemv_xc(xs, xc.view(), ws[i % copies].view(), ab.view(), y.view(), n, k, q)
            }
        })?;
        out(&format!("gemv.{name}"), us, calls, wb as u64);
    }
    // Other per-layer ops at decode shapes
    let wn = ctx.upload_f32(&vec![1.0f32; h])?;
    let xn = f(h)?;
    let us = time_graph(&ctx, 200, &|_| ctx.rmsnorm(x.view().slice(0, (h * 4) as u64)?, wn.view(), xn.view(), 1, h, 1e-6, false))?;
    out("rmsnorm(1x4096)", us, 2 * layers + 1, 0);
    let qv = f(heads * d)?;
    let kv = f(kvh * d)?;
    let vv = f(kvh * d)?;
    let qn = ctx.upload_f32(&vec![1.0f32; d])?;
    let us = time_graph(&ctx, 200, &|_| {
        ctx.rmsnorm(qv.view(), qn.view(), qv.view(), heads, d, 1e-6, false)?;
        ctx.rmsnorm(kv.view(), qn.view(), kv.view(), kvh, d, 1e-6, false)
    })?;
    out("qk_norm(2 kernels)", us, layers, 0);
    let posv = ctx.upload_i32(&[pos as i32])?;
    let us = time_graph(&ctx, 200, &|_| {
        ctx.rope(qv.view(), posv.view(), 1, heads, d, 1e6)?;
        ctx.rope(kv.view(), posv.view(), 1, kvh, d, 1e6)
    })?;
    out("rope(2 kernels)", us, layers, 0);
    let cache_bytes = (kvh * max_tokens * d) as u64 * Context::kv_elem_bytes(true);
    let kc = ctx.alloc(cache_bytes)?;
    let vc = ctx.alloc(cache_bytes)?;
    ctx.memset(kc.view(), 0)?;
    ctx.memset(vc.view(), 0)?;
    let hp = [pos as i32];
    let us = time_graph(&ctx, 200, &|_| ctx.kv_store(kv.view(), vv.view(), kc.view(), vc.view(), posv.view(), 1, kvh, d, max_tokens, &hp, true))?;
    out("kv_store", us, layers, 0);
    let attn = f(heads * d)?;
    let scr = ctx.alloc(Context::attention_scratch_bytes(1, heads, d, max_tokens))?;
    let us = time_graph(&ctx, 100, &|_| {
        ctx.attention(qv.view(), kc.view(), vc.view(), posv.view(), attn.view(), scr.view(), 1, heads, kvh, d, max_tokens, &hp,
                      Some(max_tokens), true)
    })?;
    out(&format!("attention(3 kernels, pos {pos})"), us, layers, 0);
    let o = f(h)?;
    let us = time_graph(&ctx, 200, &|_| ctx.add(x.view().slice(0, (h * 4) as u64)?, o.view(), h))?;
    out("add(4096)", us, 2 * layers, 0);
    let g = f(inter)?;
    let u = f(inter)?;
    let us = time_graph(&ctx, 200, &|_| ctx.silu_mul(g.view(), u.view(), g.view(), inter, false))?;
    out("silu_mul(12288)", us, layers, 0);
    let am = f(1)?;
    let us = time_graph(&ctx, 50, &|_| ctx.argmax(y.view(), am.view(), 1, vocab))?;
    out("argmax(151936)", us, 1, 0);
    // graph node overhead floor: 1000 tiny kernels
    let tiny: DView = o.view().slice(0, 4)?;
    let us = time_graph(&ctx, 1000, &|_| ctx.add(tiny, tiny, 1))?;
    println!("{}", serde_json::json!({"op": "tiny_kernel_graph_node", "us": us}));
    println!("{}", serde_json::json!({"op": "SUM_per_token", "ms": total / 1e3, "variant": variant}));
    Ok(())
}
