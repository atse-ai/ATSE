//! ATSE-NRA Phase 3: kernel-level comparison of the ECSQ execution strategies on the real
//! ECSQ-IL tensors of one model layer (PHASE_3_ECSQ_FUSED_EXECUTION.md §3).
//!
//! `cargo run --release -p atse-runtime --example ecsq_kernels -- <model.atse> [layer] [device] [iters]`
//!
//! Per tensor and strategy: median-of-5 CUDA-event time of `iters` back-to-back launches
//! (µs per call), for m = 1 and m = 4 (GEMV) and for a full bf16 tile (prefill):
//!   A  tile        ecsq_il_decode_i8 (Phase 2) + ecsq_gemv_i8
//!   A' tile_fast   ecsq_il_decode_i8_fast       + ecsq_gemv_i8
//!   B  fused       ecsq_il_gemv, register-fused (no tile)
//!   C  fused_rows  ecsq_il_gemv, on-chip row tile in shared memory
//!   D  cached      ecsq_gemv_i8 on a persistent int8 copy (8 bits/weight extra VRAM)
//!   decode-only    ecsq_il_decode_i8 / _fast alone (symbols per second)
//!   bf16 tile      decode_i8 + i8_to_bf16 (Phase 2)  vs  ecsq_il_decode_bf16 (fused)
//! Prints one JSON object per line.

use atse_cuda::{Context, Cuda, DView, EcsqFused};
use atse_nra::{ls16, Fields, NraTensor};

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a = std::env::args().skip(1);
    let path = a.next().ok_or("usage: ecsq_kernels <model.atse> [layer] [device] [iters]")?;
    let layer: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(0);
    let device: i32 = a.next().map(|s| s.parse()).transpose()?.unwrap_or(0);
    let iters: usize = a.next().map(|s| s.parse()).transpose()?.unwrap_or(20);
    let f = atse_storage::AtseFile::open(&path)?;
    let cuda = Cuda::load()?;
    let ctx = cuda.context(device)?;
    let info = cuda.device_info(device)?;
    eprintln!("device {device}: {}", info.name);
    let prefix = format!("model.layers.{layer}.");
    for t in f.tensors().iter().filter(|t| t.name.starts_with(&prefix)) {
        if t.encoding != atse_format::Encoding::Nra {
            continue;
        }
        let p = atse_format::NraParams::decode(&t.encoding_params)?;
        let payload = f.tensor_data(&t.name)?;
        let nt = NraTensor::parse(p, &t.shape, &payload)?;
        let Fields::Ecsq { delta, r, c, offsets, streams, il: Some((model, slots)) } = &nt.fields else { continue };
        let (n, k, rb) = (nt.rows, nt.cols, p.row_block as usize);
        let nb = n.div_ceil(rb);
        let tb = Context::ecsq_il_packed_table(&model.freq, &model.cum, slots);
        let mut padded = streams.clone();
        padded.resize(streams.len().div_ceil(4) * 4 + 4, 0);
        let mut aux: Vec<f32> = r.iter().map(|&u| ls16::decode(u)).collect();
        aux.extend(c.iter().map(|&u| ls16::decode(u)));
        aux.push(ls16::decode(*delta));
        let st = ctx.upload(&padded)?;
        let off = ctx.upload(&offsets.iter().flat_map(|o| o.to_le_bytes()).collect::<Vec<u8>>())?;
        let tbl = ctx.upload(&tb)?;
        let auxb = ctx.upload_f32(&aux)?;
        let q = ctx.alloc((n * k) as u64)?;
        let deq = ctx.alloc((n * k * 2) as u64)?;
        let x = ctx.upload_f32(&(0..4 * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect::<Vec<_>>())?;
        let y = ctx.alloc((4 * n * 4) as u64)?;
        let err = ctx.upload_i32(&[0])?;
        let e = Some(err.view());
        let (sv, ov, tv, av, qv) = (st.view(), off.view(), tbl.view(), auxb.view(), q.view());
        let time = |g: &dyn Fn() -> atse_cuda::Result<()>| -> Result<f32, Box<dyn std::error::Error>> {
            g()?;
            let mut v = Vec::new();
            for _ in 0..5 {
                v.push(ctx.time_ms(|| {
                    for _ in 0..iters {
                        g()?;
                    }
                    Ok(())
                })? * 1000.0 / iters as f32);
            }
            Ok(median(v))
        };
        let dec = || ctx.ecsq_il_decode_i8(sv, ov, tv, qv, n, k, rb, 0, nb, e);
        let decf = || ctx.ecsq_il_decode_i8_fast(sv, ov, tv, qv, n, k, rb, 0, nb, e);
        let gemv = |m: usize, xv: DView| ctx.ecsq_gemv_i8(xv, qv, av, y.view(), m, n, k, 0, n);
        let mut row = serde_json::json!({
            "tensor": t.name, "rows": n, "cols": k, "row_block": rb,
            "stream_bytes": streams.len(), "bpw_streams": streams.len() as f64 * 8.0 / (n * k) as f64,
            "decode_us": time(&dec)?, "decode_fast_us": time(&decf)?,
        });
        dec()?;
        for m in [1usize, 4] {
            let xv = x.view();
            let tile = time(&|| { dec()?; gemv(m, xv) })?;
            let tile_fast = time(&|| { decf()?; gemv(m, xv) })?;
            let fused = time(&|| ctx.ecsq_il_gemv(sv, ov, tv, av, xv, y.view(), m, n, k, rb, EcsqFused::Registers, e))?;
            let fused_rows = time(&|| ctx.ecsq_il_gemv(sv, ov, tv, av, xv, y.view(), m, n, k, rb, EcsqFused::RowTile, e))?;
            dec()?;
            let cached = time(&|| gemv(m, xv))?;
            row[format!("m{m}")] = serde_json::json!({"tile_us": tile, "tile_fast_us": tile_fast, "fused_us": fused, "fused_rows_us": fused_rows, "cached_us": cached});
        }
        let bf_tile = time(&|| { dec()?; ctx.ecsq_i8_to_bf16(qv, av, deq.view(), n, k, 0, 0, n) })?;
        let bf_fused = time(&|| ctx.ecsq_il_decode_bf16(sv, ov, tv, av, deq.view(), n, k, rb, 0, n, e))?;
        row["bf16_tile"] = serde_json::json!({"tile_us": bf_tile, "fused_us": bf_fused});
        let us = row["decode_fast_us"].as_f64().unwrap();
        row["decode_fast_gsym_per_s"] = serde_json::json!((n * k) as f64 / us / 1e3);
        row["fused_m1_stream_gb_per_s"] = serde_json::json!(streams.len() as f64 / row["m1"]["fused_us"].as_f64().unwrap() / 1e3);
        ctx.synchronize()?;
        if ctx.download_i32(err.view(), 1)?[0] != 0 {
            return Err(format!("{}: decoder reported an invalid stream", t.name).into());
        }
        println!("{row}");
    }
    Ok(())
}
