//! WGSL compute kernels. Every kernel reads its scalar arguments from one 64-byte uniform block `P` (bound with a
//! dynamic offset, so one buffer serves all dispatches of a step); the meaning of each field is given per kernel.
//!
//! Portability rules kept by every kernel here: core WGSL only (no f16 / subgroup / int8-dot extensions), at most
//! 16 KiB of workgroup memory, at most 256 invocations per workgroup, at most 7 storage buffers per kernel.

/// Uniform block shared by all kernels (16 x 4 bytes; Rust side: [`crate::gpu::Params`]).
const PARAMS: &str = r#"
struct P {
    u0: u32, u1: u32, u2: u32, u3: u32,
    u4: u32, u5: u32, u6: u32, u7: u32,
    u8: u32, u9: u32, u10: u32, u11: u32,
    f0: f32, f1: f32, f2: f32, f3: f32,
}
@group(0) @binding(0) var<uniform> p: P;
"#;

/// Weight formats of the matrix kernels. Each provides `fn w8(row: u32, j0: u32) -> array<f32, 8>`: the eight
/// weights `row, j0 .. j0 + 8` (row local to the weight shard, j0 a multiple of 8), reconstructed exactly as the
/// CPU reference does (atse-compression `dequantize_f32`, atse-nra `decode_f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WFmt {
    /// bf16 row-major, two values per u32 word.
    Bf16,
    /// RTN group quantization (FORMAT_SPEC Quant): `w = (code + off) * s_g + m_g`; codes `bits` wide, packed
    /// LSB-first, `aux` = (s, m) f32 pairs per group.
    Rtn { bits: u32 },
    /// NRA SSF / SSFG (and ECSQ states repacked as 8-bit codes): `w = (((r_i * c_j) * mod_g) * phi[q]) * post`;
    /// codes `bits` wide packed LSB-first, rows word-aligned; `aux` = r[n] c[k] phi[L] mod[16] post.
    Nra { bits: u32 },
}

impl WFmt {
    pub fn name(self) -> String {
        match self {
            WFmt::Bf16 => "bf16".into(),
            WFmt::Rtn { bits } => format!("rtn{bits}"),
            WFmt::Nra { bits } => format!("nra{bits}"),
        }
    }

    /// Storage buffers after `x` and `y`: (count, all read-only).
    pub fn extra_buffers(self) -> usize {
        match self {
            WFmt::Bf16 => 1,
            WFmt::Rtn { .. } => 2,
            WFmt::Nra { .. } => 3,
        }
    }
}

/// Unpack eight `BITS`-wide codes starting at element j0 of a word-aligned row of `wpr` words.
const CODES8: &str = r#"
const MASK: u32 = (1u << BITS) - 1u;
fn codes8(row: u32, j0: u32, wpr: u32) -> array<u32, 8> {
    var o: array<u32, 8>;
    // 32 elements = BITS whole words; then the bit offset inside that chunk. (Computing the word as (j0 * BITS) / 32
    // gave wrong b5 results in the decode kernel on NVIDIA's Vulkan driver 617.42, while DX12 was exact: selftest, 12-02.)
    let inb = (j0 % 32u) * BITS;
    let wb = row * wpr + (j0 / 32u) * BITS + inb / 32u;
    let bit0 = inb;
    if (BITS == 4u) {
        let a = wq[wb];
        for (var e = 0u; e < 8u; e++) { o[e] = (a >> (4u * e)) & 15u; }
    } else if (BITS == 8u) {
        let a = wq[wb];
        let b = wq[wb + 1u];
        for (var e = 0u; e < 4u; e++) { o[e] = (a >> (8u * e)) & 255u; o[e + 4u] = (b >> (8u * e)) & 255u; }
    } else {
        // 8 * BITS <= 64 bits starting at bit sh0 < 32: inside a window of three words (branch-free selects)
        let sh0 = bit0 % 32u;
        let a = wq[wb];
        let b = wq[wb + 1u];
        let c = wq[wb + 2u];
        for (var e = 0u; e < 8u; e++) {
            let bo = sh0 + e * BITS;
            let wi = bo / 32u;
            let s = bo % 32u;
            let lo = select(select(c, b, wi == 1u), a, wi == 0u);
            let hi = select(select(0u, c, wi == 1u), b, wi == 0u);
            // WGSL shifts are taken modulo 32: no high part when s == 0
            let v = (lo >> s) | select(hi << ((32u - s) % 32u), 0u, s == 0u);
            o[e] = v & MASK;
        }
    }
    return o;
}
"#;

fn format_src(f: WFmt) -> String {
    match f {
        // P: u0 n (rows of the shard), u1 k
        WFmt::Bf16 => r#"
@group(0) @binding(3) var<storage, read> wq: array<u32>;
fn fmt_wg_init(li: u32) {}
fn fmt_row_init(row: u32) {}
fn fmt_colscale(j: u32) -> f32 { return 1.0; }
fn fmt_rowscale() -> f32 { return 1.0; }
fn w8s(row: u32, j0: u32) -> array<f32, 8> { return w8(row, j0); }
fn w8(row: u32, j0: u32) -> array<f32, 8> {
    var o: array<f32, 8>;
    let base = (row * p.u1 + j0) / 2u;
    for (var i = 0u; i < 4u; i++) {
        let w = wq[base + i];
        o[2u * i] = bitcast<f32>(w << 16u);
        o[2u * i + 1u] = bitcast<f32>(w & 0xffff0000u);
    }
    return o;
}
"#
        .to_string(),
        // P: u8 groups per row, u9 group size; f0 code offset (-128 sym int8 stored xor 0x80, -8 sym int4, 0 asym)
        WFmt::Rtn { bits } => format!(
            r#"
const BITS: u32 = {bits}u;
@group(0) @binding(3) var<storage, read> wq: array<u32>;
// per group: the stored f16 scale (low half) and min (high half; 0 when symmetric)
@group(0) @binding(4) var<storage, read> aux: array<u32>;
{CODES8}
fn fmt_wg_init(li: u32) {{}}
fn fmt_row_init(row: u32) {{}}
fn fmt_colscale(j: u32) -> f32 {{ return 1.0; }}
fn fmt_rowscale() -> f32 {{ return 1.0; }}
fn w8s(row: u32, j0: u32) -> array<f32, 8> {{ return w8(row, j0); }}
fn w8(row: u32, j0: u32) -> array<f32, 8> {{
    var o: array<f32, 8>;
    let q = codes8(row, j0, p.u1 * BITS / 32u);
    let sm = unpack2x16float(aux[row * p.u8 + j0 / p.u9]);
    let s = sm.x;
    let m = sm.y;
    for (var e = 0u; e < 8u; e++) {{ o[e] = (f32(q[e]) + p.f0) * s + m; }}
    return o;
}}
"#
        ),
        // P: u8 levels L, u9 modifier words per row, u10 modifier group (0 = none)
        WFmt::Nra { bits } => format!(
            r#"
const BITS: u32 = {bits}u;
@group(0) @binding(3) var<storage, read> wq: array<u32>;
@group(0) @binding(4) var<storage, read> aux: array<f32>;
@group(0) @binding(5) var<storage, read> mods: array<u32>;
{CODES8}
// state table and modifier values in workgroup memory; the row scale and `post` per invocation (each invocation
// decodes one row at a time). The products keep the reference order ((r * c) * mod) * phi * post.
var<workgroup> phi: array<f32, {levels}>;
var<workgroup> mdt: array<f32, 16>;
var<private> g_r: f32;
var<private> g_post: f32;
var<private> g_wpr: u32;
fn fmt_wg_init(li: u32) {{
    let tb = p.u0 + p.u1;
    for (var i = li; i < {levels}u; i += WGS) {{ phi[i] = aux[tb + i]; }}
    if (li < 16u) {{ mdt[li] = aux[tb + {levels}u + li]; }}
}}
fn fmt_row_init(row: u32) {{
    g_r = aux[row];
    g_post = aux[p.u0 + p.u1 + {levels}u + 16u];
    g_wpr = (p.u1 * BITS + 31u) / 32u;
}}
fn w8(row: u32, j0: u32) -> array<f32, 8> {{
    var o: array<f32, 8>;
    let q = codes8(row, j0, g_wpr);
    let cb = p.u0 + j0;
    if (p.u10 != 0u) {{
        let g = j0 / p.u10;
        let md = mdt[(mods[row * p.u9 + g / 8u] >> ((g % 8u) * 4u)) & 15u];
        for (var e = 0u; e < 8u; e++) {{ o[e] = (((g_r * aux[cb + e]) * md) * phi[q[e]]) * g_post; }}
    }} else {{
        for (var e = 0u; e < 8u; e++) {{ o[e] = ((g_r * aux[cb + e]) * phi[q[e]]) * g_post; }}
    }}
    return o;
}}
// decode kernel: the column scale is folded into the staged input (x * c), the row scale and `post` are applied
// once per row (a different float order than w8: equal within rounding, checked by `selftest`)
fn fmt_colscale(j: u32) -> f32 {{ return aux[p.u0 + j]; }}
fn fmt_rowscale() -> f32 {{ return g_r * g_post; }}
fn w8s(row: u32, j0: u32) -> array<f32, 8> {{
    var o: array<f32, 8>;
    let q = codes8(row, j0, g_wpr);
    var md = 1.0;
    if (p.u10 != 0u) {{
        let g = j0 / p.u10;
        md = mdt[(mods[row * p.u9 + g / 8u] >> ((g % 8u) * 4u)) & 15u];
    }}
    for (var e = 0u; e < 8u; e++) {{ o[e] = md * phi[q[e]]; }}
    return o;
}}
"#,
            levels = 1u32 << bits
        ),
    }
}

/// Matrix kernels `y[t, yoff + r] (+)= sum_j W[r, j] x[xoff + t * ldx + j]` for t < m tokens.
/// P: u0 n, u1 k, u2 m, u3 ldy, u4 yoff, u5 accumulate (0 / 1), u6 xoff, u7 ldx, u8.. format fields.
/// Dispatch: gemv (m <= 8) workgroups = ceil(n / 8) as (x <= 65535, y); gemm workgroups = (ceil(n / 64), ceil(m / 64)).
pub fn matmul(f: WFmt, gemm: bool, mt: u32) -> String {
    let body = if !gemm {
        r#"
const MT: u32 = MTu;  // tokens of this variant (>= m; padded tokens compute on zeros)
// 8 rows per workgroup, 32 invocations per row. Each 256-wide k range of x (and the format's staged column data)
// is loaded once into workgroup memory and shared by the 8 rows; each invocation takes 8 consecutive weights.
const WGS: u32 = 256u;
const TPR: u32 = 32u;
const RPW: u32 = 8u;
var<workgroup> xsh: array<vec4<f32>, 512>;  // [token < 8][256 / 4]; reused for the reduction
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    fmt_wg_init(li);
    let row = (wg.x + wg.y * 65535u) * RPW + li / TPR;
    let lane = li % TPR;
    if (row < p.u0) { fmt_row_init(row); }
    var acc: array<f32, 8>;
    for (var k0 = 0u; k0 < p.u1; k0 += 256u) {
        workgroupBarrier();
        if (li < 64u) {
            for (var t = 0u; t < MT; t++) {
                var v = vec4<f32>(0.0);
                let j = k0 + li * 4u;
                if (j < p.u1 && t < p.u2) {
                    let xb = p.u6 + t * p.u7 + j;
                    v = vec4<f32>(x[xb] * fmt_colscale(j), x[xb + 1u] * fmt_colscale(j + 1u),
                                  x[xb + 2u] * fmt_colscale(j + 2u), x[xb + 3u] * fmt_colscale(j + 3u));
                }
                xsh[t * 64u + li] = v;
            }
        }
        workgroupBarrier();
        let j0 = k0 + lane * 8u;
        if (row < p.u0 && j0 < p.u1) {
            let w = w8s(row, j0);
            for (var t = 0u; t < MT; t++) {
                let a = xsh[t * 64u + lane * 2u];
                let b = xsh[t * 64u + lane * 2u + 1u];
                acc[t] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w
                        + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w;
            }
        }
    }
    workgroupBarrier();
    xsh[li * 2u] = vec4<f32>(acc[0], acc[1], acc[2], acc[3]);
    xsh[li * 2u + 1u] = vec4<f32>(acc[4], acc[5], acc[6], acc[7]);
    workgroupBarrier();
    if (row < p.u0 && lane < p.u2) {
        let rb = (li / TPR) * TPR;
        var s = 0.0;
        for (var j = 0u; j < TPR; j++) { s += xsh[(rb + j) * 2u + lane / 4u][lane % 4u]; }
        s = s * fmt_rowscale();
        let yi = lane * p.u3 + p.u4 + row;
        if (p.u5 != 0u) { y[yi] = y[yi] + s; } else { y[yi] = s; }
    }
}
"#
    } else {
        r#"
// 64 rows x 64 tokens per workgroup, k in steps of 32; 256 invocations, 4 tokens x 4 rows each (vec4 tiles).
const WGS: u32 = 256u;
var<workgroup> xs: array<vec4<f32>, 512>;  // [32 k][16 token quads]
var<workgroup> ws: array<vec4<f32>, 512>;  // [32 k][16 row quads]
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    fmt_wg_init(li);
    workgroupBarrier();
    let r0 = wg.x * 64u;
    let t0 = wg.y * 64u;
    let tr = li % 16u;
    let tt = li / 16u;
    // decode role: row rl of the tile, 8 values (part) of each k step
    let rl = li / 4u;
    let part = li % 4u;
    let drow = r0 + rl;
    if (drow < p.u0) { fmt_row_init(drow); }
    var acc: array<vec4<f32>, 4>;
    let nk = p.u1 / 32u;
    for (var c = 0u; c < nk; c++) {
        for (var i = 0u; i < 2u; i++) {
            let idx = li + i * 256u;
            let e = idx % 32u;
            let tq = idx / 32u;
            var v = vec4<f32>(0.0);
            for (var a = 0u; a < 4u; a++) {
                let tok = t0 + tq * 4u + a;
                if (tok < p.u2) { v[a] = x[p.u6 + tok * p.u7 + c * 32u + e]; }
            }
            xs[e * 16u + tq] = v;
        }
        if (drow < p.u0) {
            let w = w8(drow, c * 32u + part * 8u);
            for (var e = 0u; e < 8u; e++) { ws[(part * 8u + e) * 16u + rl / 4u][rl % 4u] = w[e]; }
        } else {
            for (var e = 0u; e < 8u; e++) { ws[(part * 8u + e) * 16u + rl / 4u][rl % 4u] = 0.0; }
        }
        workgroupBarrier();
        for (var e = 0u; e < 32u; e++) {
            let xv = xs[e * 16u + tt];
            let wv = ws[e * 16u + tr];
            acc[0] += xv.x * wv;
            acc[1] += xv.y * wv;
            acc[2] += xv.z * wv;
            acc[3] += xv.w * wv;
        }
        workgroupBarrier();
    }
    for (var a = 0u; a < 4u; a++) {
        let tok = t0 + tt * 4u + a;
        if (tok >= p.u2) { continue; }
        for (var b = 0u; b < 4u; b++) {
            let row = r0 + tr * 4u + b;
            if (row >= p.u0) { continue; }
            let yi = tok * p.u3 + p.u4 + row;
            if (p.u5 != 0u) { y[yi] = y[yi] + acc[a][b]; } else { y[yi] = acc[a][b]; }
        }
    }
}
"#
    };
    let body = body.replace("MTu", &format!("{mt}u"));
    format!(
        "{PARAMS}\n@group(0) @binding(1) var<storage, read> x: array<f32>;\n@group(0) @binding(2) var<storage, read_write> y: array<f32>;\n{}\n{body}",
        format_src(f)
    )
}

/// Embedding lookup on the GPU: `y[t, :] = W[ids[t] - row0, :]` for the tokens whose id falls in this shard's rows
/// (one dispatch per shard), reconstructed by the format's `w8` (exact, as the reference decoders).
/// P: u0 rows of the shard, u1 width, u4 first row of the shard, u8.. format fields. Workgroups (ceil(width / 512),
/// tokens). Bindings: 1 ids, 2 y, then the format's buffers.
pub fn embed(f: WFmt) -> String {
    let body = r#"
const WGS: u32 = 64u;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    fmt_wg_init(li);
    workgroupBarrier();
    let t = wg.y;
    let id = ids[t];
    if (id < p.u4 || id >= p.u4 + p.u0) { return; }
    let row = id - p.u4;
    fmt_row_init(row);
    let j0 = (wg.x * 64u + li) * 8u;
    if (j0 >= p.u1) { return; }
    let w = w8(row, j0);
    for (var e = 0u; e < 8u; e++) { y[t * p.u1 + j0 + e] = w[e]; }
}
"#;
    let head = "@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
";
    format!("{PARAMS}
{head}{}
{body}", format_src(f))
}

/// RMSNorm rows: `out[r, :] = x[xrow0 + r, :] * rsqrt(mean(x^2) + eps) * w`. One workgroup per row.
/// P: u0 rows, u1 h, u2 xrow0, u3 out row0; f0 eps. Bindings: 1 x, 2 w, 3 out.
pub const RMSNORM: &str = r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r = wg.x;
    let h = p.u1;
    let xb = (p.u2 + r) * h;
    let ob = (p.u3 + r) * h;
    var ss = 0.0;
    for (var i = li; i < h; i += 256u) { let v = x[xb + i]; ss += v * v; }
    red[li] = ss;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) { red[li] += red[li + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / f32(h) + p.f0);
    for (var i = li; i < h; i += 256u) { o[ob + i] = x[xb + i] * inv * w[i]; }
}
"#;

/// Per-head q / k RMSNorm (Qwen3 / hybrid; skipped when u8 = 0), RoPE on the first 2 * rh dimensions (rotate-half
/// pairs i, i + rh from the host table `rope[(pos * rh + i) * 2 + {0 cos, 1 sin}]`; the rest pass through), q written
/// compact to `qkv[u11 + (t * heads + h) * d]`, k and v stored as f16 pairs into the caches `[kv_heads][max_tokens][d/2]`.
/// Workgroup (head of heads + kv_heads, token).
/// P: u0 heads, u1 kv_heads, u2 d, u3 ld (row stride of qkv), u4 max_tokens, u5 q offset, u6 k offset, u7 v offset,
/// u8 has_norm, u9 q head stride (d, or 2d with an output gate), u10 rh, u11 compact q base; f0 eps.
/// Bindings: 1 qkv, 2 qn, 3 kn, 4 rope, 5 pos, 6 kc, 7 vc.
pub const QK_ROPE_STORE: &str = r#"
@group(0) @binding(1) var<storage, read_write> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> qn: array<f32>;
@group(0) @binding(3) var<storage, read> kn: array<f32>;
@group(0) @binding(4) var<storage, read> rope: array<f32>;
@group(0) @binding(5) var<storage, read> pos: array<u32>;
@group(0) @binding(6) var<storage, read_write> kc: array<u32>;
@group(0) @binding(7) var<storage, read_write> vc: array<u32>;
var<workgroup> hv: array<f32, 256>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let hh = wg.x;
    let t = wg.y;
    let d = p.u2;
    let half = d / 2u;
    let is_q = hh < p.u0;
    var base: u32;
    if (is_q) { base = t * p.u3 + p.u5 + hh * p.u9; } else { base = t * p.u3 + p.u6 + (hh - p.u0) * d; }
    for (var i = li; i < d; i += 64u) { hv[i] = qkv[base + i]; }
    workgroupBarrier();
    if (p.u8 != 0u) {
        var ss = 0.0;
        for (var i = li; i < d; i += 64u) { ss += hv[i] * hv[i]; }
        red[li] = ss;
        workgroupBarrier();
        for (var s = 32u; s > 0u; s >>= 1u) {
            if (li < s) { red[li] += red[li + s]; }
            workgroupBarrier();
        }
        let inv = inverseSqrt(red[0] / f32(d) + p.f0);
        workgroupBarrier();
        for (var i = li; i < d; i += 64u) {
            if (is_q) { hv[i] = hv[i] * inv * qn[i]; } else { hv[i] = hv[i] * inv * kn[i]; }
        }
        workgroupBarrier();
    }
    let ps = pos[t];
    let rh = p.u10;
    for (var i = li; i < rh; i += 64u) {
        let c = rope[(ps * rh + i) * 2u];
        let s = rope[(ps * rh + i) * 2u + 1u];
        let a = hv[i];
        let b = hv[i + rh];
        hv[i] = a * c - b * s;
        hv[i + rh] = b * c + a * s;
    }
    workgroupBarrier();
    if (is_q) {
        let qo = p.u11 + (t * p.u0 + hh) * d;
        for (var i = li; i < d; i += 64u) { qkv[qo + i] = hv[i]; }
    } else {
        let kh = hh - p.u0;
        let cb = (kh * p.u4 + ps) * half;
        let vb = t * p.u3 + p.u7 + kh * d;
        for (var i = li; i < half; i += 64u) {
            kc[cb + i] = pack2x16float(vec2<f32>(hv[2u * i], hv[2u * i + 1u]));
            vc[cb + i] = pack2x16float(vec2<f32>(qkv[vb + 2u * i], qkv[vb + 2u * i + 1u]));
        }
    }
}
"#;

/// Attention scores: `S[(tq * heads + h) * nctx + key] = scale * q . k` (keys above the query position: -3e38).
/// Workgroup (key block of 64, head, block of QB = 16 queries); the queries are staged in workgroup memory so each
/// key row is read once per 16 queries. P: u0 heads, u1 kv_heads, u2 d, u3 ld (qkv row stride), u4 max_tokens, u5 nctx,
/// u6 first query token, u7 nq; f0 scale. Bindings: 1 qkv, 2 kc, 3 pos, 4 S.
pub const ATTN_QB: u32 = 16;
pub fn attn_scores(qb: u32) -> String {
    with_params(&r#"
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<u32>;
@group(0) @binding(3) var<storage, read> pos: array<u32>;
@group(0) @binding(4) var<storage, read_write> sc: array<f32>;
const QB: u32 = QBu;
var<workgroup> qv: array<vec2<f32>, QB_HALF>;  // [QB queries][d / 2 <= 128]
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.y;
    let q0 = wg.z * QB;
    let nqb = min(QB, p.u7 - q0);
    let d = p.u2;
    let half = d / 2u;
    for (var qi = 0u; qi < QB; qi++) {
        let qb = p.u9 + (p.u6 + q0 + qi) * p.u3 + h * d;
        for (var i = li; i < half; i += 64u) {
            var v = vec2<f32>(0.0);
            if (qi < nqb) { v = vec2<f32>(qkv[qb + 2u * i], qkv[qb + 2u * i + 1u]); }
            qv[qi * 128u + i] = v;
        }
    }
    workgroupBarrier();
    let key = wg.x * 64u + li;
    if (key >= p.u5) { return; }
    let kh = h / (p.u0 / p.u1);
    let kb = (kh * p.u4 + key) * half;
    var acc: array<f32, QB>;
    for (var i = 0u; i < half; i++) {
        let kv = unpack2x16float(kc[kb + i]);
        for (var qi = 0u; qi < QB; qi++) {
            let q = qv[qi * 128u + i];
            acc[qi] += q.x * kv.x + q.y * kv.y;
        }
    }
    for (var qi = 0u; qi < nqb; qi++) {
        let tq = q0 + qi;
        let o = (tq * p.u0 + h) * p.u5 + key;
        if (key > pos[p.u6 + tq]) { sc[o] = -3.0e38; } else { sc[o] = acc[qi] * p.f0; }
    }
}
"#.replace("QBu", &format!("{qb}u")).replace("QB_HALF", &(qb * 128).to_string()))
}

/// Softmax of each score row over keys 0..=pos (in place; masked keys become 0). Workgroup per (query, head).
/// P: u0 heads, u5 nctx, u6 first query token. Bindings: 1 S, 2 pos.
pub const ATTN_SOFTMAX: &str = r#"
@group(0) @binding(1) var<storage, read_write> sc: array<f32>;
@group(0) @binding(2) var<storage, read> pos: array<u32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let tq = wg.y;
    let n = min(pos[p.u6 + tq] + 1u, p.u5);
    let b = (tq * p.u0 + h) * p.u5;
    var m = -3.4e38;
    for (var i = li; i < n; i += 256u) { m = max(m, sc[b + i]); }
    red[li] = m;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) { red[li] = max(red[li], red[li + s]); }
        workgroupBarrier();
    }
    let mx = red[0];
    workgroupBarrier();
    var sum = 0.0;
    for (var i = li; i < n; i += 256u) { let e = exp(sc[b + i] - mx); sc[b + i] = e; sum += e; }
    red[li] = sum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) { red[li] += red[li + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / red[0];
    for (var i = li; i < p.u5; i += 256u) {
        if (i < n) { sc[b + i] = sc[b + i] * inv; } else { sc[b + i] = 0.0; }
    }
}
"#;

/// `out[t, h * d + i] = sum_key P[tq, h, key] * v[key, i]` for a block of QB = 16 queries: workgroup (head, query
/// block), one invocation per value pair; probabilities staged 64 keys at a time, so each value row is read once per
/// 16 queries. P: u0 heads, u1 kv_heads, u2 d, u4 max_tokens, u5 nctx, u6 first query token, u7 nq.
/// Bindings: 1 S, 2 vc, 3 pos, 4 out.
pub fn attn_av(qb: u32) -> String {
    with_params(&r#"
const QB: u32 = QBu;
@group(0) @binding(1) var<storage, read> sc: array<f32>;
@group(0) @binding(2) var<storage, read> vc: array<u32>;
@group(0) @binding(3) var<storage, read> pos: array<u32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;
var<workgroup> ps: array<f32, QB_KEYS>;  // [QB queries][64 keys]
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let q0 = wg.y * QB;
    let nqb = min(QB, p.u7 - q0);
    let d = p.u2;
    let half = d / 2u;
    // keys beyond the last query's position have probability 0 for every query of the block
    let n = min(pos[p.u6 + q0 + nqb - 1u] + 1u, p.u5);
    let kh = h / (p.u0 / p.u1);
    var acc: array<vec2<f32>, QB>;
    for (var k0 = 0u; k0 < n; k0 += 64u) {
        workgroupBarrier();
        for (var i = li; i < QB * 64u; i += 128u) {
            let qi = i / 64u;
            let key = k0 + i % 64u;
            var v = 0.0;
            if (qi < nqb && key < n) { v = sc[((q0 + qi) * p.u0 + h) * p.u5 + key]; }
            ps[i] = v;
        }
        workgroupBarrier();
        if (li < half) {
            let kend = min(64u, n - k0);
            for (var kk = 0u; kk < kend; kk++) {
                let v = unpack2x16float(vc[(kh * p.u4 + k0 + kk) * half + li]);
                for (var qi = 0u; qi < QB; qi++) { acc[qi] += ps[qi * 64u + kk] * v; }
            }
        }
    }
    if (li < half) {
        for (var qi = 0u; qi < QB; qi++) {
            if (qi >= nqb) { break; }
            let ob = (p.u6 + q0 + qi) * p.u0 * d + h * d + 2u * li;
            o[ob] = acc[qi].x;
            o[ob + 1u] = acc[qi].y;
        }
    }
}
"#.replace("QBu", &format!("{qb}u")).replace("QB_KEYS", &(qb * 64).to_string()))
}

/// Split-key `P V` for few queries (decode): workgroup (head, query, key block of AV_KB keys) writes its partial sum
/// to `part[((kb * nq + tq) * heads + h) * d + i]`; [`ATTN_AV_SUM`] adds the blocks.
/// P: u0 heads, u1 kv_heads, u2 d, u4 max_tokens, u5 nctx, u6 first query token, u7 nq. Bindings: 1 S, 2 vc, 3 pos, 4 part.
pub const AV_KB: u32 = 128;
pub const ATTN_AV_PART: &str = r#"
@group(0) @binding(1) var<storage, read> sc: array<f32>;
@group(0) @binding(2) var<storage, read> vc: array<u32>;
@group(0) @binding(3) var<storage, read> pos: array<u32>;
@group(0) @binding(4) var<storage, read_write> part: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let tq = wg.y;
    let kb = wg.z;
    let t = p.u6 + tq;
    let d = p.u2;
    let half = d / 2u;
    if (li >= half) { return; }
    let n = min(pos[t] + 1u, p.u5);
    let k0 = kb * 128u;
    let k1 = min(k0 + 128u, n);
    let kh = h / (p.u0 / p.u1);
    let b = (tq * p.u0 + h) * p.u5;
    var acc = vec2<f32>(0.0, 0.0);
    for (var key = k0; key < k1; key++) {
        acc += sc[b + key] * unpack2x16float(vc[(kh * p.u4 + key) * half + li]);
    }
    let ob = ((kb * p.u7 + tq) * p.u0 + h) * d + 2u * li;
    part[ob] = acc.x;
    part[ob + 1u] = acc.y;
}
"#;

/// Sum of the split-key partials: `out[t, h * d + i] = sum_kb part[kb, tq, h, i]`. Workgroup per (head, query).
/// P: as ATTN_AV_PART, u8 key blocks. Bindings: 1 part, 2 out.
pub const ATTN_AV_SUM: &str = r#"
@group(0) @binding(1) var<storage, read> part: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let tq = wg.y;
    let d = p.u2;
    if (li >= d) { return; }
    var s = 0.0;
    for (var kb = 0u; kb < p.u8; kb++) { s += part[((kb * p.u7 + tq) * p.u0 + h) * d + li]; }
    o[(p.u6 + tq) * p.u0 * d + h * d + li] = s;
}
"#;

/// `act[t, j] = silu(gu[t, j]) * gu[t, I + j]`. P: u0 m, u1 I. Workgroups (ceil(I / 256), m). Bindings: 1 gu, 2 act.
pub const SILU_MUL: &str = r#"
@group(0) @binding(1) var<storage, read> gu: array<f32>;
@group(0) @binding(2) var<storage, read_write> act: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let j = wg.x * 256u + li;
    let t = wg.y;
    if (j >= p.u1) { return; }
    let g = gu[t * 2u * p.u1 + j];
    let u = gu[t * 2u * p.u1 + p.u1 + j];
    act[t * p.u1 + j] = g / (1.0 + exp(-g)) * u;
}
"#;

/// Index of the largest logit (first on ties). One workgroup. P: u0 vocab. Bindings: 1 logits, 2 out.
pub const ARGMAX: &str = r#"
@group(0) @binding(1) var<storage, read> lg: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<u32>;
var<workgroup> rv: array<f32, 256>;
var<workgroup> ri: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    var bv = -3.4e38;
    var bi = 0xffffffffu;
    for (var i = li; i < p.u0; i += 256u) {
        let v = lg[i];
        if (v > bv) { bv = v; bi = i; }
    }
    rv[li] = bv;
    ri[li] = bi;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) {
            let v = rv[li + s];
            let i = ri[li + s];
            if (v > rv[li] || (v == rv[li] && i < ri[li])) { rv[li] = v; ri[li] = i; }
        }
        workgroupBarrier();
    }
    if (li == 0u) { o[0] = ri[0]; }
}
"#;

/// Negative log-likelihood of each row's target: `nll[t0 + r] = logsumexp(logits[r, :]) - logits[r, target]`.
/// Workgroup per row. P: u0 vocab, u1 t0. Bindings: 1 logits, 2 targets, 3 nll.
pub const NLL: &str = r#"
@group(0) @binding(1) var<storage, read> lg: array<f32>;
@group(0) @binding(2) var<storage, read> tg: array<u32>;
@group(0) @binding(3) var<storage, read_write> nll: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r = wg.x;
    let b = r * p.u0;
    var m = -3.4e38;
    for (var i = li; i < p.u0; i += 256u) { m = max(m, lg[b + i]); }
    red[li] = m;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) { red[li] = max(red[li], red[li + s]); }
        workgroupBarrier();
    }
    let mx = red[0];
    workgroupBarrier();
    var sum = 0.0;
    for (var i = li; i < p.u0; i += 256u) { sum += exp(lg[b + i] - mx); }
    red[li] = sum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) { red[li] += red[li + s]; }
        workgroupBarrier();
    }
    if (li == 0u) { nll[p.u1 + r] = mx + log(red[0]) - lg[b + tg[p.u1 + r]]; }
}
"#;

/// Prepend the uniform block to a kernel body.
pub fn with_params(body: &str) -> String {
    format!("{PARAMS}\n{body}")
}
