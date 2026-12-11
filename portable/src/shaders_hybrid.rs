//! WGSL kernels of the hybrid text model: the attention output gate and the Gated DeltaNet linear-attention path
//! (causal conv, q / k L2 norm, decay and write strength, gated delta rule, gated RMSNorm). Reference: transformers
//! `models/qwen3_5/modeling_qwen3_5.py` (torch_recurrent_gated_delta_rule, causal_conv1d_*, Qwen3_5RMSNormGated).

/// Attention output gate: `attn[t, h * d + i] *= sigmoid(qkv[t * ld + h * 2d + d + i])`. Workgroup (head, token).
/// P: u0 heads, u2 d, u3 ld. Bindings: 1 qkv, 2 attn.
pub const ATTN_GATE: &str = r#"
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let t = wg.y;
    let d = p.u2;
    for (var i = li; i < d; i += 256u) {
        let g = qkv[t * p.u3 + h * 2u * d + d + i];
        let oi = (t * p.u0 + h) * d + i;
        o[oi] = o[oi] * (1.0 / (1.0 + exp(-g)));
    }
}
"#;

/// Depthwise causal conv (kernel 4) + SiLU over the token chunk, continuing from the 3 previous inputs kept in
/// `state[3][C]`, which is then advanced. One invocation per channel. P: u0 tokens, u1 C. Workgroups ceil(C / 256).
/// Bindings: 1 x [t][C], 2 w [C][4], 3 state, 4 out [t][C].
pub const CONV_SILU: &str = r#"
@group(0) @binding(1) var<storage, read> xin: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> st: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;
fn inp(t: i32, c: u32) -> f32 {
    if (t >= 0) { return xin[u32(t) * p.u1 + c]; }
    return st[u32(3 + t) * p.u1 + c];
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let c = wg.x * 256u + li;
    if (c >= p.u1) { return; }
    let n = i32(p.u0);
    for (var t = 0; t < n; t++) {
        var s = 0.0;
        for (var j = 0; j < 4; j++) { s += w[c * 4u + u32(j)] * inp(t + j - 3, c); }
        o[u32(t) * p.u1 + c] = s / (1.0 + exp(-s));
    }
    // new state slot k = input at position n - 3 + k. Slots are written in increasing order and each reads a later
    // slot (or the chunk), so every old value is read before it is overwritten.
    for (var k = 0; k < 3; k++) { st[u32(k) * p.u1 + c] = inp(n - 3 + k, c); }
}
"#;

/// L2-normalize the q and k heads of the conv output in place (eps 1e-6 inside the root); q is then divided by
/// sqrt(dk). Workgroup (head of 2 * nk, token), 128 invocations. P: u0 nk, u1 dk, u2 C. Bindings: 1 x.
pub const L2NORM_QK: &str = r#"
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let hh = wg.x;
    let t = wg.y;
    let dk = p.u1;
    let b = t * p.u2 + hh * dk;
    var ss = 0.0;
    for (var i = li; i < dk; i += 128u) { let v = x[b + i]; ss += v * v; }
    red[li] = ss;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s >>= 1u) {
        if (li < s) { red[li] += red[li + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] + 1e-6);
    let is_q = hh < p.u0;
    let qs = sqrt(f32(dk));
    for (var i = li; i < dk; i += 128u) {
        var v = x[b + i] * inv;
        if (is_q) { v = v / qs; }
        x[b + i] = v;
    }
}
"#;

/// Per token and value head: `g = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)`. Input [t][b (nv), a (nv)],
/// output [t][g (nv), beta (nv)]. P: u0 tokens, u1 nv. Workgroups (ceil(nv / 64), tokens).
/// Bindings: 1 ab, 2 A_log, 3 dt_bias, 4 gb.
pub const GBETA: &str = r#"
@group(0) @binding(1) var<storage, read> ab: array<f32>;
@group(0) @binding(2) var<storage, read> alog: array<f32>;
@group(0) @binding(3) var<storage, read> dtb: array<f32>;
@group(0) @binding(4) var<storage, read_write> gb: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x * 64u + li;
    let t = wg.y;
    let nv = p.u1;
    if (h >= nv) { return; }
    let bb = ab[t * 2u * nv + h];
    let a = ab[t * 2u * nv + nv + h] + dtb[h];
    var sp = a;
    if (a <= 20.0) { sp = log(1.0 + exp(a)); }  // torch softplus, threshold 20
    gb[t * 2u * nv + h] = -exp(alog[h]) * sp;
    gb[t * 2u * nv + nv + h] = 1.0 / (1.0 + exp(-bb));
}
"#;

/// Gated delta rule over the token chunk, continuing the per-head state S [nv][dk = 128][dv]:
/// `S *= exp(g); delta = (v - S^T k) * beta; S += k delta^T; out = S^T q`. Workgroup (value head, 32-column block of
/// dv), 128 invocations = 32 columns x 4 row groups of 32; each invocation keeps its 32 x 1 slice of S in registers.
/// P: u0 tokens, u1 nv, u2 ratio nv / nk, u3 C (row stride of the conv output), u4 key_dim (k offset), u5 value offset,
/// u6 output row stride, u7 dv. Bindings: 1 conv output (q, k normalized), 2 gb, 3 S, 4 out.
pub const DELTA_RULE: &str = r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gb: array<f32>;
@group(0) @binding(3) var<storage, read_write> sm: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;
var<workgroup> qs: array<f32, 128>;
var<workgroup> ks: array<f32, 128>;
var<workgroup> vs: array<f32, 32>;
var<workgroup> sc: array<f32, 2>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let hv = wg.x;
    let cb = wg.y;
    let col = li % 32u;
    let rg = li / 32u;
    let dv = p.u7;
    let kh = hv / p.u2;
    let nv = p.u1;
    var st: array<f32, 32>;
    let sb = hv * 128u * dv + cb * 32u + col;
    for (var r = 0u; r < 32u; r++) { st[r] = sm[sb + (rg * 32u + r) * dv]; }
    for (var t = 0u; t < p.u0; t++) {
        workgroupBarrier();
        qs[li] = x[t * p.u3 + kh * 128u + li];
        ks[li] = x[t * p.u3 + p.u4 + kh * 128u + li];
        if (li < 32u) { vs[li] = x[t * p.u3 + p.u5 + hv * dv + cb * 32u + li]; }
        if (li == 0u) {
            sc[0] = exp(gb[t * 2u * nv + hv]);
            sc[1] = gb[t * 2u * nv + nv + hv];
        }
        workgroupBarrier();
        let dec = sc[0];
        var part = 0.0;
        for (var r = 0u; r < 32u; r++) {
            st[r] = st[r] * dec;
            part += st[r] * ks[rg * 32u + r];
        }
        red[li] = part;
        workgroupBarrier();
        let kvm = red[col] + red[32u + col] + red[64u + col] + red[96u + col];
        let delta = (vs[col] - kvm) * sc[1];
        var op = 0.0;
        for (var r = 0u; r < 32u; r++) {
            st[r] = st[r] + ks[rg * 32u + r] * delta;
            op += st[r] * qs[rg * 32u + r];
        }
        workgroupBarrier();
        red[li] = op;
        workgroupBarrier();
        if (rg == 0u) {
            o[t * p.u6 + hv * dv + cb * 32u + col] = red[col] + red[32u + col] + red[64u + col] + red[96u + col];
        }
    }
    for (var r = 0u; r < 32u; r++) { sm[sb + (rg * 32u + r) * dv] = st[r]; }
}
"#;

/// Gated RMSNorm per value head, in place: `o = w * (o * rsqrt(mean(o^2) + eps)) * silu(z)`. Workgroup (value head,
/// token), 128 invocations. P: u0 nv, u1 dv, u2 row stride; f0 eps. Bindings: 1 o, 2 z, 3 w.
pub const GATED_NORM: &str = r#"
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@group(0) @binding(2) var<storage, read> z: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let hv = wg.x;
    let t = wg.y;
    let dv = p.u1;
    let b = t * p.u2 + hv * dv;
    var ss = 0.0;
    for (var i = li; i < dv; i += 128u) { let v = o[b + i]; ss += v * v; }
    red[li] = ss;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s >>= 1u) {
        if (li < s) { red[li] += red[li + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / f32(dv) + p.f0);
    for (var i = li; i < dv; i += 128u) {
        let zz = z[b + i];
        o[b + i] = w[i] * (o[b + i] * inv) * (zz / (1.0 + exp(-zz)));
    }
}
"#;
