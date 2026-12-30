//! Hybrid 8-bit KV cache (kernels/hybrid.cu): a step of several tokens (speculative decoding) that crosses a 128-position
//! group must give every row the attention of one-token steps, also after a rollback into the older group (12-24).

use atse_cuda::{Context, Cuda, DeviceBuffer};

const D: usize = 256;
const MAX: usize = 512;
const THETA: f32 = 1e6;

fn rnd(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            ((x as f32 / u32::MAX as f32) - 0.5) * 2.0 * scale
        })
        .collect()
}

struct Net<'a> {
    ctx: &'a Context,
    heads: usize,
    kvh: usize,
    k: DeviceBuffer,
    v: DeviceBuffer,
    ones: DeviceBuffer,
}

impl<'a> Net<'a> {
    fn new(ctx: &'a Context, heads: usize, kvh: usize) -> Net<'a> {
        Net {
            ctx, heads, kvh,
            k: ctx.alloc(Context::hyb_kv8_k_bytes(kvh, MAX)).unwrap(),
            v: ctx.alloc(Context::hyb_kv8_v_bytes(kvh, MAX)).unwrap(),
            ones: ctx.upload_f32(&[1f32; D]).unwrap(),
        }
    }

    /// Store tokens p0 .. p0 + t (rows depend on `variant` from position `from` on), attention of each: [t][heads * 256].
    fn step(&self, p0: usize, t: usize, from: usize, variant: u32) -> Vec<f32> {
        let row = |p: usize, n: usize, s: u32| rnd(n, 1000 * (p as u32 + 1) + s + if p >= from { variant * 7919 } else { 0 }, 1.0);
        let cat = |n: usize, s: u32| (p0..p0 + t).flat_map(|p| row(p, n, s)).collect::<Vec<f32>>();
        let c = self.ctx;
        let qg = c.upload_f32(&cat(self.heads * 2 * D, 1)).unwrap();
        let (k, v) = (c.upload_f32(&cat(self.kvh * D, 2)).unwrap(), c.upload_f32(&cat(self.kvh * D, 3)).unwrap());
        let pos: Vec<i32> = (p0..p0 + t).map(|p| p as i32).collect();
        let pb = c.upload_i32(&pos).unwrap();
        let w = self.heads * D;
        let (q, out) = (c.alloc((t * w * 4) as u64).unwrap(), c.alloc((t * w * 4) as u64).unwrap());
        c.hyb_qk_rope_kv8(qg.view(), k.view(), v.view(), self.ones.view(), self.ones.view(), q.view(), self.k.view(), self.v.view(),
                          pb.view(), t, self.heads, self.kvh, D, 64, MAX, &pos, 1e-6, THETA).unwrap();
        let scr = c.alloc(c.hyb_attn_decode_scratch_bytes(self.heads, MAX).unwrap()).unwrap();
        for i in 0..t {
            let s = |b: &DeviceBuffer, n: usize| b.view().slice((i * n * 4) as u64, (n * 4) as u64).unwrap();
            c.hyb_kv8_attn_decode(s(&q, w), self.k.view(), self.v.view(), s(&pb, 1), s(&out, w), scr.view(), self.heads, self.kvh,
                                  MAX, MAX).unwrap();
        }
        c.download_f32(out.view(), t * w).unwrap()
    }
}

#[test]
fn steps_across_a_group_equal_single_tokens() {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("SKIP: ATSE CUDA backend not built");
        return;
    };
    for dev in 0..cuda.device_count().unwrap() {
        let ctx = cuda.context(dev).unwrap();
        if !ctx.has_hyb_kv8() {
            continue;
        }
        let (heads, kvh) = (16, 2);
        let w = heads * D;
        let plain = Net::new(&ctx, heads, kvh);
        let want: Vec<Vec<f32>> = (0..264).map(|p| plain.step(p, 1, usize::MAX, 0)).collect();
        for p0 in [122usize, 125, 126, 127, 128, 250, 254, 255] {
            let n = Net::new(&ctx, heads, kvh);
            for p in 0..p0 {
                n.step(p, 1, usize::MAX, 0);
            }
            // drafts of which only the first is right: rows p0 + 1 .. differ, then the true tokens are read again
            n.step(p0, 4, p0 + 1, 1);
            let got = n.step(p0 + 1, 1, usize::MAX, 0);
            assert!(got == want[p0 + 1], "dev {dev}: token {} after a rejected draft", p0 + 1);
            let got = n.step(p0 + 2, 4, usize::MAX, 0);
            for i in 0..4 {
                assert!(got[i * w..(i + 1) * w] == want[p0 + 2 + i][..], "dev {dev}: step at {} token {i}", p0 + 2);
            }
        }
    }
}
