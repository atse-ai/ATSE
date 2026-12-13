"""Sequential GPTQ + vector-codebook quantization of a Hugging Face decoder,
written directly as an ATSE file (Encoding::Vq, FORMAT_SPEC §4.5.3).

    python -m atse.quantize_model <hf-dir-or-repo> <out.atse> [--bits 2] [--dim 4]

Memory: the model stays in host RAM (BF16); one decoder layer at a time is
moved to the GPU. Calibration activations flow through the *already
quantized* layers ("sequential across layers"); within a layer, all linear
inputs are captured once from that layer's input ("parallel within layer").
That makes 8B models feasible on a 16 GB GPU.

What is stored:
- every decoder linear (q,k,v,o,gate,up,down; in hybrid models such as
  Qwen3.5 also the linear-attention in_proj_qkv / in_proj_z / out_proj) as VQ (lossy);
- optionally the output head as VQ (`--quantize-head`); it is the largest
  matrix in models with untied embeddings;
- everything else (embeddings, norms, config / tokenizer files) copied
  bit-exactly from the source;
- `atse.quantization` metadata: method, parameters, calibration, per-tensor
  output-error proxy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time

import numpy as np
import torch

from atse import quant_methods as M

LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
           "in_proj_qkv", "in_proj_z", "out_proj")
SOURCE = {"q_proj": "q_proj", "k_proj": "q_proj", "v_proj": "q_proj", "o_proj": "o_proj",
          "gate_proj": "gate_proj", "up_proj": "gate_proj", "down_proj": "down_proj",
          "in_proj_qkv": "in_proj_qkv", "in_proj_z": "in_proj_qkv", "out_proj": "out_proj"}
# token mixers (self_attn; linear_attn in hybrid layers) and the MLP; each layer has the ones it has
SUBS = ("self_attn", "linear_attn", "mlp")


def _calibration(tok, n_seqs: int, seq_len: int, seed: int = 0) -> list[list[int]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset")
    ids = tok("\n\n".join(pq.read_table(p).column("text").to_pylist()))["input_ids"]
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(ids) - seq_len, (n_seqs,), generator=g).tolist()
    return [ids[s:s + seq_len] for s in starts]


class _Stop(Exception):
    pass


@torch.no_grad()
def _layer_type(model, li: int) -> str:
    types = getattr(model.config, "layer_types", None) or getattr(getattr(model.config, "text_config", None),
                                                                   "layer_types", None)
    return types[li] if types else "full_attention"


def _layer_inputs(model, calib, dev):
    """Run embeddings on the GPU and capture what decoder layer 0 receives, and the arguments (masks, positions)
    each layer type receives (hybrid models pass a different mask to linear-attention layers). Every layer is
    replaced by a stand-in that records and passes its input through; the last one stops the forward."""
    layers = model.model.layers
    store = {"h": [], "kw": {}}
    real = list(layers)

    class Catcher(torch.nn.Module):
        def __init__(self, inner, li):
            super().__init__()
            self.inner, self.li = inner, li
            self.attention_type = getattr(inner, "attention_type", "full_attention")

        def forward(self, hidden, *args, **kwargs):
            if self.li == 0:
                store["h"].append(hidden.detach())
            store["kw"].setdefault(_layer_type(model, self.li), (args, kwargs))
            if self.li == len(real) - 1:
                raise _Stop
            return hidden

    model.model.embed_tokens.to(dev)
    model.model.rotary_emb.to(dev)
    if getattr(model.model, "norm", None) is not None:
        model.model.norm.to(dev)
    for li, layer in enumerate(real):
        layers[li] = Catcher(layer, li)
    for seq in calib:
        try:
            model(torch.tensor([seq], device=dev))
        except _Stop:
            pass
    for li, layer in enumerate(real):
        layers[li] = layer
    model.model.embed_tokens.cpu()
    return store["h"], store["kw"]


def _to_dev(x, dev):
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, tuple):
        return tuple(_to_dev(v, dev) for v in x)
    if isinstance(x, dict):
        return {k: _to_dev(v, dev) for k, v in x.items()}
    return x


def _learn_codebook(w, imp, dim, k, group):
    u, s = M._absmax_normalize(w, group)
    n, G, g = u.shape
    x = u.reshape(-1, dim)
    a = (imp.reshape(1, G, g).float() * s ** 2).expand_as(u).reshape(-1, dim)
    return M.kmeans_nd(x, a, k)


def _payload(r: M.Result, index_bits: int) -> bytes:
    idx = r.codes.cpu().numpy()
    idx = idx.astype(np.uint8 if index_bits <= 8 else np.uint16)
    scales = r.scales.cpu().numpy().astype(np.float16)
    cb = r.codebook.cpu().numpy().astype(np.float16)
    return idx.tobytes() + scales.tobytes() + cb.tobytes()


def _quant_payload(r: M.Result) -> bytes:
    """ATSE `Quant` payload (FORMAT_SPEC §4.5.2) for 4-bit asymmetric codes."""
    c = r.codes.cpu().numpy().astype(np.uint8)
    packed = (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)
    return (packed.tobytes() + r.scales.cpu().numpy().astype(np.float16).tobytes()
            + r.mins.cpu().numpy().astype(np.float16).tobytes())


def _keep(r: M.Result) -> M.Result:
    """CPU copy of what the writer needs (drops w_hat)."""
    return M.Result(None, r.bits_per_weight, r.codes.cpu(), r.scales.cpu(),
                    None if r.codebook is None else r.codebook.cpu(),
                    None if r.mins is None else r.mins.cpu())


def _rel_output_error(w, w_hat, H, rows: int = 8192):
    """tr((W_hat - W) H (W_hat - W)^T) / tr(W H W^T), in row chunks (bounded memory)."""
    num = den = 0.0
    for r in range(0, w.shape[0], rows):
        wr = w[r:r + rows].float()
        e = w_hat[r:r + rows].float() - wr
        num += float(((e @ H) * e).sum())
        den += float(((wr @ H) * wr).sum())
    return num / max(den, 1e-30)


def _quantize_matrix(w, H, bits, dim, group, method="gptq-vq"):
    if method == "gptq-int4":
        r = M.gptq(w, H, 4, group)
        return r, _rel_output_error(w, r.w_hat, H)
    k = 2 ** (bits * dim)
    imp = torch.diag(H)
    cb = _learn_codebook(w, imp, dim, k, group)
    r = M.gptq_vector(w, H, cb, group, importance=imp)
    # Output-error proxy: tr((W - Q) H (W - Q)^T) / tr(W H W^T)
    return r, _rel_output_error(w, r.w_hat, H)


def _quantize_matrix_rows(w, H, bits, dim, group, method="gptq-vq", rows: int = 16384,
                          codebook_rows: int = 16384, seed: int = 0):
    """Row-chunked `_quantize_matrix` for very tall matrices (e.g. a 151k-row output head).

    GPTQ treats rows independently given H, so quantizing row blocks with the same H
    gives the same result as one call (up to floating-point summation order). For VQ
    a single codebook is learned once, on a fixed random sample of rows (seeded), and
    shared by every block; it is stored once, so bits/weight counts it once."""
    n = w.shape[0]
    if n <= rows:
        return _quantize_matrix(w, H, bits, dim, group, method)
    cb, imp = None, None
    if method != "gptq-int4":
        imp = torch.diag(H)
        g = torch.Generator().manual_seed(seed)
        sel = torch.randperm(n, generator=g)[:codebook_rows].sort().values.to(w.device)
        cb = _learn_codebook(w[sel], imp, dim, 2 ** (bits * dim), group)
    parts, num, den = [], 0.0, 0.0
    for r0 in range(0, n, rows):
        wr = w[r0:r0 + rows]
        r = M.gptq(wr, H, 4, group) if method == "gptq-int4" else M.gptq_vector(wr, H, cb, group, importance=imp)
        e = r.w_hat.float() - wr
        num += float(((e @ H) * e).sum())
        den += float(((wr @ H) * wr).sum())
        parts.append(_keep(r))
        del r, e
    cat = lambda xs: None if xs[0] is None else torch.cat(xs, 0)
    bpw = parts[0].bits_per_weight
    if cb is not None:  # replace the per-block codebook share with the whole-matrix one
        cb_bits = cb.numel() * M.F16_BITS
        bpw = bpw - cb_bits / min(rows, n) / w.shape[1] + cb_bits / w.numel()
    out = M.Result(None, bpw, cat([p.codes for p in parts]), cat([p.scales for p in parts]),
                   None if cb is None else cb.cpu(), cat([p.mins for p in parts]))
    return out, num / max(den, 1e-30)


def quantize(src: str, dst: str, *, bits: int = 2, dim: int = 4, group: int = 128, calib_seqs: int = 128,
             calib_len: int = 512, quantize_head: bool = False, device: str = "cuda", log=print,
             calib_ids: list[list[int]] | None = None, method: str = "gptq-vq") -> dict:
    """calib_ids: pre-tokenized calibration sequences (default: WikiText-2
    train windows tokenized with the model's own tokenizer)."""
    import atse
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from atse.hf import resolve_model_dir

    t_start = time.time()
    src_dir = resolve_model_dir(src)
    if method not in ("gptq-vq", "gptq-int4"):
        raise ValueError(f"unknown method {method}")
    index_bits = bits * dim
    if method == "gptq-vq" and index_bits > 16:
        raise ValueError("codebook too large (bits * dim must be <= 16)")
    model = AutoModelForCausalLM.from_pretrained(src_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    model.config.use_cache = False
    if calib_ids is not None:
        calib = [list(c) for c in calib_ids]
        calib_seqs, calib_len = len(calib), max(len(c) for c in calib)
    else:
        calib = _calibration(AutoTokenizer.from_pretrained(src_dir), calib_seqs, calib_len)
    hs, layer_kw = _layer_inputs(model, calib, device)
    hs = [h.float() for h in hs]
    layer_kw = {t: (a, {k: v for k, v in kw.items() if k not in ("past_key_values", "past_key_value", "use_cache")})
                for t, (a, kw) in layer_kw.items()}
    results: dict[str, tuple[M.Result, float, tuple[int, int]]] = {}
    layers = model.model.layers
    for li, layer in enumerate(layers):
        t0 = time.time()
        args, kwargs = layer_kw[_layer_type(model, li)]
        layer.to(device).float()
        # Capture inputs of each distinct linear source.
        H, cnt, hooks = {}, {}, []
        for sub in (x for x in SUBS if hasattr(layer, x)):
            for name, mod in getattr(layer, sub).named_children():
                if name in set(SOURCE.values()):
                    def hook(_m, inp, _o, name=name):
                        x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                        H[name] = H.get(name, 0) + x.T @ x
                        cnt[name] = cnt.get(name, 0) + x.shape[0]
                    hooks.append(mod.register_forward_hook(hook))
        with torch.no_grad():
            for h in hs:
                layer(h, *args, **kwargs)
        for hk in hooks:
            hk.remove()
        with torch.no_grad():
            for sub in (x for x in SUBS if hasattr(layer, x)):
                for name, mod in getattr(layer, sub).named_children():
                    if name not in LINEARS:
                        continue
                    Hn = H[SOURCE[name]] / cnt[SOURCE[name]]
                    w = mod.weight.data.float()
                    r, rel = _quantize_matrix(w, Hn, bits, dim, group, method)
                    mod.weight.data.copy_(r.w_hat)
                    full = f"model.layers.{li}.{sub}.{name}.weight"
                    results[full] = (_keep(r), rel, tuple(w.shape))
            # Propagate calibration through the quantized layer.
            out = []
            for h in hs:
                o = layer(h, *args, **kwargs)
                out.append((o[0] if isinstance(o, tuple) else o).float())
            hs = out
        layer.to("cpu").to(torch.bfloat16)
        del H
        torch.cuda.empty_cache()
        log(f"layer {li + 1}/{len(layers)} quantized in {time.time() - t0:.1f}s")
    if quantize_head:
        head = model.lm_head
        with torch.no_grad():
            norm = model.model.norm.to(device).float()
            Hh, n = 0, 0
            for h in hs:
                x = norm(h).reshape(-1, h.shape[-1])
                Hh = Hh + x.T @ x
                n += x.shape[0]
            hs.clear()  # free calibration activations before the (large) head
            torch.cuda.empty_cache()
            w = head.weight.data.to(device).float()
            r, rel = _quantize_matrix_rows(w, Hh / n, bits, dim, group, method)
            results["lm_head.weight"] = (_keep(r), rel, tuple(w.shape))
            del w, r
        if getattr(model.config, "tie_word_embeddings", False):
            raise ValueError("--quantize-head with tied embeddings would change the embedding table; not supported")
    del model, hs
    torch.cuda.empty_cache()

    # Write: copy everything from a lossless conversion, replacing quantized tensors.
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(dst))) as tmp:
        base_path = os.path.join(tmp, "base.atse")
        atse.convert(src_dir, base_path)
        base = atse.load(base_path)
        q_bits = sum(r.bits_per_weight * math.prod(shape) for r, _, shape in results.values())
        q_n = sum(math.prod(shape) for _, _, shape in results.values())
        meta = {
            "method": f"{method} (atse.quantize_model)",
            "group": group,
            **({"bits_per_dim": bits, "dim": dim, "codebook_size": 2 ** index_bits} if method == "gptq-vq"
               else {"bits": 4, "symmetric": False}),
            "calibration": {"dataset": "wikitext-2-raw-v1 train" if calib_ids is None else "caller-provided",
                            "seqs": calib_seqs, "len": calib_len, "seed": 0},
            "quantized_bits_per_weight": q_bits / q_n,
            "tensors": {k: {"output_rel_error": rel, "bits_per_weight": r.bits_per_weight} for k, (r, rel, _) in results.items()},
        }
        with atse.Writer(dst) as w:
            for k, v in base.metadata.items():
                if k == "atse.source.safetensors":
                    continue  # no longer reproducible byte-for-byte
                w.add_metadata(k, v)
            names = list(base._where)
            # the text model's names in the file (a multimodal wrapper stores model.language_model.layers.*)
            stored = {}
            for k in results:
                cands = [k] + ([k.replace("model.", "model.language_model.", 1)] if k.startswith("model.") else [])
                hit = next((c for c in cands if c in base._where), None)
                if hit is None:
                    raise ValueError(f"quantized tensor {k} is not in the converted file")
                stored[hit] = k
            meta["tensors"] = {next(h for h, k2 in stored.items() if k2 == k): v for k, v in meta["tensors"].items()}
            w.add_metadata("atse.quantization", json.dumps(meta))
            for name in names:
                info = base.tensor_info(name)
                if name in stored:
                    r, _, shape = results[stored[name]]
                    if method == "gptq-vq":
                        w.add_vq(name, info["dtype"], list(shape), dim=dim, index_bits=index_bits, group=group,
                                 payload=_payload(r, index_bits))
                    else:
                        w.add_quant(name, info["dtype"], list(shape), bits=4, symmetric=False, group=group,
                                    payload=_quant_payload(r))
                else:
                    w.add_raw(name, info["dtype"], info["shape"], base.raw(name))
        del base
    meta["seconds"] = time.time() - t_start
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--bits", type=int, default=2, help="bits per dimension (index bits = bits * dim)")
    ap.add_argument("--dim", type=int, default=4)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--calib-seqs", type=int, default=128)
    ap.add_argument("--calib-len", type=int, default=512)
    ap.add_argument("--quantize-head", action="store_true")
    ap.add_argument("--method", default="gptq-vq", choices=["gptq-vq", "gptq-int4"])
    a = ap.parse_args()
    m = quantize(a.src, a.dst, bits=a.bits, dim=a.dim, group=a.group, calib_seqs=a.calib_seqs,
                 calib_len=a.calib_len, quantize_head=a.quantize_head, method=a.method)
    print(json.dumps({k: v for k, v in m.items() if k != "tensors"}, indent=1))


if __name__ == "__main__":
    main()
