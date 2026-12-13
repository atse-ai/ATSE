"""Weight quantizers used by `atse.quantize_model` (PyTorch, GPU).

Every method maps a weight matrix W [n, k] (rows = output channels, columns =
input channels) to a reconstruction W_hat of the same shape and reports the
storage cost in bits per weight, counting every scale, minimum and codebook
entry it would have to store. All groups run along the input dimension.

Implemented:
- rtn_uniform      : asymmetric uniform grid per group (RTN; ATSE Quant encoding)
- nf_codebook      : fixed NormalFloat-style levels (normal quantiles), absmax scale per group
- learned_scalar   : 1-D codebook per tensor from (optionally importance-weighted) k-means
- learned_vector   : d-dimensional codebook per tensor from weighted k-means
- gptq             : GPTQ error feedback (Frantar et al. 2022) around any of the
                     per-column quantizers above (uniform or codebook)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

F16_BITS = 16


@dataclass
class Result:
    w_hat: torch.Tensor
    bits_per_weight: float
    #: integer codes (uniform-grid methods only), same shape as w_hat
    codes: torch.Tensor | None = None
    #: per-group scales [n, k/group] (f16-representable), for methods that store them
    scales: torch.Tensor | None = None
    #: codebook [K, d] (f16-representable), for codebook methods
    codebook: torch.Tensor | None = None
    #: per-group minimums [n, k/group] (asymmetric uniform grids)
    mins: torch.Tensor | None = None


def code_entropy_bits(codes: torch.Tensor, levels: int) -> float:
    """Order-0 entropy (bits/code) of a tensor's codes with one static table
    per tensor, plus that table's cost (16 bits per used level), per element."""
    c = torch.bincount(codes.reshape(-1).long(), minlength=levels).double()
    p = c[c > 0] / c.sum()
    return float(-(p * torch.log2(p)).sum()) + int((c > 0).sum()) * 16 / codes.numel()


def _groups(w: torch.Tensor, g: int) -> torch.Tensor:
    n, k = w.shape
    assert k % g == 0, (k, g)
    return w.reshape(n, k // g, g)


# ---------------------------------------------------------------- uniform RTN
def rtn_uniform(w: torch.Tensor, bits: int, group: int = 128) -> Result:
    x = _groups(w.float(), group)
    mn, mx = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    q = 2 ** bits - 1
    s = ((mx - mn) / q).half().float().clamp_min(2 ** -24)
    mn = mn.half().float()
    codes = ((x - mn) / s).round().clamp(0, q)
    return Result((codes * s + mn).reshape(w.shape), bits + 2 * F16_BITS / group, codes.reshape(w.shape).to(torch.int16))


# ---------------------------------------------------------- codebook helpers
def _absmax_normalize(w: torch.Tensor, group: int):
    x = _groups(w.float(), group)
    s = x.abs().amax(-1, keepdim=True).half().float().clamp_min(2 ** -24)
    return x / s, s


def nf_levels(bits: int) -> torch.Tensor:
    """Normal-quantile levels in [-1, 1] (NF-style; includes 0 for even sizes like QLoRA NF4)."""
    from statistics import NormalDist

    k = 2 ** bits
    nd = NormalDist()
    # Asymmetric split like NF4: k/2 negative levels, 0, k/2-1 positive levels.
    neg = [nd.inv_cdf(0.5 * (1 - 0.9677) + 0.9677 * (i + 0.5) / (k // 2) * 0.5) for i in range(k // 2)]
    pos = [nd.inv_cdf(0.5 + 0.9677 * 0.5 * (i + 1) / (k // 2)) for i in range(k // 2 - 1)]
    lv = torch.tensor(sorted(neg + [0.0] + pos), dtype=torch.float32)
    return lv / lv.abs().max()


def _nearest_1d(u: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
    """Index of the nearest level for each value (cb sorted ascending)."""
    mid = (cb[1:] + cb[:-1]) / 2
    return torch.bucketize(u.contiguous(), mid)


def nf_codebook(w: torch.Tensor, bits: int, group: int = 128) -> Result:
    u, s = _absmax_normalize(w, group)
    cb = nf_levels(bits).to(w.device)
    idx = _nearest_1d(u, cb)
    return Result((cb[idx] * s).reshape(w.shape), bits + F16_BITS / group)


def kmeans_1d(u: torch.Tensor, a: torch.Tensor | None, k: int, iters: int = 30) -> torch.Tensor:
    """Weighted Lloyd-Max on values u (weights a), k levels, init at quantiles."""
    u = u.reshape(-1)
    a = torch.ones_like(u) if a is None else a.reshape(-1)
    qs = torch.linspace(0.5 / k, 1 - 0.5 / k, k, device=u.device)
    sample = u[torch.randperm(u.numel(), device=u.device)[: min(u.numel(), 1 << 22)]]
    cb = torch.quantile(sample, qs).sort().values
    for _ in range(iters):
        idx = _nearest_1d(u, cb)
        num = torch.zeros(k, device=u.device).index_add_(0, idx, a * u)
        den = torch.zeros(k, device=u.device).index_add_(0, idx, a)
        cb = torch.where(den > 0, num / den.clamp_min(1e-30), cb).sort().values
    return cb.half().float()


def learned_scalar(w: torch.Tensor, bits: int, group: int = 128, importance: torch.Tensor | None = None) -> Result:
    """importance: per-input-channel weights h [k] (e.g. E[x_j^2]); None = plain MSE."""
    u, s = _absmax_normalize(w, group)
    a = None
    if importance is not None:
        a = (importance.reshape(1, -1, group).float() * s ** 2).expand_as(u)
    cb = kmeans_1d(u, a, 2 ** bits)
    idx = _nearest_1d(u, cb)
    n_cb = 2 ** bits * F16_BITS
    return Result((cb[idx] * s).reshape(w.shape), bits + F16_BITS / group + n_cb / w.numel())


def kmeans_nd(x: torch.Tensor, a: torch.Tensor, k: int, iters: int = 25) -> torch.Tensor:
    """Weighted k-means on rows of x [N, d] with per-coordinate weights a [N, d]."""
    n, d = x.shape
    g = torch.Generator(device=x.device).manual_seed(0)
    cb = x[torch.randperm(n, device=x.device, generator=g)[:k]].clone()
    for _ in range(iters):
        idx = _assign_nd(x, a, cb)
        num = torch.zeros(k, d, device=x.device).index_add_(0, idx, a * x)
        den = torch.zeros(k, d, device=x.device).index_add_(0, idx, a)
        cb = torch.where(den > 0, num / den.clamp_min(1e-30), cb)
    return cb.half().float()


def _assign_nd(x: torch.Tensor, a: torch.Tensor, cb: torch.Tensor, chunk: int = 1 << 16) -> torch.Tensor:
    out = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    for s in range(0, x.shape[0], chunk):
        xs, as_ = x[s:s + chunk], a[s:s + chunk]
        # sum_t a_t (x_t - c_t)^2 = sum a x^2 - 2 sum a x c + sum a c^2 (first term constant)
        dist = -2 * (as_ * xs) @ cb.T + as_ @ (cb ** 2).T
        out[s:s + chunk] = dist.argmin(1)
    return out


def learned_vector(w: torch.Tensor, bits: float, dim: int, group: int = 128,
                   importance: torch.Tensor | None = None) -> Result:
    """d-dimensional codebook with 2^(bits*dim) entries over consecutive input-dim vectors."""
    k = int(round(2 ** (bits * dim)))
    u, s = _absmax_normalize(w, group)  # [n, G, g]
    n, G, g = u.shape
    x = u.reshape(-1, dim)
    if importance is None:
        a = torch.ones_like(x)
    else:
        a = (importance.reshape(1, G, g).float() * s ** 2).expand_as(u).reshape(-1, dim)
    cb = kmeans_nd(x, a, k)
    idx = _assign_nd(x, a, cb)
    w_hat = (cb[idx].reshape(n, G, g) * s).reshape(w.shape)
    return Result(w_hat, math.log2(k) / dim + F16_BITS / group + k * dim * F16_BITS / w.numel())


# ---------------------------------------------------------------- GPTQ
def gptq(w: torch.Tensor, H: torch.Tensor, bits: int, group: int = 128, codebook: torch.Tensor | None = None,
         block: int = 128, damp: float = 0.01) -> Result:
    """GPTQ (Frantar et al. 2022) with per-group scales computed on the
    error-updated weights when a group starts (no act-order).
    codebook=None: asymmetric uniform grid (b + 32/g bits);
    codebook (sorted levels in [-1,1]): absmax-scaled codebook (b + 16/g bits)."""
    W = w.float().clone()
    n, k = W.shape
    H = H.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(k, device=W.device)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    Q = torch.zeros_like(W)
    C = torch.zeros(W.shape, dtype=torch.int16, device=W.device)
    S = torch.zeros(n, k // group, device=W.device)
    Z = torch.zeros(n, k // group, device=W.device)
    qmax = 2 ** bits - 1
    scale = zero = None
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                # Use current (error-updated) values of the group: columns inside the
                # current block come from W1, later ones from W.
                cur = torch.cat([W1[:, i:], W[:, i2:]], 1)[:, :group]
                if codebook is None:
                    mn, mx = cur.amin(1, keepdim=True), cur.amax(1, keepdim=True)
                    scale = ((mx - mn) / qmax).half().float().clamp_min(2 ** -24)
                    zero = mn.half().float()
                    Z[:, col // group] = zero[:, 0]
                else:
                    scale = cur.abs().amax(1, keepdim=True).half().float().clamp_min(2 ** -24)
                S[:, col // group] = scale[:, 0]
            x = W1[:, i:i + 1]
            if codebook is None:
                c = ((x - zero) / scale).round().clamp(0, qmax)
                q = c * scale + zero
                C[:, col:col + 1] = c.to(torch.int16)
            else:
                ci = _nearest_1d(x / scale, codebook)
                q = codebook[ci] * scale
                C[:, col:col + 1] = ci.to(torch.int16)
            Q1[:, i:i + 1] = q
            d = Hinv1[i, i]
            err = (x - q) / d
            W1[:, i:].addmm_(err, Hinv1[i:i + 1, i:], alpha=-1.0)
            Err1[:, i:i + 1] = err
        Q[:, i1:i2] = Q1
        if i2 < k:  # in place: no [n, k] temporary (matters for 151k-row output heads)
            W[:, i2:].addmm_(Err1, Hinv[i1:i2, i2:], alpha=-1.0)
    bpw = bits + (2 if codebook is None else 1) * F16_BITS / group
    if codebook is not None:
        bpw += codebook.numel() * F16_BITS / w.numel()
    return Result(Q.to(w.dtype), bpw, C, S, codebook, Z if codebook is None else None)


def gptq_vector(w: torch.Tensor, H: torch.Tensor, codebook: torch.Tensor, group: int = 128,
                importance: torch.Tensor | None = None, damp: float = 0.01) -> Result:
    """GPTQ-style error feedback with a d-dimensional codebook (cf. GPTVQ,
    van Baalen et al. 2024; simplified). Columns are processed d at a time:
    each row's d-vector (scaled by the group absmax of the *current*, error-
    updated weights) is replaced by its nearest codebook entry (importance-
    weighted distance), then the d column errors are propagated to all later
    columns through the inverse-Hessian factor. Codes: one index per d-vector.
    """
    K, d = codebook.shape
    W = w.float().clone()
    n, k = W.shape
    assert group % d == 0
    H = H.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(k, device=W.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    imp = torch.ones(k, device=W.device) if importance is None else importance.float()
    Q = torch.zeros_like(W)
    C = torch.zeros(n, k // d, dtype=torch.int32, device=W.device)
    S = torch.zeros(n, k // group, device=W.device)
    scale = None
    for c0 in range(0, k, d):
        if c0 % group == 0:
            scale = W[:, c0:c0 + group].abs().amax(1, keepdim=True).half().float().clamp_min(2 ** -24)
            S[:, c0 // group] = scale[:, 0]
        x = W[:, c0:c0 + d] / scale                               # [n, d]
        a = (imp[c0:c0 + d].unsqueeze(0) * scale ** 2).expand(n, d)
        idx = _assign_nd(x.contiguous(), a.contiguous(), codebook)
        q = codebook[idx] * scale
        Q[:, c0:c0 + d] = q
        C[:, c0 // d] = idx.to(torch.int32)
        for j in range(d):  # propagate each column's error to later columns
            col = c0 + j
            err = (W[:, col] - q[:, j]) / Hinv[col, col]
            if col + 1 < k:
                W[:, col + 1:].addr_(err, Hinv[col, col + 1:], alpha=-1.0)  # in place
            # Columns of this vector after `col` were already quantized; their stored
            # values stay q, consistent with GPTQ never revisiting quantized columns.
    bpw = math.log2(K) / d + F16_BITS / group + K * d * F16_BITS / w.numel()
    return Result(Q.to(w.dtype), bpw, C, S, codebook)
