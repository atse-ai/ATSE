"""Measurement-driven mixed precision (ATSE Optimizer, Phase 8).

>>> from atse.optimize import plan_mixed_precision
>>> plan = plan_mixed_precision("hf-model-dir", target_bits=4.5)
>>> atse.convert("hf-model-dir", "mixed.atse", quant_plan=plan["plan"])

Every eligible tensor (same policy as ``atse.convert(quant=...)``) is
quantized with each candidate scheme. Its stored size and weight-space error
``numel * rel_l2**2`` are measured, and the Rust optimizer picks one scheme per
tensor minimizing total error within the byte budget implied by
``target_bits`` (average stored bits per quantized element, including scales).

Weight-space error is a proxy: whether it predicts model quality has to be
measured (see docs/benchmarks/2026-11-20-optimizer.md).
"""
from __future__ import annotations

import os
from typing import Any, Sequence

from . import _atse

DEFAULT_SCHEMES = ("int4", "int4-g64", "int4-g32", "int8")


_TIES = (("q_proj", "qkv"), ("k_proj", "qkv"), ("v_proj", "qkv"), ("gate_proj", "gate_up"), ("up_proj", "gate_up"))


def _group_key(name: str) -> str:
    for part, group in _TIES:
        if f".{part}." in name:
            return name.replace(part, group)
    return name


def plan_mixed_precision(src: str | os.PathLike, *, target_bits: float,
                         schemes: Sequence[str] = DEFAULT_SCHEMES,
                         skip: Sequence[str] | None = None, min_numel: int | None = None,
                         tie_fused: bool = True) -> dict[str, Any]:
    """``tie_fused``: give q/k/v and gate/up of a layer the same scheme, so
    the native engine can keep them fused (one GEMV per group at decode)."""
    rows = _atse.quant_candidates(os.fspath(src), list(schemes), list(skip) if skip else None, min_numel)
    groups: dict[str, list] = {}
    for name, _src_bytes, numel, res in rows:
        if all(r is None for r in res):
            continue
        groups.setdefault(_group_key(name) if tie_fused else name, []).append((name, numel, res))
    names, cands, maps, members = [], [], [], []
    numel_total = 0
    for key, items in groups.items():
        opts = []
        for i in range(len(schemes)):
            if any(res[i] is None for _, _, res in items):
                continue  # a group's scheme must apply to every member
            opts.append((sum(res[i][0] for _, _, res in items), sum(n * res[i][1] ** 2 for _, n, res in items), i))
        if not opts:
            continue
        names.append(key)
        members.append([n for n, _, _ in items])
        cands.append([(b, e) for b, e, _ in opts])
        maps.append([i for _, _, i in opts])
        numel_total += sum(n for _, n, _ in items)
    budget = int(numel_total * target_bits / 8)
    pick = _atse.allocate(cands, budget)
    plan = {m: schemes[maps[t][p]] for t, p in enumerate(pick) for m in members[t]}
    used = sum(cands[t][p][0] for t, p in enumerate(pick))
    counts: dict[str, int] = {}
    for s in plan.values():  # counts per tensor
        counts[s] = counts.get(s, 0) + 1
    return {
        "plan": plan,
        "budget_bytes": budget,
        "planned_bytes": used,
        "bits_per_element": used * 8 / numel_total if numel_total else 0.0,
        "scheme_counts": counts,
        "proxy_error": sum(cands[t][p][1] for t, p in enumerate(pick)),
        # bytes of every applicable scheme per planning unit (tensor or tied group)
        "candidate_bytes": {n: {schemes[maps[t][j]]: cands[t][j][0] for j in range(len(maps[t]))}
                            for t, n in enumerate(names)},
        "groups": {n: members[t] for t, n in enumerate(names)},
    }
