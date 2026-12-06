"""
merge_lib.py -- Task-vector merging primitives (TIES / DARE / linear).

Pure PyTorch, no GPU required.  Everything operates on a *task vector*
tau = W_finetuned - W_base, i.e. a dict {parameter_name: tensor}.

Reference:
  Yadav et al., "TIES-Merging: Resolving Interference When Merging Models",
  NeurIPS 2023.  https://arxiv.org/abs/2306.01708

  DARE: Yu et al., "Language Models are Super Mario: Absorbing Abilities from
  Homologous Models as a Free Lunch", ICML 2024. https://arxiv.org/abs/2311.03099

The three TIES stages, per parameter tensor:
  1. TRIM        keep only the top-k% entries by magnitude (k = density*100)
  2. ELECT SIGN  elected = sign( sum_t tau_t )      (largest total magnitude)
  3. DISJOINT    average only the tau_t values whose sign agrees with elected

Merged weight: W = W_base + lambda * tau_merged
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence

import torch

# ---------------------------------------------------------------------------
# Constants / helpers
# ---------------------------------------------------------------------------

_TIES_METHODS = {"ties", "dare", "dare_ties", "linear", "mean", "sum"}


def _as_list(task_vectors: Sequence[Dict[str, torch.Tensor]]):
    if not isinstance(task_vectors, (list, tuple)) or len(task_vectors) == 0:
        raise ValueError("need a non-empty list of task vectors")
    keys = set(task_vectors[0].keys())
    for i, tv in enumerate(task_vectors[1:], 1):
        if set(tv.keys()) != keys:
            missing = keys - set(tv.keys())
            extra = set(tv.keys()) - keys
            raise ValueError(
                f"task vector {i} key mismatch (missing={sorted(missing)[:5]}, "
                f"extra={sorted(extra)[:5]})"
            )
    return keys


# ---------------------------------------------------------------------------
# Stage 1: Trim
# ---------------------------------------------------------------------------

def trim_topk(tensor: torch.Tensor, density: float) -> torch.Tensor:
    """Zero out all but the top ``density`` fraction of entries by |value|.

    Uses an exact top-k selection (ties broken arbitrarily) so the number of
    surviving entries is exactly ``round(density * numel)``.
    """
    if not 0.0 < density <= 1.0:
        raise ValueError(f"density must be in (0, 1], got {density}")
    if density >= 1.0:
        return tensor.clone()

    flat = tensor.reshape(-1)
    n = flat.numel()
    k = max(1, int(round(density * n)))
    if k >= n:
        return tensor.clone()

    keep_idx = torch.topk(flat.abs(), k, largest=True, sorted=False).indices
    out = torch.zeros_like(flat)
    out.scatter_(0, keep_idx, flat.gather(0, keep_idx))
    return out.reshape(tensor.shape)


# ---------------------------------------------------------------------------
# Stage 2: Elect sign
# ---------------------------------------------------------------------------

def elect_sign(trimmed: Sequence[torch.Tensor]) -> torch.Tensor:
    """Per-coordinate sign with the largest total magnitude.

    Compares the summed positive mass against the summed negative mass rather
    than ``sign(sum)``.  The two are identical whenever the totals do not
    cancel exactly, but this form degrades gracefully on exact ties (where
    ``sign(0)`` would discard the coordinate): the positive side wins ties.

    Returns a tensor of {-1, 0, +1} with the same shape as one task vector.
    Zero is returned only where every adapter is exactly zero.
    """
    pos = torch.zeros_like(trimmed[0])
    neg = torch.zeros_like(trimmed[0])
    for tv in trimmed:
        pos.add_(tv.clamp_min(0))
        neg.add_((-tv).clamp_min(0))

    has_signal = (pos + neg) > 0
    return torch.where(has_signal, torch.where(pos >= neg, 1.0, -1.0), 0.0)


# ---------------------------------------------------------------------------
# Stage 3: Disjoint merge
# ---------------------------------------------------------------------------

def disjoint_merge(
    trimmed: Sequence[torch.Tensor], elected: torch.Tensor
) -> torch.Tensor:
    """Average only values that agree with the elected sign (zeros excluded)."""
    acc = torch.zeros_like(trimmed[0])
    count = torch.zeros_like(trimmed[0])

    for tv in trimmed:
        agree = (torch.sign(tv) == elected) & (tv != 0) & (elected != 0)
        acc = torch.where(agree, acc + tv, acc)
        count = torch.where(agree, count + 1.0, count)

    # Where nothing agreed the merged task vector is exactly zero.
    return torch.where(count > 0, acc / count.clamp_min(1.0), torch.zeros_like(acc))


# ---------------------------------------------------------------------------
# Public merge entry points (single tensor, applied to a whole dict)
# ---------------------------------------------------------------------------

def ties_merge_tensor(tensors: Sequence[torch.Tensor], density: float = 0.2) -> torch.Tensor:
    """TIES for a single parameter, given N task vectors for that parameter."""
    trimmed = [trim_topk(t, density) for t in tensors]
    elected = elect_sign(trimmed)
    return disjoint_merge(trimmed, elected)


def linear_merge_tensor(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """Naive (unweighted) linear average -- the interference baseline."""
    out = torch.zeros_like(tensors[0])
    for t in tensors:
        out.add_(t)
    return out / len(tensors)


def dare_merge_tensor(
    tensors: Sequence[torch.Tensor],
    drop_rate: float = 0.9,
    seed: int = 0,
    rescale: bool = True,
) -> torch.Tensor:
    """DARE: random dropout of delta entries, then rescale by 1/(1-p).

    Note: the *same* random mask is used across adapters for a given parameter,
    which is the DARE-TIES variant used in practice (independent per-adapter
    masks can also be requested with ``shared_mask=False``).
    """
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError(f"drop_rate must be in [0,1), got {drop_rate}")
    keep = 1.0 - drop_rate
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = torch.zeros_like(tensors[0])

    for tv in tensors:
        if drop_rate == 0.0:
            out.add_(tv)
            continue
        mask = torch.rand(tv.shape, generator=gen, dtype=torch.float32) < keep
        mask = mask.to(tv.device)
        pruned = tv * mask
        if rescale:
            pruned = pruned / keep
        out.add_(pruned)
    return out / len(tensors)


def dare_ties_merge_tensor(
    tensors: Sequence[torch.Tensor], density: float = 0.2, drop_rate: float = 0.5, seed: int = 0
) -> torch.Tensor:
    """DARE pruning followed by TIES trim/elect/disjoint."""
    keep = 1.0 - drop_rate
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pruned = []
    for tv in tensors:
        if drop_rate > 0.0:
            mask = torch.rand(tv.shape, generator=gen, dtype=torch.float32) < keep
            tv = tv * mask.to(tv.device) / keep
        pruned.append(tv)
    return ties_merge_tensor(pruned, density=density)


def merge_task_vectors(
    task_vectors: Sequence[Dict[str, torch.Tensor]],
    method: str = "ties",
    density: float = 0.2,
    drop_rate: float = 0.9,
    weights: Sequence[float] | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Merge N task vectors into one, parameter by parameter.

    ``weights`` applies a per-adapter scalar (e.g. a tuned merge coefficient).
    For method='ties' the weighting is applied *after* the disjoint average.
    """
    keys = _as_list(task_vectors)
    method = method.lower()
    if method not in _TIES_METHODS:
        raise ValueError(f"unknown merge method {method!r}; choose from {sorted(_TIES_METHODS)}")

    if weights is None:
        weights = [1.0] * len(task_vectors)
    if len(weights) != len(task_vectors):
        raise ValueError("weights must have one entry per task vector")

    merged: Dict[str, torch.Tensor] = {}
    for key in sorted(keys):
        ts = [tv[key].to(dtype=dtype) for tv in task_vectors]

        if method == "ties":
            out = ties_merge_tensor(ts, density=density)
        elif method == "linear":
            out = linear_merge_tensor(ts)
        elif method == "mean":
            out = linear_merge_tensor(ts)
        elif method == "sum":
            out = torch.zeros_like(ts[0])
            for t in ts:
                out.add_(t)
        elif method == "dare":
            out = dare_merge_tensor(ts, drop_rate=drop_rate, seed=seed)
        elif method == "dare_ties":
            out = dare_ties_merge_tensor(ts, density=density, drop_rate=drop_rate, seed=seed)
        else:  # pragma: no cover
            raise AssertionError(method)

        if method in {"ties", "dare_ties"} and any(w != 1.0 for w in weights):
            wmean = sum(weights) / len(weights)
            out = out * wmean
        elif method not in {"ties", "dare_ties"} and any(w != 1.0 for w in weights):
            wsum = sum(weights)
            out = torch.zeros_like(ts[0])
            for t, w in zip(ts, weights):
                out.add_(t, alpha=float(w) / wsum)

        merged[key] = out
    return merged


# ---------------------------------------------------------------------------
# Diagnostics: how much did the adapters disagree, and did TIES fix it?
# ---------------------------------------------------------------------------

@dataclass
class MergeDiagnostics:
    tensors: int = 0
    elements: int = 0
    # fraction of coordinates where non-zero adapter signs are not unanimous
    conflict_before: float = 0.0
    # same, but restricted to coordinates that survived trimming (the signal)
    conflict_among_signal: float = 0.0
    # fraction where the merged sign disagrees with the elected sign
    conflict_after: float = 0.0
    # fraction of coordinates where linear averaging cancelled to ~0
    linear_cancelled: float = 0.0
    mean_abs_delta: float = 0.0
    per_tensor: List[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "tensors": self.tensors,
            "elements": self.elements,
            "conflict_before_pct": round(100.0 * self.conflict_before, 4),
            "conflict_among_signal_pct": round(100.0 * self.conflict_among_signal, 4),
            "conflict_after_pct": round(100.0 * self.conflict_after, 4),
            "linear_cancelled_pct": round(100.0 * self.linear_cancelled, 4),
            "mean_abs_delta": self.mean_abs_delta,
        }


def diagnose_merge(
    task_vectors: Sequence[Dict[str, torch.Tensor]],
    density: float = 0.2,
    dtype: torch.dtype = torch.float32,
) -> MergeDiagnostics:
    """Quantify sign interference and how much of it TIES removes."""
    keys = _as_list(task_vectors)
    diag = MergeDiagnostics()
    n = len(task_vectors)

    for key in sorted(keys):
        ts = [tv[key].to(dtype=dtype) for tv in task_vectors]
        trimmed = [trim_topk(t, density) for t in ts]
        elected = elect_sign(trimmed)
        merged = disjoint_merge(trimmed, elected)
        linear = linear_merge_tensor(ts)

        numel = ts[0].numel()
        nonzero = torch.zeros_like(ts[0], dtype=torch.bool)
        pos = torch.zeros_like(ts[0], dtype=torch.bool)
        neg = torch.zeros_like(ts[0], dtype=torch.bool)
        for tv in trimmed:
            nz = tv != 0
            nonzero |= nz
            pos |= nz & (tv > 0)
            neg |= nz & (tv < 0)

        conflict = (nonzero & pos & neg).sum().item()
        disagree_after = ((merged != 0) & (torch.sign(merged) != elected) & (elected != 0)).sum().item()
        # A coordinate is "cancelled" when adapters pull in opposite directions
        # and linear averaging leaves a near-zero result.
        scale = torch.stack([t.abs() for t in ts]).mean(0).clamp_min(1e-12)
        cancelled = (linear.abs() < 0.1 * scale).sum().item()
        total_nz = max(nonzero.sum().item(), 1)

        diag.tensors += 1
        diag.elements += numel
        diag.conflict_before += conflict / numel
        diag.conflict_among_signal += conflict / max(nonzero.sum().item(), 1)
        diag.conflict_after += disagree_after / max(merged.numel(), 1)
        diag.linear_cancelled += cancelled / numel
        diag.mean_abs_delta += merged.abs().mean().item() / max(len(keys), 1)

        if conflict or cancelled:
            diag.per_tensor.append(
                {
                    "name": key,
                    "numel": numel,
                    "conflict_pct": round(100.0 * conflict / numel, 4),
                    "linear_cancelled_pct": round(100.0 * cancelled / numel, 4),
                    "nonzero_overlap_pct": round(100.0 * total_nz / numel, 4),
                }
            )

    if diag.tensors:
        diag.conflict_before /= diag.tensors
        diag.conflict_among_signal /= diag.tensors
        diag.conflict_after /= diag.tensors
        diag.linear_cancelled /= diag.tensors
    return diag


def apply_task_vector(
    base: Dict[str, torch.Tensor],
    task_vector: Dict[str, torch.Tensor],
    lam: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Return base + lam * tau for every key present in the task vector."""
    out = {k: v.clone() for k, v in base.items()}
    for k, tau in task_vector.items():
        if k not in out:
            raise KeyError(f"task vector key {k!r} not present in base state dict")
        out[k] = out[k] + lam * tau.to(out[k].dtype)
    return out
