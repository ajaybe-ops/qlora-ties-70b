"""
demo_ties.py -- Executable, CPU-only demonstration of TIES vs linear merging.

This is NOT a 70B run.  It is a controlled proxy that isolates the mechanism
TIES was designed for: N fine-tuning task vectors that share most of their
signal, carry dense low-magnitude noise, and disagree in sign on a *minority*
of coordinates.  It measures downstream task loss (not weight-space proxies),
so the comparison against naive averaging is meaningful.

Model:           y = x W^T,  x ~ N(0, I)
Base weights:    W0
Task i ideal:    W0 + signal_i            <- noise-free target function
Observed delta:  signal_i + dense noise   <- what QLoRA actually produces
Merge:           W = W0 + lambda * merge(deltas)

Score for task i, on held-out data:
    0.0 = base model
    1.0 = that task's ideal specialist
    <0  = worse than doing nothing

With N >= 3 adapters, a sign conflict has a majority: TIES keeps the majority
direction, while a linear average attenuates or cancels it.  With N == 2 no
majority exists, and TIES necessarily favours one task -- run
``--num-adapters 2`` to see that caveat for yourself.

Run:  python demo_ties.py --dim 512 --num-adapters 4
Outputs: reports/ties_demo.json, reports/ties_demo.md, reports/ties_demo.png
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import torch

from merge_lib import (
    dare_merge_tensor,
    dare_ties_merge_tensor,
    diagnose_merge,
    linear_merge_tensor,
    ties_merge_tensor,
)

torch.set_num_threads(max(1, os.cpu_count() or 1))


# ---------------------------------------------------------------------------
# Scenario construction
# ---------------------------------------------------------------------------

@dataclass
class Scenario:
    W0: torch.Tensor
    tasks: dict           # name -> ideal (noise-free) weight matrix
    deltas: dict          # name -> observed task vector (signal + noise)
    X: dict               # split -> inputs
    Y: dict               # (task, split) -> targets
    conflict_pct: float
    conflict_coords_pct: float


def build_scenario(
    dim: int = 512,
    num_adapters: int = 4,
    sparsity: float = 0.02,
    shared_frac: float = 0.75,
    dissent_frac: float = 0.30,
    noise_std: float = 0.0005,
    label_std: float = 0.05,
    delta_scale: float = 0.01,
    n_train: int = 4096,
    n_eval: int = 4096,
    seed: int = 0,
) -> Scenario:
    """Create a base model, N specialists, and held-out data.

    Each adapter's *signal* has:
      * a support shared by every adapter (``shared_frac``), same values --
        the transferable direction every domain agrees on;
      * a private support (the rest), unique per adapter;
      * a minority of shared coordinates where one adapter dissents (sign
        flipped) -- the interference that sign election must resolve.

    The observed task vector adds dense, small, random-sign noise on every
    coordinate, which is what a low-rank finetune leaves behind.  Task targets
    are generated from the noise-free signal, so noise is genuinely junk.
    """
    g = torch.Generator().manual_seed(seed)
    names = [f"T{i + 1}" for i in range(num_adapters)]
    W0 = 0.02 * torch.randn(dim, dim, generator=g)

    n_total = dim * dim
    n_support = max(num_adapters, int(sparsity * n_total))
    n_shared = max(1, int(shared_frac * n_support))
    n_private = max(1, (n_support - n_shared) // num_adapters)

    perm = torch.randperm(n_total, generator=g)
    shared_idx = perm[:n_shared]
    shared_vals = delta_scale * (1.0 + 0.25 * torch.randn(n_shared, generator=g)).abs()

    signals = {n: torch.zeros(n_total) for n in names}
    for n in names:
        signals[n][shared_idx] = shared_vals

    # one dissenting adapter on a minority of shared coordinates
    n_dissent = int(dissent_frac * n_shared)
    if n_dissent and num_adapters > 1:
        dissent_coords = shared_idx[torch.randperm(n_shared, generator=g)[:n_dissent]]
        dissenters = torch.randint(0, num_adapters, (n_dissent,), generator=g)
        for c, who in zip(dissent_coords.tolist(), dissenters.tolist()):
            signals[names[who]][c] *= -1.0

    cursor = n_shared
    for n in names:
        idx = perm[cursor:cursor + n_private]
        cursor += n_private
        signals[n][idx] = delta_scale * (1.0 + 0.25 * torch.randn(idx.numel(), generator=g)).abs()

    deltas = {}
    tasks = {}
    for n in names:
        sig = signals[n].reshape(dim, dim)
        tasks[n] = W0 + sig
        deltas[n] = sig + noise_std * torch.randn(dim, dim, generator=g)

    X = {
        "train": torch.randn(n_train, dim, generator=g),
        "val": torch.randn(n_eval, dim, generator=g),
        "eval": torch.randn(n_eval, dim, generator=g),
    }
    Y = {}
    for n in names:
        for split, x in X.items():
            clean = x @ tasks[n].T
            Y[(n, split)] = clean + label_std * torch.randn(clean.shape, generator=g)

    # interference statistics over significant (signal) coordinates
    sig_all = torch.stack([signals[n].abs() for n in names])
    strong = sig_all.max(0).values > 20 * noise_std
    signs = torch.stack([torch.sign(signals[n]) for n in names])
    mixed = strong & (signs.max(0).values > 0) & (signs.min(0).values < 0)
    conflict_pct = 100.0 * mixed.sum().item() / max(strong.sum().item(), 1)

    return Scenario(
        W0=W0,
        tasks={k: v for k, v in tasks.items()},
        deltas={k: v for k, v in deltas.items()},
        X=X,
        Y=Y,
        conflict_pct=conflict_pct,
        conflict_coords_pct=100.0 * n_dissent / max(n_shared, 1),
    )


def mse(W: torch.Tensor, X: torch.Tensor, Y: torch.Tensor) -> float:
    pred = X @ W.T
    return torch.mean((pred - Y) ** 2).item()


def normalised(scenario: Scenario, W: torch.Tensor, task: str, split: str = "eval") -> float:
    """Normalised improvement: 0 = base model, 1 = ideal specialist, higher better."""
    X, Y = scenario.X[split], scenario.Y[(task, split)]
    base = mse(scenario.W0, X, Y)
    spec = mse(scenario.tasks[task], X, Y)
    got = mse(W, X, Y)
    denom = base - spec
    if abs(denom) < 1e-12:
        return float("nan")
    return (base - got) / denom


def signal_mass(tv_merged: torch.Tensor, tvs: list, density: float) -> float:
    """Mean fraction of each adapter's strongest entries that survive merging.

    This is the behaviour-retention view: a merge that halves every update
    (the linear mean) scores ~1/N here even though it may look fine under a
    shrinkage-friendly weight MSE.  TIES keeps agreeing entries at full
    strength, so it should approach 1.0.
    """
    vals = []
    for tv in tvs:
        k = max(1, int(round(density * tv.numel())))
        idx = torch.topk(tv.abs().flatten(), k).indices
        denom = tv.flatten()[idx].abs().sum().item()
        if denom == 0:
            continue
        vals.append(tv_merged.flatten()[idx].abs().sum().item() / denom)
    return sum(vals) / len(vals) if vals else float("nan")


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

def run(args) -> dict:
    sc = build_scenario(
        dim=args.dim,
        num_adapters=args.num_adapters,
        sparsity=args.sparsity,
        shared_frac=args.shared_frac,
        dissent_frac=args.dissent_frac,
        noise_std=args.noise_std,
        label_std=args.label_std,
        delta_scale=args.delta_scale,
        seed=args.seed,
    )
    names = list(sc.deltas)
    tvs = [sc.deltas[n] for n in names]

    diag = diagnose_merge([{"w": t} for t in tvs], density=args.density)

    rows = []

    def record(label, weights, tv=None, note=""):
        scores = {n: normalised(sc, weights, n) for n in names}
        rows.append(
            {
                "method": label,
                "scores": scores,
                "mean": sum(scores.values()) / len(scores),
                "worst": min(scores.values()),
                "signal_mass": signal_mass(tv, tvs, args.density) if tv is not None else None,
                "note": note,
            }
        )

    record("base", sc.W0, note="no fine-tuning")

    merge_fns = {
        "linear": lambda: linear_merge_tensor(tvs),
        "TIES": lambda: ties_merge_tensor(tvs, density=args.density),
        "DARE": lambda: dare_merge_tensor(tvs, drop_rate=args.drop_rate),
        "DARE-TIES": lambda: dare_ties_merge_tensor(
            tvs, density=args.density, drop_rate=args.drop_rate
        ),
        "task arithmetic (sum)": lambda: sum(tvs),
    }
    lam_grid = [0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

    lam_sweep = {}
    for name, fn in merge_fns.items():
        tv = fn()
        record(f"{name} (lambda=1.0)", sc.W0 + tv, tv=tv)

        best_lam, best_score = None, float("-inf")
        for l in lam_grid:
            W = sc.W0 + l * tv
            # model selection on the validation split, never on eval
            s = min(normalised(sc, W, n, "val") for n in names)
            lam_sweep[f"{name}@{l}"] = {
                n: normalised(sc, W, n, "val") for n in names
            }
            if s > best_score:
                best_lam, best_score = l, s
        lam_sweep[f"best_{name}"] = {"lambda": best_lam, "worst_task_val": best_score}
        record(f"{name} (best lambda={best_lam})", sc.W0 + best_lam * tv, tv=best_lam * tv)

    result = {
        "config": vars(args),
        "scenario": {
            "dim": args.dim,
            "num_adapters": len(names),
            "parameters_per_adapter": args.dim * args.dim,
            "support_fraction": args.sparsity,
            "shared_fraction": args.shared_frac,
            "dissent_coords_pct": round(sc.conflict_coords_pct, 3),
            "sign_conflict_pct": round(sc.conflict_pct, 3),
            "tasks": names,
        },
        "diagnostics": diag.as_dict(),
        "rows": rows,
        "lambda_sweep": lam_sweep,
    }

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "ties_demo.json"), "w") as f:
        json.dump(result, f, indent=2)

    write_markdown(result, args.out)
    try:
        plot(result, args.out)
    except Exception as e:  # matplotlib optional
        print(f"[warn] plot skipped: {e}")
    return result


def write_markdown(result: dict, out: str) -> None:
    rows = result["rows"]
    names = result["scenario"]["tasks"]
    lines = []
    lines.append("# TIES sign-conflict demonstration (CPU proxy)\n")
    lines.append(
        "> Synthetic linear-regression proxy. **Not** a 70B language-model run.\n"
        "> Score = normalised held-out improvement: **0 = base model, 1 = ideal"
        " specialist, higher is better; negative = worse than no fine-tuning**.\n"
    )
    lines.append("## Scenario\n")
    sc = result["scenario"]
    lines.append(f"- Adapters merged: **{sc['num_adapters']}**")
    lines.append(f"- Parameters per adapter: **{sc['parameters_per_adapter']:,}**")
    lines.append(f"- Signal support per adapter: **{sc['support_fraction']*100:.1f}%**")
    lines.append(f"- Shared across all adapters: **{sc['shared_fraction']*100:.0f}% of support**")
    lines.append(f"- Dissent coordinates: **{sc['dissent_coords_pct']:.1f}% of shared coordinates**")
    lines.append(f"- Significant sign conflict: **{sc['sign_conflict_pct']:.2f}%**")
    lines.append(f"- TIES density k: **{result['config']['density']}**\n")
    lines.append("## Results\n")
    header = "| Method | " + " | ".join(names) + " | Mean | Worst | Sig. mass |"
    lines.append(header)
    lines.append("|---|" + "---:|" * (len(names) + 3))
    for r in rows:
        cells = " | ".join(f"{r['scores'][n]:.3f}" for n in names)
        mass = "n/a" if r["signal_mass"] is None else f"{r['signal_mass']:.2f}"
        lines.append(f"| {r['method']} | {cells} | {r['mean']:.3f} | {r['worst']:.3f} | {mass} |")
    lines.append("")

    def find(prefix):
        return next((r for r in rows if r["method"].startswith(prefix)), None)

    for tag, lintag, tiestag in (
        ("lambda=1", "linear (lambda=1.0)", "TIES (lambda=1.0)"),
        ("best lambda", "linear (best", "TIES (best"),
    ):
        lr, tr = find(lintag), find(tiestag)
        if lr and tr:
            lines.append(
                f"**{tag}:** mean {lr['mean']:.3f} -> {tr['mean']:.3f} "
                f"({tr['mean'] - lr['mean']:+.3f}), worst {lr['worst']:.3f} -> "
                f"{tr['worst']:.3f} ({tr['worst'] - lr['worst']:+.3f}) for TIES vs linear.\n"
            )

    lines.append("## Diagnostics\n")
    d = result["diagnostics"]
    lines.append(f"- Conflict before merge: **{d['conflict_before_pct']:.2f}%** of all coordinates")
    lines.append(f"- Conflict among surviving (trimmed) signal: **{d['conflict_among_signal_pct']:.2f}%**")
    lines.append(f"- Conflict remaining after TIES: **{d['conflict_after_pct']:.4f}%**")
    lines.append(
        f"- Coordinates a linear average cancels (<10% of mean |tau|): "
        f"**{d['linear_cancelled_pct']:.2f}%**"
    )
    with open(os.path.join(out, "ties_demo.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def plot(result: dict, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["rows"]
    main = [r for r in rows if r["method"] in ("linear (lambda=1.0)", "TIES (lambda=1.0)")]
    if not main:
        main = rows
    labels = [r["method"] for r in main]
    means = [r["mean"] for r in main]
    worst = [r["worst"] for r in main]

    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(labels))
    ax.bar([i - 0.2 for i in x], means, width=0.4, label="mean over tasks", color="#4C78A8")
    ax.bar([i + 0.2 for i in x], worst, width=0.4, label="worst task", color="#F58518")
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--", label="base model")
    ax.axhline(1.0, color="gray", linewidth=0.8, linestyle=":", label="ideal specialist")
    ax.set_ylabel("normalised improvement (higher better)")
    ax.set_title(f"TIES vs linear averaging, {result['scenario']['num_adapters']} adapters")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ties_demo.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--num-adapters", type=int, default=4)
    p.add_argument("--sparsity", type=float, default=0.02)
    p.add_argument("--shared-frac", type=float, default=0.75)
    p.add_argument("--dissent-frac", type=float, default=0.30)
    p.add_argument("--noise-std", type=float, default=0.0005)
    p.add_argument("--label-std", type=float, default=0.05)
    p.add_argument("--delta-scale", type=float, default=0.01)
    p.add_argument("--density", type=float, default=0.02)
    p.add_argument("--drop-rate", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="reports")
    args = p.parse_args()

    result = run(args)

    names = result["scenario"]["tasks"]
    print(f"\nScenario: {result['scenario']['num_adapters']} adapters, "
          f"{result['scenario']['parameters_per_adapter']:,} params each, "
          f"{result['scenario']['sign_conflict_pct']:.2f}% significant sign conflict\n")
    print(f"{'method':34s} " + " ".join(f"{n:>6s}" for n in names) + f" {'mean':>7s} {'worst':>7s} {'mass':>6s}")
    for r in result["rows"]:
        cells = " ".join(f"{r['scores'][n]:6.3f}" for n in names)
        mass = "  —   " if r["signal_mass"] is None else f"{r['signal_mass']:6.2f}"
        print(f"{r['method']:34s} {cells} {r['mean']:7.3f} {r['worst']:7.3f} {mass}")
    print(f"\nwrote {args.out}/ties_demo.{{json,md,png}}")


if __name__ == "__main__":
    main()
