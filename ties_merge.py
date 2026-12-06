#!/usr/bin/env python3
"""
ties_merge.py -- Merge QLoRA adapters into a base model with TIES / DARE / linear.

Designed for 70B models on a single workstation:

  * the base checkpoint is streamed tensor-by-tensor, never fully materialised;
  * LoRA deltas are formed per tensor (optionally in output-row chunks), so the
    peak allocation is one tensor's worth, not the ~260 GB a full fp32 delta
    for every adapted layer would need;
  * elect-sign and disjoint-merge are elementwise; trimming is global per
    tensor by default.  Use ``--chunk-elements`` on low-RAM hosts to trade a
    little trim precision for a hard memory ceiling.

Two adapter modes are supported:
  - LoRA factors  (lora_A / lora_B in adapter_model.safetensors)
  - modules_to_save full tensors (delta = saved_weight - base_weight)

Example
-------
  python ties_merge.py \
      --base  /models/Llama-3.1-70B-bf16 \
      --adapter medical=/runs/medical \
      --adapter legal=/runs/legal \
      --output /models/llama70b-medical-legal-ties \
      --method ties --density 0.2 --lam 1.0 --dtype bf16

  # single adapter (Phase 3 of the brief): density=1.0 is an exact merge
  python ties_merge.py --base ... --adapter medical=/runs/medical --output ... \
      --method ties --density 1.0
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from merge_lib import (
    dare_merge_tensor,
    dare_ties_merge_tensor,
    linear_merge_tensor,
    ties_merge_tensor,
)

WEIGHT_EXT = (".safetensors", ".bin")
LORA_RE = re.compile(r"^(?P<module>.+)\.lora_(?P<ab>[AB])(?:\.(?:default|weight|linear))?\.weight$")
SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


# ---------------------------------------------------------------------------
# Adapter loading
# ---------------------------------------------------------------------------

@dataclass
class LoraFactor:
    A: torch.Tensor          # [r, in]
    B: torch.Tensor          # [out, r]
    scale: float
    adapter: str


@dataclass
class FullWeight:
    weight: torch.Tensor     # saved full tensor (modules_to_save)
    adapter: str


@dataclass
class Adapter:
    name: str
    path: str
    scaling: float
    rank: Optional[int]
    lora: Dict[str, LoraFactor] = field(default_factory=dict)
    full: Dict[str, torch.Tensor] = field(default_factory=dict)
    bias: Dict[str, torch.Tensor] = field(default_factory=dict)
    unmatched: List[str] = field(default_factory=list)


def _load_state_dict(directory: Path) -> Dict[str, torch.Tensor]:
    """Load an adapter state dict from safetensors (sharded or single) or .bin."""
    st_files = sorted(directory.glob("*.safetensors"))
    if st_files:
        state: Dict[str, torch.Tensor] = {}
        index = directory / "adapter_model.safetensors.index.json"
        if index.exists():
            for f in st_files:
                with safe_open(str(f), framework="pt", device="cpu") as fh:
                    for k in fh.keys():
                        state[k] = fh.get_tensor(k)
        else:
            for f in st_files:
                with safe_open(str(f), framework="pt", device="cpu") as fh:
                    for k in fh.keys():
                        state[k] = fh.get_tensor(k)
        return state

    bins = sorted(directory.glob("*.bin"))
    if bins:
        state = {}
        for f in bins:
            obj = torch.load(str(f), map_location="cpu", weights_only=True)
            state.update(obj)
        return state
    raise FileNotFoundError(f"no adapter weights (*.safetensors or *.bin) in {directory}")


def _module_to_base_key(module_path: str) -> str:
    """'base_model.model.model.layers.0.self_attn.q_proj' -> 'model.layers...weight'."""
    p = module_path
    changed = True
    while changed:
        changed = False
        for pref in ("base_model.model.", "base_model."):
            if p.startswith(pref):
                p = p[len(pref):]
                changed = True
    p = p.replace(".modules_to_save.default", "").replace(".modules_to_save", "")
    if not p.endswith(".weight"):
        p += ".weight"
    return p


def load_adapter(name: str, path: str, scale_override: Optional[float] = None) -> Adapter:
    d = Path(path)
    cfg_path = d / "adapter_config.json"
    cfg = {}
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())

    r = cfg.get("r") or cfg.get("lora_r")
    alpha = cfg.get("lora_alpha", r)
    if r is None:
        raise ValueError(f"{path}: adapter_config.json has no rank 'r'")

    if cfg.get("use_rslora"):
        auto = float(alpha) / math.sqrt(float(r))
    else:
        auto = float(alpha) / float(r)
    scaling = float(scale_override) if scale_override is not None else auto

    state = _load_state_dict(d)
    ad = Adapter(name=name, path=str(d), scaling=scaling, rank=int(r))

    grouped: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, tensor in state.items():
        m = LORA_RE.match(key)
        if m:
            module = m.group("module")
            ab = m.group("ab")
            grouped.setdefault(module, {})[ab] = tensor
            continue
        if key.endswith(".weight"):
            base_key = _module_to_base_key(key)
            if "modules_to_save" in key:
                ad.full[base_key] = tensor
                continue
        if key.endswith(".bias"):
            base_key = _module_to_base_key(key[:-5] + ".weight").replace(".weight", ".bias")
            ad.bias[base_key] = tensor

    for module, parts in grouped.items():
        if "A" not in parts or "B" not in parts:
            raise ValueError(f"{path}: incomplete LoRA pair for {module}")
        A, B = parts["A"], parts["B"]
        if A.dim() == 3:  # some kernels store [1, r, in]
            A = A[0]
        if B.dim() == 3:
            B = B[0]
        ad.lora[_module_to_base_key(module)] = LoraFactor(
            A=A.contiguous().float(), B=B.contiguous().float(), scale=scaling, adapter=name
        )
    return ad


# ---------------------------------------------------------------------------
# Base checkpoint access
# ---------------------------------------------------------------------------

@dataclass
class BaseIndex:
    root: Path
    shards: List[Path]
    weight_map: Dict[str, str]
    total_bytes: int


def resolve_base(base: str, revision: Optional[str], trust_remote_code: bool) -> BaseIndex:
    p = Path(base)
    if p.is_dir():
        root = p
    else:
        from huggingface_hub import snapshot_download  # imported lazily

        print(f"[base] resolving {base} from the Hub (this can download ~140 GB) ...")
        root = Path(
            snapshot_download(
                repo_id=base,
                revision=revision,
                allow_patterns=[
                    "*.safetensors", "*.safetensors.index.json", "*.json",
                    "*.model", "*.txt", "tokenizer*", "*.jinja",
                ],
            )
        )

    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text())
        weight_map = idx["weight_map"]
        shards = sorted({root / s for s in set(weight_map.values())})
        total = sum(f.stat().st_size for f in shards)
        return BaseIndex(root=root, shards=shards, weight_map=weight_map, total_bytes=total)

    singles = sorted(root.glob("*.safetensors"))
    if len(singles) == 1:
        with safe_open(str(singles[0]), framework="pt", device="cpu") as fh:
            keys = list(fh.keys())
        weight_map = {k: singles[0].name for k in keys}
        return BaseIndex(root=root, shards=singles, weight_map=weight_map,
                         total_bytes=singles[0].stat().st_size)

    if len(singles) > 1:
        # sharded checkpoint without an index: build the map by scanning headers
        weight_map = {}
        for f in singles:
            with safe_open(str(f), framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    weight_map[k] = f.name
        return BaseIndex(root=root, shards=singles, weight_map=weight_map,
                         total_bytes=sum(f.stat().st_size for f in singles))

    bins = sorted(root.glob("*.bin"))
    if bins:
        raise SystemExit(
            f"{root} contains .bin weights. Convert to safetensors first:\n"
            f"  python -c \"from transformers import AutoModel; "
            f"AutoModel.from_pretrained('{root}', torch_dtype='bfloat16', "
            f"low_cpu_mem_usage=True).save_pretrained('{root}-bf16', safe_serialization=True)\""
        )
    raise SystemExit(f"no safetensors checkpoint found in {root}")


# ---------------------------------------------------------------------------
# Chunked merge
# ---------------------------------------------------------------------------

def _merge_chunk(deltas: List[torch.Tensor], args) -> torch.Tensor:
    if len(deltas) == 1:
        # A single adapter is just a task vector: TIES trims, the others pass through.
        if args.method == "ties":
            return ties_merge_tensor(deltas, density=args.density)
        if args.method == "dare":
            return dare_merge_tensor(deltas, drop_rate=args.drop_rate, seed=args.seed)
        if args.method == "dare_ties":
            return dare_ties_merge_tensor(deltas, density=args.density,
                                          drop_rate=args.drop_rate, seed=args.seed)
        return deltas[0]

    if args.method == "ties":
        return ties_merge_tensor(deltas, density=args.density)
    if args.method == "linear":
        return linear_merge_tensor(deltas)
    if args.method == "sum":
        out = torch.zeros_like(deltas[0])
        for d in deltas:
            out.add_(d)
        return out
    if args.method == "dare":
        return dare_merge_tensor(deltas, drop_rate=args.drop_rate, seed=args.seed)
    if args.method == "dare_ties":
        return dare_ties_merge_tensor(deltas, density=args.density,
                                      drop_rate=args.drop_rate, seed=args.seed)
    raise ValueError(f"unknown method {args.method}")


def merge_tensor(base_w: torch.Tensor, adapters: List[Adapter], args,
                 key: str) -> torch.Tensor:
    """Return base + lam * merge(deltas) for one parameter, chunked over rows."""
    out_dtype = base_w.dtype

    if base_w.dim() == 1:
        Wc = base_w.float()
        deltas: List[torch.Tensor] = []
        for ad in adapters:
            if key in ad.bias:
                deltas.append(ad.bias[key].float() - Wc)
            elif key in ad.full:
                deltas.append(ad.full[key].float() - Wc)
            elif key in ad.lora:
                f = ad.lora[key]
                deltas.append(f.scale * (f.B @ f.A).reshape(-1))
            else:
                raise KeyError(f"adapter {ad.name} has no tensor for {key}")
        return (Wc + args.lam * _merge_chunk(deltas, args)).to(out_dtype)

    out = torch.empty_like(base_w)
    row_elems = max(1, base_w[0].numel())
    if args.chunk_elements and args.chunk_elements > 0:
        chunk_rows = max(1, int(args.chunk_elements // row_elems))
    else:
        chunk_rows = base_w.shape[0]
    n_rows = base_w.shape[0]

    for start in range(0, n_rows, chunk_rows):
        stop = min(n_rows, start + chunk_rows)
        sl = slice(start, stop)
        Wc = base_w[sl].float()

        deltas: List[torch.Tensor] = []
        for ad in adapters:
            if key in ad.lora:
                f = ad.lora[key]
                Bc = f.B[sl] if base_w.dim() > 1 else f.B
                deltas.append(f.scale * (Bc @ f.A))
            elif key in ad.full:
                saved = ad.full[key][sl] if base_w.dim() > 1 else ad.full[key]
                deltas.append(saved.float() - Wc)
            elif key in ad.bias:
                saved = ad.bias[key][sl] if base_w.dim() > 1 else ad.bias[key]
                deltas.append(saved.float() - Wc)
            else:
                raise KeyError(
                    f"adapter {ad.name} has no tensor for {key}; "
                    f"its LoRA target modules do not match the base checkpoint"
                )

        tau = _merge_chunk(deltas, args)
        merged = Wc + args.lam * tau
        out[sl] = merged.to(out_dtype)

    return out


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------

class ShardWriter:
    def __init__(self, out_dir: Path, max_bytes: int):
        self.out_dir = out_dir
        self.max_bytes = max_bytes
        self.buffer: Dict[str, torch.Tensor] = {}
        self.size = 0
        self.index = 0
        self.weight_map: Dict[str, str] = {}
        self.shards: List[str] = []

    def _flush(self):
        if not self.buffer:
            return
        name = f"model-{self.index:05d}.safetensors"
        self.index += 1
        save_file({k: v.contiguous() for k, v in self.buffer.items()},
                  str(self.out_dir / name), metadata={"format": "pt"})
        for k in self.buffer:
            self.weight_map[k] = name
        self.shards.append(name)
        print(f"[write] {name} ({self.size / 1e9:.2f} GB, {len(self.buffer)} tensors)")
        self.buffer = {}
        self.size = 0

    def add(self, key: str, tensor: torch.Tensor):
        self.buffer[key] = tensor
        self.size += tensor.numel() * tensor.element_size()
        if self.size >= self.max_bytes:
            self._flush()

    def finish(self):
        self._flush()
        idx = {
            "metadata": {"total_size": sum((self.out_dir / s).stat().st_size for s in self.shards)},
            "weight_map": self.weight_map,
        }
        (self.out_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))


def copy_non_weight_files(src: Path, dst: Path):
    skip_suffixes = WEIGHT_EXT
    for f in src.iterdir():
        if not f.is_file():
            continue
        if f.name.endswith(skip_suffixes) or f.name.endswith(".index.json"):
            continue
        shutil.copy2(f, dst / f.name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="local bf16 safetensors checkpoint or HF repo id")
    ap.add_argument("--adapter", action="append", required=True, metavar="NAME=PATH",
                    help="repeatable, e.g. medical=/runs/medical")
    ap.add_argument("--output", required=True)
    ap.add_argument("--method", default="ties",
                    choices=["ties", "linear", "sum", "dare", "dare_ties"])
    ap.add_argument("--density", type=float, default=0.2, help="TIES keep-rate k (0-1]")
    ap.add_argument("--drop-rate", type=float, default=0.9, help="DARE drop probability")
    ap.add_argument("--lam", type=float, default=1.0, help="merge coefficient lambda")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--lora-scale", type=float, default=None,
                    help="override alpha/r scaling for every adapter")
    ap.add_argument("--chunk-elements", type=int, default=0,
                    help="0 = exact global trim per tensor (needs ~10x largest "
                         "tensor RAM); >0 = stream in chunks on small hosts")
    ap.add_argument("--max-shard-size", default="5GB")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--report", default=None, help="write JSON merge report here")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.output)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"{out_dir} exists and is not empty (use --overwrite)")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- adapters
    adapters: List[Adapter] = []
    for spec in args.adapter:
        if "=" not in spec:
            raise SystemExit(f"--adapter must be NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        ad = load_adapter(name, path, args.lora_scale)
        print(f"[adapter] {name}: rank={ad.rank} scale={ad.scaling:.5f} "
              f"lora_tensors={len(ad.lora)} full={len(ad.full)}")
        adapters.append(ad)
    if args.method in ("ties", "dare_ties") and not 0 < args.density <= 1:
        raise SystemExit("--density must be in (0, 1]")

    # ---- base
    base = resolve_base(args.base, args.revision, args.trust_remote_code)
    print(f"[base] {len(base.shards)} shard(s), {base.total_bytes / 1e9:.1f} GB")
    free = shutil.disk_usage(out_dir).free
    if free < base.total_bytes * 1.05:
        print(f"[warn] only {free / 1e9:.1f} GB free; merged checkpoint needs "
              f"~{base.total_bytes / 1e9:.1f} GB", file=sys.stderr)

    copy_non_weight_files(base.root, out_dir)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype_name = args.dtype
    args.dtype = dtype_map[args.dtype] if isinstance(args.dtype, str) else args.dtype

    max_bytes = _parse_size(args.max_shard_size)
    writer = ShardWriter(out_dir, max_bytes)

    base_keys = set(base.weight_map)
    adapted_keys = set()
    for ad in adapters:
        adapted_keys |= set(ad.lora) | set(ad.full) | set(ad.bias)

    unmatched = adapted_keys - base_keys
    # A tied-embedding model may have no separate lm_head tensor; the adapter's
    # modules_to_save copy of lm_head is then redundant.
    benign = {
        k for k in unmatched
        if k == "lm_head.weight" and "model.embed_tokens.weight" in base_keys
    }
    hard = sorted(unmatched - benign)
    if hard:
        raise SystemExit(
            f"{len(hard)} adapter tensors have no matching base tensor, e.g. {hard[:3]}. "
            "Check that the adapter was trained on this exact base model."
        )
    if benign:
        print(f"[warn] ignoring tied {sorted(benign)} (embeddings are shared)")
        for ad in adapters:
            for k in benign:
                ad.lora.pop(k, None)
                ad.full.pop(k, None)
                ad.bias.pop(k, None)
        adapted_keys -= benign

    print(f"[merge] method={args.method} density={args.density} lam={args.lam} "
          f"adapters={len(adapters)} adapted_tensors={len(adapted_keys)}")

    merged_count = 0
    for shard in base.shards:
        with safe_open(str(shard), framework="pt", device="cpu") as fh:
            for key in fh.keys():
                w = fh.get_tensor(key)
                if key in adapted_keys:
                    w = merge_tensor(w, adapters, args, key)
                    merged_count += 1
                w = w.to(args.dtype)
                writer.add(key, w)
                del w
        gc.collect()

    writer.finish()

    elapsed = time.time() - t0
    report = {
        "base": str(base.root),
        "output": str(out_dir),
        "method": args.method,
        "density": args.density,
        "drop_rate": args.drop_rate,
        "lam": args.lam,
        "dtype": dtype_name,
        "chunk_elements": args.chunk_elements,
        "adapters": [
            {"name": a.name, "path": a.path, "rank": a.rank, "scaling": a.scaling,
             "lora_tensors": len(a.lora), "full_tensors": len(a.full)}
            for a in adapters
        ],
        "adapted_tensors_merged": merged_count,
        "total_tensors": len(base.weight_map),
        "base_bytes": base.total_bytes,
        "output_bytes": sum((out_dir / s).stat().st_size for s in writer.shards),
        "shards": writer.shards,
        "elapsed_sec": round(elapsed, 1),
    }
    rp = Path(args.report) if args.report else out_dir / "merge_report.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2))

    print(f"\n[done] merged {merged_count}/{len(base.weight_map)} tensors in "
          f"{elapsed / 60:.1f} min -> {out_dir}")
    print(f"[done] report -> {rp}")


def _parse_size(s: str) -> int:
    s = s.strip().upper()
    for suf, mul in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if s.endswith(suf):
            return int(float(s[:-2]) * mul)
    return int(s)


if __name__ == "__main__":
    main()
