#!/usr/bin/env python3
"""
eval_compare.py -- Perplexity + multiple-choice accuracy for base / LoRA / merged.

Runs on CPU (tiny models) or GPU (70B, sharded).  Produces the comparison table
the brief asks for:

    model        perplexity   MMLU-subset   HellaSwag-subset
    base             ...
    + LoRA           ...
    TIES-merged      ...

Examples
--------
  python eval_compare.py \
      --run base=/models/llama70b-bf16 \
      --run lora=/models/llama70b-bf16::adapter=/runs/medical \
      --run ties=/models/llama70b-medical-ties \
      --dataset data/heldout.jsonl --mc-data data/mmlu_subset.jsonl \
      --max-seq-len 2048 --output reports/compare

Data formats
------------
--dataset : JSONL, each line {"text": "..."} or {"messages": [...]}
--mc-data : JSONL, each line {"question": "...", "choices": ["A","B",...],
                              "answer": 0}       # answer is an index

For a turn-key HellaSwag/MMLU number, pipe the same checkpoints through
`lm_eval --model hf --model_args pretrained=...` (see README); this script is
for the fast, dependency-light comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch


def parse_runs(specs):
    runs = []
    for s in specs:
        if "=" not in s:
            raise SystemExit(f"--run must be LABEL=PATH[::adapter=PATH], got {s!r}")
        label, rest = s.split("=", 1)
        parts = rest.split("::")
        path = parts[0]
        adapter = None
        for p in parts[1:]:
            if p.startswith("adapter="):
                adapter = p[len("adapter="):]
        runs.append((label, path, adapter))
    return runs


def load_model(path, adapter, dtype, device, trust_remote_code):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw = dict(trust_remote_code=trust_remote_code, low_cpu_mem_usage=True)
    if device == "auto":
        kw["device_map"] = "auto"
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **kw)
    if device != "auto":
        model = model.to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


@torch.no_grad()
def perplexity(model, tok, texts, max_len, device, batch_size=1):
    """Token-level perplexity over packed, non-overlapping blocks."""
    eos = tok.eos_token_id
    ids = []
    for t in texts:
        ids.extend(tok(t, add_special_tokens=False)["input_ids"])
        ids.append(eos)
    if not ids:
        return float("nan"), 0

    blocks = [ids[i:i + max_len] for i in range(0, len(ids), max_len)]
    blocks = [b for b in blocks if len(b) > 1]
    total_nll, total_tok = 0.0, 0
    for i in range(0, len(blocks), batch_size):
        batch = blocks[i:i + batch_size]
        width = max(len(b) for b in batch)
        input_ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros_like(input_ids)
        for j, b in enumerate(batch):
            input_ids[j, :len(b)] = torch.tensor(b)
            attn[j, :len(b)] = 1
        input_ids = input_ids.to(device)
        attn = attn.to(device)
        labels = input_ids.clone()
        labels[attn == 0] = -100
        out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
        n_tok = int(attn[:, 1:].sum().item())
        total_nll += float(out.loss.item()) * n_tok
        total_tok += n_tok
    ppl = math.exp(total_nll / max(total_tok, 1))
    return ppl, total_tok


@torch.no_grad()
def mc_accuracy(model, tok, items, device, max_len):
    """Length-normalised log-likelihood scoring of each choice."""
    correct = 0
    scores_all = []
    for item in items:
        prompt = item.get("prompt") or item.get("question") or ""
        if item.get("context"):
            prompt = item["context"] + "\n" + prompt
        choices = item["choices"]
        if isinstance(choices[0], dict):
            choices = [c.get("text", "") for c in choices]
        answer = item.get("answer", item.get("label"))

        prompt_ids = tok(prompt + "\n", add_special_tokens=False)["input_ids"]
        scores = []
        for choice in choices:
            c_ids = tok(choice, add_special_tokens=False)["input_ids"]
            ids = (prompt_ids + c_ids)[-max_len:]
            if len(ids) <= 1:
                scores.append(float("-inf"))
                continue
            input_ids = torch.tensor([ids], device=device)
            logits = model(input_ids=input_ids).logits[0].float()
            logprobs = torch.log_softmax(logits[:-1], dim=-1)
            tgt = torch.tensor(ids[1:], device=device)
            lp = logprobs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            n_choice = max(1, len(ids) - len(prompt_ids))
            scores.append(float(lp[-n_choice:].mean().item()))
        scores_all.append(scores)
        if answer is not None and int(max(range(len(scores)), key=lambda i: scores[i])) == int(answer):
            correct += 1
    acc = correct / len(items) if items else float("nan")
    return acc, scores_all


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=PATH[::adapter=PATH]")
    ap.add_argument("--dataset", help="held-out JSONL for perplexity")
    ap.add_argument("--mc-data", help="multiple-choice JSONL")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default=None, help="cpu | cuda | auto (default: auto if CUDA)")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--output", default="reports/compare")
    args = ap.parse_args()

    device = args.device or ("auto" if torch.cuda.is_available() else "cpu")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    texts, mc_items = [], []
    if args.dataset:
        with open(args.dataset, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                if "text" in ex:
                    texts.append(ex["text"])
                elif "messages" in ex:
                    texts.append(" ".join(m.get("content", "") for m in ex["messages"]))
        if args.limit:
            texts = texts[:args.limit]

    if args.mc_data:
        with open(args.mc_data, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    mc_items.append(json.loads(line))
        if args.limit:
            mc_items = mc_items[:args.limit]

    if not texts and not mc_items:
        raise SystemExit("provide --dataset and/or --mc-data")

    print(f"[eval] device={device} dtype={args.dtype} "
          f"texts={len(texts)} mc_items={len(mc_items)}")
    results = []
    for label, path, adapter in parse_runs(args.run):
        t0 = time.time()
        model, tok = load_model(path, adapter, dtype, device, args.trust_remote_code)
        row = {"label": label, "path": path, "adapter": adapter}
        if texts:
            ppl, ntok = perplexity(model, tok, texts, args.max_seq_len,
                                   "cuda" if device == "auto" else device, args.batch_size)
            row["perplexity"] = round(ppl, 4)
            row["ppl_tokens"] = ntok
        if mc_items:
            acc, _ = mc_accuracy(model, tok, mc_items, "cuda" if device == "auto" else device,
                                 args.max_seq_len)
            row["mc_accuracy"] = round(acc, 4)
            row["mc_items"] = len(mc_items)
        row["elapsed_sec"] = round(time.time() - t0, 1)
        results.append(row)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": vars(args), "results": results}
    Path(str(out) + ".json").write_text(json.dumps(payload, indent=2))

    # markdown table
    base = next((r for r in results if r["label"] == "base"), None)
    lines = ["# Evaluation comparison\n"]
    cols = ["model"]
    if texts:
        cols += ["perplexity", "ppl vs base"]
    if mc_items:
        cols += ["MC accuracy", "MC vs base"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|---|" + "---:|" * (len(cols) - 1))
    for r in results:
        cells = [r["label"]]
        if texts:
            cells.append(f"{r['perplexity']:.3f}")
            if base and base.get("perplexity"):
                cells.append(f"{100 * (r['perplexity'] / base['perplexity'] - 1):+.2f}%")
            else:
                cells.append("—")
        if mc_items:
            cells.append(f"{r['mc_accuracy'] * 100:.2f}%")
            if base and base.get("mc_accuracy") is not None:
                cells.append(f"{100 * (r['mc_accuracy'] - base['mc_accuracy']):+.2f} pp")
            else:
                cells.append("—")
        lines.append("| " + " | ".join(cells) + " |")
    Path(str(out) + ".md").write_text("\n".join(lines) + "\n")

    print()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
