#!/usr/bin/env python3
"""
benchmark_latency.py -- tokens/sec and peak memory for a checkpoint.

Used for the stretch goal "quantize the merged model back to 4-bit and benchmark
inference latency": run it once on the bf16 merge and once with --load-4bit.

Example
-------
  python benchmark_latency.py --model /models/llama70b-medical-merged \
      --prompt "Patient presents with" --max-new-tokens 64 --runs 3 \
      --output reports/latency_bf16.json

  python benchmark_latency.py --model /models/llama70b-medical-merged \
      --load-4bit --prompt "Patient presents with" --max-new-tokens 64 \
      --runs 3 --output reports/latency_4bit.json

On CPU it still works (dtype float32, no 4-bit) for pipeline validation.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--prompt", default="The first step is")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("auto" if torch.cuda.is_available() else "cpu")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    kw = dict(trust_remote_code=True, low_cpu_mem_usage=True)
    if device == "auto":
        kw["device_map"] = "auto"
    if args.load_4bit:
        if not torch.cuda.is_available():
            raise SystemExit("--load-4bit needs a CUDA device (bitsandbytes)")
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kw["dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    if device != "auto":
        model = model.to(device)
    model.eval()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    inputs = tok(args.prompt, return_tensors="pt").to(model.device)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    times, generated = [], []
    with torch.no_grad():
        for i in range(args.warmup + args.runs):
            t0 = time.perf_counter()
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            dt = time.perf_counter() - t0
            n_new = out.shape[1] - inputs["input_ids"].shape[1]
            if i >= args.warmup:
                times.append(dt)
                generated.append(int(n_new))

    med = statistics.median(times)
    report = {
        "model": args.model,
        "adapter": args.adapter,
        "load_4bit": args.load_4bit,
        "dtype": args.dtype,
        "device": device,
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "max_new_tokens": args.max_new_tokens,
        "runs": args.runs,
        "median_sec": round(med, 4),
        "tokens_per_sec": round(statistics.median(generated) / med, 3),
        "min_sec": round(min(times), 4),
        "max_sec": round(max(times), 4),
        "peak_cuda_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if torch.cuda.is_available() else None,
        "peak_cuda_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3)
        if torch.cuda.is_available() else None,
    }

    print(json.dumps(report, indent=2))
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
