#!/usr/bin/env python3
"""
qlora_finetune.py -- QLoRA fine-tuning of a 70B model on a single 24 GB GPU.

What it does
------------
1. loads the base model in 4-bit NF4 with double quantization and bf16 compute;
2. pins the GPU budget with ``max_memory`` and offloads the overflow to CPU RAM
   and (optionally) disk, so a 70B model fits a 24 GB card;
3. attaches LoRA adapters to every linear layer;
4. trains with paged 8-bit AdamW, gradient checkpointing, batch size 1 and
   gradient accumulation, masking loss to assistant tokens only;
5. writes the adapter, a loss curve, and a VRAM/loss report.

A 70B model is ~35-40 GB even in 4-bit, so on a 24 GB card the remainder is
offloaded.  That is the documented trade-off: it fits, but it is slow.  See
README.md for measured expectations and the exact workarounds.

Quick local check (no GPU needed):
    python qlora_finetune.py --smoke-test --output-dir runs/smoke

Real run:
    python qlora_finetune.py \
        --model meta-llama/Llama-3.1-70B-Instruct \
        --dataset data/medical_sft.jsonl \
        --output-dir runs/medical \
        --lora-r 16 --lora-alpha 32 \
        --max-seq-len 2048 --grad-accum 16 \
        --gpu-max-mem 20GiB --epochs 1
"""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import math
import os
import platform
import sys
import threading
import time
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Optional imports are resolved late so --help works on a bare machine.
# ---------------------------------------------------------------------------


def _require(pkg: str):
    try:
        return __import__(pkg)
    except ImportError:
        raise SystemExit(
            f"missing dependency '{pkg}'. Install with:\n"
            f"  pip install -r requirements.txt"
        )


# ---------------------------------------------------------------------------
# Dataset / tokenisation
# ---------------------------------------------------------------------------

def to_messages(example: dict) -> list:
    """Accept three common SFT schemas and normalise to chat messages."""
    if "messages" in example:
        msgs = example["messages"]
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
        return msgs
    if "conversations" in example:  # sharegpt
        out = []
        for turn in example["conversations"]:
            role = turn.get("from", turn.get("role", "user"))
            role = {"human": "user", "gpt": "assistant", "system": "system"}.get(role, role)
            out.append({"role": role, "content": turn.get("value", turn.get("content", ""))})
        return out
    if "instruction" in example:
        user = example["instruction"]
        if example.get("input"):
            user = f"{user}\n\n{example['input']}"
        return [
            {"role": "user", "content": user},
            {"role": "assistant", "content": example.get("output", example.get("response", ""))},
        ]
    if "text" in example:
        return [{"role": "user", "content": example["text"]}]
    raise ValueError(f"unrecognised example keys: {sorted(example)}")


def encode_example(example: dict, tokenizer, max_seq_len: int) -> dict:
    """Tokenise one example and build labels masked to assistant tokens."""
    messages = to_messages(example)

    try:
        enc = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_assistant_tokens_mask=True,
            return_dict=True,
            truncation=True,
            max_length=max_seq_len,
        )
        input_ids = enc["input_ids"]
        assistant = enc.get("assistant_masks") or enc.get("assistant_token_mask")
        if assistant is None or sum(assistant) == 0:
            raise ValueError("tokenizer returned no usable assistant mask")
        labels = [tid if m else -100 for tid, m in zip(input_ids, assistant)]
    except Exception:
        # Fallback: tokenise the prompt (everything before the final answer) and
        # mask that prefix.  Slightly conservative at template boundaries.
        prompt_msgs = messages[:-1] if messages and messages[-1]["role"] == "assistant" else messages
        prompt = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        enc = tokenizer(full, truncation=True, max_length=max_seq_len, add_special_tokens=False)
        input_ids = enc["input_ids"]
        n = min(len(prompt_ids), len(input_ids))
        labels = [-100] * n + input_ids[n:]

    if not input_ids:
        input_ids = [tokenizer.eos_token_id]
        labels = [-100]
    return {"input_ids": input_ids, "labels": labels}


class AssistantCollator:
    """Right-pad input_ids and labels; padding is ignored by the loss."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list) -> dict:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attn = [], [], []
        for f in features:
            n = len(f["input_ids"])
            pad = max_len - n
            input_ids.append(f["input_ids"] + [self.pad_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attn.append([1] * n + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Tiny offline tokenizer + model for --smoke-test
# ---------------------------------------------------------------------------

def build_smoke_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast

    words = ["[UNK]", "[PAD]", "[BOS]", "[EOS]",
             "user", "assistant", "system", "the", "a", "model", "answer", "is",
             "hello", "world", "math", "code", "medical", "legal", "def", "sum",
             "add", "patient", "contract", "value", "result", "yes", "no", "ok"]
    vocab = {w: i for i, w in enumerate(words)}
    for i in range(64):  # single digits as their own tokens
        vocab[str(i)] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.decoder = decoders.WordPiece()
    hf = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        pad_token="[PAD]",
    )
    hf.chat_template = (
        "{% for m in messages %}{{ m['role'] }}: "
        "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}{% endgeneration %}"
        "{% else %}{{ m['content'] }}{% endif %} "
        "{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    )
    return hf


def build_smoke_model(vocab_size: int):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    return LlamaForCausalLM(cfg)


def build_smoke_dataset(n: int = 96):
    from datasets import Dataset

    rows = []
    for i in range(n):
        a, b = i % 17, (i * 3) % 13
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": f"add {a} {b}"},
                    {"role": "assistant", "content": f"the answer is {a + b}"},
                ]
            }
        )
    return Dataset.from_list(rows)


# ---------------------------------------------------------------------------
# Memory watchdog
# ---------------------------------------------------------------------------

class MemoryWatch:
    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.peak_cuda_alloc = 0
        self.peak_cuda_reserved = 0
        self.peak_rss = 0
        self._stop = threading.Event()
        self._thread = None
        try:
            import psutil

            self.proc = psutil.Process()
        except Exception:
            self.proc = None

    def _run(self):
        while not self._stop.is_set():
            if torch.cuda.is_available():
                self.peak_cuda_alloc = max(
                    self.peak_cuda_alloc, torch.cuda.memory_allocated()
                )
                self.peak_cuda_reserved = max(
                    self.peak_cuda_reserved, torch.cuda.memory_reserved()
                )
            if self.proc is not None:
                self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)
            self._stop.wait(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="HF id or local checkpoint")
    ap.add_argument("--dataset", default=None, help="JSONL with messages/instruction/output")
    ap.add_argument("--output-dir", default="runs/qlora")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--target-modules", default="all-linear",
                    help="'all-linear' or a comma-separated list (q_proj,k_proj,...)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--optim", default="paged_adamw_8bit")
    ap.add_argument("--grad-checkpointing", action="store_true", default=True)
    ap.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    ap.add_argument("--gpu-max-mem", default="20GiB")
    ap.add_argument("--cpu-max-mem", default=None, help="e.g. 120GiB for CPU offload")
    ap.add_argument("--offload-folder", default=None)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--attn-implementation", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--smoke-test", action="store_true",
                    help="tiny CPU model + synthetic data; no GPU, no downloads")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke_test:
        _smoke_defaults(args)

    if not args.model or not args.dataset:
        raise SystemExit("--model and --dataset are required (or use --smoke-test)")

    _banner(args)

    # ---- lazy imports
    transformers = _require("transformers")
    peft = _require("peft")
    datasets = _require("datasets")
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print(f"[gpu] {torch.cuda.get_device_name(0)} "
              f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif not args.smoke_test:
        raise SystemExit(
            "No CUDA device found. QLoRA needs a GPU (bitsandbytes 4-bit).\n"
            "Use --smoke-test to validate the pipeline on CPU, or run on a GPU host."
        )

    # ---- tokenizer
    if args.smoke_test:
        tokenizer = build_smoke_tokenizer()
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model, trust_remote_code=args.trust_remote_code, use_fast=True
        )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise SystemExit("tokenizer has neither a pad nor an eos token; set one explicitly")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ---- dataset
    if args.smoke_test:
        raw = build_smoke_dataset()
    else:
        raw = datasets.load_dataset("json", data_files=args.dataset, split="train")
    if len(raw) == 0:
        raise SystemExit("dataset is empty")

    encoded = raw.map(
        lambda ex: encode_example(ex, tokenizer, args.max_seq_len),
        remove_columns=raw.column_names,
        desc="tokenising",
    )
    encoded = encoded.filter(lambda ex: len(ex["input_ids"]) > 1)
    total_tokens = sum(len(x) for x in encoded["input_ids"]) * args.epochs
    print(f"[data] {len(encoded)} examples, "
          f"mean tokens {sum(len(x) for x in encoded['input_ids']) / len(encoded):.0f}")

    # ---- model
    quantized = False
    model_kwargs = dict(trust_remote_code=args.trust_remote_code, low_cpu_mem_usage=True)
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation

    if args.smoke_test:
        model = build_smoke_model(len(tokenizer))
        model = model.to(torch.float32)
        base_dir = out / "base"
        model.save_pretrained(str(base_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(base_dir))
        print(f"[smoke] base checkpoint -> {base_dir}")
    elif use_cuda:
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model_kwargs["quantization_config"] = bnb
        model_kwargs["device_map"] = "auto"
        max_memory = {0: args.gpu_max_mem}
        if args.cpu_max_mem:
            max_memory["cpu"] = args.cpu_max_mem
        model_kwargs["max_memory"] = max_memory
        if args.offload_folder:
            model_kwargs["offload_folder"] = args.offload_folder
        model_kwargs["dtype"] = torch.bfloat16
        try:
            model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
        except TypeError:
            model_kwargs.pop("dtype", None)
            model_kwargs["torch_dtype"] = torch.bfloat16
            model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
        quantized = True
        _print_device_map(model)

    model.config.use_cache = False

    if quantized:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.grad_checkpointing
        )

    target_modules = (
        "all-linear" if args.target_modules == "all-linear"
        else [m.strip() for m in args.target_modules.split(",") if m.strip()]
    )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    if args.grad_checkpointing and not quantized:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[lora] trainable {trainable:,} / {total:,} ({100 * trainable / max(total, 1):.3f}%)")

    # ---- training
    bf16_ok = use_cuda and torch.cuda.is_bf16_supported()
    steps_per_epoch = max(1, math.ceil(len(encoded) / max(1, args.batch_size * args.grad_accum)))
    total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    targs = dict(
        output_dir=str(out),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.03 * total_steps)),
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=bf16_ok,
        fp16=use_cuda and not bf16_ok,
        gradient_checkpointing=args.grad_checkpointing,
        optim=args.optim if use_cuda else "adamw_torch",
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        seed=args.seed,
        data_seed=args.seed,
        logging_first_step=True,
    )
    sig = inspect.signature(TrainingArguments.__init__).parameters
    if "gradient_checkpointing_kwargs" in sig:
        targs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    # be tolerant of fields that move between transformers releases
    targs = {k: v for k, v in targs.items() if k in sig}

    training_args = TrainingArguments(**targs)
    collator = AssistantCollator(tokenizer.pad_token_id)

    init_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=encoded,
        data_collator=collator,
    )
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        init_kwargs["processing_class"] = tokenizer
    else:
        init_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**init_kwargs)

    watch = MemoryWatch()
    watch.start()
    t0 = time.time()
    train_result = trainer.train()
    elapsed = time.time() - t0
    watch.stop()

    # ---- save adapter
    adapter_dir = out / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    adapter_bytes = sum(f.stat().st_size for f in adapter_dir.glob("*.safetensors"))
    if adapter_bytes == 0:
        adapter_bytes = sum(f.stat().st_size for f in adapter_dir.glob("*.bin"))

    # ---- loss history
    history = [h for h in trainer.state.log_history if "loss" in h]
    hist_path = out / "loss_history.csv"
    with hist_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "epoch", "loss", "lr"])
        for h in history:
            w.writerow([h.get("step"), h.get("epoch"), h.get("loss"), h.get("learning_rate")])

    # convergence health: compare the first and last quarter of log points
    loss_improved = None
    loss_slope = None
    if len(history) >= 4:
        n = max(1, len(history) // 4)
        first = sum(h["loss"] for h in history[:n]) / n
        last = sum(h["loss"] for h in history[-n:]) / n
        loss_improved = bool(last < first)
        loss_slope = round((last - first) / max(first, 1e-9), 5)
        print(f"[loss] first-quarter {first:.4f} -> last-quarter {last:.4f} "
              f"({loss_slope:+.2%})")
        if not loss_improved:
            print("[warn] loss is not decreasing; check the assistant mask, LR, "
                  "and that the dataset actually differs from the base distribution")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        steps = [h["step"] for h in history]
        losses = [h["loss"] for h in history]
        if len(steps) >= 2:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(steps, losses, marker="o", markersize=2, linewidth=1.2)
            ax.set_xlabel("step")
            ax.set_ylabel("training loss")
            ax.set_title(f"QLoRA loss - {Path(args.output_dir).name}")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(out / "loss_curve.png", dpi=150)
            plt.close(fig)
    except Exception as e:
        print(f"[warn] loss curve not plotted: {e}")

    # ---- report
    vram_total = (
        torch.cuda.get_device_properties(0).total_memory / 1e9 if use_cuda else 0.0
    )
    report = {
        "model": args.model,
        "dataset": args.dataset,
        "examples": len(encoded),
        "max_seq_len": args.max_seq_len,
        "quantization": {
            "load_in_4bit": quantized,
            "quant_type": "nf4" if quantized else None,
            "double_quant": quantized,
            "compute_dtype": "bfloat16",
            "device_map": "auto" if quantized else "single/cpu",
            "gpu_max_mem": args.gpu_max_mem,
            "cpu_max_mem": args.cpu_max_mem,
            "offload_folder": args.offload_folder,
        },
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": target_modules,
            "trainable_params": trainable,
            "total_params": total,
            "trainable_pct": round(100 * trainable / max(total, 1), 4),
        },
        "training": {
            "epochs": args.epochs,
            "steps": trainer.state.global_step,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch": args.batch_size * args.grad_accum,
            "lr": args.lr,
            "optim": targs["optim"],
            "grad_checkpointing": args.grad_checkpointing,
            "bf16": bf16_ok,
        },
        "memory": {
            "gpu_total_gb": round(vram_total, 2),
            "peak_cuda_alloc_gb": round(watch.peak_cuda_alloc / 1e9, 3),
            "peak_cuda_reserved_gb": round(watch.peak_cuda_reserved / 1e9, 3),
            "peak_rss_gb": round(watch.peak_rss / 1e9, 3),
            "fits_24gb": (watch.peak_cuda_reserved / 1e9) <= 24.0 if use_cuda else None,
        },
        "throughput": {
            "elapsed_sec": round(elapsed, 1),
            "tokens_per_sec": round(total_tokens / max(elapsed, 1e-9), 2),
        },
        "adapter": {
            "dir": str(adapter_dir),
            "size_mb": round(adapter_bytes / 1e6, 1),
        },
        "loss": {
            "first": history[0]["loss"] if history else None,
            "last": history[-1]["loss"] if history else None,
            "final_train_loss": train_result.training_loss,
            "improved": loss_improved,
            "first_to_last_change": loss_slope,
            "points": len(history),
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "platform": platform.platform(),
            "cuda": torch.version.cuda,
        },
    }
    rp = Path(args.report) if args.report else out / "qlora_report.json"
    rp.write_text(json.dumps(report, indent=2))
    (out / "qlora_report.md").write_text(_report_md(report))

    print(f"\n[done] adapter -> {adapter_dir} ({report['adapter']['size_mb']:.1f} MB)")
    print(f"[done] peak VRAM {report['memory']['peak_cuda_reserved_gb']:.2f} GB "
          f"(alloc {report['memory']['peak_cuda_alloc_gb']:.2f} GB), "
          f"peak RSS {report['memory']['peak_rss_gb']:.2f} GB")
    print(f"[done] report -> {rp}")


def _smoke_defaults(args):
    if args.model is None:
        args.model = "smoke-tiny-llama"
    if args.dataset is None:
        args.dataset = "synthetic"
    args.max_seq_len = min(args.max_seq_len, 128)
    args.epochs = 1
    args.max_steps = 8
    args.lora_r = 4
    args.lora_alpha = 8
    args.grad_accum = 1
    args.logging_steps = 1
    args.save_steps = 1000
    args.optim = "adamw_torch"


def _banner(args):
    print("=" * 68)
    print("QLoRA fine-tune")
    print(f"  model        : {args.model}")
    print(f"  dataset      : {args.dataset}")
    print(f"  seq len      : {args.max_seq_len}")
    print(f"  lora         : r={args.lora_r} alpha={args.lora_alpha} "
          f"dropout={args.lora_dropout}")
    print(f"  batch        : {args.batch_size} x {args.grad_accum} accum")
    print(f"  optim        : {args.optim}")
    print(f"  grad ckpt    : {args.grad_checkpointing}")
    print(f"  gpu budget   : {args.gpu_max_mem}  cpu: {args.cpu_max_mem}")
    print("=" * 68)


def _print_device_map(model):
    dm = getattr(model, "hf_device_map", None)
    if not dm:
        print("[device] model not sharded")
        return
    counts = {}
    for v in dm.values():
        counts[str(v)] = counts.get(str(v), 0) + 1
    print(f"[device] {counts}")
    if any(k == "cpu" or k == "disk" for k in counts):
        print("[device] NOTE: some layers are offloaded. Training will be correct "
              "but dramatically slower than a fully-resident model.")


def _report_md(r: dict) -> str:
    m, t, a = r["memory"], r["training"], r["adapter"]
    return f"""# QLoRA run report

| field | value |
|---|---|
| model | `{r['model']}` |
| examples | {r['examples']} |
| sequence length | {r['max_seq_len']} |
| LoRA | r={r['lora']['r']}, alpha={r['lora']['alpha']}, {r['lora']['trainable_pct']:.3f}% trainable |
| optimiser | {t['optim']} |
| effective batch | {t['effective_batch']} |
| steps | {t['steps']} |
| adapter size | {a['size_mb']:.1f} MB |
| peak VRAM (reserved) | {m['peak_cuda_reserved_gb']:.2f} GB |
| peak VRAM (allocated) | {m['peak_cuda_alloc_gb']:.2f} GB |
| peak RSS | {m['peak_rss_gb']:.2f} GB |
| final train loss | {r['loss']['final_train_loss']:.4f} |
| fits in 24 GB | {m['fits_24gb']} |

Loss curve: `loss_curve.png`  |  raw history: `loss_history.csv`
"""


if __name__ == "__main__":
    main()
