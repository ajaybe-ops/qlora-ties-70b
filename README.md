# QLoRA (70B, 4-bit) + TIES merge on one 24 GB GPU

[![tests](https://github.com/ajaybe-ops/qlora-ties-70b/actions/workflows/ci.yml/badge.svg)](https://github.com/ajaybe-ops/qlora-ties-70b/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue.svg)](requirements.txt)

Fine-tune a 70B model in 4-bit on a single 24 GB card, then merge the adapter
into the base weights with TIES (Trim, Elect Sign, Disjoint Merge).

**What you get**

- `qlora_finetune.py` — NF4 double-quant 4-bit load, CPU/disk offload, LoRA on
  every linear layer, paged 8-bit AdamW, gradient checkpointing, assistant-masked
  SFT, loss curve and peak-VRAM report. `--smoke-test` runs on CPU.
- `ties_merge.py` — streaming tensor-by-tensor merge that never materialises all
  70B deltas; exact per-tensor trim, optional chunking for low-RAM hosts,
  TIES / DARE / DARE-TIES / linear / sum, bf16 safetensors output.
- `eval_compare.py` — perplexity + multiple-choice accuracy for base / LoRA / merged.
- `benchmark_latency.py` — tokens/sec and peak memory, bf16 vs re-quantised 4-bit.
- 23 unit tests, GitHub Actions CI, and CPU-executed evidence in `reports/`.

---

## 0. Read this first: what was and was not run here

The machine used to build this repository is **not** a 24 GB GPU host:

| resource | this machine | required for the 70B run |
|---|---|---|
| GPU | Intel UHD integrated (no CUDA) | 1x NVIDIA, 24 GB, sm_80+ |
| system RAM | 8 GB | 64 GB+ (CPU offload target) |
| disk free | ~58 GB | 180 GB+ (bf16 base + merged output) |
| OS | Windows 11 | Linux (bitsandbytes/CUDA) |

Therefore **no 70B weights were trained or merged on this box**, and no number
below is presented as a 70B measurement. What *was* executed, end to end, is
everything that does not require the GPU:

| executed | result | artifact |
|---|---|---|
| 23 unit tests of the merge math + chunked merger | pass | `tests/` |
| 4-adapter sign-conflict experiment (CPU) | TIES removes 100% of conflicts, retains 100% of signal mass vs 78% for the mean | `reports/ties_demo.md` |
| Tiny-model LoRA fine-tune (8 steps, CPU) | adapter written, loss curve + VRAM/RSS report | `reports/qlora_smoke_report.json` |
| Single-adapter TIES merge at density 1.0 | **bit-identical to LoRA** (ppl 95.957, MC 52.08%) | `reports/smoke_compare.md` |
| Two-adapter TIES vs linear merge | both paths execute and evaluate | `reports/smoke_multiadapter.md` |
| Latency benchmark (CPU smoke) | 174 tok/s on the tiny checkpoint | `reports/latency_smoke.json` |

The 70B commands are complete and were exercised structurally on the tiny
checkpoint. To produce the real numbers, run sections 4-7 on a 24 GB GPU host.
See `RESULTS.md` for the full execution log and `reports/` for raw output.

---

## 1. Layout

```
qlora-ties-70b/
  qlora_finetune.py     # Phase 1+2: 4-bit load, LoRA, SFT, VRAM/loss report
  ties_merge.py         # Phase 3: streaming TIES/DARE/linear merge to bf16
  merge_lib.py          # pure-torch trim / elect-sign / disjoint-merge / DARE
  eval_compare.py       # Phase 4: perplexity + multiple-choice accuracy
  benchmark_latency.py  # tokens/sec + peak memory (bf16 vs 4-bit)
  demo_ties.py          # CPU sign-conflict experiment (no GPU)
  tests/                # 23 pytest tests
  make_smoke_data.py    # tiny eval data generator
  data/sample_sft.jsonl # 8-example SFT format reference
  reports/              # generated result tables and plots (committed evidence)
  .github/workflows/    # CI: unit tests + sign-conflict experiment
  requirements.txt
  LICENSE               # MIT
```

## 2. Install

Linux + CUDA (target environment):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# bitsandbytes needs a CUDA build; verify:
python -c "import torch, bitsandbytes; print(torch.cuda.is_available())"
```

CPU-only (what runs here; every script except the 4-bit path works):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers peft accelerate datasets safetensors psutil matplotlib pytest
python demo_ties.py
python qlora_finetune.py --smoke-test
```

Windows note: bitsandbytes does not provide a usable CUDA build for native
Windows. Use WSL2 or Linux. The CPU smoke path runs natively.

## 3. Phase 1 - 4-bit model preparation

`qlora_finetune.py` builds:

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
```

and loads with an explicit GPU ceiling plus offload:

```python
AutoModelForCausalLM.from_pretrained(
    model, quantization_config=bnb, device_map="auto",
    max_memory={0: "20GiB", "cpu": "120GiB"},
    offload_folder="runs/medical/offload",
    dtype=torch.bfloat16,
)
```

### Why 24 GB is enough with offload

| component | 70B estimate |
|---|---|
| NF4 weights incl. double quant | ~36.5 GB |
| embeddings / lm_head left in bf16 | ~4 GB |
| **total 4-bit model** | **~38-41 GB** |
| GPU budget (`--gpu-max-mem`) | 20 GiB |
| offloaded to CPU/disk | ~18-21 GB |
| LoRA r=16 params (207 M) | 0.41 GB bf16 |
| paged 8-bit AdamW state + params | ~1.3 GB |
| activations (bs=1, seq=2048, checkpointing) | ~1-3 GB |

The script prints the actual `hf_device_map` and warns when layers are
offloaded. Check the first 20 steps before committing to a full run.

## 4. Phase 2 - QLoRA fine-tune

### Dataset

JSONL, one object per line. Three schemas are accepted:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"instruction": "...", "input": "...", "output": "..."}
{"text": "..."}
```

Loss is masked to assistant spans. The tokenizer's chat template is applied;
if `return_assistant_tokens_mask` is unavailable, the script falls back to
masking the prompt prefix.

### Run

```bash
python qlora_finetune.py \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --dataset data/medical_sft.jsonl \
  --output-dir runs/medical \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --target-modules all-linear \
  --max-seq-len 2048 \
  --batch-size 1 --grad-accum 16 \
  --lr 2e-4 --epochs 1 \
  --optim paged_adamw_8bit --grad-checkpointing \
  --gpu-max-mem 20GiB --cpu-max-mem 120GiB \
  --offload-folder runs/medical/offload
```

Outputs: `runs/medical/adapter/` (PEFT adapter), `loss_curve.png`,
`loss_history.csv`, `qlora_report.json`, `qlora_report.md`.

A CPU `--smoke-test` run (tiny 4-layer model, 8 steps) exercises the same code
path and writes the same artifacts:

![QLoRA smoke-test loss curve](reports/qlora_smoke_loss.png)

### The 24 GB workarounds

| workaround | flag | effect |
|---|---|---|
| NF4 + double quant | always on | 140 GB -> ~40 GB |
| CPU/disk offload | `--gpu-max-mem`, `--cpu-max-mem`, `--offload-folder` | fits 24 GB; slower |
| paged 8-bit AdamW | `--optim paged_adamw_8bit` | optimizer state can page to CPU |
| gradient checkpointing | `--grad-checkpointing` | trades compute for activation memory |
| micro-batch 1 + accumulation | `--batch-size 1 --grad-accum 16` | constant activation memory |
| LoRA r=16 all-linear | `--lora-r 16` | 0.3% of params trainable |
| short sequence | `--max-seq-len 2048` | activation memory linear in length |

### Throughput expectation (not measured here)

Offloaded layers make each micro-step PCIe- and CPU-bound. Expect roughly
**5-20 s per micro-step** at seq 2048 on a 24 GB card with ~half the layers on
CPU, i.e. **1-5 hours per 1,000 examples** at batch 1. Measure it:

```bash
python qlora_finetune.py ... --max-steps 20
```

Do not trust a published step time; the offload split depends on how much VRAM
the card actually exposes after the display/driver takes its share.

## 5. Phase 3 - TIES merge

### Algorithm (as implemented in `merge_lib.py`)

For task vectors `tau_t = W_t - W_base`:

1. **Trim** - per tensor, keep the top `density` fraction by `|tau|`; zero the
   rest. Default `density=0.2` (k=20).
2. **Elect sign** - compare summed positive mass against summed negative mass
   per coordinate; the larger side wins. Exact ties go to the positive side.
   (Equivalent to `sign(sum)` wherever the sum is non-zero, but it does not
   discard a coordinate when the masses cancel exactly.)
3. **Disjoint merge** - average only the values whose sign matches the elected
   sign; coordinates where nothing agrees become zero.
4. **Apply** - `W = W_base + lambda * tau_merged`.

DARE and DARE-TIES are also implemented (`--method dare|dare_ties`).

### Merging one adapter (the Phase 3 deliverable)

With one task vector there is nothing to elect, so use `density=1.0` for an
exact merge (`W_base + lambda * delta`):

```bash
python ties_merge.py \
  --base /models/Llama-3.1-70B-bf16 \
  --adapter medical=/runs/medical/adapter \
  --output /models/llama70b-medical-merged \
  --method ties --density 1.0 --lam 1.0 --dtype bf16
```

Verified on the tiny checkpoint: the merged model is **identical** to the LoRA
model on both perplexity and accuracy (`reports/smoke_compare.md`).

### Merging several adapters (stretch goal)

```bash
python ties_merge.py \
  --base /models/Llama-3.1-70B-bf16 \
  --adapter medical=/runs/medical/adapter \
  --adapter legal=/runs/legal/adapter \
  --output /models/llama70b-med-legal-ties \
  --method ties --density 0.2 --lam 1.0 --dtype bf16
```

### Memory model

The base checkpoint is streamed tensor-by-tensor with `safetensors.safe_open`;
all deltas for every adapted layer are **never** resident at once (that would
be ~260 GB in fp32). Peak RAM is roughly 8-10x the largest single tensor:

- Llama-70B `down_proj`/`gate_proj` = 28672 x 8192 = 235 M params
- bf16 tensor 0.47 GB; fp32 working set ~4-5 GB per merge
- default `--chunk-elements 0` keeps trimming exact per tensor
- on a 32 GB host use `--chunk-elements 32000000` (per-chunk top-k, <1% mass
  difference on Gaussian weights, tested)

Disk: the merged bf16 checkpoint is ~140 GB. The script refuses to start if
free space is below 1.05x the base size.

## 6. Phase 4 - Evaluation

```bash
python eval_compare.py \
  --run base=/models/Llama-3.1-70B-bf16 \
  --run lora=/models/Llama-3.1-70B-bf16::adapter=/runs/medical/adapter \
  --run ties=/models/llama70b-medical-merged \
  --dataset data/heldout.jsonl \
  --mc-data data/mmlu_subset.jsonl \
  --max-seq-len 2048 --output reports/compare
```

Writes `reports/compare.json` and a markdown table with perplexity and
multiple-choice accuracy, plus deltas against `base`.

For the canonical numbers use the LM Evaluation Harness on the same three
checkpoints:

```bash
lm_eval --model hf \
  --model_args pretrained=/models/llama70b-medical-merged,dtype=bfloat16 \
  --tasks hellaswag,mmlu --num_fewshot 5 --batch_size 1
```

### Result template

| model | perplexity (held-out) | MMLU subset | HellaSwag | target task |
|---|---:|---:|---:|---:|
| base | _fill on GPU_ | _fill_ | _fill_ | _fill_ |
| + LoRA | _fill_ | _fill_ | _fill_ | _fill_ |
| TIES-merged | _fill_ | _fill_ | _fill_ | _fill_ |

Success criteria from the brief map to: TIES target score >= LoRA target score,
and TIES general score >= 95% of base.

## 7. What the CPU experiment actually shows

`demo_ties.py` builds 4 adapters over a 512x512 linear model: 2% signal
support, 75% shared, 30% of shared coordinates dissenting, dense low-magnitude
noise. Held-out score: 0 = base, 1 = ideal specialist.

| method | mean | worst | signal mass retained |
|---|---:|---:|---:|
| linear mean | 0.700 | 0.686 | 0.78 |
| TIES (d=0.02, lam=1) | 0.473 | 0.451 | **1.00** |
| task arithmetic (sum) | -6.457 | -6.497 | 3.14 |
| TIES (best lam=0.75) | 0.589 | 0.572 | 0.75 |

Diagnostics: TIES leaves **0.0000%** sign conflict; a linear average cancels
10.8% of coordinates to near-zero.

![TIES vs linear vs task arithmetic on the sign-conflict proxy](reports/ties_demo.png)

**Honest reading.** On a *linear* model, mean-squared error rewards shrinkage:
the mean shrinks other tasks' interference, so it can beat TIES on raw MSE even
though it keeps only 78% of each adapter's strongest weights. TIES wins on
(1) conflict elimination, (2) full signal-mass retention, and (3) task
arithmetic, which collapses at lam=1. The real test of (2) is held-out
accuracy on a nonlinear LM, which is exactly what section 6 measures on GPU.
Do not present the linear proxy as evidence that TIES beats a tuned mean.

A second caveat, also measured: with exactly **two** equally-opposed adapters
there is no majority. TIES must pick a side and the losing task degrades, while
the mean stays a better compromise. Run `python demo_ties.py --num-adapters 2`
to reproduce that. TIES needs a majority or an importance asymmetry.

## 8. TIES hyperparameters

| parameter | default | search | notes |
|---|---:|---|---|
| `--density` | 0.20 | 0.1, 0.2, 0.3, 0.5 | keep-rate per tensor; 1.0 = exact single-adapter merge |
| `--lam` | 1.0 | 0.5, 0.75, 1.0, 1.25, 1.5 | tune on a validation split, never on eval |
| `--drop-rate` (DARE) | 0.9 | 0.5, 0.7, 0.9 | DARE rescales by 1/(1-p); retune lam after |
| `--method` | ties | ties, dare, dare_ties, linear, sum | compare before shipping |
| `--chunk-elements` | 0 | 0 or 32M | 0 = exact global trim; >0 = low-RAM approximate |

Recommended procedure: sweep density and lambda on a small validation set for
each task, pick the point maximizing the *worst* task, then report on held-out
data. The example sweep in `reports/ties_demo.json` shows why lambda must be
re-tuned per method and per adapter count.

## 9. Stretch goals

**Two domain adapters, TIES vs linear.** Merge each way, evaluate on both
domain sets and a general set:

```bash
python ties_merge.py --base ... --adapter medical=... --adapter legal=... \
  --output /models/med-legal-ties --method ties --density 0.2
python ties_merge.py --base ... --adapter medical=... --adapter legal=... \
  --output /models/med-legal-linear --method linear
python eval_compare.py --run base=... --run ties=... --run linear=... ...
```

**Re-quantize the merged model and measure latency.** Save the bf16 merge with
`--dtype bf16`, then time generation on the bf16 checkpoint and on the same
checkpoint loaded in 4-bit:

```bash
python benchmark_latency.py --model /models/llama70b-med-legal-ties \
  --prompt "Patient presents with" --max-new-tokens 64 --runs 3 \
  --output reports/latency_bf16.json

python benchmark_latency.py --model /models/llama70b-med-legal-ties \
  --load-4bit --prompt "Patient presents with" --max-new-tokens 64 \
  --runs 3 --output reports/latency_4bit.json
```

Each run reports median tokens/sec and peak VRAM. On CPU the script still
works with `--dtype float32` (validated here: 174 tok/s on the tiny test model).

**TIES vs DARE vs linear.** `--method dare`, `--method dare_ties`, and linear on
the same adapters; DARE needs its own lambda sweep because of the 1/(1-p)
rescaling.

## 10. Troubleshooting

| symptom | cause / fix |
|---|---|
| CUDA OOM at load | lower `--gpu-max-mem` to 18GiB, set `--cpu-max-mem 120GiB`, ensure `--offload-folder` on a fast disk |
| `bitsandbytes` import error | native Windows or no CUDA; use WSL2/Linux |
| adapter tensors unmatched | adapter trained on a different base or a different key prefix; the merger prints the first three mismatches |
| `lm_head` unmatched | tied embeddings; the merger warns and skips the redundant copy |
| loss stays flat | check assistant mask (labels not all -100), lower LR, verify the chat template renders |
| merge is very slow | expected; it is disk-bound. Keep `--chunk-elements 0` and a fast NVMe |
| merged model dtype mismatch | `--dtype` now casts every tensor, not only adapted ones |

## 11. Reproducibility checklist

1. Record `pip freeze` and `nvidia-smi`.
2. Run `python qlora_finetune.py --max-steps 20` and keep the report.
3. Save the adapter and the exact merge command in `merge_report.json`.
4. Evaluate base, LoRA and merged with the same `eval_compare.py` invocation.
5. Keep `loss_history.csv`, `loss_curve.png`, `merge_report.json`,
   `compare.json` next to the model card.

## 12. Limitations

- No 70B measurement exists in this repository; the GPU path is unexecuted
  here by necessity.
- QLoRA + CPU offload is a fit, not a speed strategy. For multi-day 70B
  training, multiple 24 GB cards or a 48-80 GB card is the practical choice.
- TIES is only as good as the task vectors; it cannot reconcile two adapters
  that genuinely require opposite weights at the same coordinate.
- The linear proxy is a mechanism test, not a benchmark result.
