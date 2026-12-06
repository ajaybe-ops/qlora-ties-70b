# Execution log

Everything in this file was actually run on the build machine. Nothing here is
a 70B measurement; see the hardware section for why.

`runs/` is gitignored (model weights and checkpoints). Report snapshots from
these runs are committed under `reports/`; rerun the commands to regenerate the
rest.

## Environment

| item | value |
|---|---|
| OS | Windows 11 (native) |
| Python | 3.12.10 |
| torch | 2.9.1+cpu |
| transformers | 5.15.1 |
| peft | 0.22.0 |
| accelerate | 1.16.0 |
| datasets | 5.0.1 |
| safetensors | 0.8.0 |
| GPU | Intel UHD integrated, `torch.cuda.is_available() == False` |
| system RAM | 8 GB |
| free disk | ~58 GB |

A 70B NF4 checkpoint is ~38-41 GB and needs ~140 GB of RAM to dequantize for
merging. Neither fits. The 4-bit training path is therefore unexecuted here.

## 1. Unit tests

```
python -m pytest tests -q
23 passed in 8.00s
```

Covered: exact top-k trim, sign election with cancellation, disjoint averaging,
provable TIES-dominance over the mean when density=1, DARE equivalence at p=0,
diagnostics, task-vector application, adapter key mapping, chunked-vs-full
merge equivalence, single-adapter identity, lambda scaling, modules_to_save.

## 2. Sign-conflict experiment (CPU proxy)

```
python demo_ties.py --dim 512 --num-adapters 4
```

4 adapters, 262,144 parameters each, 2% signal support, 75% shared, 30% dissent,
22.79% significant sign conflict.

| method | mean | worst | signal mass |
|---|---:|---:|---:|
| base | 0.000 | 0.000 | n/a |
| linear (lam=1) | 0.700 | 0.686 | 0.78 |
| TIES (d=0.02, lam=1) | 0.473 | 0.451 | **1.00** |
| TIES (best lam=0.75) | 0.589 | 0.572 | 0.75 |
| DARE (best lam=0.75) | 0.507 | 0.504 | 0.60 |
| task arithmetic (sum, lam=1) | -6.457 | -6.497 | 3.14 |

Diagnostics: conflict before merge 0.46% of all coordinates / 13.08% of
trimmed signal; **0.0000% remaining after TIES**; linear cancels 10.77% of
coordinates to near-zero.

Interpretation: TIES eliminates sign conflict and keeps 100% of each adapter's
strongest weights. In a purely linear model the mean still wins raw MSE because
shrinkage suppresses the other tasks' signal; that is a property of the proxy,
not a benchmark. See README section 7.

## 3. Tiny QLoRA-style fine-tune (CPU smoke)

```
python qlora_finetune.py --smoke-test --output-dir runs/smoke
```

Tiny random Llama (2 layers, hidden 64), 96 synthetic examples, LoRA r=4,
8 optimizer steps, CPU.

| field | value |
|---|---|
| steps | 8 |
| adapter size | 36,256 bytes |
| peak RSS | 0.47 GB |
| peak VRAM | n/a (no GPU) |
| final step loss | 4.50 |
| loss health check | improved: true (-0.83% first quarter -> last quarter) |
| runtime | 1.0 s |

This validates: chat-template tokenisation, assistant-only loss masking,
LoRA attachment, Trainer loop, adapter save, loss CSV + PNG, report JSON.
It is **not** convergence evidence: 8 steps on 96 examples cannot converge.

## 4. Single-adapter merge (correctness proof)

```
python ties_merge.py --base runs/smoke/base \
  --adapter a=runs/smoke/adapter \
  --output runs/smoke/merged --method ties --density 1.0 --dtype fp32

python eval_compare.py --run base=runs/smoke/base \
  --run lora=runs/smoke/base::adapter=runs/smoke/adapter \
  --run ties=runs/smoke/merged ...
```

| model | perplexity | MC accuracy |
|---|---:|---:|
| base | 96.138 | 50.00% |
| LoRA | 95.957 | 52.08% |
| TIES-merged | **95.957** | **52.08%** |

The merged model is identical to the LoRA model, which is the expected result
for a single adapter at density 1.0. This exercises adapter parsing, delta
extraction, streaming writes, output config copying, and reload.

## 5. Two-adapter merge (path validation)

```
python ties_merge.py ... --adapter a=... --adapter b=... --method ties --density 0.5
python ties_merge.py ... --adapter a=... --adapter b=... --method linear
```

| model | perplexity | MC accuracy |
|---|---:|---:|
| base | 96.138 | 50.00% |
| LoRA A | 95.957 | 52.08% |
| LoRA B | 96.180 | 50.00% |
| linear merge | 96.069 | 50.00% |
| TIES merge | 96.102 | 50.00% |

Both multi-adapter paths execute. Scores are not meaningful: the tiny model is
undertrained and the two adapters saw the same synthetic data.

## 5b. Latency benchmark (CPU smoke)

```
python benchmark_latency.py --model runs/smoke/base --dtype float32 \
  --device cpu --prompt "add 3 4" --max-new-tokens 8 --runs 2
```

Median 0.046 s for 8 new tokens = **174 tokens/sec** on the tiny 94K-parameter
model. This validates the timing path and the report schema; it says nothing
about 70B throughput. The 4-bit path requires CUDA.

## 6. Not run (requires the 24 GB GPU)

| item | status |
|---|---|
| Llama-3.1-70B / Qwen2.5-72B download | not run (no disk/RAM) |
| bitsandbytes NF4 load | not run (no CUDA) |
| 70B QLoRA training | not run |
| 70B TIES merge | not run |
| 70B perplexity / MMLU / HellaSwag | not run |
| DARE vs TIES on real adapters | not run |

Commands for each are in README sections 4-9. The only expected blocker on a
real host is OOM; lower `--gpu-max-mem` and raise `--cpu-max-mem`.

## 7. Reproduction

```bash
# CPU-only checks (run here)
python -m pytest tests -q
python demo_ties.py --dim 512 --num-adapters 4
python qlora_finetune.py --smoke-test --output-dir runs/smoke
python make_smoke_data.py
python eval_compare.py --run base=runs/smoke/base \
  --run lora=runs/smoke/base::adapter=runs/smoke/adapter \
  --run ties=runs/smoke/merged \
  --dataset data/smoke_eval.jsonl --mc-data data/smoke_mc.jsonl \
  --dtype float32 --max-seq-len 64 --output reports/smoke_compare

# GPU (not run here)
python qlora_finetune.py --model ... --dataset ... --gpu-max-mem 20GiB
python ties_merge.py --base ... --adapter ... --output ... --method ties
python eval_compare.py --run base=... --run lora=... --run ties=...
```
