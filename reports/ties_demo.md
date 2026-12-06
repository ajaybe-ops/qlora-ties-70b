# TIES sign-conflict demonstration (CPU proxy)

> Synthetic linear-regression proxy. **Not** a 70B language-model run.
> Score = normalised held-out improvement: **0 = base model, 1 = ideal specialist, higher is better; negative = worse than no fine-tuning**.

## Scenario

- Adapters merged: **4**
- Parameters per adapter: **262,144**
- Signal support per adapter: **2.0%**
- Shared across all adapters: **75% of support**
- Dissent coordinates: **30.0% of shared coordinates**
- Significant sign conflict: **22.79%**
- TIES density k: **0.02**

## Results

| Method | T1 | T2 | T3 | T4 | Mean | Worst | Sig. mass |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | n/a |
| linear (lambda=1.0) | 0.701 | 0.704 | 0.710 | 0.686 | 0.700 | 0.686 | 0.78 |
| linear (best lambda=1.0) | 0.701 | 0.704 | 0.710 | 0.686 | 0.700 | 0.686 | 0.78 |
| TIES (lambda=1.0) | 0.481 | 0.478 | 0.483 | 0.451 | 0.473 | 0.451 | 1.00 |
| TIES (best lambda=0.75) | 0.595 | 0.592 | 0.598 | 0.572 | 0.589 | 0.572 | 0.75 |
| DARE (lambda=1.0) | 0.421 | 0.408 | 0.409 | 0.407 | 0.411 | 0.407 | 0.81 |
| DARE (best lambda=0.75) | 0.514 | 0.504 | 0.506 | 0.504 | 0.507 | 0.504 | 0.60 |
| DARE-TIES (lambda=1.0) | -1.285 | -1.325 | -1.369 | -1.331 | -1.328 | -1.369 | 1.78 |
| DARE-TIES (best lambda=0.25) | 0.472 | 0.461 | 0.456 | 0.460 | 0.462 | 0.456 | 0.44 |
| task arithmetic (sum) (lambda=1.0) | -6.442 | -6.423 | -6.464 | -6.497 | -6.457 | -6.497 | 3.14 |
| task arithmetic (sum) (best lambda=0.25) | 0.701 | 0.704 | 0.710 | 0.686 | 0.700 | 0.686 | 0.78 |

**lambda=1:** mean 0.700 -> 0.473 (-0.227), worst 0.686 -> 0.451 (-0.234) for TIES vs linear.

**best lambda:** mean 0.700 -> 0.589 (-0.111), worst 0.686 -> 0.572 (-0.113) for TIES vs linear.

## Diagnostics

- Conflict before merge: **0.46%** of all coordinates
- Conflict among surviving (trimmed) signal: **13.08%**
- Conflict remaining after TIES: **0.0000%**
- Coordinates a linear average cancels (<10% of mean |tau|): **10.77%**
