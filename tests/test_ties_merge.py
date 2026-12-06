"""Tests for the streaming/chunked merger.  Run: python -m pytest tests -q"""

import types

import pytest
import torch

import ties_merge as tm
from ties_merge import Adapter, LoraFactor, _module_to_base_key


def make_args(**kw):
    base = dict(
        method="ties", density=0.5, drop_rate=0.9, lam=1.0,
        seed=0, dtype=torch.float32, chunk_elements=0,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def make_adapter(name, out_dim, in_dim, r=4, seed=0, scale=2.0):
    g = torch.Generator().manual_seed(seed)
    ad = Adapter(name=name, path="x", scaling=scale, rank=r)
    A = torch.randn(r, in_dim, generator=g)
    B = torch.randn(out_dim, r, generator=g)
    ad.lora["w.weight"] = LoraFactor(A=A, B=B, scale=scale, adapter=name)
    return ad


def reference(base, adapters, args):
    """Unchunked reference: full deltas + merge_lib."""
    deltas = []
    for ad in adapters:
        f = ad.lora["w.weight"]
        deltas.append(f.scale * (f.B @ f.A))
    from merge_lib import ties_merge_tensor, linear_merge_tensor

    if args.method == "ties":
        tau = ties_merge_tensor(deltas, density=args.density)
    else:
        tau = linear_merge_tensor(deltas)
    return base + args.lam * tau


@pytest.mark.parametrize("method", ["linear", "ties"])
def test_chunking_matches_full_at_density_one(method):
    torch.manual_seed(0)
    base = torch.randn(32, 64)
    ads = [make_adapter("a", 32, 64, seed=1), make_adapter("b", 32, 64, seed=2)]
    # density=1 makes trim the identity -> chunking is exactly equivalent
    a_full = make_args(method=method, density=1.0, chunk_elements=0)
    a_chunk = make_args(method=method, density=1.0, chunk_elements=8 * 64)  # 8 rows
    out_full = tm.merge_tensor(base, ads, a_full, "w.weight")
    out_chunk = tm.merge_tensor(base, ads, a_chunk, "w.weight")
    assert torch.allclose(out_full, out_chunk, atol=1e-6)


def test_chunked_trim_is_close_to_global_trim():
    torch.manual_seed(0)
    base = torch.randn(64, 32)
    ads = [make_adapter("a", 64, 32, seed=1), make_adapter("b", 64, 32, seed=2)]
    out_full = tm.merge_tensor(base, ads, make_args(chunk_elements=0), "w.weight")
    out_chunk = tm.merge_tensor(base, ads, make_args(chunk_elements=16 * 32), "w.weight")
    rel = (out_full - out_chunk).norm() / out_full.norm()
    assert rel < 0.15  # per-chunk top-k approximates the global threshold


def test_single_adapter_is_base_plus_delta():
    base = torch.zeros(16, 8)
    ad = make_adapter("a", 16, 8, seed=3, scale=1.5)
    out = tm.merge_tensor(base, [ad], make_args(density=1.0, lam=1.0), "w.weight")
    f = ad.lora["w.weight"]
    assert torch.allclose(out, 1.5 * (f.B @ f.A), atol=1e-6)


def test_lambda_scales_the_task_vector():
    base = torch.ones(8, 8)
    ad = make_adapter("a", 8, 8, seed=4)
    out1 = tm.merge_tensor(base, [ad], make_args(density=1.0, lam=1.0), "w.weight")
    out2 = tm.merge_tensor(base, [ad], make_args(density=1.0, lam=0.5), "w.weight")
    assert torch.allclose(out2 - base, 0.5 * (out1 - base), atol=1e-6)


def test_modules_to_save_full_delta():
    base = torch.zeros(4, 4)
    ad = Adapter(name="x", path="x", scaling=1.0, rank=None)
    ad.full["w.weight"] = torch.ones(4, 4)
    out = tm.merge_tensor(base, [ad], make_args(method="linear", density=1.0), "w.weight")
    assert torch.allclose(out, torch.ones(4, 4))


def test_one_dimensional_bias_delta_is_not_truncated():
    base = torch.zeros(16)
    ad = Adapter(name="x", path="x", scaling=1.0, rank=None)
    ad.bias["w.bias"] = torch.full((16,), 2.0)
    out = tm.merge_tensor(base, [ad], make_args(method="linear", density=1.0), "w.bias")
    assert out.shape == (16,)
    assert torch.allclose(out, torch.full((16,), 2.0))


@pytest.mark.parametrize(
    "module,expected",
    [
        ("base_model.model.model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.q_proj.weight"),
        ("base_model.model.model.embed_tokens", "model.embed_tokens.weight"),
        ("lm_head", "lm_head.weight"),
        ("base_model.model.lm_head.modules_to_save.default", "lm_head.weight"),
    ],
)
def test_key_mapping(module, expected):
    assert _module_to_base_key(module) == expected
