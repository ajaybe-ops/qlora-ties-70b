"""Unit tests for merge_lib.  Run: python -m pytest tests -q"""

import torch

from merge_lib import (
    apply_task_vector,
    dare_merge_tensor,
    diagnose_merge,
    disjoint_merge,
    elect_sign,
    linear_merge_tensor,
    merge_task_vectors,
    ties_merge_tensor,
    trim_topk,
)


def test_trim_keeps_exact_k_and_largest_magnitudes():
    t = torch.tensor([0.1, -3.0, 0.2, 5.0, -0.05, 2.5, 0.0])
    out = trim_topk(t, density=0.5)  # keep 4 of 7 -> round(3.5)=4
    assert (out != 0).sum().item() == 4
    kept = set(out.abs().tolist())
    assert {3.0, 5.0, 2.5}.issubset(kept)
    # the surviving values are unchanged
    for a, b in zip(t.tolist(), out.tolist()):
        assert b == 0.0 or a == b


def test_trim_density_one_is_identity():
    t = torch.randn(64)
    assert torch.equal(trim_topk(t, 1.0), t)


def test_elect_sign_uses_total_magnitude():
    t1 = torch.tensor([2.0, -0.5, 0.0])
    t2 = torch.tensor([1.0, -0.2, 0.0])   # agreement on +, minority -
    t3 = torch.tensor([-0.1, -3.0, 0.0])  # majority magnitude is - on idx 1
    s = elect_sign([t1, t2, t3])
    assert s.tolist() == [1.0, -1.0, 0.0]


def test_disjoint_merge_averages_only_agreeing_values():
    a = torch.tensor([4.0, -10.0])
    b = torch.tensor([2.0, 10.0])
    elected = elect_sign([a, b])
    out = disjoint_merge([a, b], elected)
    # idx0 both + -> mean 3 ; idx1 elected + -> only b participates -> 10
    assert torch.allclose(out, torch.tensor([3.0, 10.0]))


def test_linear_cancellation_vs_ties():
    """The core failure mode: equal-and-opposite adapters cancel under averaging."""
    a = torch.tensor([5.0, 5.0, 0.0, 0.0])
    b = torch.tensor([-5.0, -5.0, 0.0, 0.0])

    lin = linear_merge_tensor([a, b])
    assert torch.allclose(lin, torch.zeros(4))

    ties = ties_merge_tensor([a, b], density=1.0)
    # TIES must not collapse to zero: it keeps the elected direction.
    assert ties.norm() > 0
    assert torch.equal(ties.abs(), torch.tensor([5.0, 5.0, 0.0, 0.0]))


def test_ties_dominates_linear_in_magnitude():
    """With no trimming, TIES provably cannot shrink a coordinate more than the
    signed average does: averaging one sign is at least as large in magnitude
    as averaging mixed signs."""
    torch.manual_seed(0)
    a = torch.randn(4096)
    b = -a * 0.9 + 0.1 * torch.randn(4096)

    lin = linear_merge_tensor([a, b])
    ties = ties_merge_tensor([a, b], density=1.0)

    assert (ties.abs() >= lin.abs() - 1e-6).all()
    assert ties.norm() > lin.norm()

    # Every surviving coordinate follows the elected (majority) direction.
    elected = elect_sign([a, b])
    nz = ties != 0
    assert (torch.sign(ties[nz]) == elected[nz]).all()


def test_ties_retains_top_signal_mass_under_trimming():
    """Trimming must concentrate magnitude on the shared task's strongest
    weights instead of smearing it thin, which is the point of top-k retention."""
    torch.manual_seed(0)
    shared = torch.randn(5000)
    a = shared + 0.5 * torch.randn(5000)
    b = shared + 0.5 * torch.randn(5000)

    lin = linear_merge_tensor([a, b])
    ties = ties_merge_tensor([a, b], density=0.2)

    idx = torch.topk(shared.abs(), 1000).indices
    assert ties[idx].abs().sum() > lin[idx].abs().sum()


def test_merge_task_vectors_all_methods():
    torch.manual_seed(0)
    tvs = [
        {"w": torch.randn(32, 32), "b": torch.randn(32)},
        {"w": torch.randn(32, 32), "b": torch.randn(32)},
    ]
    for method in ("ties", "linear", "mean", "sum", "dare", "dare_ties"):
        out = merge_task_vectors(tvs, method=method, density=0.3, drop_rate=0.5)
        assert set(out) == {"w", "b"}
        assert out["w"].shape == (32, 32)
        assert torch.isfinite(out["w"]).all()


def test_dare_zero_drop_equals_mean():
    torch.manual_seed(0)
    tvs = [{"w": torch.randn(128)}, {"w": torch.randn(128)}]
    dare = dare_merge_tensor([t["w"] for t in tvs], drop_rate=0.0)
    mean = linear_merge_tensor([t["w"] for t in tvs])
    assert torch.allclose(dare, mean)


def test_diagnose_reports_conflict_then_resolves_it():
    torch.manual_seed(1)
    tvs = [
        {"w": torch.randn(2000)},
        {"w": -torch.randn(2000)},
        {"w": torch.randn(2000)},
    ]
    d = diagnose_merge(tvs, density=1.0)
    assert d.conflict_before > 0.3
    assert d.conflict_after == 0.0 or d.conflict_after < 1e-6


def test_apply_task_vector():
    base = {"w": torch.zeros(3)}
    tv = {"w": torch.tensor([1.0, 2.0, 3.0])}
    out = apply_task_vector(base, tv, lam=0.5)
    assert torch.allclose(out["w"], torch.tensor([0.5, 1.0, 1.5]))
    assert torch.equal(base["w"], torch.zeros(3))  # input untouched


def test_key_mismatch_raises():
    tvs = [{"a": torch.zeros(1)}, {"b": torch.zeros(1)}]
    try:
        merge_task_vectors(tvs)
    except ValueError as e:
        assert "key mismatch" in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
