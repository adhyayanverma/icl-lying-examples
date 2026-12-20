"""Plan checks 3 and 4: the classical baselines are correct and ignore example order."""

import pytest
import torch

from src import baselines as B
from src.data import Problem, make_generator, sample_prompts

P = Problem()
S = P.sigma


def draw(kind, n_liars, n=3000, seed=0, sigma=S):
    q = sample_prompts(n, P.k, P.d, sigma, kind, make_generator(seed),
                       n_liars=n_liars, dtype=torch.float64)
    return q, q.xs[:, :-1], q.ys


def rule_error(w_hat, w):
    """Error averaged over all possible queries; less noisy than using one query."""
    return ((w_hat - w) ** 2).sum(-1).mean().item() / P.d


def fit(name, xs, ys, q, kind):
    if name == "em":
        return B.em(xs, ys, S, 0.2, kind, generator=make_generator(0))
    return {"ridge": lambda: B.ridge(xs, ys, S),
            "huber": lambda: B.huber(xs, ys, S, 0.25),
            "oracle": lambda: B.oracle(xs, ys, S, q.is_liar)}[name]()


def test_weighted_ridge_matches_direct_solution():
    q, xs, ys = draw("random", 4, n=5)
    weights = torch.rand(5, P.k, dtype=torch.float64)
    got = B.weighted_ridge(xs, ys, weights, 0.3)
    for i in range(5):
        D = torch.diag(weights[i])
        want = torch.linalg.solve(xs[i].T @ D @ xs[i] + 0.3 * torch.eye(P.d, dtype=torch.float64),
                                  xs[i].T @ D @ ys[i])
        assert torch.allclose(got[i], want)


def test_ols_recovers_the_rule_without_noise():
    q, xs, ys = draw("clean", 0, n=50, sigma=0.0)
    assert torch.allclose(B.ols(xs, ys), q.w)
    # Fewer examples than dimensions: still fits the examples it has.
    short = B.ols(xs[:, :3], ys[:, :3])
    assert torch.allclose(torch.einsum("bkd,bd->bk", xs[:, :3], short), ys[:, :3])


def test_oracle_equals_ridge_without_liars():
    q, xs, ys = draw("random", 0, n=100)
    assert torch.allclose(B.oracle(xs, ys, S, q.is_liar), B.ridge(xs, ys, S))


def test_huber_with_huge_delta_is_ridge():
    _, xs, ys = draw("random", 6, n=100)
    assert torch.allclose(B.huber(xs, ys, S, 1e6), B.ridge(xs, ys, S))


def test_huber_solves_its_own_optimality_condition():
    """At the Huber optimum: sum_i clip(r_i, +-delta) x_i = lam w."""
    _, xs, ys = draw("random", 4, n=200)
    w = B.huber(xs, ys, S, 0.25, iters=500)
    r = ys - torch.einsum("bkd,bd->bk", xs, w)
    gap = torch.einsum("bk,bkd->bd", r.clamp(-0.25, 0.25), xs) - S**2 * w
    assert gap.abs().max() < 1e-3


# Errors from Section 5 of the plan, produced by a separate NumPy implementation.
REFERENCE = [
    ("random", 2, dict(ridge=0.088, huber=0.009, em=0.006, oracle=0.005)),
    ("random", 4, dict(ridge=0.196, huber=0.022, em=0.008, oracle=0.006)),
    ("random", 6, dict(ridge=0.287, huber=0.076, em=0.016, oracle=0.008)),
    ("random", 8, dict(ridge=0.420, huber=0.198, em=0.054, oracle=0.010)),
    ("coord", 2, dict(ridge=0.092, huber=0.009, em=0.007, oracle=0.005)),
    ("coord", 4, dict(ridge=0.189, huber=0.023, em=0.009, oracle=0.006)),
    ("coord", 6, dict(ridge=0.337, huber=0.125, em=0.017, oracle=0.008)),
    ("coord", 8, dict(ridge=0.501, huber=0.392, em=0.079, oracle=0.010)),
]


@pytest.mark.parametrize("kind,n_liars,expected", REFERENCE)
def test_matches_the_plan(kind, n_liars, expected):
    q, xs, ys = draw(kind, n_liars)
    for name, want in expected.items():
        got = rule_error(fit(name, xs, ys, q, kind), q.w)
        assert got == pytest.approx(want, rel=0.25, abs=0.004), name


@pytest.mark.parametrize("kind", ["random", "coord"])
def test_methods_rank_as_expected(kind):
    q, xs, ys = draw(kind, 6)
    e = {name: rule_error(fit(name, xs, ys, q, kind), q.w) for name in ("ridge", "huber", "em", "oracle")}
    assert e["oracle"] < e["em"] < e["huber"] < e["ridge"]


@pytest.mark.parametrize("name", ["ridge", "huber", "oracle"])
def test_example_order_does_not_matter(name):
    q, xs, ys = draw("coord", 6, n=200)
    perm = torch.randperm(P.k, generator=make_generator(0))
    shuffled = q._replace(is_liar=q.is_liar[:, perm])
    assert torch.allclose(fit(name, xs, ys, q, "coord"),
                          fit(name, xs[:, perm], ys[:, perm], shuffled, "coord"), atol=1e-8)


def test_em_is_reproducible_and_chunking_is_consistent():
    _, xs, ys = draw("coord", 4, n=300)
    a = B.em(xs, ys, S, 0.2, "coord", generator=make_generator(7))
    assert torch.equal(a, B.em(xs, ys, S, 0.2, "coord", generator=make_generator(7)))
    b = B.em(xs, ys, S, 0.2, "coord", generator=make_generator(7), chunk=100)
    assert ((a - b).abs().amax(1) < 1e-3).double().mean() > 0.9


def test_error_scale():
    q, *_ = draw("clean", 0, n=50_000)
    zero = torch.zeros(50_000, dtype=torch.float64)
    assert B.normalized_error(zero, q.targets[:, -1], P.d).mean().item() == pytest.approx(1.0, rel=0.05)
