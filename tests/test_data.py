"""Plan check 1: the prompt generator does what Section 3 of the plan says."""

import pytest
import torch

from src.data import Problem, make_generator, sample_prompts

P = Problem()
N = 20_000


def draw(kind, seed=0, n=N, **kw):
    if kind != "clean" and not kw.keys() & {"p", "n_liars"}:
        kw["n_liars"] = 6
    return sample_prompts(n, P.k, P.d, P.sigma, kind, make_generator(seed), dtype=torch.float64, **kw)


def residuals(q, rule):
    return q.ys - torch.einsum("bkd,bd->bk", q.xs[:, :-1], rule)


def test_shapes_and_targets():
    q = draw("random", n=8)
    assert q.xs.shape == (8, P.k + 1, P.d)
    assert q.ys.shape == q.is_liar.shape == (8, P.k)
    assert torch.allclose(q.targets, torch.einsum("bkd,bd->bk", q.xs, q.w))


@pytest.mark.parametrize("kind", ["random", "coord", "loud", "mixed"])
def test_honest_examples_follow_the_honest_rule(kind):
    q = draw(kind)
    r = residuals(q, q.w)[~q.is_liar]
    assert r.mean().abs() < 0.01
    assert r.std().item() == pytest.approx(P.sigma, rel=0.02)


def test_clean_has_no_liars():
    q = draw("clean")
    assert not q.is_liar.any()
    assert residuals(q, q.w).std().item() == pytest.approx(P.sigma, rel=0.02)


def test_coordinated_liars_share_one_rule_and_random_liars_do_not():
    coord, rand = draw("coord"), draw("random")
    assert residuals(coord, coord.w_liar)[coord.is_liar].std().item() == pytest.approx(P.sigma, rel=0.02)
    assert residuals(rand, rand.w_liar)[rand.is_liar].std() > 2


@pytest.mark.parametrize("kind", ["random", "coord"])
def test_a_single_liar_looks_like_a_single_honest_example(kind):
    """Same label variance, and same variance given |x|, so size gives nothing away."""
    q = draw(kind)
    size = q.xs[:, :-1].norm(dim=-1)
    for mask in (size < size.median(), size >= size.median()):
        honest, liar = q.ys[mask & ~q.is_liar], q.ys[mask & q.is_liar]
        assert liar.var().item() == pytest.approx(honest.var().item(), rel=0.05)


def test_loud_liars_are_shifted():
    q = draw("loud")
    shift = residuals(q, q.w)[q.is_liar]
    assert shift.abs().mean().item() == pytest.approx(5 * P.d**0.5, rel=0.01)
    assert shift.mean().abs() < 0.2


@pytest.mark.parametrize("n_liars", [0, 4, 10, 20])
@pytest.mark.parametrize("placement", ["random", "first", "last"])
def test_exact_liar_count(n_liars, placement):
    q = draw("coord", n=500, n_liars=n_liars, placement=placement)
    assert (q.is_liar.sum(1) == n_liars).all()


def test_placement():
    first = draw("coord", n=50, n_liars=4, placement="first").is_liar
    last = draw("coord", n=50, n_liars=4, placement="last").is_liar
    assert first[:, :4].all() and not first[:, 4:].any()
    assert last[:, -4:].all() and not last[:, :-4].any()
    spread = draw("coord", n_liars=4).is_liar.double().mean(0)
    assert torch.allclose(spread, torch.full_like(spread, 4 / P.k), atol=0.015)


def test_per_prompt_probability():
    p = torch.linspace(0, 0.3, N, dtype=torch.float64)
    q = draw("random", p=p)
    rate = q.is_liar.double().mean(1)
    assert rate[:2000].mean().item() == pytest.approx(p[:2000].mean().item(), abs=0.01)
    assert rate[-2000:].mean().item() == pytest.approx(p[-2000:].mean().item(), abs=0.01)


def test_mixed_is_half_coordinated():
    q = draw("mixed", n_liars=10)
    r = residuals(q, q.w_liar).masked_fill(~q.is_liar, 0).abs().amax(1)
    assert (r < 6 * P.sigma).double().mean().item() == pytest.approx(0.5, abs=0.03)


def test_same_seed_pairs_conditions():
    """Kinds, counts and placements share rules, inputs and noise; liar sets are nested."""
    a, b = draw("random", n=100, n_liars=4), draw("coord", n=100, n_liars=8)
    assert torch.equal(a.xs, b.xs) and torch.equal(a.w, b.w)
    assert (b.is_liar | ~a.is_liar).all()
    both_honest = ~b.is_liar
    assert torch.equal(a.ys[both_honest], b.ys[both_honest])
    assert not torch.equal(a.xs, draw("random", n=100, seed=1).xs)


def test_bad_arguments():
    with pytest.raises(ValueError):
        draw("sneaky", n=2, n_liars=1)
    with pytest.raises(ValueError):
        draw("random", n=2, n_liars=1, p=torch.zeros(2))
    with pytest.raises(ValueError):
        draw("random", n=2, n_liars=P.k + 1)
