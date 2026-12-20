"""Plan check 5, plus checks on the evaluation and failure-analysis code."""

import pytest
import torch

from src import baselines as B
from src.data import make_generator
from src.evaluate import PROBLEM as P
from src.evaluate import draw, model_predictions, summarize, write_csv
from src.influence import (N_QUERIES, auroc, classical_fit, classical_influence, draw_queries, fit_sides,
                           histogram_rows, model_influence, model_multi_query)
from src.model import InContextTransformer

SETTINGS = {"huber_delta": 0.25, "em_random_rate": 0.1, "em_coord_rate": 0.1}


def setup(kind="random", n_liars=4, n=400):
    return draw("val", kind, n_liars, n, "cpu"), draw_queries("val", n, "cpu")


def random_model():
    torch.manual_seed(0)
    return InContextTransformer(P.d, P.k, layers=2, width=32, heads=4).eval().requires_grad_(False)


# Values from Section 7 (E5) of the plan, produced by a separate NumPy finite-difference script.
@pytest.mark.parametrize("method,kind,expected", [
    ("ridge", "random", 0.50), ("ridge", "coord", 0.50),
    ("huber", "random", 0.84), ("huber", "coord", 0.82),
    ("oracle", "random", 1.00), ("oracle", "coord", 1.00),
])
def test_influence_matches_known_answers(method, kind, expected):
    prompts, queries = setup(kind)
    influence = classical_influence(classical_fit(method, SETTINGS), prompts, queries)
    assert auroc(influence, prompts.is_liar) == pytest.approx(expected, abs=0.03)


@pytest.mark.parametrize("method", ["ridge", "huber", "em_random", "em_coord"])
def test_classical_influence_matches_finite_differences(method):
    prompts, queries = setup(n=20)
    fit = classical_fit(method, SETTINGS)
    exact = classical_influence(fit, prompts, queries)
    step = 1e-5
    for i in (0, 11):
        shift = torch.zeros_like(prompts.ys)
        shift[:, i] = step
        up, down = (fit(prompts.xs[:, :-1], prompts.ys + s, prompts.is_liar) for s in (shift, -shift))
        numeric = (queries @ ((up - down) / (2 * step)).unsqueeze(-1)).squeeze(-1).abs().mean(1)
        # A prompt can sit exactly on a switching point, so allow a rare disagreement.
        assert ((exact[:, i] - numeric).abs() < 1e-3).double().mean() >= 0.95


def test_model_influence_matches_finite_differences():
    prompts, queries = setup(n=6)
    model = random_model().double()

    class AsFloat:  # the pipeline feeds float32; run the model itself in float64 for precision
        def __call__(self, x, y):
            return model(x.double(), y.double())

    exact = model_influence(AsFloat(), prompts, queries, chunk=4)
    step = 0.01
    for i in (0, 19):
        shift = torch.zeros_like(prompts.ys)
        shift[:, i] = step
        up, down = (model_multi_query(AsFloat(), prompts._replace(ys=prompts.ys + s), queries)
                    for s in (shift, -shift))
        numeric = ((up - down) / (2 * step)).abs().mean(1)
        assert torch.allclose(exact[:, i], numeric, rtol=0.02, atol=1e-5)


def test_multi_query_agrees_with_the_single_query_path():
    prompts, queries = setup(n=10)
    model = random_model()
    queries[:, 0] = prompts.xs[:, -1]
    assert torch.allclose(model_multi_query(model, prompts, queries, chunk=3)[:, 0],
                          model_predictions(model, prompts)[:, -1], atol=1e-5)


def test_auroc():
    liar = torch.tensor([[True, True, False, False]])
    assert auroc(torch.tensor([[0.1, 0.2, 0.3, 0.4]]), liar) == 1.0
    assert auroc(torch.tensor([[0.4, 0.3, 0.2, 0.1]]), liar) == 0.0
    assert auroc(torch.tensor([[0.5, 0.5, 0.5, 0.5]]), liar) == 0.5


def test_sides_recovers_known_mixtures():
    prompts, queries = setup("coord", 10, 200)
    for a, b in ((1.0, 0.0), (0.5, 0.5), (0.0, 1.0)):
        blend = a * prompts.w + b * prompts.w_liar
        got_a, got_b, r2 = fit_sides((queries @ blend.unsqueeze(-1)).squeeze(-1), queries, prompts.w, prompts.w_liar)
        assert torch.allclose(got_a, torch.full_like(got_a, a), atol=1e-6)
        assert torch.allclose(got_b, torch.full_like(got_b, b), atol=1e-6)
        assert r2.min() > 0.999


def test_plan_reference_errors_for_hedging_and_picking_a_side():
    prompts = draw("val", "coord", 10, 50_000, "cpu")
    for a, expected in ((1.0, 0.0), (0.5, 0.5), (0.0, 2.0)):
        blend = a * prompts.w + (1 - a) * prompts.w_liar
        errors = B.normalized_error(B.predict(blend, prompts.xs[:, -1]), prompts.targets[:, -1], P.d)
        assert errors.mean().item() == pytest.approx(expected, abs=0.05)


def test_order_free_methods_have_flat_position_results():
    """The same examples in any order give the same fit, so only which examples lie matters."""
    first, last = (draw("val", "coord", 6, 20_000, "cpu", placement) for placement in ("first", "last"))
    assert torch.equal(first.xs, last.xs)
    errors = [B.normalized_error(B.predict(B.ridge(q.xs[:, :-1], q.ys, P.sigma), q.xs[:, -1]),
                                 q.targets[:, -1], P.d).mean().item() for q in (first, last)]
    assert errors[0] == pytest.approx(errors[1], rel=0.05)


def test_bootstrap_interval():
    errors = torch.randn(5000, dtype=torch.float64, generator=make_generator(0)) + 3
    s = summarize(errors)
    assert s["ci_low"] < s["error"] < s["ci_high"]
    assert s["ci_high"] - s["ci_low"] == pytest.approx(2 * 1.96 / 5000**0.5, rel=0.15)


def test_evaluation_draws_do_not_depend_on_the_device():
    """Prompts, queries and EM's random starts come from the CPU, so a GPU gives the same ones."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU to compare with")
    cpu, gpu = (draw("val", "coord", 6, 200, device) for device in ("cpu", "cuda"))
    assert gpu.xs.is_cuda
    assert all(torch.equal(a, b.cpu()) for a, b in zip(cpu, gpu))
    assert torch.equal(draw_queries("val", 200, "cpu"), draw_queries("val", 200, "cuda").cpu())
    fits = [B.em(q.xs[:, :-1], q.ys, P.sigma, 0.1, "coord", generator=make_generator(7)).cpu() for q in (cpu, gpu)]
    assert ((fits[0] - fits[1]).abs().amax(1) < 1e-6).double().mean() >= 0.99


def test_depth_figure_draws_from_small_tables():
    import pandas as pd

    from src.plots import DEPTH_OF, figure6

    conditions = (("coord", 0.3), ("random", 0.3), ("clean", 0.0))
    errors = [{"method": m, "seed": s, "kind": kind, "fraction": f, "error": 0.2 / n, "layers": n}
              for m, n in DEPTH_OF.items() for s in (0, 1) for kind, f in conditions]
    errors += [{"method": "huber", "seed": None, "kind": kind, "fraction": f, "error": 0.05, "layers": None}
               for kind, f in conditions]
    detection = [{"method": m, "seed": 0, "kind": kind, "auroc": 0.7}
                 for m in (*DEPTH_OF, "huber", "clean") for kind in ("coord", "random", "loud")]
    fig = figure6({"depth": pd.DataFrame(errors), "influence": pd.DataFrame(detection)})
    assert len(fig.axes) == 2
    assert [len(ax.lines) for ax in fig.axes] == [6, 5]  # a model line and a Huber line per condition; chance


def test_histogram_keeps_every_value():
    rows = histogram_rows(torch.tensor([-9.0, 0.05, 0.95, 9.0]), (0.0, 1.0, 10))
    assert len(rows) == 10 and sum(r["share"] for r in rows) == pytest.approx(1)
    assert rows[0]["share"] == rows[-1]["share"] == 0.5


def test_test_results_are_protected(tmp_path):
    path = tmp_path / "test" / "x.csv"
    write_csv([{"a": 1}], path, overwrite=False)
    with pytest.raises(SystemExit):
        write_csv([{"a": 2}], path, overwrite=False)
    write_csv([{"a": 2}], path, overwrite=True)
    assert N_QUERIES == 32
