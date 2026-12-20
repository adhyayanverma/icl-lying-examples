"""Experiments E5 and E7: does the model really discount liars, and how does it fail?

    python -m src.influence                 # validation split
    python -m src.influence --split test    # once, after settings are frozen

E5  The influence of example i is the mean over queries of |d prediction / d y_i|. If a method
    discounts liars, their influence is lower than that of honest examples. The AUROC measures
    how well low influence identifies liars: 0.5 is chance, 1 is perfect.
E7  With coordinated liars, each prompt's predictions are fitted as a (w.x) + b (w'.x).
    a near 0.5 on a 50/50 prompt means the method hedges; a near 0 or 1 means it picks a side.
    The worst prompts are also compared with the rest.

Covers the four training regimes, the depth models and the size-test models. Writes influence_by_position.csv,
influence.csv, influence_hist.csv, sides.csv, sides_hist.csv and worst.csv to results/<split>/.
"""

import argparse

import torch

from src import baselines as B
from src.data import make_generator
from src.evaluate import (DEPTHS, EM_SEED, PROBLEM, REGIMES, SIZE_TEST, SPLITS, add_common_arguments, draw,
                          load_models, load_settings, model_predictions, write_csv)

N_QUERIES = 32
CLASSICAL = ("ridge", "huber", "em_random", "em_coord", "oracle")
MODELS = tuple(dict.fromkeys((*REGIMES, *DEPTHS.values(), *SIZE_TEST)))  # each name once, in this order


def draw_queries(split, n_prompts, device):
    """(n_prompts, N_QUERIES, d) fresh queries, independent of the prompts themselves."""
    queries = torch.randn(n_prompts, N_QUERIES, PROBLEM.d, dtype=torch.float64,
                          generator=make_generator(10_000 + SPLITS[split]))
    return queries.to(device)  # drawn on the CPU so every machine gets the same queries


# ---------------------------------------------------------------- predictions at many queries

def with_queries(xs, ys, queries):
    """Repeat each context once per query, replacing the final x."""
    n, q, d = queries.shape
    contexts = xs[:, :-1].repeat_interleave(q, 0)
    return torch.cat([contexts, queries.reshape(n * q, 1, d)], 1), ys.repeat_interleave(q, 0)


def classical_fit(method, settings):
    """A function (xs, ys, is_liar) -> estimated rule for one classical method."""
    sigma = PROBLEM.sigma
    if method == "ridge":
        return lambda xs, ys, liar: B.ridge(xs, ys, sigma)
    if method == "huber":
        return lambda xs, ys, liar: B.huber(xs, ys, sigma, settings["huber_delta"])
    if method == "oracle":
        return lambda xs, ys, liar: B.oracle(xs, ys, sigma, liar)
    kind = method.removeprefix("em_")
    return lambda xs, ys, liar: B.em(xs, ys, sigma, settings[f"em_{kind}_rate"], kind,
                                     generator=make_generator(EM_SEED))


def model_multi_query(model, prompts, queries, chunk=100):
    """Transformer predictions at each query, (n, q)."""
    out = []
    for xs, ys, qs in zip(prompts.xs.split(chunk), prompts.ys.split(chunk), queries.split(chunk)):
        x, y = with_queries(xs, ys, qs)
        with torch.no_grad():
            out.append(model(x.float(), y.float())[:, -1].view(qs.shape[:2]))
    return torch.cat(out).double()


# ---------------------------------------------------------------- influence

def model_influence(model, prompts, queries, chunk=20):
    """Mean over queries of |d prediction / d y_i| for a transformer, (n, k).

    Backpropagation keeps every activation, so ``chunk`` (prompts at a time, each repeated
    once per query) is small enough for a 6 GB GPU.
    """
    out = []
    for xs, ys, qs in zip(prompts.xs.split(chunk), prompts.ys.split(chunk), queries.split(chunk)):
        x, y = with_queries(xs, ys, qs)
        y = y.float().requires_grad_()
        # Rows do not interact, so the gradient of the sum holds each row's own gradient.
        grad, = torch.autograd.grad(model(x.float(), y)[:, -1].sum(), y)
        out.append(grad.view(*qs.shape[:2], -1).abs().mean(1))
    return torch.cat(out).double()


def classical_influence(fit, prompts, queries, chunk=100):
    """The same quantity for a method that estimates a rule w(y): |query . dw/dy_i|."""
    out = []
    for xs, ys, liar, qs in zip(prompts.xs.split(chunk), prompts.ys.split(chunk),
                                prompts.is_liar.split(chunk), queries.split(chunk)):
        ys = ys.clone().requires_grad_()
        w_hat = fit(xs[:, :-1], ys, liar)
        jacobian = torch.stack([torch.autograd.grad(w_hat[:, j].sum(), ys, retain_graph=True)[0]
                                for j in range(w_hat.shape[1])], 1)  # (n, d, k)
        out.append((qs @ jacobian).abs().mean(1).detach())
    return torch.cat(out)


def auroc(influence, is_liar):
    """Chance that a random liar has lower influence than a random honest example."""
    scores, liar = -influence.flatten(), is_liar.flatten()
    values, inverse, counts = scores.unique(return_inverse=True, return_counts=True)
    last = counts.cumsum(0).double()
    ranks = (last - (counts - 1) / 2)[inverse]  # tied scores share their average rank
    n_liar, n_honest = liar.sum().item(), (~liar).sum().item()
    return (ranks[liar].sum().item() - n_liar * (n_liar + 1) / 2) / (n_liar * n_honest)


def histogram_rows(values, edges, **labels):
    """Share of values per bin; values outside the range go to the end bins."""
    counts = torch.histc(values.double().clamp(edges[0], edges[1]), edges[2], edges[0], edges[1])
    width = (edges[1] - edges[0]) / edges[2]
    return [{**labels, "bin_low": round(edges[0] + i * width, 6), "bin_high": round(edges[0] + (i + 1) * width, 6),
             "share": c.item() / len(values)} for i, c in enumerate(counts)]


def influence_by_position(split, models, device, n_prompts=1000):
    """Influence of each position on clean prompts. Ridge's is flat; a model that ignores part
    of its prompt shows up here."""
    prompts, queries = draw(split, "clean", 0, n_prompts, device), draw_queries(split, n_prompts, device)
    results = {key: model_influence(model, prompts, queries) for key, model in models.items()}
    results["ridge", None] = classical_influence(classical_fit("ridge", {}), prompts, queries)
    return [{"method": method, "seed": seed, "position": i + 1, "influence": v}
            for (method, seed), s in results.items() for i, v in enumerate(s.mean(0).tolist())]


def influence_experiment(split, models, settings, device, n_prompts=1000, n_liars=4):
    rows, hist = [], []
    queries = draw_queries(split, n_prompts, device)
    for kind in ("random", "coord", "loud"):
        prompts = draw(split, kind, n_liars, n_prompts, device)
        results = {key: model_influence(model, prompts, queries) for key, model in models.items()}
        results |= {(m, None): classical_influence(classical_fit(m, settings), prompts, queries)
                    for m in CLASSICAL}
        for (method, seed), s in results.items():
            labels = {"method": method, "seed": seed, "kind": kind}
            liars, honest = s[prompts.is_liar], s[~prompts.is_liar]
            rows.append({**labels, "auroc": auroc(s, prompts.is_liar), "liar_influence": liars.mean().item(),
                         "honest_influence": honest.mean().item(), "n_prompts": n_prompts, "n_liars": n_liars})
            for group, values in (("liar", liars), ("honest", honest)):
                hist += histogram_rows(values, (0.0, 0.4, 40), **labels, group=group)
    return rows, hist


# ---------------------------------------------------------------- failure cases

def fit_sides(predictions, queries, w, w_liar):
    """Least-squares (a, b) in  prediction = a (w.x) + b (w'.x), per prompt, with R^2."""
    design = torch.stack([(queries @ w.unsqueeze(-1)).squeeze(-1),
                          (queries @ w_liar.unsqueeze(-1)).squeeze(-1)], -1)  # (n, q, 2)
    coefficients = B.ols(design, predictions)
    residual = predictions - (design @ coefficients.unsqueeze(-1)).squeeze(-1)
    r2 = 1 - residual.square().sum(1) / predictions.square().sum(1)
    return coefficients[:, 0], coefficients[:, 1], r2


def sides_experiment(split, models, settings, device, n_prompts=2000):
    rows, hist = [], []
    queries = draw_queries(split, n_prompts, device)
    for n_liars in (8, 10, 12):
        prompts = draw(split, "coord", n_liars, n_prompts, device)
        results = {key: model_multi_query(model, prompts, queries) for key, model in models.items()}
        for m in CLASSICAL:
            w_hat = classical_fit(m, settings)(prompts.xs[:, :-1], prompts.ys, prompts.is_liar)
            results[m, None] = (queries @ w_hat.unsqueeze(-1)).squeeze(-1)
        for (method, seed), predictions in results.items():
            a, b, r2 = fit_sides(predictions, queries, prompts.w, prompts.w_liar)
            labels = {"method": method, "seed": seed, "n_liars": n_liars}
            between = ((a > 0.25) & (a < 0.75)).double().mean().item()
            rows.append({**labels, "mean_a": a.mean().item(), "mean_b": b.mean().item(),
                         "share_between": between, "share_honest": (a >= 0.75).double().mean().item(),
                         "share_liar": (a <= 0.25).double().mean().item(),
                         "median_r2": r2.median().item(), "n_prompts": n_prompts})
            hist += histogram_rows(a, (-0.5, 1.5, 40), **labels)
    return rows, hist


def worst_experiment(split, models, device, n_prompts=10_000, n_liars=6, share=0.01):
    """Compare the 1% of prompts with the highest error against all the others."""
    rows = []
    for kind in ("random", "coord"):
        prompts = draw(split, kind, n_liars, n_prompts, device)
        xs = prompts.xs[:, :-1]
        honest = (~prompts.is_liar).double()
        honest_gram = (honest.unsqueeze(-1) * xs).transpose(1, 2) @ xs
        honest_value = (xs @ prompts.w.unsqueeze(-1)).squeeze(-1)
        believable = ((prompts.ys - honest_value).abs() < 2 * PROBLEM.sigma) & prompts.is_liar
        oracle = B.predict(B.oracle(xs, prompts.ys, PROBLEM.sigma, prompts.is_liar), prompts.xs[:, -1])
        traits = {
            "query_norm": prompts.xs[:, -1].norm(dim=1),
            "rule_norm": prompts.w.norm(dim=1),
            "weakest_honest_direction": torch.linalg.eigvalsh(honest_gram.cpu())[:, 0].to(xs.device),
            "liars_that_look_honest": believable.sum(1).double(),
            "oracle_error": B.normalized_error(oracle, prompts.targets[:, -1], PROBLEM.d),
        }
        if kind == "coord":
            traits["rule_distance"] = (prompts.w - prompts.w_liar).norm(dim=1)
        for (method, seed), model in models.items():
            errors = B.normalized_error(model_predictions(model, prompts)[:, -1], prompts.targets[:, -1], PROBLEM.d)
            worst = torch.zeros(n_prompts, dtype=torch.bool, device=errors.device)
            worst[errors.topk(round(share * n_prompts)).indices] = True
            labels = {"method": method, "seed": seed, "kind": kind}
            for trait, values in {"error": errors, **traits}.items():
                rows.append({**labels, "trait": trait, "worst": values[worst].mean().item(),
                             "rest": values[~worst].mean().item()})
            rows.append({**labels, "trait": "share_of_total_error",
                         "worst": (errors[worst].sum() / errors.sum()).item(),
                         "rest": (errors[~worst].sum() / errors.sum()).item()})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_arguments(parser)
    args = parser.parse_args()
    folder = args.out / args.split
    if args.split == "test" and (folder / "influence.csv").exists() and not args.overwrite:
        write_csv([], folder / "influence.csv", False)

    models, settings = load_models(MODELS, args.device), load_settings()
    print("influence", flush=True)
    write_csv(influence_by_position(args.split, models, args.device), folder / "influence_by_position.csv", args.overwrite)
    rows, hist = influence_experiment(args.split, models, settings, args.device)
    write_csv(rows, folder / "influence.csv", args.overwrite)
    write_csv(hist, folder / "influence_hist.csv", args.overwrite)
    print("picking sides", flush=True)
    rows, hist = sides_experiment(args.split, models, settings, args.device)
    write_csv(rows, folder / "sides.csv", args.overwrite)
    write_csv(hist, folder / "sides_hist.csv", args.overwrite)
    print("worst prompts", flush=True)
    write_csv(worst_experiment(args.split, models, args.device), folder / "worst.csv", args.overwrite)


if __name__ == "__main__":
    main()
