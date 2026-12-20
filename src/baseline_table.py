"""Tune the classical baselines on validation prompts and tabulate their error.

    python -m src.baseline_table

Uses the validation split only; the test split stays untouched until settings are frozen.
Writes results/baseline_settings.json and results/baseline_table_val.csv.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from src import baselines as B
from src.data import VAL_SEED, Problem, evaluation_prompts, make_generator

DELTAS = (0.1, 0.25, 0.5, 1.0, 2.0)
EM_RATES = (0.1, 0.2, 0.3)
FRACTIONS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
TUNE_FRACTIONS = (0.1, 0.2, 0.3)  # the range the transformers are trained on
EM_SEED = 123                     # EM's random starts, separate from the data seeds


def load(problem, kind, fraction, n_prompts, device):
    return evaluation_prompts(VAL_SEED, n_prompts, problem, kind, device, n_liars=round(fraction * problem.k))


def score(prompts, w_hat, problem):
    err = B.normalized_error(B.predict(w_hat, prompts.xs[:, -1]), prompts.targets[:, -1], problem.d)
    return err.mean().item(), (err.std() / len(err) ** 0.5).item()


def run_em(prompts, problem, rate, kind):
    generator = make_generator(EM_SEED)
    return B.em(prompts.xs[:, :-1], prompts.ys, problem.sigma, rate, kind, generator=generator)


def tune(problem, n_prompts, device):
    """Pick one setting per method by mean validation error over TUNE_FRACTIONS."""
    data = {(kind, f): load(problem, kind, f, n_prompts, device)
            for kind in ("random", "coord") for f in TUNE_FRACTIONS}

    def mean_error(fit, kinds):
        return sum(score(data[kind, f], fit(data[kind, f]), problem)[0]
                   for kind in kinds for f in TUNE_FRACTIONS) / (len(kinds) * len(TUNE_FRACTIONS))

    searches = {"huber_delta": {
        delta: mean_error(lambda q: B.huber(q.xs[:, :-1], q.ys, problem.sigma, delta),
                          ("random", "coord")) for delta in DELTAS}}
    for kind in ("random", "coord"):
        searches[f"em_{kind}_rate"] = {
            rate: mean_error(lambda q: run_em(q, problem, rate, kind), (kind,)) for rate in EM_RATES}

    settings = {name: min(errors, key=errors.get) for name, errors in searches.items()}
    return settings, searches


def build_table(problem, settings, n_prompts, device):
    rows = []
    for kind in ("random", "coord", "loud"):
        for fraction in FRACTIONS:
            q = load(problem, kind, fraction, n_prompts, device)
            xs, ys = q.xs[:, :-1], q.ys
            estimates = {
                "ols": B.ols(xs, ys),
                "ridge": B.ridge(xs, ys, problem.sigma),
                "huber": B.huber(xs, ys, problem.sigma, settings["huber_delta"]),
                "em_random": run_em(q, problem, settings["em_random_rate"], "random"),
                "em_coord": run_em(q, problem, settings["em_coord_rate"], "coord"),
                "oracle": B.oracle(xs, ys, problem.sigma, q.is_liar),
            }
            for method, w_hat in estimates.items():
                error, stderr = score(q, w_hat, problem)
                rows.append(dict(kind=kind, fraction=fraction, method=method,
                                 error=error, stderr=stderr, n_prompts=n_prompts))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-prompts", type=int, default=10_000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    problem = Problem()
    settings, searches = tune(problem, args.n_prompts, args.device)
    print("validation search:", json.dumps(searches, indent=2))
    print("chosen:", settings)

    table = build_table(problem, settings, args.n_prompts, args.device)
    args.out.mkdir(exist_ok=True)
    (args.out / "baseline_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    table.to_csv(args.out / "baseline_table_val.csv", index=False)
    wide = table.pivot(index=["kind", "fraction"], columns="method", values="error")
    print(wide[["ols", "ridge", "huber", "em_random", "em_coord", "oracle"]].round(3).to_string())


if __name__ == "__main__":
    main()
