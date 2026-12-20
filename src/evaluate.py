"""Experiments E1-E4 and E6: prediction error under different liars.

    python -m src.evaluate                                  # everything, validation split
    python -m src.evaluate --only clean_curve position
    python -m src.evaluate --split test                     # once, after settings are frozen

Every method is scored on the same prompts. Models that are not trained yet are skipped with
a notice. Writes one CSV per experiment to results/<split>/, one row per method, seed and
condition.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from src import baselines as B
from src.data import TEST_SEED, VAL_SEED, Problem, evaluation_prompts, make_generator
from src.train import build_model

REGIMES = ("clean", "random", "coord", "mixed")
DEPTHS = {1: "mixed_depth1", 2: "mixed_depth2", 4: "mixed", 8: "mixed_depth8"}
# The 8-layer model again with twice the parameters (wide), twice the training steps (long), or both.
SIZE_TEST = ("mixed_depth8", "mixed_depth8_wide", "mixed_depth8_long", "mixed_depth8_wide_long")
ABLATION_CONDITIONS = (("clean", 0.0), ("random", 0.2), ("random", 0.3), ("coord", 0.2), ("coord", 0.3))
SEEDS = (0, 1, 2)
SPLITS = {"val": VAL_SEED, "test": TEST_SEED}
FRACTIONS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
EM_SEED = 123  # EM's random starts, separate from the data seeds

PROBLEM = Problem()


# ---------------------------------------------------------------- loading and predicting

def load_models(names, device, checkpoint_root=Path("checkpoints")):
    """{(name, seed): model} for every finished run among ``names``."""
    models = {}
    for name in names:
        for seed in SEEDS:
            path = Path(checkpoint_root) / f"{name}_seed{seed}" / "final.pt"
            if not path.exists():
                print(f"  not trained yet, skipping: {name} seed {seed}", flush=True)
                continue
            saved = torch.load(path, map_location=device)
            model = build_model(saved["config"], PROBLEM).to(device)
            model.load_state_dict(saved["model"])
            models[name, seed] = model.eval().requires_grad_(False)
    return models


def draw(split, kind, n_liars, n_prompts, device, placement="random"):
    return evaluation_prompts(SPLITS[split], n_prompts, PROBLEM, kind, device, n_liars, placement)


@torch.no_grad()
def model_predictions(model, prompts, chunk=2500):
    """Predictions at every x position, (batch, k+1)."""
    return torch.cat([model(x.float(), y.float()) for x, y in
                      zip(prompts.xs.split(chunk), prompts.ys.split(chunk))]).double()


def load_settings(path=Path("results/baseline_settings.json")):
    """Baseline settings chosen on validation prompts by src.baseline_table."""
    return json.loads(Path(path).read_text())


def classical_rules(prompts, settings):
    """{method: estimated rule (batch, d)} for every classical baseline."""
    xs, ys, sigma = prompts.xs[:, :-1], prompts.ys, PROBLEM.sigma

    def run_em(kind):
        return B.em(xs, ys, sigma, settings[f"em_{kind}_rate"], kind, generator=make_generator(EM_SEED))

    return {
        "ridge": B.ridge(xs, ys, sigma),
        "huber": B.huber(xs, ys, sigma, settings["huber_delta"]),
        "em_random": run_em("random"),
        "em_coord": run_em("coord"),
        "oracle": B.oracle(xs, ys, sigma, prompts.is_liar),
    }


# ---------------------------------------------------------------- scoring

def summarize(errors, resamples=1000):
    """Mean of per-prompt errors with a 95% bootstrap interval over prompts."""
    generator = make_generator(0)  # CPU draws, so the interval does not depend on the graphics card
    n = len(errors)
    means = torch.cat([errors[torch.randint(n, (100, n), generator=generator).to(errors.device)].mean(1)
                       for _ in range(resamples // 100)])
    low, high = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=means.dtype, device=means.device))
    return {"error": errors.mean().item(), "ci_low": low.item(), "ci_high": high.item(), "n_prompts": n}


def score_everything(prompts, models, settings, **condition):
    """Rows for all models and baselines at the query position."""
    target = prompts.targets[:, -1]
    rows = []
    for (name, seed), model in models.items():
        errors = B.normalized_error(model_predictions(model, prompts)[:, -1], target, PROBLEM.d)
        rows.append({"method": name, "seed": seed, **condition, **summarize(errors)})
    if settings is not None:
        for method, w_hat in classical_rules(prompts, settings).items():
            errors = B.normalized_error(B.predict(w_hat, prompts.xs[:, -1]), target, PROBLEM.d)
            rows.append({"method": method, "seed": None, **condition, **summarize(errors)})
    return rows


# ---------------------------------------------------------------- experiments

def clean_curve(split, n_prompts, device, settings):
    """E1: error against the number of clean examples, next to ridge and OLS."""
    prompts = draw(split, "clean", 0, n_prompts, device)
    rows = []
    for (name, seed), model in load_models(["clean"], device).items():
        errors = B.normalized_error(model_predictions(model, prompts), prompts.targets, PROBLEM.d)
        rows += [{"method": name, "seed": seed, "n_examples": n, **summarize(errors[:, n])}
                 for n in range(PROBLEM.k + 1)]
    for n in range(PROBLEM.k + 1):
        xs, ys = prompts.xs[:, :n], prompts.ys[:, :n]
        zero = torch.zeros_like(prompts.w)  # both methods predict zero without examples
        fits = {"ridge": B.ridge(xs, ys, PROBLEM.sigma) if n else zero, "ols": B.ols(xs, ys) if n else zero}
        for method, w_hat in fits.items():
            errors = B.normalized_error(B.predict(w_hat, prompts.xs[:, n]), prompts.targets[:, n], PROBLEM.d)
            rows.append({"method": method, "seed": None, "n_examples": n, **summarize(errors)})
    return rows


def fraction(split, n_prompts, device, settings):
    """E2 and E3: every regime and baseline, every liar type, 0-60% liars."""
    models = load_models(REGIMES, device)
    rows = []
    for kind in ("random", "coord", "loud"):
        for f in FRACTIONS:
            prompts = draw(split, kind, round(f * PROBLEM.k), n_prompts, device)
            rows += score_everything(prompts, models, settings, kind=kind, fraction=f)
    return rows


def position(split, n_prompts, device, settings):
    """E4: the same prompts with the liars first, last, or spread at random."""
    models = load_models(REGIMES, device)
    rows = []
    for kind in ("random", "coord"):
        for n_liars in (4, 6):
            for placement in ("first", "random", "last"):
                prompts = draw(split, kind, n_liars, n_prompts, device, placement)
                rows += score_everything(prompts, models, settings,
                                         kind=kind, n_liars=n_liars, placement=placement)
    return rows


def depth(split, n_prompts, device, settings):
    """E6: depth at equal parameter count, for the mixed regime, next to the baselines."""
    models = load_models(DEPTHS.values(), device)
    layers = {name: n for n, name in DEPTHS.items()}
    rows = []
    for kind, f in ABLATION_CONDITIONS:
        prompts = draw(split, kind, round(f * PROBLEM.k), n_prompts, device)
        rows += score_everything(prompts, models, settings, kind=kind, fraction=f)
    for row in rows:
        row["layers"] = layers.get(row["method"])  # empty for the baselines
    return rows


def size(split, n_prompts, device, settings):
    """E6, continued: is the 8-layer model limited by its size or by its training time?"""
    models = load_models(SIZE_TEST, device)
    parameters = {name: model.n_parameters() for (name, _), model in models.items()}
    rows = []
    for kind, f in ABLATION_CONDITIONS:
        prompts = draw(split, kind, round(f * PROBLEM.k), n_prompts, device)
        rows += score_everything(prompts, models, settings, kind=kind, fraction=f)
    for row in rows:
        row["parameters"] = parameters.get(row["method"])  # empty for the baselines
    return rows


EXPERIMENTS = {"clean_curve": clean_curve, "fraction": fraction, "position": position, "depth": depth,
               "size": size}


def write_csv(rows, path, overwrite):
    """Save rows. Test results are protected: the test split should be scored once."""
    path = Path(path)
    if path.parent.name == "test" and path.exists() and not overwrite:
        raise SystemExit(f"{path} already exists. The test split should be scored once; "
                         "pass --overwrite only to fix a bug, and say so in the report.")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"wrote {path} ({len(rows)} rows)", flush=True)


def add_common_arguments(parser):
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--overwrite", action="store_true", help="allow replacing test results")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_arguments(parser)
    parser.add_argument("--only", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--n-prompts", type=int, default=10_000)
    args = parser.parse_args()

    for name in args.only:
        print(f"{name} ({args.split})", flush=True)
        path = args.out / args.split / f"{name}.csv"
        if args.split == "test" and path.exists() and not args.overwrite:
            write_csv([], path, False)  # stop before spending time on it
        rows = EXPERIMENTS[name](args.split, args.n_prompts, args.device, load_settings())
        if rows:
            write_csv(rows, path, args.overwrite)


if __name__ == "__main__":
    main()
