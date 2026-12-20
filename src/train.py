"""Train transformers on freshly generated prompts.

    python -m src.train --config configs/mixed.yaml --seed 0
    python -m src.train --config configs/clean.yaml configs/random.yaml --seed 0 1 2

Several configs and seeds run one after another. Finished runs are skipped and interrupted
runs continue from their last checkpoint, so the same command can simply be run again.

Writes checkpoints/<name>_seed<seed>/{last,final}.pt and results/logs/<name>_seed<seed>.csv.
"""

import argparse
import csv
import math
import os
import time
from pathlib import Path

import torch
import yaml

from src.data import TRAIN_SEED_OFFSET, VAL_SEED, Problem, make_generator, sample_prompts
from src.model import InContextTransformer

BASE_CONFIG = Path("configs/base.yaml")

# Validation conditions tracked during training: (column, liar kind, number of liars).
VAL_CONDITIONS = (
    ("val_clean", "clean", 0),
    ("val_random_20", "random", 4),
    ("val_random_30", "random", 6),
    ("val_coord_20", "coord", 4),
    ("val_coord_30", "coord", 6),
)


def load_config(path):
    """Read configs/base.yaml, then apply the overrides in ``path``."""
    config = yaml.safe_load(BASE_CONFIG.read_text())
    overrides = yaml.safe_load(Path(path).read_text()) or {}
    unknown = overrides.keys() - config.keys() - {"name"}
    if unknown:
        raise ValueError(f"unknown settings in {path}: {sorted(unknown)}")
    return {**config, **overrides, "name": overrides.get("name", Path(path).stem)}


def learning_rate(step, config):
    """Linear warmup, then cosine decay to zero. ``step`` counts from 0."""
    if step < config["warmup"]:
        return config["lr"] * (step + 1) / config["warmup"]
    progress = (step - config["warmup"]) / max(1, config["steps"] - config["warmup"])
    return config["lr"] * 0.5 * (1 + math.cos(math.pi * progress))


def training_batch(config, problem, generator, device):
    p = None
    if config["liars"] != "clean":
        p = config["p_max"] * torch.rand(config["batch_size"], generator=generator, device=device)
    return sample_prompts(config["batch_size"], problem.k, problem.d, problem.sigma,
                          config["liars"], generator, device, p=p)


def random_shift(config, generator, device):
    """A starting position for each prompt in the batch; see InContextTransformer."""
    return torch.randint(config["position_shift"] + 1, (config["batch_size"],), generator=generator, device=device)


def loss_fn(model, prompts, d, shift=None):
    """Mean over all x positions of the normalized error against the HONEST value.

    The target is honest even where the example itself lies. Training on the lie would
    teach the model to shrink its predictions toward zero.
    """
    return ((model(prompts.xs, prompts.ys, shift) - prompts.targets) ** 2).mean() / d


def validation_sets(problem, device, n_prompts):
    return {
        column: sample_prompts(n_prompts, problem.k, problem.d, problem.sigma, kind,
                               make_generator(VAL_SEED, device), device, n_liars=n_liars)
        for column, kind, n_liars in VAL_CONDITIONS
    }


@torch.no_grad()
def query_error(model, prompts, d):
    """Mean normalized error at the query, the metric used throughout the project."""
    prediction = model(prompts.xs, prompts.ys)[:, -1]
    return ((prediction - prompts.targets[:, -1]) ** 2).mean().item() / d


def build_model(config, problem):
    return InContextTransformer(problem.d, problem.k, config["layers"], config["width"], config["heads"],
                                config["position_shift"])


def save_atomically(state, path):
    """Never leave a half-written checkpoint behind if the process is killed."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def train(config, seed, device, checkpoint_root=Path("checkpoints"), log_root=Path("results/logs"),
          stop_after=None, quiet=False):
    """Run (or continue) one training run and return the model.

    ``stop_after`` ends early after that many total steps without changing the schedule;
    it exists for speed tests and for testing resumption.
    """
    problem = Problem()
    run = f"{config['name']}_seed{seed}"
    folder = Path(checkpoint_root) / run
    folder.mkdir(parents=True, exist_ok=True)
    Path(log_root).mkdir(parents=True, exist_ok=True)
    log_path = Path(log_root) / f"{run}.csv"

    torch.manual_seed(seed)
    model = build_model(config, problem).to(device)
    if (folder / "final.pt").exists():
        saved = torch.load(folder / "final.pt", map_location=device)
        if saved["config"] != config:
            raise ValueError(f"{folder} holds a finished run with different settings")
        model.load_state_dict(saved["model"])
        print(f"{run}: already finished, skipping", flush=True)
        return model

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"],
                                  fused=str(device).startswith("cuda"))
    generator = make_generator(TRAIN_SEED_OFFSET + seed, device)
    start, rows = 0, []

    if (folder / "last.pt").exists():
        saved = torch.load(folder / "last.pt", map_location=device)
        if saved["config"] != config:
            raise ValueError(f"{folder} holds a checkpoint with different settings")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["generator"].cpu())
        start, rows = saved["step"], saved["log"]
        print(f"{run}: continuing from step {start}", flush=True)

    def checkpoint(step):
        save_atomically({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "generator": generator.get_state(), "step": step, "log": rows,
                         "config": config}, folder / "last.pt")

    val_sets = validation_sets(problem, device, config["val_prompts"])
    end = min(config["steps"], stop_after or config["steps"])
    running, counted, clock = torch.zeros((), device=device), 0, time.perf_counter()

    for step in range(start, end):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, config)
        batch = training_batch(config, problem, generator, device)
        loss = loss_fn(model, batch, problem.d, random_shift(config, generator, device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        optimizer.step()
        running += loss.detach()
        counted += 1

        done = step + 1
        if done % config["eval_every"] == 0 or done == end:
            train_loss = running.item() / counted  # .item() waits for the GPU, so timing is honest
            speed = counted / (time.perf_counter() - clock)
            model.eval()
            row = {"step": done, "train_loss": train_loss,
                   **{name: query_error(model, prompts, problem.d) for name, prompts in val_sets.items()},
                   "steps_per_second": round(speed, 1)}
            model.train()
            if not math.isfinite(train_loss):
                raise RuntimeError(f"{run}: loss became {train_loss} at step {done}")
            rows.append(row)
            with open(log_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
            if not quiet:
                shown = "  ".join(f"{key[4:]} {row[key]:.4f}" for key in val_sets)
                print(f"{run} {done:>6}  loss {train_loss:.4f}  {shown}  ({speed:.0f} steps/s)", flush=True)
            running.zero_()
            counted, clock = 0, time.perf_counter()
        if done % config["checkpoint_every"] == 0 or done == end:
            checkpoint(done)

    if end == config["steps"]:
        save_atomically({"model": model.state_dict(), "config": config, "seed": seed}, folder / "final.pt")
        (folder / "last.pt").unlink(missing_ok=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--seed", nargs="+", type=int, default=[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--logs", type=Path, default=Path("results/logs"))
    parser.add_argument("--stop-after", type=int, help="stop early, for speed tests")
    args = parser.parse_args()

    for seed in args.seed:  # seed by seed, so a full comparison exists as early as possible
        for path in args.config:
            train(load_config(path), seed, args.device, args.checkpoints, args.logs, args.stop_after)


if __name__ == "__main__":
    main()
