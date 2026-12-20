"""Prompt generator: in-context linear regression where some examples lie.

Each prompt has an honest rule w ~ N(0, I_d) and k examples (x_i, y_i):

    honest            y_i = w . x_i      + noise
    random liar       y_i = w'_i . x_i   + noise   (a new rule w'_i for every liar)
    coordinated liar  y_i = w' . x_i     + noise   (one rule w' shared by the prompt's liars)
    loud liar         y_i = w . x_i +- 5 sqrt(d) + noise

Honest examples, random liars and coordinated liars all have the same distribution
when viewed one at a time, so a liar can only be found by comparing examples.
"""

from dataclasses import dataclass
from typing import NamedTuple, Optional, Union

import torch

KINDS = ("clean", "random", "coord", "loud", "mixed")
PLACEMENTS = ("random", "first", "last")

# Seeds that define the data splits. Tune on validation only.
VAL_SEED = 1
TEST_SEED = 2
TRAIN_SEED_OFFSET = 1000


@dataclass(frozen=True)
class Problem:
    """Problem size shared by every experiment."""

    d: int = 5
    k: int = 20
    sigma: float = 0.25


class Prompts(NamedTuple):
    xs: torch.Tensor        # (batch, k+1, d)  the last x is the query
    ys: torch.Tensor        # (batch, k)       labels shown to the model
    targets: torch.Tensor   # (batch, k+1)     honest, noise-free values w . x
    is_liar: torch.Tensor   # (batch, k)       bool
    w: torch.Tensor         # (batch, d)       honest rule
    w_liar: torch.Tensor    # (batch, d)       shared liar rule (only used by "coord")


def make_generator(seed: int, device: Union[str, torch.device] = "cpu") -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def _choose_liars(scores, p, n_liars, placement):
    """Turn uniform scores (batch, k) into a liar mask."""
    batch, k = scores.shape
    if n_liars is None:
        return scores < p.reshape(batch, 1)
    if not 0 <= n_liars <= k:
        raise ValueError(f"n_liars must be between 0 and {k}, got {n_liars}")
    position = torch.arange(k, device=scores.device).expand(batch, k)
    if placement == "first":
        return position < n_liars
    if placement == "last":
        return position >= k - n_liars
    rank = scores.argsort(dim=1).argsort(dim=1)
    return rank < n_liars


def sample_prompts(
    batch: int,
    k: int,
    d: int,
    sigma: float,
    kind: str,
    generator: torch.Generator,
    device: Union[str, torch.device] = "cpu",
    p: Optional[torch.Tensor] = None,
    n_liars: Optional[int] = None,
    placement: str = "random",
    dtype: torch.dtype = torch.float32,
) -> Prompts:
    """Draw a batch of prompts.

    Training:   pass ``p``, a (batch,) tensor; each example lies with that probability.
    Evaluation: pass ``n_liars`` for an exact count, optionally with ``placement``.

    ``kind="mixed"`` makes each prompt random or coordinated with equal probability.

    Every random quantity is drawn on every call, in a fixed order, even when ``kind``
    does not need it. The same seed therefore gives the same rules, inputs and noise for
    all kinds, liar counts and placements, so conditions can be compared prompt by prompt.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}, got {placement!r}")
    if kind != "clean" and (p is None) == (n_liars is None):
        raise ValueError("pass exactly one of p (training) or n_liars (evaluation)")
    if p is not None and placement != "random":
        raise ValueError("placement only applies when n_liars is given")

    opts = dict(generator=generator, device=device, dtype=dtype)
    w = torch.randn(batch, d, **opts)
    xs = torch.randn(batch, k + 1, d, **opts)
    noise = sigma * torch.randn(batch, k, **opts)
    w_shared = torch.randn(batch, d, **opts)
    w_each = torch.randn(batch, k, d, **opts)
    signs = torch.where(torch.rand(batch, k, **opts) < 0.5, -1.0, 1.0).to(dtype)
    scores = torch.rand(batch, k, **opts)
    pick_coord = torch.rand(batch, 1, **opts) < 0.5

    targets = torch.einsum("bkd,bd->bk", xs, w)
    x_ctx, honest = xs[:, :k], targets[:, :k]

    if kind == "clean":
        is_liar = torch.zeros(batch, k, dtype=torch.bool, device=device)
        lies = honest
    else:
        is_liar = _choose_liars(scores, p, n_liars, placement)
        random_lies = torch.einsum("bkd,bkd->bk", x_ctx, w_each)
        coord_lies = torch.einsum("bkd,bd->bk", x_ctx, w_shared)
        lies = {
            "random": random_lies,
            "coord": coord_lies,
            "loud": honest + 5 * d**0.5 * signs,
            "mixed": torch.where(pick_coord, coord_lies, random_lies),
        }[kind]

    ys = torch.where(is_liar, lies, honest) + noise
    return Prompts(xs, ys, targets, is_liar, w, w_shared)


def evaluation_prompts(split_seed, batch, problem, kind, device="cpu", n_liars=None, placement="random"):
    """Prompts for a data split. They are drawn on the CPU and then moved, because GPU random
    streams differ between graphics cards; this way every machine scores the same prompts."""
    prompts = sample_prompts(batch, problem.k, problem.d, problem.sigma, kind, make_generator(split_seed),
                             n_liars=n_liars, placement=placement, dtype=torch.float64)
    return Prompts(*(t.to(device) for t in prompts))
