"""Classical baselines, batched over prompts.

Every estimator takes the context (xs: (batch, k, d), ys: (batch, k)) and returns an
estimate of the honest rule, (batch, d). Except for OLS, all of them are given the true
noise level sigma and use the penalty lam = sigma**2 that matches the N(0, I) prior on w.
"""

import math
from typing import Optional

import torch


def weighted_ridge(xs, ys, weights, lam):
    """argmin_w  sum_i weights_i (y_i - w.x_i)^2 + lam |w|^2. Accepts extra leading dims."""
    d = xs.shape[-1]
    wx = weights.unsqueeze(-1) * xs
    gram = wx.transpose(-1, -2) @ xs + lam * torch.eye(d, dtype=xs.dtype, device=xs.device)
    rhs = wx.transpose(-1, -2) @ ys.unsqueeze(-1)
    return torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).squeeze(-1)


def ols(xs, ys):
    """Least squares; the minimum-norm solution when there are fewer examples than dims.

    Runs on the CPU, which is far faster than the GPU at many tiny SVDs.
    """
    return (torch.linalg.pinv(xs.cpu()) @ ys.cpu().unsqueeze(-1)).squeeze(-1).to(xs.device)


def ridge(xs, ys, sigma):
    """Bayes-optimal when there are no liars."""
    return weighted_ridge(xs, ys, torch.ones_like(ys), sigma**2)


def oracle(xs, ys, sigma, is_liar):
    """Ridge on the honest examples only. Needs to be told who is lying."""
    return weighted_ridge(xs, ys, (~is_liar).to(ys.dtype), sigma**2)


def _residuals(xs, ys, w):
    return ys - (xs @ w.unsqueeze(-1)).squeeze(-1)


def huber(xs, ys, sigma, delta, iters=50):
    """Huber regression by iteratively reweighted ridge, started from the ridge fit."""
    w = ridge(xs, ys, sigma)
    for _ in range(iters):
        r = _residuals(xs, ys, w).abs()
        w = weighted_ridge(xs, ys, (delta / r.clamp_min(1e-9)).clamp_max(1.0), sigma**2)
    return w


def em(
    xs,
    ys,
    sigma,
    liar_rate,
    kind,
    starts=30,
    iters=40,
    generator: Optional[torch.Generator] = None,
    chunk=2000,
):
    """Fit the true generative model, "honest rule plus liars", by multi-start EM.

    kind="random": a liar's label is N(0, |x|^2 + sigma^2), i.e. its own unknown rule
                   integrated out.
    kind="coord":  all liars share a second rule v, which is fitted as well. Either rule
                   could be the honest one, so the two are averaged by posterior odds.

    Each start fits ridge to d+1 random examples. The start with the best penalized
    log-likelihood wins.
    """
    if kind not in ("random", "coord"):
        raise ValueError(f"kind must be 'random' or 'coord', got {kind!r}")
    return torch.cat([
        _em_chunk(x, y, sigma, liar_rate, kind, starts, iters, generator)
        for x, y in zip(xs.split(chunk), ys.split(chunk))
    ])


def _em_chunk(xs, ys, sigma, liar_rate, kind, starts, iters, generator):
    batch, k, d = xs.shape
    lam = sigma**2
    log_honest, log_liar = math.log(1 - liar_rate), math.log(liar_rate)

    # Weights and rules are (batch, starts, ...). The products x_i x_i' and y_i x_i are the
    # same for every start, so compute them once per prompt.
    outer = (xs.unsqueeze(-1) * xs.unsqueeze(-2)).flatten(-2)  # (batch, k, d*d)
    xy = ys.unsqueeze(-1) * xs                                 # (batch, k, d)
    penalty = lam * torch.eye(d, dtype=xs.dtype, device=xs.device)

    def fit(weights):  # weighted_ridge for all starts at once
        chol = torch.linalg.cholesky((weights @ outer).unflatten(-1, (d, d)) + penalty)
        return torch.cholesky_solve((weights @ xy).unsqueeze(-1), chol).squeeze(-1)

    # Normalizing constants shared by both components (log 2 pi) are dropped throughout.
    def rule_loglik(w):
        residuals = ys.unsqueeze(1) - w @ xs.transpose(1, 2)
        return -math.log(sigma) - 0.5 * residuals**2 / lam

    liar_var = (xs**2).sum(-1) + lam
    unruly_loglik = (-0.5 * liar_var.log() - 0.5 * ys**2 / liar_var).unsqueeze(1)

    # Drawn on the generator's own device (the CPU in every experiment), then moved to the data.
    draw_on = generator.device if generator is not None else xs.device
    scores = torch.rand(batch, starts, k, generator=generator, device=draw_on, dtype=xs.dtype).to(xs.device)
    resp = (scores.argsort(-1).argsort(-1) < d + 1).to(xs.dtype)  # P(example is honest)

    w, v = fit(resp), fit(1 - resp)
    for _ in range(iters):
        liar_ll = rule_loglik(v) if kind == "coord" else unruly_loglik
        resp = torch.sigmoid(log_honest + rule_loglik(w) - log_liar - liar_ll)
        w = fit(resp)
        if kind == "coord":
            v = fit(1 - resp)

    log_prior = -0.5 * (w**2).sum(-1)
    if kind == "random":
        objective = log_prior + torch.logaddexp(
            log_honest + rule_loglik(w), log_liar + unruly_loglik).sum(-1)
        estimate = w
    else:
        log_prior = log_prior - 0.5 * (v**2).sum(-1)
        ll_w, ll_v = rule_loglik(w), rule_loglik(v)
        w_honest = log_prior + torch.logaddexp(log_honest + ll_w, log_liar + ll_v).sum(-1)
        v_honest = log_prior + torch.logaddexp(log_honest + ll_v, log_liar + ll_w).sum(-1)
        share = torch.sigmoid(w_honest - v_honest).unsqueeze(-1)
        estimate = share * w + (1 - share) * v
        objective = torch.logaddexp(w_honest, v_honest)

    best = objective.argmax(dim=1)
    return estimate[torch.arange(batch, device=xs.device), best]


def predict(w_hat, x_query):
    """Prediction at one query per prompt: (batch, d), (batch, d) -> (batch,)."""
    return (w_hat * x_query).sum(-1)


def normalized_error(prediction, target, d):
    """Per-prompt squared error divided by d. Always predicting zero scores 1 on average."""
    return (prediction - target) ** 2 / d
