"""Plan checks 2 and 6, plus checks on the training loop."""

import pytest
import torch

from src.data import Problem, make_generator, sample_prompts
from src.model import InContextTransformer
from src.train import learning_rate, load_config, loss_fn, random_shift, train

P = Problem()


def small_model(seed=0, **kw):
    torch.manual_seed(seed)
    return InContextTransformer(P.d, P.k, **{"layers": 2, "width": 32, "heads": 4, **kw})


def prompts(n=4, kind="random", n_liars=4, seed=0):
    return sample_prompts(n, P.k, P.d, P.sigma, kind, make_generator(seed), n_liars=n_liars)


def test_token_layout():
    q = prompts()
    tokens = InContextTransformer.interleave(q.xs, q.ys)
    assert tokens.shape == (4, 2 * P.k + 1, P.d)
    assert torch.equal(tokens[:, 6], q.xs[:, 3])
    assert torch.equal(tokens[:, 7, 0], q.ys[:, 3])
    assert (tokens[:, 1::2, 1:] == 0).all()


@pytest.mark.parametrize("j", [0, 7, P.k - 1])
def test_predictions_never_use_later_tokens(j):
    """Changing y_j must leave predictions 0..j alone and change the ones after it."""
    model, q = small_model(), prompts()
    before = model(q.xs, q.ys)
    ys = q.ys.clone()
    ys[:, j] += 3
    after = model(q.xs, ys)
    assert torch.allclose(before[:, : j + 1], after[:, : j + 1], atol=1e-6)
    assert ((before[:, j + 1:] - after[:, j + 1:]).abs() > 1e-6).any(1).all()

    xs = q.xs.clone()
    xs[:, j + 1] += 3
    assert torch.allclose(before[:, : j + 1], model(xs, q.ys)[:, : j + 1], atol=1e-6)


def test_shorter_prompts_match_prefixes():
    model, q = small_model(), prompts()
    assert torch.allclose(model(q.xs[:, :6], q.ys[:, :5]), model(q.xs, q.ys)[:, :6], atol=1e-6)


def test_depth_ablation_has_matched_sizes():
    sizes = [InContextTransformer(P.d, P.k, layers, width, 4).n_parameters()
             for layers, width in ((1, 256), (2, 180), (4, 128), (8, 92))]
    assert max(sizes) / min(sizes) < 1.06
    assert 0.75e6 < sizes[2] < 0.85e6


def test_size_test_changes_one_thing_at_a_time():
    base, wide, long, both = (load_config(f"configs/mixed_depth8{suffix}.yaml")
                              for suffix in ("", "_wide", "_long", "_wide_long"))

    def size(config):
        return InContextTransformer(P.d, P.k, config["layers"], config["width"], config["heads"]).n_parameters()

    def changed(config):
        return {key for key in base if key != "name" and config[key] != base[key]}

    assert changed(wide) == {"width"} and changed(long) == {"steps"} and changed(both) == {"width", "steps"}
    assert 1.8 < size(wide) / size(base) < 2.1 and size(both) == size(wide)
    assert long["steps"] == both["steps"] == 2 * base["steps"]


def test_loss_uses_honest_targets():
    model, q = small_model(), prompts(kind="loud", n_liars=10)
    want = ((model(q.xs, q.ys) - torch.einsum("bkd,bd->bk", q.xs, q.w)) ** 2).mean() / P.d
    assert loss_fn(model, q, P.d).item() == pytest.approx(want.item(), rel=1e-5)


def test_can_memorize_one_batch():
    model, q = small_model(width=64), prompts(n=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0)
    first = loss_fn(model, q, P.d).item()
    for _ in range(600):
        optimizer.zero_grad()
        loss = loss_fn(model, q, P.d)
        loss.backward()
        optimizer.step()
    assert first > 0.5 and loss.item() < 0.01


def test_learning_rate_schedule():
    config = {"lr": 1.0, "warmup": 10, "steps": 110}
    rates = [learning_rate(s, config) for s in range(110)]
    assert rates[0] == pytest.approx(0.1) and max(rates) == rates[10] == 1.0
    assert rates[60] == pytest.approx(0.5) and rates[-1] < 0.001


@pytest.mark.parametrize("name", ["clean", "random", "coord", "mixed"])
def test_regimes_differ_only_in_their_liars(name):
    config, reference = load_config(f"configs/{name}.yaml"), load_config("configs/clean.yaml")
    assert config["name"] == config["liars"] == name
    assert all(config[key] == reference[key] for key in config if key not in ("name", "liars"))


def test_position_shift():
    """Shifts cover 0..max, and shifting equals moving along the position table."""
    config = load_config("configs/mixed.yaml")
    shift = random_shift(config, make_generator(0), "cpu")
    assert shift.shape == (config["batch_size"],)
    assert shift.min() == 0 and shift.max() == config["position_shift"] == P.k

    model, q = small_model(max_shift=5), prompts()
    assert torch.equal(model(q.xs, q.ys), model(q.xs, q.ys, torch.zeros(4, dtype=torch.long)))
    shifted = model(q.xs, q.ys, torch.tensor([0, 1, 3, 5]))
    with torch.no_grad():
        model.position.copy_(model.position.roll(-6, 0))  # 3 examples = 6 tokens
    assert torch.allclose(shifted[2], model(q.xs, q.ys)[2], atol=1e-6)


def test_resuming_gives_the_same_model(tmp_path):
    config = {**load_config("configs/mixed.yaml"), "layers": 1, "width": 16, "steps": 12, "warmup": 2,
              "batch_size": 8, "eval_every": 4, "checkpoint_every": 4, "val_prompts": 16}
    straight = train(config, 0, "cpu", tmp_path / "a", tmp_path / "a_logs", quiet=True)
    train(config, 0, "cpu", tmp_path / "b", tmp_path / "b_logs", stop_after=8, quiet=True)
    assert not (tmp_path / "b/mixed_seed0/final.pt").exists()
    resumed = train(config, 0, "cpu", tmp_path / "b", tmp_path / "b_logs", quiet=True)
    for a, b in zip(straight.parameters(), resumed.parameters()):
        assert torch.equal(a, b)
    steps = [line.split(",")[0] for line in (tmp_path / "b_logs/mixed_seed0.csv").read_text().split()[1:]]
    assert steps == ["4", "8", "12"]
    with pytest.raises(ValueError, match="different settings"):
        train({**config, "lr": 1.0}, 0, "cpu", tmp_path / "b", tmp_path / "b_logs", quiet=True)
