# Can Transformers Spot Lying Examples in Their Context?

NYU Deep Learning, Fall 2026, Project 3.
Team: Adhyayan Verma (av4159), Shreyas Kaldate (sk12898), Sumit Shah (sks9535).

A transformer sees 20 examples of a hidden linear rule, some with wrong labels, and must
predict the answer for a new input. We ask whether it can learn to discount the wrong
examples, and whether that carries over to kinds of wrong labels it was not trained on.
The full design is in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

**Status:** all 24 models are trained (12 core, 9 for the depth ablation, 3 for the size test) and
evaluated on validation prompts. The test split was scored once, on 2026-12-19, after all settings
were fixed. A draft of the report is in `report/report.tex`.

## Setup

Tested with Python 3.11 on Windows 11 and an RTX 3060 Laptop GPU (6 GB).

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` installs the CUDA 12.6 build of PyTorch. On a machine without an NVIDIA
GPU, install PyTorch from pytorch.org instead; everything here also runs on the CPU.

## Run

```
python -m pytest                # checks, about a minute
python -m src.baseline_table    # tunes and tabulates the baselines, a few minutes on a GPU

# the 12 core models: 4 training regimes x 3 seeds
python -m src.train --config configs/clean.yaml configs/random.yaml configs/coord.yaml configs/mixed.yaml --seed 0 1 2
# the depth ablation
python -m src.train --config configs/mixed_depth1.yaml configs/mixed_depth2.yaml configs/mixed_depth8.yaml --seed 0 1 2
# the size test: the 8-layer model with twice the parameters, twice the steps, or both
python -m src.train --config configs/mixed_depth8_wide.yaml configs/mixed_depth8_long.yaml configs/mixed_depth8_wide_long.yaml --seed 0
```

A 4-layer run takes about 15 minutes on the laptop GPU at full power (56 steps per second) and
about 26 minutes in its quiet mode. Training can be interrupted: run the same command again and
it skips finished runs and continues from the last checkpoint.

Once the models are trained:

```
python -m src.evaluate          # error under every kind, amount and position of liars
python -m src.influence         # influence of each example, and failure cases
python -m src.plots             # every figure, as PDF and PNG
```

These use validation prompts. Add `--split test` to each for the final numbers. Test results are
written once; replacing them needs `--overwrite`. Evaluation needs about 2 GB of GPU memory, so
avoid running it on a 6 GB GPU while a model is training.

## Layout

| Path | Contents |
|---|---|
| `src/data.py` | Prompt generator: honest examples and three kinds of liar |
| `src/baselines.py` | OLS, ridge, Huber, EM, and an oracle that knows who is lying |
| `src/baseline_table.py` | Tunes the baselines on validation prompts and writes the table |
| `src/model.py` | Causal transformer, about 0.8M parameters |
| `src/train.py` | Training loop with checkpoints and validation logs |
| `src/evaluate.py` | Experiments E1-E4 and E6, and the size test |
| `src/influence.py` | Experiments E5 and E7, for the four training regimes, the depth models and the size-test models |
| `notebooks/make_colab.py` | Builds `notebooks/colab.ipynb`, which trains and evaluates on a Google Colab GPU |
| `src/plots.py` | Report figures |
| `configs/` | `base.yaml` holds the shared settings; the others list only what they change |
| `tests/` | Checks on the generator, baselines, model, training loop and analysis |
| `report/report.tex` | The report (LaTeX, IEEE conference format). Build with `pdflatex report.tex` from `report/`; it reads the figures in `results/test/figures/` |
| `results/` | Saved tables, chosen settings and training logs. `pilot_k20/` and `pilot_k24/` hold early pilots (plan, Section 4) |
| `checkpoints/` | Trained models (not in git) |

## Baseline results (validation prompts)

Squared error divided by the input dimension, averaged over 10,000 prompts per row.
0 is perfect; always predicting zero scores 1. EM is the version matching the liar type.
All methods and liar types are in `results/baseline_table_val.csv`.

| Liars | Fraction | Ridge | Huber | EM | Oracle |
|---|---|---|---|---|---|
| none | 0 | 0.004 | 0.005 | 0.005 | 0.004 |
| random | 0.2 | 0.184 | 0.023 | 0.009 | 0.006 |
| random | 0.3 | 0.292 | 0.075 | 0.016 | 0.008 |
| random | 0.4 | 0.405 | 0.193 | 0.060 | 0.010 |
| coordinated | 0.2 | 0.209 | 0.031 | 0.009 | 0.006 |
| coordinated | 0.3 | 0.347 | 0.131 | 0.017 | 0.008 |
| coordinated | 0.4 | 0.510 | 0.391 | 0.092 | 0.010 |

## Test results

Scored once on test prompts (seed 2) with the settings chosen on validation prompts. Same error
measure, 10,000 prompts per row; transformer rows are means of three seeds. Every conclusion drawn
from the validation prompts held. All tables are in `results/test/`.

| Method | No liars | 30% random liars | 30% coordinated liars | 30% loud liars |
|---|---|---|---|---|
| Transformer trained on clean prompts | 0.0048 | 0.288 | 0.334 | 0.80 |
| Transformer trained with random liars | 0.0084 | 0.096 | 0.156 | 2.32 |
| Transformer trained with coordinated liars | 0.0085 | 0.105 | 0.138 | 0.58 |
| Transformer trained with both | 0.0085 | 0.099 | 0.140 | 0.87 |
| Same, 8 layers | 0.0066 | 0.078 | 0.112 | not measured |
| Ridge | 0.0043 | 0.297 | 0.335 | 2.64 |
| Huber | 0.0047 | 0.077 | 0.125 | 0.32 |
| EM (matching the liar type; random-liar version for no liars) | 0.0044 | 0.017 | 0.016 | not applicable |
| Oracle | 0.0043 | 0.008 | 0.008 | 0.008 |

How well low influence identifies liars (AUROC, 20% liars; 0.5 is chance): 0.50, 0.60, 0.73 and 0.77
for 1, 2, 4 and 8 layers with random liars, against 0.85 for Huber.

## Size test (validation prompts)

Is the 8-layer model held back by its size or by its training time? Same error measure, 10,000
prompts per column. The first row is the mean of three seeds; the three new models have one seed
each, so small differences between them are within seed-to-seed variation (the three seeds of the
first row span 0.107-0.119 at 30% coordinated liars). Full table: `results/val/size.csv`.

| 8-layer model | No liars | 20% random | 30% random | 20% coordinated | 30% coordinated |
|---|---|---|---|---|---|
| 0.8M parameters, 50,000 steps | 0.0068 | 0.032 | 0.076 | 0.036 | 0.113 |
| 1.6M parameters, 50,000 steps | 0.0066 | 0.031 | 0.072 | 0.035 | 0.103 |
| 0.8M parameters, 100,000 steps | 0.0061 | 0.026 | 0.063 | 0.029 | 0.093 |
| 1.6M parameters, 100,000 steps | 0.0059 | 0.026 | 0.062 | 0.027 | 0.086 |
| Huber | 0.0049 | 0.023 | 0.075 | 0.031 | 0.131 |
| EM (matching the liar type) | 0.0046 | 0.009 | 0.017 | 0.009 | 0.017 |

Training twice as long helps more than doubling the parameters, and neither closes the gap to EM.

## Reproducibility

Prompts are generated, so data splits are random seeds: training `1000 + seed`, validation
`1`, test `2`. Baseline settings are chosen on validation prompts only and saved in
`results/baseline_settings.json`. The test seed was used once, for the final tables in `results/test/`.

Everything random in evaluation (prompts, queries, EM's starting points, bootstrap resamples) is
drawn on the CPU and then moved to the GPU, so every machine scores the same prompts and results
agree up to floating-point rounding. Training batches are drawn on the GPU for speed, so retraining
on a different graphics card gives slightly different models.

## Acknowledgments

The plan, the code and a first draft of the report were written with an AI coding assistant.
