# Can Transformers Spot Lying Examples in Their Context?

Implementation plan. Written December 17, 2026. Report due December 22, 2026, 11:59pm.

## 1. Research question and hypotheses

**Question.** When some examples in a transformer's context have wrong labels, can it learn to discount them, and does that ability carry over to kinds of wrong labels it was not trained on?

Error is normalized so that 0 is perfect and 1.0 is what you get by always predicting zero.

| # | Hypothesis | Supported if |
|---|---|---|
| H1 | A transformer trained on clean prompts fails the way ridge regression does | Its error rises with the liar fraction close to the ridge curve (about 0.2 at 20% liars) |
| H2 | A transformer trained with liars beats Huber regression on liars of the same kind | Its error is below Huber's at 20–40% liars |
| H3 | Robustness is specific to the kind of liar seen in training | A model trained on random liars does worse on coordinated liars than a model trained on coordinated ones, and vice versa |
| H4 | When honest and coordinated examples are split 50/50, the model hedges instead of picking a side | Error is near 0.50 (hedging), not near 1.00 (picking one side at random) |
| H5 | Liar-trained models reduce the influence of liars on the prediction | Influence AUROC is well above 0.50, and above Huber's |
| H6 | The position of the liars matters | Error differs between liars-first and liars-last by more than the spread across seeds. No direction predicted. |

A failed hypothesis is still a result. Do not change this table after seeing the test results; discuss any mismatch in the report.

## 2. Prior work and what is different here

| Paper | What it does | What we add |
|---|---|---|
| Garg et al. 2022, [arXiv:2208.01066](https://arxiv.org/abs/2208.01066) | Transformers trained on random linear functions come close to least squares. 20 dimensions, 12 layers, 9.5M parameters, 500k steps. | This is our baseline, reproduced at small scale |
| Cheng et al. 2024, [arXiv:2404.18191](https://arxiv.org/abs/2404.18191) | Tests robustness to **added** label noise and outliers, and training with noise | Labels that follow a *different rule*, coordinated liars, robust baselines |
| Anwar et al., [arXiv:2411.05189](https://arxiv.org/abs/2411.05189) | Optimized attacks that hijack the prediction, and adversarial training | Our liars are not optimized against the model; we study fraction, agreement, and position |
| Cao et al. 2026, [arXiv:2603.18564](https://arxiv.org/abs/2603.18564) | Heavy-tailed noise and distribution shift, compared with least squares, ridge, and L1 regression | Same differences as for Cheng et al. |
| Jin et al. 2024, [arXiv:2410.14183](https://arxiv.org/abs/2410.14183) | Mixtures of linear regressions, apparently with one rule per prompt | Two rules inside a single prompt |

**Originality.** In the text checked for the first four papers, we found no study of coordinated liars, liar position, or per-example influence. That check covered parts of each paper, not every page. Read all five before writing the related-work section, and do not claim to be "the first."

## 3. Problem definition

| Symbol | Value | Meaning |
|---|---|---|
| `d` | 5 | Input dimension |
| `k` | 20 | Examples per prompt |
| `sigma` | 0.25 | Label noise standard deviation |
| `p` | varies | Fraction of liars |

For each prompt, draw an honest rule `w ~ N(0, I_d)`. For each example, draw `x_i ~ N(0, I_d)`.

- **Honest:** `y_i = w·x_i + sigma·e_i`
- **Random liar:** `y_i = w'_i·x_i + sigma·e_i`, with a new `w'_i ~ N(0, I_d)` for every liar
- **Coordinated liar:** `y_i = w'·x_i + sigma·e_i`, with one `w' ~ N(0, I_d)` shared by all liars in the prompt
- **Loud liar (test only):** honest label shifted by `±5·sqrt(d)`, sign chosen at random

**Why this design.** Taken one at a time, honest examples, random liars, and coordinated liars have exactly the same distribution. A single example never gives itself away; liars can only be found by checking examples against each other. Random and coordinated liars differ in one thing only: whether they agree. Loud liars are the easy case, since their size gives them away.

**Target.** Always the honest, noise-free value `w·x_query`.

## 4. Model and training

**Input.** A sequence of `2k + 1 = 41` tokens: `x_1, y_1, ..., x_20, y_20, x_query`. Each `y` goes in the first coordinate of a `d`-dimensional zero vector. One linear layer maps tokens to the model width, with learned position embeddings added.

**Random position shifts.** Train and evaluate on 20 examples, but during training start each prompt at a random position, 0 to 20 examples late. Evaluation always starts at 0.

This was added after pilot runs on clean prompts. With ordinary learned positions, the model matched ridge up to about 18 examples and then ignored the rest, although its error looked fine (0.0053). Training on 24 examples instead of 20 did not help: that model ignored everything after the 18th. The likely reason is that each position is learned separately, and late examples barely improve a clean prediction. Left alone, this would have made liars in late positions look harmless in E4.

| Design (clean prompts, 10,000 steps, one seed) | Error | Influence of examples 19 and 20, relative to ridge |
|---|---|---|
| Learned positions | 0.0067 | 0.03, 0.02 |
| Learned positions, random shifts | 0.0060 | 1.11, 1.14 |
| Rotary positions | 0.0111 | 1.16, 1.08 |

Pilot logs are in `results/pilot_k20/` and `results/pilot_k24/`. Cover this in the report's lessons learned: a good error score hid the problem, and the influence test found it.

**Architecture.** Causal (GPT-style) transformer, pre-LayerNorm, GELU, no dropout: 4 layers, 4 heads, width 128, MLP width 512, about 0.8M parameters. A linear layer reads out one number at each `x` token.

**Loss.** Mean over all `x` positions `j = 1..k+1` of `(prediction_j - w·x_j)² / d`.

> **Important:** use the honest target even at positions where example `j` is a liar. If the target were the lie, the model would be trained to shrink its predictions toward zero and the results would be misleading.

**Starting hyperparameters** (our choices, to be confirmed on validation data):

| Setting | Value |
|---|---|
| Optimizer | AdamW, learning rate 3e-4, weight decay 0 |
| Schedule | 1,000 warmup steps, then cosine decay to 0 |
| Batch size | 256 new prompts per step, generated on the GPU |
| Steps | 50,000 |
| Gradient clipping | 1.0 |
| Seeds | 0, 1, 2 |

**Training regimes.** Everything except the data is identical.

| Name | Liars in training |
|---|---|
| `clean` | None |
| `random` | Random liars |
| `coord` | Coordinated liars |
| `mixed` | Each prompt is random or coordinated, 50/50 |

For the last three, each prompt draws `p ~ Uniform(0, 0.3)` and each example is a liar with probability `p`. Test fractions above 0.3 are therefore extrapolation. High liar counts are rare in training but not impossible, so describe them as "rarely seen," not "never seen."

## 5. Classical baselines

| Method | Details |
|---|---|
| OLS | Reported for the clean reproduction |
| Ridge | `lambda = sigma²`. This is the optimal method when there are no liars. |
| Huber | Iteratively reweighted ridge, 50 iterations. One `delta` from {0.1, 0.25, 0.5, 1, 2}, chosen on validation data and then fixed. |
| EM | Fits "honest rule plus liars" directly, with 30 random starts and 40 iterations, keeping the best objective. One version for random liars, one for coordinated. Assumed liar fraction from {0.1, 0.2, 0.3}, chosen on validation data and then fixed. |
| Oracle | Ridge on the honest examples only. Not achievable in practice; shows the best case. |

**Why EM is needed.** Huber doesn't know how the liars were generated, while a liar-trained transformer has seen millions of them. Beating Huber alone would not be a fair win. EM is also told how liars work, so it is the demanding comparison.

For coordinated liars, EM finds two rules and must decide which is honest. Weight the two by how many examples support each.

**Design check already done.** A NumPy simulation with the settings in Section 3 (1,500 prompts per row) gave the errors below. Your implementation should roughly reproduce them.

| Liars | Fraction | Ridge | Huber (0.25) | EM (assumes 0.2) | Oracle |
|---|---|---|---|---|---|
| Random | 0.1 | 0.088 | 0.009 | 0.006 | 0.005 |
| Random | 0.2 | 0.196 | 0.022 | 0.008 | 0.006 |
| Random | 0.3 | 0.287 | 0.076 | 0.016 | 0.008 |
| Random | 0.4 | 0.420 | 0.198 | 0.054 | 0.010 |
| Random | 0.5 | 0.548 | 0.388 | 0.244 | 0.016 |
| Random | 0.6 | 0.755 | 0.665 | 0.693 | 0.026 |
| Coordinated | 0.1 | 0.092 | 0.009 | 0.007 | 0.005 |
| Coordinated | 0.2 | 0.189 | 0.023 | 0.009 | 0.006 |
| Coordinated | 0.3 | 0.337 | 0.125 | 0.017 | 0.008 |
| Coordinated | 0.4 | 0.501 | 0.392 | 0.079 | 0.010 |
| Coordinated | 0.5 | 0.696 | 0.811 | 0.791 | 0.015 |
| Coordinated | 0.6 | 0.914 | 1.266 | 1.840 | 0.027 |

With no liars, ridge scores 0.004. The gap between Huber and EM at 20–40% is where the transformer has room to show something.

## 6. Evaluation protocol

- **Data splits.** Prompts are generated, so splits are separate random seeds: training `1000 + seed`, validation `1`, test `2`. Tune only on validation. Run the test set once, after all settings are fixed.
- **Size.** 10,000 prompts per test condition. Every method sees the same prompts.
- **Liar count.** At test time, use exactly `round(p·k)` liars in random positions, unless position is being tested.
- **Metric.** Mean of `(prediction - w·x_query)² / d`.
- **Uncertainty.** Transformers: mean and range over 3 seeds, with each seed shown as a dot. Classical methods: 95% bootstrap interval over prompts.
- **Plots.** Use a log scale for error; values range from about 0.004 to 2.

## 7. Experiments

### E1. Reproduce the baseline (Task 1)
Test the `clean` model on clean prompts and plot error against the number of examples, 0 to 20, next to OLS and ridge.
**Figure 1.** Expected: the transformer follows ridge closely.

### E2. Liar fraction (main result)
All 4 regimes and all baselines, at `p` = 0, 0.1, ..., 0.6, on random and coordinated liars.
**Figure 2.** Two panels, error against liar fraction, with the training range shaded.

Reference values for coordinated liars at 50%: **0.50** for hedging, **1.00** for picking a side at random, **2.00** for following the liars.

### E3. Transfer between liar types
4 training regimes × 3 test types (random, coordinated, loud) at `p = 0.3`.
**Figure 3.** Heatmap of error, with Huber and EM as extra rows.

### E4. Liar position
Place 4 or 6 liars first, last, or at random positions, for random and coordinated liars.
**Figure 4.** Grouped bars. Ridge, Huber, and the oracle ignore order, so their bars must be flat. If they are not, there is a bug.

### E5. Influence: does the model really discount liars?
Use 1,000 prompts with 4 liars, and 32 query points per prompt.

1. Compute the gradient of the prediction with respect to each label `y_i`.
2. Average its absolute value over the 32 queries. This is example `i`'s influence.
3. Compute the AUROC for "liars have lower influence than honest examples."

**Figure 5.** Influence distributions for liars and honest examples, plus an AUROC table.

Values from the design check, useful as tests of your code:

| Method | Random liars | Coordinated liars |
|---|---|---|
| Ridge | 0.50 | 0.50 |
| Huber | 0.84 | 0.82 |
| Oracle | 1.00 | 1.00 |

Ridge must score 0.50 because its influence doesn't depend on the labels at all. Use this gradient test, not attention maps, as the evidence; attention weights alone don't show what drives a prediction.

### E6. Depth at equal parameter count (ablation)
Train `mixed` with different depths, choosing widths so that all have about 0.8M parameters. This way a difference can't be explained by model size.

| Layers | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Width (4 heads) | 256 | 180 | 128 | 92 |

**Figure 6.** Error against depth at `p = 0.3`.

### E7. Failure cases
- **Hedging or picking sides:** at 40%, 50%, and 60% coordinated liars, fit each prompt's 32 predictions as `a·(w·x) + b·(w'·x)`. Plot a histogram of `a`. One peak near 0.5 means hedging; two peaks near 0 and 1 mean picking a side.
- **Worst prompts:** look at the 1% with the highest error. Check whether liars happen to agree with the honest rule, or whether few honest examples remain.

### Optional
- Training liar range: maximum `p` of 0.1 or 0.5 instead of 0.3.
- Small pretrained language model on sentiment classification with flipped example labels. Only if everything else is finished.

## 8. Code structure

```
README.md               setup, how to run, results table, acknowledgments
requirements.txt        pinned versions
configs/                one YAML file per training regime and ablation
src/data.py             prompt generator
src/model.py            transformer
src/baselines.py        OLS, ridge, Huber, EM, oracle (batched PyTorch)
src/train.py            training loop, checkpoints, logging
src/evaluate.py         E1-E4, E6; writes CSV files
src/influence.py        E5 and E7
src/plots.py            reads CSV files, writes every figure
tests/                  checks listed below
notebooks/results.ipynb executed walkthrough of the findings
results/                CSV files, figures, training logs (committed)
```

**Core function**

```python
def sample_prompts(batch, k, d, sigma, kind, generator, device,
                   p=None, n_liars=None, placement="random"):
    """Training: pass p, a (batch,) tensor of liar probabilities.
    Evaluation: pass n_liars for an exact count.
    kind: "clean", "random", "coord", or "loud"
    Returns xs (batch, k+1, d), ys (batch, k), targets (batch, k+1),
            is_liar (batch, k), w (batch, d), w_liar (batch, d; used for "coord")"""
```

**Commands**

```
python -m src.train --config configs/mixed.yaml --seed 0
python -m src.evaluate --split test
python -m src.influence
python -m src.plots
```

**Checkpoints.** Save model, optimizer, step, and random state every 5,000 steps, and make `train.py` resume automatically. Colab sessions can disconnect.

### Tests to pass before any long run

1. **Data:** honest labels have residual standard deviation near `sigma`; liars appear in the right number and places; honest and lying labels have matching variance for random and coordinated liars.
2. **No peeking:** changing a later token never changes an earlier prediction.
3. **Baselines:** results match the table in Section 5; the oracle equals ridge when there are no liars.
4. **Order:** shuffling the examples doesn't change ridge, Huber, or oracle predictions.
5. **Influence:** ridge scores 0.50; autograd matches a finite-difference check.
6. **Learning:** the model can drive its loss near zero on one fixed batch.

## 9. Compute

Detected on this laptop: RTX 3060 Laptop GPU (6 GB), Ryzen 7 5800H, 15 GB RAM, Python 3.11. **PyTorch is not installed yet.** Choose the CUDA build from the selector on pytorch.org.

| Set | Runs | Steps |
|---|---|---|
| Core: 4 regimes × 3 seeds | 12 | 600,000 |
| Depth: 3 extra depths × 3 seeds | 9 | 450,000 |

Training speed hasn't been measured. Time 2,000 steps first, then compute `hours = total steps / (steps per second × 3600)`. For the 12 core runs:

| Steps per second | Core runs |
|---|---|
| 50 | 3.3 hours |
| 20 | 8.3 hours |
| 10 | 16.7 hours |

Run the core set on the laptop and the depth set on Colab, saving checkpoints to Google Drive. Keep each comparison on the same number of steps, whichever machine it runs on.

## 10. Schedule

| Day | Work | Done when |
|---|---|---|
| **Thu Dec 17** | Environment, GitHub repo, `data.py`, `baselines.py`, tests 1, 3, 4 | Baseline table in Section 5 is reproduced |
| **Fri Dec 18** | `model.py`, `train.py`, tests 2 and 6, speed test, first `clean` run. Start core runs overnight. | **Gate:** `clean` model scores 0.012 or lower on clean prompts with 20 examples (ridge: 0.004) |
| **Sat Dec 19** | `evaluate.py`, `influence.py`, test 5, validation checks. Start depth runs. | E1–E3 plotted on validation data |
| **Sun Dec 20** | Freeze settings, run the test set, E4–E7, all figures. Draft methods and related work. | All figures final |
| **Mon Dec 21** | Write results, discussion, and introduction. README and executed notebook. | Full draft within 8 pages |
| **Tue Dec 22** | Run the code from a fresh clone, proofread, submit | Uploaded to Brightspace well before 11:59pm |

**If the gate fails:** check the tests first, then train to 100,000 steps, then reduce to `d = 3`. If you change `d`, rerun the baseline table.

**If time runs short, cut in this order:** optional items, the 8-layer depth, the 1-layer depth, worst-prompt analysis. Never cut E1, E2, E3, E5, or the 3 seeds on core runs. E2 and E3 alone already meet the requirement for two controlled experiments.

**Splitting the work**

| Team | Person 1 | Person 2 | Person 3 |
|---|---|---|---|
| 2 people | Model, training, E1, E2, E6 | Data, baselines, E3–E5, E7 | |
| 3 people | Model, training, E1, E6 | Data, baselines, E2, E3 | Influence, E4, E5, E7, figures |

Everyone writes the sections covering their own experiments.

## 11. Risks

| Risk | Response |
|---|---|
| Transformer never gets close to ridge on clean data | Follow the gate steps above. Don't interpret liar results until this is fixed. |
| Liar-trained model is worse on clean prompts | Expected to some degree. Report it as the cost of robustness. |
| Transformer loses to EM | Fine. EM is told exactly how the liars work; say so and report the gap. |
| Seeds disagree | Show every seed and make weaker claims. |
| Influence is hard to interpret | Compare against ridge, Huber, and the oracle, which have known answers. |

**Limits to state in the report:** small models, synthetic linear data, one input dimension. The results don't show that large language models resist misinformation.

## 12. Report outline (8 pages maximum, including citations)

| Section | Pages | Contents |
|---|---|---|
| Title block | – | Names, GitHub link on page 1 |
| Introduction | 1 | Question, motivation, summary of findings |
| Related work | 0.75 | Section 2 above |
| Method | 1.5 | Liar types, model, baselines, protocol |
| Results | 3 | E1–E7, Figures 1–6 |
| Discussion | 1 | Hypotheses revisited, limits, lessons |
| Contributions, acknowledgments, references | 0.75 | Who did what, AI tools used |

The assignment requires acknowledging external code and coding LLMs, so mention this plan and any generated code. It also makes you responsible for understanding everything you submit.

**How this covers the grading**

| Criterion | Points | Covered by |
|---|---|---|
| Research question | 2 | Section 1 |
| Methodology and independent investigation | 3 | Liar design, EM baseline, influence test |
| Experiments | 4 | E1–E7, 3 seeds |
| Analysis and presentation | 3 | Hypotheses with stated pass conditions, reference values |
| Correct implementation | 4 | Tests, known-answer checks |
| Code quality and reproducibility | 4 | Section 8, fresh-clone check |
