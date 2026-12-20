"""Draw every report figure from the saved CSV files.

    python -m src.plots                 # results/val   -> results/val/figures
    python -m src.plots --split test    # results/test  -> results/test/figures

Each figure is saved as PDF (for the report) and PNG. Figures whose data does not exist yet
are skipped. Transformer lines are means over seeds; small dots show the individual seeds.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
P_MAX = 0.3  # upper end of the liar probabilities used in training

# A method keeps its color and marker in every figure. Classical methods are gray.
STYLE = {
    "clean": dict(label="Trained on clean", color="#257de0", marker="o"),
    "random": dict(label="Trained on random liars", color="#f47230", marker="s"),
    "coord": dict(label="Trained on coordinated liars", color="#00b894", marker="^"),
    "mixed": dict(label="Trained on both", color="#f2a600", marker="D"),
    "ols": dict(label="Least squares", color="#a8a8a8", linestyle=(0, (1, 1.5))),
    "ridge": dict(label="Ridge", color="#8a8a8a", linestyle="--"),
    "huber": dict(label="Huber", color="#5c5c5c", linestyle="-."),
    "em_random": dict(label="EM (random)", color="#191919", linestyle=":"),
    "em_coord": dict(label="EM (coordinated)", color="#191919", linestyle=":"),
    "oracle": dict(label="Oracle", color="#bdbdbd", linestyle="-"),
}
REGIMES = ["clean", "random", "coord", "mixed"]
KIND_LABEL = {"random": "Random liars", "coord": "Coordinated liars", "loud": "Loud liars", "clean": "No liars"}
KIND_STYLE = {"random": dict(color="#ee7fac", marker="s"), "coord": dict(color="#008a17", marker="^"),
              "loud": dict(color="#6a4ce2", marker="o")}
DEPTH_OF = {"mixed_depth1": 1, "mixed_depth2": 2, "mixed": 4, "mixed_depth8": 8}  # layers per model
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fd", "#8fbdf0", "#257de0", "#0d3f7d"])

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#b5b5b5",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlelocation": "left", "legend.frameon": False,
    "lines.linewidth": 1.7, "lines.markersize": 4.5, "figure.constrained_layout.use": True, "pdf.fonttype": 42,
})

ERROR_LABEL = "Error (0 = perfect, 1 = predict zero)"


def plain_log(axis):
    """Log axis labelled 0.01, 0.1, 1 instead of powers of ten."""
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def method_line(ax, data, x, method, label=None):
    """Mean line for one method, plus a dot per seed or a band for the prompt interval."""
    rows = data[data.method == method]
    if rows.empty:
        return
    style = {**STYLE[method], **({"label": label} if label else {})}
    mean = rows.groupby(x).error.mean()
    ax.plot(mean.index, mean.values, zorder=3 if method in REGIMES else 2, **style)
    if method in REGIMES:
        ax.scatter(rows[x], rows.error, s=5, color=style["color"], alpha=0.55, linewidths=0, zorder=4)
    else:
        ax.fill_between(rows[x], rows.ci_low, rows.ci_high, color=style["color"], alpha=0.15, linewidth=0)


def figure1(tables):
    """E1: the clean-trained transformer against ridge and least squares."""
    data = tables["clean_curve"]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for method in ("ols", "ridge", "clean"):
        method_line(ax, data, "n_examples", method, {"clean": "Transformer (clean)"}.get(method))
    ax.set(yscale="log", ylim=(0.003, 3), xlim=(0, 20.4), xticks=range(0, 21, 5),
           xlabel="Examples in the prompt", ylabel=ERROR_LABEL)
    plain_log(ax.yaxis)
    ax.legend(loc="upper right")
    return fig


def figure2(tables):
    """E2: error against the liar fraction."""
    data = tables["fraction"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.5), sharey=True)
    for ax, kind in zip(axes, ("random", "coord")):
        part = data[data.kind == kind]
        ax.axvspan(0, P_MAX, color="#f3f3f3", linewidth=0, zorder=0)
        ax.text(0.005, 2.75, "seen in training", color=MUTED, fontsize=7, va="top")
        for method in ("ridge", "huber", f"em_{kind}", "oracle", *REGIMES):
            method_line(ax, part, "fraction", method, "EM (told the liar type)" if "em_" in method else None)
        ax.set(yscale="log", ylim=(0.003, 3), xlim=(0, 0.615), xlabel="Fraction of liars", title=KIND_LABEL[kind])
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        plain_log(ax.yaxis)
    for value, name in ((0.5, "hedge"), (1.0, "pick a side"), (2.0, "follow liars")):
        axes[1].plot([0.45, 0.615], [value, value], color=INK, linewidth=0.8, zorder=1)
        axes[1].text(0.622, value, name, fontsize=7, va="center", color=INK, clip_on=False)
    axes[0].set_ylabel(ERROR_LABEL)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    return fig


def figure3(tables):
    """E3: training regime against test liar type, at 30% liars."""
    data = tables["fraction"]
    data = data[np.isclose(data.fraction, 0.3)]
    methods = [m for m in (*REGIMES, "huber", "em_random", "em_coord") if m in set(data.method)]
    kinds = ["random", "coord", "loud"]
    grid = data.groupby(["method", "kind"]).error.mean().unstack().loc[methods, kinds].values
    fig, ax = plt.subplots(figsize=(4.6, 0.36 * len(methods) + 0.8))
    norm = LogNorm(0.01, 3)
    ax.imshow(grid, cmap=BLUES, norm=norm, aspect="auto")
    for i, j in np.ndindex(grid.shape):
        ax.text(j, i, f"{grid[i, j]:.3f}" if grid[i, j] < 1 else f"{grid[i, j]:.2f}", ha="center", va="center",
                color="white" if norm(grid[i, j]) > 0.55 else INK)
    ax.set_xticks(range(3), [KIND_LABEL[k].replace(" ", "\n") for k in kinds], color=INK)
    ax.set_yticks(range(len(methods)), [STYLE[m]["label"] for m in methods], color=INK)
    ax.set_xticks(np.arange(0.5, 2), minor=True)
    ax.set_yticks(np.arange(0.5, len(methods) - 1), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.xaxis.tick_top()
    if len(methods) > 3:
        ax.axhline(sum(m in REGIMES for m in methods) - 0.5, color=INK, linewidth=0.8)
    return fig


def figure4(tables):
    """E4: the same number of liars placed first, spread out, or last."""
    data = tables["position"]
    data = data[data.n_liars == data.n_liars.max()]
    methods = [m for m in (*REGIMES, "ridge", "huber", "oracle") if m in set(data.method)]
    places = {"first": ("#0d3f7d", "<"), "random": ("#8fbdf0", "o"), "last": ("#257de0", ">")}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 0.33 * len(methods) + 1.1), sharey=True, sharex=True)
    for ax, kind in zip(axes, ("random", "coord")):
        table = data[data.kind == kind].groupby(["method", "placement"]).error.mean().unstack()
        for row, method in enumerate(methods):
            values = table.loc[method]
            ax.plot([values.min(), values.max()], [row, row], color="#c9c9c9", linewidth=1.5, zorder=1)
            for offset, (place, (color, marker)) in zip((-0.22, 0, 0.22), places.items()):
                ax.scatter(values[place], row + offset, color=color, marker=marker, s=34, edgecolors="white",
                           linewidths=0.8, zorder=3)
        ax.set(xscale="log", title=KIND_LABEL[kind], xlabel=ERROR_LABEL)
        plain_log(ax.xaxis)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(methods)), [STYLE[m]["label"] for m in methods], color=INK)
    axes[0].invert_yaxis()
    handles = [Line2D([], [], color=c, marker=m, linestyle="", label=label) for label, (c, m) in
               zip(("Liars first", "Spread out", "Liars last"), places.values())]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    return fig


def figure5(tables):
    """E5: how well influence separates liars, and the distributions behind it."""
    summary, hist = tables["influence"], tables["influence_hist"]
    methods = [m for m in (*REGIMES, "ridge", "huber", "em_random", "em_coord") if m in set(summary.method)]
    shown = [m for m in ("clean", "mixed") if m in methods] or methods[:1]
    fig = plt.figure(figsize=(6.8, 3.0))
    grid = fig.add_gridspec(len(shown), 2, width_ratios=(1.25, 1))
    ax = fig.add_subplot(grid[:, 0])
    for offset, (kind, style) in zip((-0.2, 0, 0.2), KIND_STYLE.items()):
        for row, method in enumerate(methods):
            values = summary[(summary.method == method) & (summary.kind == kind)].auroc
            ax.scatter(values, [row + offset] * len(values), s=20, linewidths=0.5, edgecolors="white", zorder=3,
                       label=KIND_LABEL[kind] if row == 0 else None, **style)
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle="--")
    ax.set_yticks(range(len(methods)), [STYLE[m]["label"] for m in methods], color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="AUROC (0.5 = chance)", title="Do liars have less influence?")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=3, columnspacing=1, handletextpad=0.2)

    groups = {"honest": ("Honest", "#257de0"), "liar": ("Liars", "#f47230")}
    first = None
    for row, method in enumerate(shown):
        ax = fig.add_subplot(grid[row, 1], sharex=first)
        first = first or ax
        part = hist[(hist.method == method) & (hist.kind == "coord")]
        for group, (_, color) in groups.items():
            h = part[part.group == group].groupby("bin_low").share.mean()
            edges = np.append(h.index, part.bin_high.max())
            ax.stairs(h.values, edges, fill=True, color=color, alpha=0.25)
            ax.stairs(h.values, edges, color=color, linewidth=1.3)
        ax.set(title=STYLE[method]["label"], yticks=[], ylabel="Share")
        if row == 0:
            ax.legend(handles=[Patch(color=c, alpha=0.6, label=name) for name, c in groups.values()])
    ax.set_xlabel("Influence on the prediction")
    return fig


def figure6(tables):
    """E6: depth at equal parameter count. Left: error. Right: how well influence separates liars."""
    errors, detection = tables["depth"], tables["influence"]
    detection = detection.assign(layers=detection.method.map(DEPTH_OF))
    depths = sorted(DEPTH_OF.values())
    place = {n: i for i, n in enumerate(depths)}
    dashes = (0, (4, 2))
    styles = {"coord": KIND_STYLE["coord"], "random": KIND_STYLE["random"], "clean": dict(color=MUTED, marker="o")}

    def draw(ax, rows, value, kind):
        """Mean over seeds per depth, a dot per seed, and Huber's value as a dashed line."""
        style, models = styles[kind], rows[rows.layers.notna()]
        mean = models.groupby("layers")[value].mean()
        ax.plot([place[n] for n in mean.index], mean.values, label=KIND_LABEL[kind], zorder=3, **style)
        ax.scatter([place[n] for n in models.layers], models[value], s=5, color=style["color"], alpha=0.55,
                   linewidths=0, zorder=4)
        huber = rows[rows.method == "huber"][value]
        if len(huber):
            ax.axhline(huber.iloc[0], color=style["color"], linewidth=1, linestyle=dashes, zorder=2)

    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 3.1))
    for kind, f in (("coord", 0.3), ("random", 0.3), ("clean", 0.0)):
        draw(left, errors[(errors.kind == kind) & np.isclose(errors.fraction, f)], "error", kind)
    left.set(yscale="log", title="Error with 30% liars", ylabel=ERROR_LABEL)
    plain_log(left.yaxis)
    for kind in ("coord", "random"):
        draw(right, detection[detection.kind == kind], "auroc", kind)
    right.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
    right.text(len(depths) - 0.9, 0.51, "chance", color=MUTED, fontsize=7, ha="right", va="bottom")
    right.set(ylim=(0.45, 1), title="Do liars have less influence? (20% liars)", ylabel="AUROC (1 = perfect)")
    for ax in (left, right):
        ax.set_xticks(range(len(depths)), depths)
        ax.set(xlim=(-0.2, len(depths) - 0.8), xlabel="Layers (about 0.8M parameters each)")
    handles, labels = left.get_legend_handles_labels()
    handles.append(Line2D([], [], color=MUTED, linewidth=1, linestyle=dashes))
    fig.legend(handles, labels + ["Huber on the same prompts"], loc="outside lower center", ncol=4)
    return fig


def figure7(tables):
    """E7: whether each method hedges or picks a side when coordinated liars are numerous."""
    data = tables["sides_hist"]
    methods = [m for m in (*REGIMES, "huber", "em_coord") if m in set(data.method)]
    counts = sorted(data.n_liars.unique())
    fig, axes = plt.subplots(len(methods), len(counts), figsize=(6.8, 0.72 * len(methods) + 0.8),
                             sharex=True, sharey="row", squeeze=False)
    for i, method in enumerate(methods):
        for j, n_liars in enumerate(counts):
            ax = axes[i, j]
            h = data[(data.method == method) & (data.n_liars == n_liars)].groupby("bin_low").share.mean()
            edges = np.append(h.index, data.bin_high.max())
            ax.stairs(h.values, edges, fill=True, color=STYLE[method]["color"], alpha=0.8)
            ax.set(yticks=[], xticks=[0, 0.5, 1], xlim=(-0.5, 1.5))
            ax.spines["left"].set_visible(False)
            if i == 0:
                ax.set_title(f"{n_liars / 20:.0%} liars")
            if j == 0:
                ax.set_ylabel(STYLE[method]["label"].replace("Trained on ", "Trained on\n"), rotation=0,
                              ha="right", va="center")
    for ax in axes[-1]:
        ax.set_xticks([0, 0.5, 1], ["liars", "hedge", "honest"], fontsize=7)
    return fig


FIGURES = {
    "fig1_clean_curve": (figure1, ["clean_curve"]),
    "fig2_liar_fraction": (figure2, ["fraction"]),
    "fig3_transfer": (figure3, ["fraction"]),
    "fig4_position": (figure4, ["position"]),
    "fig5_influence": (figure5, ["influence", "influence_hist"]),
    "fig6_depth": (figure6, ["depth", "influence"]),
    "fig7_sides": (figure7, ["sides_hist"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    folder = args.results / args.split
    (folder / "figures").mkdir(parents=True, exist_ok=True)
    for name, (draw, needed) in FIGURES.items():
        missing = [table for table in needed if not (folder / f"{table}.csv").exists()]
        if missing:
            print(f"{name}: skipped, no {', '.join(missing)} results yet")
            continue
        fig = draw({table: pd.read_csv(folder / f"{table}.csv") for table in needed})
        for suffix in ("pdf", "png"):
            fig.savefig(folder / "figures" / f"{name}.{suffix}", dpi=200)
        plt.close(fig)
        print(f"{name}: done")


if __name__ == "__main__":
    main()
