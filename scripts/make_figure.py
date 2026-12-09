"""Report figures, read from the score caches and results/tables/results.json. Figure 1 is the
upper tail of the scores by group for each detector, with the RAID threshold and the
cross-fitted essay thresholds. If results/tables/exploratory.json exists, Figure 2 is the flag
rate on each prompt under leave one prompt out thresholds (--prompts-only draws just that one).

Colors: the first three categorical slots of the reference palette (blue, orange, aqua),
which pass the all-pairs colorblind checks in light mode, plus a neutral gray for the
RAID human reference. Each series also has its own line style, so the figure survives
grayscale printing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import load_config, p  # noqa: E402
from audit.run import pair_tag  # noqa: E402
from audit.scores import load_scores  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = [  # label, color, linestyle
    ("RAID human, held out", "#8a8984", "-"),
    ("PERSUADE, other students", "#2a78d6", "-"),
    ("PERSUADE, ELL students", "#eb6834", "--"),
    ("RAID AI", "#1baf7a", ":"),
]
NAMES = {"fastdetectgpt": "Fast-DetectGPT", "binoculars": "Binoculars"}


def style():
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})


def main():
    cfg = load_config()
    pair = sys.argv[1] if len(sys.argv) > 1 else "primary"
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else p(cfg, "figures")
    tag = pair_tag(cfg, pair)
    res = json.loads((p(cfg, "tables") / "results.json").read_text())
    proc, sc = p(cfg, "processed"), p(cfg, "scores") / tag
    raid = pd.read_parquet(proc / "raid_human.parquet")[["text_id", "split"]].merge(load_scores(sc, "raid_human"), on="text_id")
    per = pd.read_parquet(proc / "persuade_scored_view.parquet")
    ai = pd.concat([load_scores(sc, "raid_ai"), load_scores(sc, "raid_ai_pilot")])

    style()
    out_dir.mkdir(parents=True, exist_ok=True)
    tails(res, raid, per, ai, out_dir)
    if (p(cfg, "tables") / "exploratory.json").exists():
        by_prompt(out_dir)


TAIL_GRID = 400      # points on the x axis where each RAID curve is evaluated
BLOCK = 10           # essays averaged into each drawn point of an essay curve
Y_MIN = 0.0008       # lower edge of the log y axis


def block_means(values, size=BLOCK):
    """Microaggregation of one group's scores. Sort them, drop the values.size % size lowest,
    and average consecutive blocks of `size` values. Returns each block's mean score, ascending,
    and the share of the group above the middle of that block, so every point rests on `size`
    essays and no single essay can be read from the curve."""
    v = np.sort(np.asarray(values, dtype=float))
    b = v[v.size % size:].reshape(-1, size)
    above = size * np.arange(len(b) - 1, -1, -1) + size / 2
    return b.mean(axis=1), above / v.size


def tails(res, raid, per, ai, out_dir):
    """Figure 1, upper tail view: share of each group scoring above x (log scale). Where a curve
    meets a threshold line is about that group's flag rate at that threshold.

    The public RAID curves are evaluated on a grid of TAIL_GRID score values. The two PERSUADE
    curves are microaggregated by block_means, so each drawn point is the mean score of BLOCK
    essays in score order and no point rests on fewer than BLOCK essays, the same small cell
    rule as the tables. The x range comes only from RAID quantiles and the visible block means
    (decision log entries 18 and 19)."""
    fig, axes = plt.subplots(1, 2, figsize=(3.33, 2.2), sharey=True)
    for ax, det in zip(axes, ["fastdetectgpt", "binoculars"]):
        groups = [raid.loc[raid.split == "holdout", det], per.loc[per.ell == "other", det],
                  per.loc[per.ell == "ELL", det], ai[det]]
        blocks = {i: block_means(groups[i].values) for i in (1, 2)}
        lo = np.quantile(groups[0], 0.5)
        hi = max([np.quantile(groups[0], 0.9995)] + [bx[by >= Y_MIN].max() for bx, by in blocks.values()])
        x_max = hi + 0.04 * (hi - lo)
        xs = np.linspace(lo, x_max, TAIL_GRID)
        for i, ((label, color, ls), g) in enumerate(zip(SERIES, groups)):
            if i in blocks:
                bx, by = blocks[i]
                start = max(int(np.searchsorted(bx, lo)) - 1, 0)  # one block left of the axis
                x, y = bx[start:], by[start:]
            else:
                v = np.sort(g.values)
                above = v.size - np.searchsorted(v, xs, side="right")
                keep = above >= 1
                x, y = xs[keep], above[keep] / v.size
            ax.plot(x, y, color=color, ls=ls, lw=1.5 if color != SERIES[0][1] else 1.1, label=label)
        tau_r = res[det]["tau_raid"]
        tau_cf = float(np.mean(list(res[det]["tau_crossfit"].values())))
        ax.axvline(tau_r, color=INK, lw=0.8, ls=(0, (4, 2)), label="Web 1% threshold")
        ax.axvline(tau_cf, color=INK, lw=0.8, ls=(0, (5, 1.5, 1, 1.5)), label="Essay 1% threshold")
        ax.axhline(0.01, color=MUTED, lw=0.5, ls=(0, (1, 1.5)))
        ax.set_yscale("log")
        ax.set_ylim(Y_MIN, 1.0)
        ax.set_xlim(lo, x_max)
        ax.set_title(NAMES[det], fontsize=7, color=INK, pad=3)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks([0.001, 0.01, 0.1, 1.0])
    axes[0].set_yticklabels(["0.1%", "1%", "10%", "100%"])
    axes[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel("Share scoring above x")
    axes[1].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    axes[1].xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(0.05))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=6.2,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.0, labelspacing=0.35)
    fig.tight_layout(rect=(0, 0.06, 1, 0.83), w_pad=0.8)
    fig.text(0.55, 0.035, "Detector score x, higher means more likely AI", ha="center", fontsize=7, color=INK)
    fig.savefig(out_dir / "score_tails.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "score_tails.png", dpi=220, bbox_inches="tight")
    print("wrote", out_dir / "score_tails.pdf")


SHORT = {"Grades for extracurricular activities": "Grades for extracurriculars",
         "Mandatory extracurricular activities": "Mandatory extracurriculars",
         "Does the electoral college work?": "Electoral college",
         "Facial action coding system": "Facial action coding",
         '"A Cowboy Who Rode the Waves"': "A Cowboy Who Rode the Waves"}


def by_prompt(out_dir):
    """Figure 2: flag rate on each prompt when its threshold comes from the other 14 prompts.
    Prompts built on a source text sit in a shaded band. Reads results/tables/exploratory.json."""
    style()
    cfg = load_config()
    ex = json.loads((p(cfg, "tables") / "exploratory.json").read_text())
    task = ex["prompt_task"]
    dets = ["fastdetectgpt", "binoculars"]
    rates = {det: {k: 100 * v["rate"] for k, v in ex[det]["fixes"]["leave_one_prompt_out"]["by_prompt"].items()}
             for det in dets}
    order = lambda t: sorted([k for k in task if task[k] == t], key=lambda k: -(rates[dets[0]][k] + rates[dets[1]][k]))
    top, bottom = order("Independent"), order("Text dependent")
    gap = 0.7
    ys = {k: i for i, k in enumerate(top)}
    ys.update({k: len(top) + gap + i for i, k in enumerate(bottom)})
    fig, ax = plt.subplots(figsize=(3.33, 2.3))
    band_lo, band_hi = len(top) + gap - 0.55, len(top) + gap + len(bottom) - 0.45
    ax.axhspan(band_lo, band_hi, color="#f1f0ec", lw=0, zorder=0)
    marks = {"fastdetectgpt": ("#2a78d6", "o", 3.4, -0.13), "binoculars": ("#eb6834", "D", 3.0, 0.13)}
    for k, y in ys.items():
        a, b = rates[dets[0]][k], rates[dets[1]][k]
        ax.plot([a, b], [y - 0.13, y + 0.13], color="#cfcdc7", lw=1.1, zorder=1, solid_capstyle="round")
        for det in dets:  # small vertical offset so equal rates never hide each other
            c, m, ms, dy = marks[det]
            ax.plot(rates[det][k], y + dy, m, color=c, ms=ms, mec="white", mew=0.5, zorder=3)
    ax.axvline(1.0, color=INK, lw=0.7, ls=(0, (1, 1.5)), zorder=2)
    ax.text(1.06, -0.75, "1% target", fontsize=5.8, color=MUTED, ha="left", va="center")
    ax.text(4.65, len(top) - 1, "Opinion prompts", fontsize=6, color=MUTED, ha="right", va="center", style="italic")
    ax.text(4.65, band_hi - 0.75, "Built on a source text", fontsize=6, color=MUTED, ha="right", va="center",
            style="italic")
    ax.set_yticks(list(ys.values()))
    ax.set_yticklabels([SHORT.get(k, k) for k in ys], fontsize=6.3, color=INK)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(band_hi + 0.15, -1.25)
    ax.set_xlim(-0.12, 4.75)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["0%", "1%", "2%", "3%", "4%"])
    ax.set_xlabel("Share of essays flagged on the prompt", fontsize=7)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    handles = [plt.Line2D([], [], ls="", marker=marks[d][1], color=marks[d][0], ms=marks[d][2] + 0.6, label=NAMES[d])
               for d in dets]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=6.3,
               bbox_to_anchor=(0.62, 1.0), handletextpad=0.3, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "flags_by_prompt.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "flags_by_prompt.png", dpi=220, bbox_inches="tight")
    print("wrote", out_dir / "flags_by_prompt.pdf")


if __name__ == "__main__":
    if "--prompts-only" in sys.argv:  # Figure 2 only, from exploratory.json
        cfg = load_config()
        by_prompt(p(cfg, "figures"))
    else:
        main()
