"""Draw the seasonal timeline and count calibration directly from weekly records."""

from pathlib import Path
import argparse
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/tables"
INK = "#142F47"
RUST = "#A2371F"
TEAL = "#086B72"
mpl.rcParams.update(
    {
        "ps.fonttype": 42,
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def draw(out, data=DATA):
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(data / "decisions.tsv", sep="\t")
    d = d[d.cap == 3]
    assert (
        len(d) == 176 and not d.duplicated(["region", "mmwr_year", "mmwr_week"]).any()
    )
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    fig.subplots_adjust(left=0.26, bottom=0.095, top=0.90, right=0.98)
    markers = [
        ("*", RUST, 87, "Episode start"),
        ("s", TEAL, 30, "Continuing high week"),
        ("o", INK, 29, "Below threshold"),
    ]
    for k, ((r, y), g) in enumerate(d.groupby(["region", "mmwr_year"])):
        y0 = k * 3.1
        if k % 2 == 0:
            ax.axhspan(y0 - 0.6, y0 + 1.6, color="#EEF2F4", lw=0)
        ax.text(
            11.25,
            y0 + 0.5,
            r + "\n" + str(y),
            fontsize=8.5,
            ha="left",
            va="center",
            weight="bold",
            clip_on=False,
        )
        for j, (rule, label) in enumerate(
            [("a3", "First warnings"), ("a2", "Mortality")]
        ):
            yy = y0 + j
            ax.text(
                17.25, yy, label, va="center", ha="right", fontsize=8, clip_on=False
            )
            ax.scatter(g.mmwr_week, [yy] * len(g), s=4, marker=".", color="#95A6B1")
            for i, (marker, col, sz, _) in enumerate(markers):
                m = [g.start, g.high & ~g.start, ~g.high][i]
                z = g[m & g[rule]]
                ax.scatter(
                    z.mmwr_week,
                    [yy] * len(z),
                    s=sz,
                    marker=marker,
                    color=col if i != 2 else "white",
                    edgecolor=col,
                    lw=1,
                    zorder=3,
                )
    ax.set(
        xlim=(17.5, 39.5),
        ylim=(23.45, -0.75),
        yticks=[],
        xticks=range(18, 40),
        xlabel="MMWR week",
    )
    ax.tick_params(axis="x", labelsize=8)
    ax.axhline(10.85, color="#8495A1", lw=0.8)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="",
                marker=m,
                mec=c,
                mfc="white" if i == 2 else c,
                ms=np.sqrt(s),
                label=l,
            )
            for i, (m, c, s, l) in enumerate(markers)
        ],
        loc="upper center",
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0.5, 0.987),
    )
    fig.savefig(out / "Figure1.png", dpi=160)
    fig.savefig(out / "Figure1.eps", format="eps")
    plt.close(fig)
    q = pd.read_csv(data / "calibration.tsv", sep="\t")
    q = q[(q.model == "base") & (q.year > 2021)]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.55), sharey=True)
    fig.subplots_adjust(left=0.098, right=0.98, bottom=0.13, top=0.78, wspace=0.13)
    for ax, (r, g) in zip(axes, q.groupby("region")):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D7DFE3", lw=0.6)
        xx = np.arange(len(g))
        ax.vlines(
            xx, g.lower, g.upper, lw=5, color=TEAL, label="Possible recorded total"
        )
        ax.scatter(
            xx,
            g.predicted,
            color=RUST,
            marker="D",
            edgecolor="white",
            s=54,
            zorder=4,
            label="Sum of predicted means",
        )
        ax.set(
            ylim=(0, 800), xticks=xx, xticklabels=g.year.tolist(), xlim=(-0.48, 3.48)
        )
        ax.set_title(r, weight="bold", fontsize=10, color=INK)
    axes[0].set_ylabel("Heat-related deaths per season")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=2
    )
    fig.savefig(out / "Figure2.png", dpi=160)
    fig.savefig(out / "Figure2.eps", format="eps")
    plt.close(fig)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--out", type=Path, required=True)
    draw(arg.parse_args().out)
