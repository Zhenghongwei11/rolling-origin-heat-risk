#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.graphics import renderPDF, renderPM
from svglib.svglib import svg2rlg

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.figures.fig1_workflow_svg import build_svg  # noqa: E402


def ensure_dirs() -> None:
    Path("plots/publication/pdf").mkdir(parents=True, exist_ok=True)
    Path("plots/publication/png").mkdir(parents=True, exist_ok=True)
    Path("plots/publication/svg").mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(f"plots/publication/pdf/{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"plots/publication/png/{stem}.png", dpi=300, bbox_inches="tight")


def emit_fig1_workflow_from_master() -> None:
    """
    Fig1 is a workflow/architecture schematic rendered from a deterministic SVG.
    """
    # Script-generated SVG → deterministic PDF/PNG, no generative assets required.
    svg_path = Path("plots/publication/svg/fig1_workflow.svg")
    svg_path.write_text(build_svg(), encoding="utf-8")

    drawing = svg2rlg(str(svg_path))
    renderPDF.drawToFile(drawing, "plots/publication/pdf/fig1_workflow.pdf")
    renderPM.drawToFile(drawing, "plots/publication/png/fig1_workflow.png", fmt="PNG", dpi=300)


def _draw_box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str,
              facecolor: str, edgecolor: str = "#34495E", fontsize: int = 10,
              weight: str = "normal") -> None:
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.4,
        facecolor=facecolor,
        edgecolor=edgecolor,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, weight=weight, color="#17202A", wrap=True)


def _draw_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                            linewidth=1.4, color="#566573")
    ax.add_patch(arrow)


def plot_fig2(analysis: pd.DataFrame, forecast_paired: pd.DataFrame) -> None:
    # Fig1 is a mastered editorial schematic for consistent visual quality.
    # Keep the signature stable; inputs are unused.
    _ = analysis
    _ = forecast_paired
    emit_fig1_workflow_from_master()


def plot_fig3(forecast_paired: pd.DataFrame) -> None:
    d = forecast_paired.sort_values("horizon_weeks")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = d["horizon_weeks"].astype(int)
    y = d["delta_vs_baseline"].astype(float)
    lo = d["ci_lower"].astype(float)
    hi = d["ci_upper"].astype(float)

    ax.axhline(0, color="#7B7D7D", lw=1.2, ls="--")
    ax.plot(x, y, color="#117A65", alpha=0.75, lw=2)
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", color="#117A65",
                ecolor="#117A65", elinewidth=2, capsize=5, markersize=9)

    ax.set_xlabel("Lead time")
    ax.set_ylabel("Paired MAE difference (per 100,000; baseline − ridge)")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["1 week", "2 weeks", "3 weeks"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    save_fig(fig, "fig2_mae_improvement")
    plt.close(fig)


def plot_fig4(hardening: pd.DataFrame) -> None:
    """
    Fig3: Comparator hardening analysis. Shows whether the revised model checks
    support the manuscript's updated interpretation.
    """
    required = {"model", "horizon_weeks", "delta_vs_harmonic_baseline", "ci_lower", "ci_upper"}
    missing = required - set(hardening.columns)
    if missing:
        raise ValueError(
            f"plot_fig4: hardening_comparators.tsv is missing required columns: {missing}. "
            "Re-run stage_analysis.py to regenerate the file."
        )

    d = hardening.copy()
    d["horizon_weeks"] = d["horizon_weeks"].astype(int)
    d["delta_vs_harmonic_baseline"] = d["delta_vs_harmonic_baseline"].astype(float)
    d["ci_lower"] = d["ci_lower"].astype(float)
    d["ci_upper"] = d["ci_upper"].astype(float)

    label_map = {
        "autoregressive_seasonal_ridge": "Autoregressive\nseasonal ridge",
        "poisson_offset_climate": "Poisson offset\nclimate model",
        "quadratic_distributed_lag_ridge": "Quadratic distributed-\nlag ridge",
    }
    palette = {
        "autoregressive_seasonal_ridge": "#6C3483",
        "poisson_offset_climate": "#1F618D",
        "quadratic_distributed_lag_ridge": "#117A65",
    }
    ordered_models = [
        "autoregressive_seasonal_ridge",
        "poisson_offset_climate",
        "quadratic_distributed_lag_ridge",
    ]
    d = d[d["model"].isin(ordered_models)].copy()
    if d.empty:
        raise ValueError("plot_fig4: no recognized hardening comparator rows found.")

    offsets = {1: -0.18, 2: 0.0, 3: 0.18}
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.axhline(0, color="#7B7D7D", lw=1.2, ls="--")

    for model_i, model in enumerate(ordered_models):
        dd = d[d["model"] == model].sort_values("horizon_weeks")
        x = [model_i + offsets[int(h)] for h in dd["horizon_weeks"]]
        y = dd["delta_vs_harmonic_baseline"].to_numpy(dtype=float)
        lo = dd["ci_lower"].to_numpy(dtype=float)
        hi = dd["ci_upper"].to_numpy(dtype=float)
        color = palette[model]
        for xx, yy, ll, hh, horizon in zip(x, y, lo, hi, dd["horizon_weeks"], strict=False):
            ax.errorbar(
                xx,
                yy,
                yerr=[[yy - ll], [hh - yy]],
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=1.8,
                capsize=4,
                markersize=7.5,
            )
            ax.text(xx, yy + 0.00035, f"{int(horizon)}w", ha="center", va="bottom", fontsize=8, color="#17202A")

    ax.set_xticks(range(len(ordered_models)))
    ax.set_xticklabels([label_map[m] for m in ordered_models])
    ax.set_ylabel("MAE difference vs harmonic baseline\n(per 100,000; positive favors comparator)")
    ax.set_ylim(-0.0027, 0.0095)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)

    fig.tight_layout()
    save_fig(fig, "fig3_hardening_comparators")
    plt.close(fig)


def plot_fig5(expected_cost: pd.DataFrame) -> None:
    """
    Fig4: Decision-utility summary (policy frontier) expressed as expected cost.
    Uses real pipeline output from results/benchmarks/expected_cost.tsv.
    Raises ValueError if required columns are absent (no synthetic fallback).
    """
    required = {"cost_ratio", "policy", "expected_cost"}
    missing = required - set(expected_cost.columns)
    if missing:
        raise ValueError(
            f"plot_fig5: expected_cost.tsv is missing required columns: {missing}. "
            "Re-run stage_analysis.py to regenerate the file."
        )

    d = expected_cost.copy()
    if "event_quantile" in d.columns:
        d = d[d["event_quantile"].astype(float) == 0.90].copy()
        if d.empty:
            raise ValueError("plot_fig5: expected_cost.tsv contains event_quantile but has no rows at 0.90.")
    d["cost_ratio"] = d["cost_ratio"].astype(int)
    d = d.sort_values(["policy", "cost_ratio"])
    policies = list(d["policy"].dropna().astype(str).unique())
    if not policies:
        raise ValueError("plot_fig5: no policies found in expected_cost.tsv")

    # Treat cost ratios as ordered categories (equal spacing) for readability.
    ratios = sorted(d["cost_ratio"].unique().tolist())
    pos = {r: i for i, r in enumerate(ratios)}

    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    colors = {
        "hazard_only": "#AF601A",
        "health_risk": "#1F618D",
    }
    for pol in policies:
        dd = d[d["policy"].astype(str) == pol].sort_values("cost_ratio")
        x = dd["cost_ratio"].astype(int).map(pos).to_numpy()
        y = dd["expected_cost"].astype(float).to_numpy()
        ax.plot(x, y, lw=2.2, marker="o", markersize=7, label=pol.replace("_", " "), color=colors.get(pol, None))

    ax.set_xlabel("Miss:false-alarm cost ratio (1:ratio)")
    ax.set_ylabel("Expected cost (per evaluation week)")
    ax.set_xticks(list(pos.values()))
    ax.set_xticklabels([str(r) for r in ratios])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig4_expected_cost")
    plt.close(fig)


def plot_figS2_expected_cost_threshold_sensitivity(expected_cost: pd.DataFrame) -> None:
    """
    Supplementary Figure S2: Expected-cost frontier sensitivity to the event-definition quantile.
    Uses results/benchmarks/expected_cost.tsv (event_quantile ∈ {0.85, 0.90, 0.95}).
    """
    if "event_quantile" not in expected_cost.columns:
        return
    d = expected_cost.copy()
    d = d.dropna(subset=["event_quantile", "cost_ratio", "policy", "expected_cost"]).copy()
    d["event_quantile"] = d["event_quantile"].astype(float)
    d["cost_ratio"] = d["cost_ratio"].astype(int)

    qs = [0.85, 0.90, 0.95]
    d = d[d["event_quantile"].isin(qs)].copy()
    if d.empty:
        return

    policies = ["hazard_only", "health_risk"]
    ratios = sorted(d["cost_ratio"].unique().tolist())
    pos = {r: i for i, r in enumerate(ratios)}

    palette = {0.85: "#7D3C98", 0.90: "#1F618D", 0.95: "#117A65"}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for ax, pol in zip(axes, policies, strict=False):
        dd_pol = d[d["policy"].astype(str) == pol].copy()
        for q in qs:
            dd = dd_pol[dd_pol["event_quantile"].astype(float) == float(q)].sort_values("cost_ratio")
            if dd.empty:
                continue
            x = dd["cost_ratio"].astype(int).map(pos).to_numpy()
            y = dd["expected_cost"].astype(float).to_numpy()
            ax.plot(
                x,
                y,
                lw=2.0,
                marker="o",
                markersize=5.5,
                label=f"q={int(q*100)}%",
                color=palette.get(float(q), None),
                alpha=0.9,
            )
        ax.set_title(pol.replace("_", " "))
        ax.set_xlabel("Miss:false-alarm cost ratio (1:ratio)")
        ax.set_xticks(list(pos.values()))
        ax.set_xticklabels([str(r) for r in ratios])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Expected cost (per evaluation week)")
    axes[1].legend(frameon=False, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "figS2_expected_cost_threshold_sensitivity")
    plt.close(fig)

def plot_figS1_station_weights() -> None:
    """
    Supplementary Figure S1: Station composition and weights used to construct
    population-weighted climate signals.
    """
    station_path = Path("data/raw/noaa_daily_station.csv")
    if not station_path.exists():
        raise FileNotFoundError(f"Missing station file: {station_path}")

    d = pd.read_csv(station_path)
    cols = {"STATION", "station_label", "weight"}
    missing = cols - set(d.columns)
    if missing:
        raise ValueError(f"plot_figS1_station_weights: missing columns: {missing}")

    weights = (
        d.loc[:, ["STATION", "station_label", "weight"]]
        .dropna()
        .drop_duplicates()
        .sort_values("weight", ascending=False)
    )
    weights["label"] = weights["station_label"].astype(str) + " (" + weights["STATION"].astype(str) + ")"

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.barh(weights["label"], weights["weight"], color="#1F618D", alpha=0.85)
    ax.invert_yaxis()
    ax.set_xlabel("Population weight")
    ax.set_ylabel("")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)

    for y, w in enumerate(weights["weight"].astype(float).tolist()):
        ax.text(w + 0.005, y, f"{w:.2f}", va="center", fontsize=9, color="#154360")

    ax.set_xlim(0, max(0.30, float(weights["weight"].max()) + 0.05))
    fig.tight_layout()
    save_fig(fig, "figS1_station_weights")
    plt.close(fig)


def main() -> int:
    ensure_dirs()

    analysis_path = Path("results/analysis/analysis_table.tsv")
    paired_path = Path("results/benchmarks/forecast_eval_paired.tsv")
    cost_path = Path("results/benchmarks/expected_cost.tsv")
    hardening_path = Path("results/benchmarks/hardening_comparators.tsv")
    if not analysis_path.exists() or not paired_path.exists():
        raise FileNotFoundError("Missing required analysis outputs for figure generation")

    analysis = pd.read_csv(analysis_path, sep="\t")
    forecast_paired = pd.read_csv(paired_path, sep="\t")

    plot_fig2(analysis, forecast_paired)
    plot_fig3(forecast_paired)

    if not hardening_path.exists():
        raise FileNotFoundError(f"Hardening comparator file not found: {hardening_path}. Re-run stage_analysis.py.")
    hardening = pd.read_csv(hardening_path, sep="\t")
    plot_fig4(hardening)

    if not cost_path.exists():
        raise FileNotFoundError(f"Expected cost file not found: {cost_path}. Re-run stage_analysis.py.")
    expected_cost = pd.read_csv(cost_path, sep="\t")
    plot_fig5(expected_cost)
    plot_figS1_station_weights()
    plot_figS2_expected_cost_threshold_sensitivity(expected_cost)

    Path("docs/FIGURE_PROVENANCE.tsv").write_text(
        "figure_panel\tscript_path\tanchor_tables\n"
        "Fig1\tscripts/pipeline/stage_figures.py\tplots/publication/svg/fig1_workflow.svg\n"
        "Fig2\tscripts/pipeline/stage_figures.py\tresults/benchmarks/forecast_eval_paired.tsv\n"
        "Fig3\tscripts/pipeline/stage_figures.py\tresults/benchmarks/hardening_comparators.tsv\n"
        "Fig4\tscripts/pipeline/stage_figures.py\tresults/benchmarks/expected_cost.tsv; results/benchmarks/policy_thresholds.tsv\n",
        encoding="utf-8",
    )
    prov = Path("docs/FIGURE_PROVENANCE.tsv").read_text(encoding="utf-8")
    Path("docs/FIGURE_PROVENANCE.tsv").write_text(
        prov
        + "FigS1\tscripts/pipeline/stage_figures.py\tdata/raw/noaa_daily_station.csv\n"
        + "FigS2\tscripts/pipeline/stage_figures.py\tresults/benchmarks/expected_cost.tsv\n",
        encoding="utf-8",
    )

    Path("docs/PLOT_STYLE_GUIDE.md").write_text(
        "# Plot Style Guide\n\n"
        "- Palette: high-contrast, color-blind safer tones (#C0392B outcome, #1F618D climate, #117A65 improvement)\n"
        "- Lines: >=1.5 pt in main panels; visible zero-reference line where needed\n"
        "- Typography: consistent sans-serif for figures and legends\n"
        "- Export: vector PDF + 300-dpi PNG\n",
        encoding="utf-8",
    )

    print("Figures stage generated Fig1/Fig2/Fig3/Fig4 + FigS1/FigS2 and updated provenance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
