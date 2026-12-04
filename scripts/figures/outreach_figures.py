#!/usr/bin/env python3
"""Plot temperature forecast agreement, alert reach, and weekly outreach selections."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OKABE_BLUE = "#0072B2"
OKABE_VERMILION = "#D55E00"
OKABE_GREEN = "#009E73"
OKABE_ORANGE = "#E69F00"
OKABE_PURPLE = "#CC79A7"
DARK_GRAY = "#333333"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "savefig.dpi": 300,
    })


def save_pdf(fig: plt.Figure, path: Path, *, pad_inches: float = 0.1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=pad_inches, facecolor="white")


def make_figure1_nbm_and_timeline(tables: Path, pdf: Path) -> None:
    """Figure 1: NBM agreement (2021-2025) and 8-season regional outreach selections (2022-2025)."""
    oos_all = pd.read_csv(tables / "calibration_oos_scores.tsv", sep="\t")
    led_all = pd.read_csv(tables / "model_ledger_2022_2025.tsv", sep="\t")
    skill = pd.read_csv(tables / "nbm_forecast_skill_2021_2025.tsv", sep="\t")
    dec = pd.read_csv(tables / "outreach_decisions_2022_2025.tsv", sep="\t")

    nbm_21 = oos_all[(oos_all["model"] == "season_trend_forecast_tmax") & (oos_all["mmwr_year"] == 2021)][
        ["region", "target_week", "raw_forecast_tmax", "target_observed_tmax"]
    ]
    nbm_22_25 = led_all[led_all["model"] == "season_trend_forecast_tmax"][
        ["region", "target_week", "raw_forecast_tmax", "target_observed_tmax"]
    ]
    nbm_fc = pd.concat([nbm_21, nbm_22_25], ignore_index=True).drop_duplicates()

    fig = plt.figure(figsize=(11.6, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.90, 1.42], wspace=0.27)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    lims = [12, 40]
    ax1.plot(lims, lims, color=DARK_GRAY, lw=1.0, ls="--", zorder=1, label="Identity line")
    for reg, color, marker in [("South", OKABE_BLUE, "o"), ("West", OKABE_VERMILION, "^")]:
        sub = nbm_fc[nbm_fc["region"] == reg]
        row = skill[(skill["region"] == reg) & (skill["period"] == "2021-2025")].iloc[0]
        diff_str = f"{row['mean_difference_c']:+.2f}".replace("-", "\u2212")
        lbl = f"{reg} (n=110, diff {diff_str} °C, r={row['pearson_r']:.3f})"
        ax1.scatter(
            sub["target_observed_tmax"],
            sub["raw_forecast_tmax"],
            color=color,
            marker=marker,
            s=23,
            alpha=0.72,
            edgecolors="white",
            linewidths=0.35,
            label=lbl,
            zorder=3,
        )

    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel(r"Observed nClimGrid-Daily 24 h $T_{\max}$ (°C)")
    ax1.set_ylabel(r"Operational NBM 12:00–00:00 UTC forecast $T_{\max}$ (°C)")
    ax1.set_title("A. Forecast vs. Observed Temperatures (2021–2025)", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=7.5)
    ax1.grid(alpha=0.2, lw=0.5)

    dec["target_week_dt"] = pd.to_datetime(dec["target_week"])
    seasons = [
        ("South", 2022), ("South", 2023), ("South", 2024), ("South", 2025),
        ("West", 2022), ("West", 2023), ("West", 2024), ("West", 2025),
    ]
    rev_seasons = list(reversed(seasons))
    y_positions = [i + (0.55 if i >= 4 else 0.0) for i in range(len(rev_seasons))]

    for y_idx, (reg, yr) in enumerate(rev_seasons):
        y_pos = y_positions[y_idx]
        sub = dec[(dec["region"] == reg) & (dec["mmwr_year"] == yr)].sort_values("mmwr_week")
        for row in sub.itertuples(index=False):
            wk = row.mmwr_week
            if row.severity == 2 and row.scheduled_share > 0.05:
                bg = "#CCE5F5"
            elif row.scheduled_share > 0.0:
                bg = "#EBF5FB"
            else:
                bg = "#F4F6F7"
            edge = "#99B8CC" if yr == 2025 else "#CCCCCC"
            rect = mpatches.Rectangle(
                (wk - 0.44, y_pos - 0.31), 0.88, 0.62, facecolor=bg, edgecolor=edge, linewidth=0.55, zorder=1
            )
            ax2.add_patch(rect)

            if row.onset:
                ax2.scatter([wk], [y_pos + 0.13], marker="*", s=70, color=OKABE_VERMILION, zorder=4)
            elif row.high:
                ax2.scatter([wk], [y_pos + 0.13], marker="s", s=20, color=OKABE_ORANGE, zorder=3)

            if row.nws_only_selected and row.nws_plus_mortality_selected:
                ax2.scatter([wk], [y_pos - 0.16], marker="o", s=26, color=OKABE_GREEN, zorder=5)
            elif row.nws_only_selected:
                ax2.scatter([wk], [y_pos - 0.16], marker="v", s=32, color=OKABE_BLUE, zorder=5)
            elif row.nws_plus_mortality_selected:
                ax2.scatter([wk], [y_pos - 0.16], marker="^", s=32, color=OKABE_PURPLE, zorder=5)

    # Separator between West and South blocks
    ax2.axhline(3.84, color="#B0B0B0", lw=0.8, ls=":", zorder=2)

    base, augmented = dec.nws_only_selected, dec.nws_plus_mortality_selected
    discordant = dec.loc[dec.onset.eq(True) & (base ^ augmented)]
    for row in discordant.sort_values(["mmwr_year", "region", "mmwr_week"]).itertuples(index=False):
        y_idx = rev_seasons.index((row.region, row.mmwr_year))
        y = y_positions[y_idx]
        if row.region == "West" and row.mmwr_year == 2022:
            if row.nws_only_selected:
                dx, dy, col, txt = -5.6, 0.0, OKABE_BLUE, "Jun 12 (NWS)"
            else:
                dx, dy, col, txt = 1.6, 0.56, OKABE_PURPLE, "Jul 10 (+Mort)"
        else:
            # 2025 South W26 and W30 unique +Mort captures
            col = OKABE_PURPLE
            txt = f"{row.target_week_dt:%b %d} (+Mort)"
            dx = -5.6 if row.mmwr_week == 26 else 2.6
            dy = 0.0
        ax2.annotate(
            txt,
            xy=(row.mmwr_week, y + 0.13),
            xytext=(row.mmwr_week + dx, y + dy),
            va="center",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.75, shrinkA=1, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#D0D0D0", lw=0.5, alpha=0.95),
            fontsize=6.9,
            color=col,
            fontweight="bold",
            zorder=7,
        )

    ax2.set_xlim(17.3, 39.7)
    ax2.set_ylim(-0.55, y_positions[-1] + 0.55)
    ax2.set_xticks(range(18, 40, 2))
    ax2.set_yticks(y_positions)
    ax2.set_yticklabels([f"{r} {y}" + (" *" if y == 2025 else "") for r, y in rev_seasons])
    ax2.set_xlabel("MMWR heat-season week (* indicates 2025 temporal holdout)")
    ax2.set_title("B. Weekly Mortality Episodes, NWS Coverage, and Outreach Selections (2022–2025)", loc="left", pad=8)

    legend_handles = [
        mpatches.Patch(facecolor="#CCE5F5", edgecolor="#CCCCCC", label="Warning present, combined reach >5%"),
        mpatches.Patch(facecolor="#EBF5FB", edgecolor="#CCCCCC", label="Other NWS alert (>0%)"),
        mpatches.Patch(facecolor="#F4F6F7", edgecolor="#CCCCCC", label="No NWS alert (0%)"),
        mlines.Line2D([], [], color=OKABE_VERMILION, marker="*", ls="None", ms=8,
                      label=f"Episode start (n={dec.onset.eq(True).sum()})"),
        mlines.Line2D([], [], color=OKABE_ORANGE, marker="s", ls="None", ms=5,
                      label=f"Continuing high (n={(dec.high & dec.onset.eq(False)).sum()})"),
        mlines.Line2D([], [], color=OKABE_GREEN, marker="o", ls="None", ms=5.5,
                      label=f"Selected by both (n={(base & augmented).sum()})"),
        mlines.Line2D([], [], color=OKABE_BLUE, marker="v", ls="None", ms=6,
                      label=f"NWS only unique (n={(base & ~augmented).sum()})"),
        mlines.Line2D([], [], color=OKABE_PURPLE, marker="^", ls="None", ms=6,
                      label=f"NWS + mortality unique (n={(augmented & ~base).sum()})"),
    ]
    ax2.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.48, -0.15),
        ncol=4, frameon=False, handletextpad=0.35, columnspacing=0.85, fontsize=7.4,
    )

    save_pdf(fig, pdf, pad_inches=0.16)
    plt.close(fig)


def make_figure2_severity_reach_and_caps(tables: Path, pdf: Path) -> None:
    """Figure 2: NWS severity x reach breakdown (2022-2025) and seasonal budget-cap curves."""
    pan = pd.read_csv(tables / "paired_panel_2022_2025.tsv", sep="\t")
    cap_df = pd.read_csv(tables / "outreach_cap_sensitivity_2022_2025.tsv", sep="\t")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.6), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.28}
    )

    # Panel A: Older-adult reach stratified by Advisory vs Warning across 176 weeks
    # Fix the point order so the seeded vertical offsets match the published plot.
    pos = pan.loc[pan.scheduled_share.gt(0)].assign(holdout=lambda rows: rows.mmwr_year.eq(2025))
    pos = pos.sort_values(["holdout", "region", "mmwr_year", "mmwr_week"])
    n_adv = int(pos["severity"].eq(1).sum())
    n_warn = int(pos["severity"].eq(2).sum())
    y_rows = [
        (f"Advisory only\n(n = {n_adv} weeks)", pos["severity"].eq(1)),
        (f"Warning present\n(n = {n_warn} weeks)", pos["severity"].eq(2)),
    ]
    rng = np.random.default_rng(7)
    plotted_coords: dict[tuple[str, int, int], tuple[float, float]] = {}
    for y_idx, (_, sev_mask) in enumerate(y_rows):
        sub_sev = pos[sev_mask].copy()
        for label, o_mask, color, marker, sz in [
            ("Low-mortality week", ~sub_sev["high"], "#7F8C8D", "o", 26),
            ("Continuing high week", sub_sev["high"] & ~sub_sev["onset"], OKABE_ORANGE, "s", 32),
            ("Episode start (2022–2024)", sub_sev["onset"] & sub_sev["mmwr_year"].le(2024), OKABE_VERMILION, "D", 44),
            ("Episode start (2025 temporal holdout)", sub_sev["onset"] & sub_sev["mmwr_year"].eq(2025), "#8E1B00", "*", 95),
        ]:
            subset = sub_sev.loc[o_mask]
            pts = subset["scheduled_share"].to_numpy() * 100.0
            if len(pts):
                ys = y_idx + rng.uniform(-0.22, 0.22, size=len(pts))
                ax1.scatter(pts, ys, color=color, marker=marker, s=sz, alpha=0.88, edgecolors="white", linewidths=0.45, zorder=4)
                for row_pt, x_pt, y_pt in zip(subset.itertuples(index=False), pts, ys):
                    plotted_coords[(row_pt.region, int(row_pt.mmwr_year), int(row_pt.mmwr_week))] = (float(x_pt), float(y_pt))

    # Annotate the 2025 South W26 and West W32 starts between 5% and 10% using exact plotted coordinates
    for wk, reg, lbl, xytext in [
        (26, "South", "South 2025 W26 (7.7%)", (11.5, 1.32)),
        (32, "West", "West 2025 W32 (9.4%)", (14.5, 0.56)),
    ]:
        x, y = plotted_coords[(reg, 2025, wk)]
        ax1.annotate(
            lbl, xy=(x, y), xytext=xytext,
            arrowprops=dict(arrowstyle="->", color="#8E1B00", lw=0.85, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CCCCCC", lw=0.5, alpha=0.92),
            fontsize=7.2, color="#8E1B00", fontweight="bold", zorder=6,
        )

    ax1.axvline(5.0, color=OKABE_GREEN, lw=1.3, ls="--", zorder=2)
    ax1.axvline(10.0, color=OKABE_BLUE, lw=1.1, ls=":", zorder=2)
    ax1.text(6.1, 1.60, ">5% reach with a warning\n(11/14 starts)", color=OKABE_GREEN, fontsize=7.4, fontweight="bold", va="top")
    ax1.text(10.8, 0.42, "10% reach\n(9/14 starts)", color=OKABE_BLUE, fontsize=7.4, fontweight="bold", va="top")
    ax1.text(28.0, 0.22, "Advisory-only (>0%):\n1/14 starts, 33/39 low weeks\n(15.4% PPV)", fontsize=7.4, color="#555555",
             bbox=dict(boxstyle="round,pad=0.25", fc="#F9F9F9", ec="#DDDDDD", lw=0.6))

    ax1.set_yticks([0, 1])
    ax1.set_yticklabels([lbl for lbl, _ in y_rows])
    ax1.set_xlim(-1.0, 68.0)
    ax1.set_ylim(-0.48, 1.68)
    ax1.set_xlabel("Combined advisory and warning reach at cutoff (%)")
    ax1.set_title(f"A. NWS Severity vs. Population Reach (2022–2025, {n_adv + n_warn} Alert Weeks)", loc="left", pad=8)

    leg_a = [
        mlines.Line2D([], [], color="#7F8C8D", marker="o", ls="None", ms=5.5, label="Low-mortality"),
        mlines.Line2D([], [], color=OKABE_ORANGE, marker="s", ls="None", ms=5.5, label="Continuing high"),
        mlines.Line2D([], [], color=OKABE_VERMILION, marker="D", ls="None", ms=6, label="Start (2022–2024)"),
        mlines.Line2D([], [], color="#8E1B00", marker="*", ls="None", ms=8, label="Start (2025 temporal holdout)"),
    ]
    ax1.legend(handles=leg_a, loc="upper right", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=7.3)
    ax1.grid(axis="x", alpha=0.2, lw=0.5)

    # Panel B: Budget-cap sensitivity (Cap = 1..6 weeks/season) across 2022-2025
    c_all = cap_df[cap_df["period"] == "2022–2025"].copy()
    for rule, lbl, color, marker, ms, zorder in [
        ("nws_only", "NWS only (severity + reach)", OKABE_BLUE, "s", 8.0, 4),
        ("nws_plus_mortality", "NWS + mortality score", OKABE_VERMILION, "D", 5.8, 5),
    ]:
        sub = c_all[c_all["rule"] == rule].sort_values("cap_per_region_season")
        ax2.plot(
            sub["cap_per_region_season"],
            sub["capture_rate"] * 100.0,
            color=color,
            marker=marker,
            lw=2.0,
            ms=ms,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=lbl,
            zorder=zorder,
        )
        for r in sub.itertuples(index=False):
            cap = int(r.cap_per_region_season)
            y_val = r.capture_rate * 100.0
            dx_lbl = 0.0
            dy_lbl = 4.8 if rule == "nws_plus_mortality" else -9.2
            arrow = None
            if cap == 1 and rule == "nws_plus_mortality":
                dx_lbl, dy_lbl = 0.02, 13.5
                arrow = dict(arrowstyle="-", color=color, lw=0.6, alpha=0.7)
            elif cap == 1 and rule == "nws_only":
                dx_lbl, dy_lbl = 0.05, -10.5
            elif cap == 2 and rule == "nws_plus_mortality":
                dx_lbl, dy_lbl = -0.18, 7.5
            elif cap == 2 and rule == "nws_only":
                dx_lbl, dy_lbl = 0.12, -10.5
            elif cap == 3 and rule == "nws_plus_mortality":
                dx_lbl, dy_lbl = -0.08, 5.2
            elif cap == 6 and rule == "nws_plus_mortality":
                dx_lbl, dy_lbl = -0.12, 5.0
            ax2.annotate(
                f"{int(r.starts_captured)}/14\n({r.ppv:.0%} PPV)",
                xy=(cap, y_val),
                xytext=(cap + dx_lbl, y_val + dy_lbl),
                ha="center",
                fontsize=6.9,
                color=color,
                fontweight="bold" if cap == 3 else "normal",
                arrowprops=arrow,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85),
                zorder=6,
            )

    ax2.axvline(3.0, color="#999999", lw=1.0, ls=":", zorder=1)
    ax2.text(3.08, 12.0, "Primary 3-week cap", color="#555555", fontsize=7.5)
    ax2.set_xticks(range(1, 7))
    ax2.set_xlim(0.55, 6.45)
    ax2.set_ylim(5, 96)
    ax2.set_xlabel("Outreach budget cap (weeks per region and heat season)")
    ax2.set_ylabel("Episode-start capture (% of 14 starts)")
    ax2.set_title("B. Outreach Capture & PPV Across Budget Caps (2022–2025)", loc="left", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=7.8)
    ax2.grid(alpha=0.2, lw=0.5)

    save_pdf(fig, pdf)
    plt.close(fig)
