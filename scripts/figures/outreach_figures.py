"""Plot regional forecast agreement, alert reach and weekly outreach choices."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# Colorblind-safe Okabe-Ito palette
OKABE_BLUE = "#0072B2"
OKABE_VERMILION = "#D55E00"
OKABE_GREEN = "#009E73"
OKABE_ORANGE = "#E69F00"
OKABE_PURPLE = "#CC79A7"
DARK_RED = "#8E1B00"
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
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "savefig.dpi": 300,
        "ps.fonttype": 42,
        "pdf.fonttype": 42,
    })


def save_figure(fig, folder, name, *, pad_inches):
    folder.mkdir(parents=True, exist_ok=True)
    layout = dict(bbox_inches="tight", pad_inches=pad_inches, facecolor="white")
    fig.savefig(folder / f"{name}.pdf", **layout)
    png = folder / f"{name}.png"
    fig.savefig(png, dpi=300, **layout)
    with Image.open(png) as image:
        image.convert("RGB").save(folder / f"{name}.tiff", dpi=(300, 300), compression="tiff_lzw")
    fig.savefig(folder / f"{name}.eps", **layout)


def make_figure1(tables: Path, folder: Path) -> None:
    """Figure 1: NBM temperature agreement (2021-2025) and 3-rule weekly outreach selections (2022-2025)."""
    oos_all = pd.read_csv(tables / "calibration_oos_scores.tsv", sep="\t")
    led_all = pd.read_csv(tables / "model_ledger_2022_2025.tsv", sep="\t")
    skill = pd.read_csv(tables / "nbm_forecast_skill_2021_2025.tsv", sep="\t")
    dec = pd.read_csv(tables / "outreach_rule_decisions.tsv", sep="\t")
    dec3 = dec[dec["cap"].eq(3)].copy()

    # Pivot 3-rule selections onto week-level table
    keys = ["region", "mmwr_year", "mmwr_week", "target_week"]
    sel_piv = dec3.pivot(index=keys, columns="rule", values="selected").reset_index()
    meta = dec3.drop_duplicates(keys)[keys + ["severity", "scheduled_share", "high", "onset"]]
    weekly = meta.merge(sel_piv, on=keys, validate="one_to_one")
    weekly["target_week_dt"] = pd.to_datetime(weekly["target_week"])

    nbm_21 = oos_all[(oos_all["model"] == "season_trend_forecast_tmax") & (oos_all["mmwr_year"] == 2021)][
        ["region", "target_week", "raw_forecast_tmax", "target_observed_tmax"]
    ]
    nbm_22_25 = led_all[led_all["model"] == "season_trend_forecast_tmax"][
        ["region", "target_week", "raw_forecast_tmax", "target_observed_tmax"]
    ]
    nbm_fc = pd.concat([nbm_21, nbm_22_25], ignore_index=True).drop_duplicates()

    fig = plt.figure(figsize=(12.2, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.86, 1.48], wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel A: Weekly temperature agreement
    lims = [16, 38]
    ax1.plot(lims, lims, color=DARK_GRAY, lw=1.0, ls="--", zorder=1, label="Identity line")
    for reg, color, marker in [("South", OKABE_BLUE, "o"), ("West", OKABE_VERMILION, "^")]:
        sub = nbm_fc[nbm_fc["region"] == reg]
        row = skill[(skill["region"] == reg) & (skill["period"] == "2021-2025")].iloc[0]
        diff_str = f"{row['mean_difference_c']:+.2f}".replace("-", "\u2212")
        lbl = f"{reg} (n = 110, mean diff {diff_str} °C, r = {row['pearson_r']:.3f})"
        ax1.scatter(
            sub["target_observed_tmax"],
            sub["raw_forecast_tmax"],
            color=color,
            marker=marker,
            s=24,
            alpha=0.76,
            edgecolors="white",
            linewidths=0.35,
            label=lbl,
            zorder=3,
        )

    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xticks(range(16, 39, 4))
    ax1.set_yticks(range(16, 39, 4))
    ax1.set_xlabel(r"Observed nClimGrid-Daily 24-hour $T_{\max}$ (°C)")
    ax1.set_ylabel(r"Archived NBM 12:00–00:00 UTC forecast $T_{\max}$ (°C)")
    ax1.set_title("A. Forecast vs. Observed Temperatures (2021–2025)", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=7.3)
    ax1.grid(alpha=0.22, lw=0.5)

    # Panel B: Three-rule selections under 3-week seasonal cap
    seasons = [
        ("South", 2022), ("South", 2023), ("South", 2024), ("South", 2025),
        ("West", 2022), ("West", 2023), ("West", 2024), ("West", 2025),
    ]
    rev_seasons = list(reversed(seasons))
    y_positions = [i + (0.58 if i >= 4 else 0.0) for i in range(len(rev_seasons))]

    for y_idx, (reg, yr) in enumerate(rev_seasons):
        y_pos = y_positions[y_idx]
        sub = weekly[(weekly["region"] == reg) & (weekly["mmwr_year"] == yr)].sort_values("mmwr_week")
        for row in sub.itertuples(index=False):
            wk = row.mmwr_week
            if row.severity == 2 and row.scheduled_share > 0.05:
                bg = "#CCE5F5"
            elif row.scheduled_share > 0.0:
                bg = "#EBF5FB"
            else:
                bg = "#F4F6F7"
            edge = "#94B3C7" if yr == 2025 else "#CCCCCC"
            rect = mpatches.Rectangle(
                (wk - 0.44, y_pos - 0.34), 0.88, 0.68, facecolor=bg, edgecolor=edge, linewidth=0.55, zorder=1
            )
            ax2.add_patch(rect)

            if row.onset:
                ax2.scatter([wk], [y_pos + 0.14], marker="*", s=68, color=OKABE_VERMILION, zorder=4)
            elif row.high:
                ax2.scatter([wk], [y_pos + 0.14], marker="s", s=18, color=OKABE_ORANGE, zorder=3)

            # Three distinct horizontal slots at bottom of cell for the three rules
            if row.nws_only:
                ax2.scatter([wk - 0.24], [y_pos - 0.17], marker="s", s=16, color=OKABE_BLUE, zorder=5)
            if row.nws_plus_temperature:
                ax2.scatter([wk], [y_pos - 0.17], marker="^", s=20, color=OKABE_GREEN, zorder=5)
            if row.nws_plus_mortality:
                ax2.scatter([wk + 0.24], [y_pos - 0.17], marker="D", s=16, color=OKABE_PURPLE, zorder=5)

    ax2.axhline(3.84, color="#B0B0B0", lw=0.8, ls=":", zorder=2)

    # Annotate the 4 discordant episode starts across the 3 rules
    ann_specs = [
        ("South", 2025, 26, -5.8, 0.02, OKABE_PURPLE, "Jun 22 (Temp, Mort)"),
        ("South", 2025, 30, 2.7, 0.02, OKABE_PURPLE, "Jul 20 (Mort only)"),
        ("West", 2022, 24, -5.8, 0.02, OKABE_BLUE, "Jun 12 (NWS only)"),
        ("West", 2022, 28, 2.0, 0.54, OKABE_PURPLE, "Jul 10 (Mort only)"),
    ]
    for reg, yr, wk, dx, dy, col, txt in ann_specs:
        y = y_positions[rev_seasons.index((reg, yr))]
        ax2.annotate(
            txt,
            xy=(wk, y + 0.14),
            xytext=(wk + dx, y + dy),
            va="center",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.75, shrinkA=1, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#D0D0D0", lw=0.5, alpha=0.95),
            fontsize=6.8,
            color=col,
            fontweight="bold",
            zorder=7,
        )

    ax2.set_xlim(17.3, 39.7)
    ax2.set_ylim(-0.58, y_positions[-1] + 0.56)
    ax2.set_xticks(range(18, 40, 2))
    ax2.set_yticks(y_positions)
    ax2.set_yticklabels([f"{r} {y}" + (" *" if y == 2025 else "") for r, y in rev_seasons])
    ax2.set_xlabel("MMWR heat-season week (* indicates 2025 season)")
    ax2.set_title("B. Weekly Mortality Episodes and Three-Rule Selections (3-Week Cap, 2022–2025)", loc="left", pad=8)

    n_nws = int(weekly["nws_only"].sum())
    n_tmp = int(weekly["nws_plus_temperature"].sum())
    n_mrt = int(weekly["nws_plus_mortality"].sum())
    legend_handles = [
        mpatches.Patch(facecolor="#CCE5F5", edgecolor="#CCCCCC", label="Warning present, reach >5%"),
        mpatches.Patch(facecolor="#EBF5FB", edgecolor="#CCCCCC", label="Other NWS alert (>0%)"),
        mpatches.Patch(facecolor="#F4F6F7", edgecolor="#CCCCCC", label="No NWS alert (0%)"),
        mlines.Line2D([], [], color=OKABE_VERMILION, marker="*", ls="None", ms=8,
                      label=f"Episode start (n = {int(weekly.onset.sum())})"),
        mlines.Line2D([], [], color=OKABE_ORANGE, marker="s", ls="None", ms=5,
                      label=f"Continuing high (n = {int((weekly.high & ~weekly.onset).sum())})"),
        mlines.Line2D([], [], color=OKABE_BLUE, marker="s", ls="None", ms=5,
                      label=f"NWS only (NWS; n = {n_nws})"),
        mlines.Line2D([], [], color=OKABE_GREEN, marker="^", ls="None", ms=5.5,
                      label=f"NWS + temperature (Temp; n = {n_tmp})"),
        mlines.Line2D([], [], color=OKABE_PURPLE, marker="D", ls="None", ms=5,
                      label=f"NWS + mortality (Mort; n = {n_mrt})"),
    ]
    ax2.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.48, -0.15),
        ncol=4, frameon=False, handletextpad=0.35, columnspacing=0.80, fontsize=7.2,
    )

    save_figure(fig, folder, "Figure1", pad_inches=0.16)
    plt.close(fig)


def make_figure2(tables: Path, folder: Path) -> None:
    """Figure 2: NWS severity x reach breakdown (2022-2025) and 3-rule seasonal-cap curves (caps 1-6)."""
    pan = pd.read_csv(tables / "paired_panel_2022_2025.tsv", sep="\t")
    totals = pd.read_csv(tables / "threshold_summary.tsv", sep="\t")
    cap_df = totals.loc[totals.region.eq("Both") & ~totals.inclusive & totals.cap.eq(totals.target)].copy()
    cap_df["capture_pct"] = 100 * cap_df.starts / pan.onset.sum()
    cap_df["ppv_pct"] = 100 * cap_df.high / cap_df.selected

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.0, 4.8), gridspec_kw={"width_ratios": [1.04, 1.06], "wspace": 0.25}
    )

    # Panel A: Older-adult reach stratified by Advisory vs Warning across 97 alert weeks
    # Give each week a stable jitter position regardless of input row order.
    pos = (pan.loc[pan.scheduled_share.gt(0)]
           .assign(holdout=lambda x: x.mmwr_year.eq(2025))
           .sort_values(["holdout", "region", "mmwr_year", "mmwr_week"]))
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
        for o_mask, color, marker, sz in [
            (~sub_sev["high"], "#7F8C8D", "o", 26),
            (sub_sev["high"] & ~sub_sev["onset"], OKABE_ORANGE, "s", 32),
            (sub_sev["onset"] & sub_sev["mmwr_year"].le(2024), OKABE_VERMILION, "D", 44),
            (sub_sev["onset"] & sub_sev["mmwr_year"].eq(2025), DARK_RED, "*", 95),
        ]:
            subset = sub_sev.loc[o_mask]
            pts = subset["scheduled_share"].to_numpy() * 100.0
            if len(pts):
                ys = y_idx + rng.uniform(-0.22, 0.22, size=len(pts))
                ax1.scatter(pts, ys, color=color, marker=marker, s=sz, alpha=0.88,
                            edgecolors="white", linewidths=0.45, zorder=4)
                for row_pt, x_pt, y_pt in zip(subset.itertuples(index=False), pts, ys):
                    plotted_coords[(row_pt.region, int(row_pt.mmwr_year), int(row_pt.mmwr_week))] = (float(x_pt), float(y_pt))

    for wk, reg, lbl, xytext in [
        (26, "South", "South 2025 W26 (7.7%)", (12.0, 1.38)),
        (32, "West", "West 2025 W32 (9.4%)", (16.5, 0.58)),
    ]:
        x, y = plotted_coords[(reg, 2025, wk)]
        ax1.annotate(
            lbl, xy=(x, y), xytext=xytext,
            arrowprops=dict(arrowstyle="->", color=DARK_RED, lw=0.85, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CCCCCC", lw=0.5, alpha=0.94),
            fontsize=7.2, color=DARK_RED, fontweight="bold", zorder=6,
        )

    ax1.axvline(5.0, color=OKABE_GREEN, lw=1.3, ls="--", zorder=2)
    ax1.axvline(10.0, color=OKABE_BLUE, lw=1.1, ls=":", zorder=2)
    ax1.text(6.0, 1.62, "Warning present, >5% reach\n(11/14 starts)", color=OKABE_GREEN,
             fontsize=7.3, fontweight="bold", va="top")
    ax1.text(10.8, 0.43, "All NWS >10% reach\n(9/14 starts)", color=OKABE_BLUE,
             fontsize=7.3, fontweight="bold", va="top")
    ax1.text(28.0, 0.18, "Advisory only (>0%):\n1/14 starts, 33/39 lower-mortality\nweeks (15.4% PPV)",
             fontsize=7.2, color="#555555",
             bbox=dict(boxstyle="round,pad=0.25", fc="#F9F9F9", ec="#DDDDDD", lw=0.6))

    ax1.set_yticks([0, 1])
    ax1.set_yticklabels([lbl for lbl, _ in y_rows])
    ax1.set_xlim(-1.0, 68.0)
    ax1.set_ylim(-0.48, 1.70)
    ax1.set_xlabel("Combined advisory and warning reach at cutoff (%)")
    ax1.set_title(f"A. NWS Severity vs. Population Reach (2022–2025, {n_adv + n_warn} Alert Weeks)", loc="left", pad=8)

    leg_a = [
        mlines.Line2D([], [], color="#7F8C8D", marker="o", ls="None", ms=5.5, label="Lower-mortality week"),
        mlines.Line2D([], [], color=OKABE_ORANGE, marker="s", ls="None", ms=5.5, label="Continuing high-mortality week"),
        mlines.Line2D([], [], color=OKABE_VERMILION, marker="D", ls="None", ms=6, label="Episode start (2022–2024)"),
        mlines.Line2D([], [], color=DARK_RED, marker="*", ls="None", ms=8, label="Episode start (2025)"),
    ]
    ax1.legend(handles=leg_a, loc="upper right", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=7.2)
    ax1.grid(axis="x", alpha=0.2, lw=0.5)

    # Panel B: Three-rule seasonal-cap curves (1..6 weeks)
    styles = [
        ("nws_only", "NWS only (severity + reach)", OKABE_BLUE, "s", "-", 6.8, 4),
        ("nws_plus_temperature", "NWS + temperature anomaly", OKABE_GREEN, "^", "--", 6.8, 5),
        ("nws_plus_mortality", "NWS + mortality score", OKABE_VERMILION, "D", "-", 6.2, 6),
    ]
    # Slight horizontal jitter at exact ties so all three markers remain visible
    x_offsets = {"nws_only": -0.04, "nws_plus_temperature": 0.04, "nws_plus_mortality": 0.0}

    for rule, lbl, color, marker, ls, ms, zord in styles:
        sub = cap_df[cap_df["rule"].eq(rule)].sort_values("cap")
        xs = sub["cap"].to_numpy(dtype=float) + x_offsets[rule]
        ys = sub["capture_pct"].to_numpy(dtype=float)
        ax2.plot(
            xs, ys, color=color, marker=marker, ls=ls, lw=1.9, ms=ms,
            markeredgecolor="white", markeredgewidth=0.65, label=lbl, zorder=zord,
        )

    mort = cap_df[cap_df["rule"].eq("nws_plus_mortality")].set_index("cap")
    nws = cap_df[cap_df["rule"].eq("nws_only")].set_index("cap")
    tmp = cap_df[cap_df["rule"].eq("nws_plus_temperature")].set_index("cap")

    # Mortality labels (always top)
    mort_pos = {
        1: (0.04, 10.5), 2: (-0.10, 7.6), 3: (-0.02, 6.4),
        4: (-0.04, 6.4), 5: (-0.04, 6.4), 6: (-0.16, 5.8),
    }
    for cap in range(1, 7):
        r = mort.loc[cap]
        dx, dy = mort_pos[cap]
        ax2.annotate(
            f"{int(r.starts)}/14 ({r.ppv_pct:.0f}%)",
            xy=(cap, r.capture_pct), xytext=(cap + dx, r.capture_pct + dy),
            ha="center", fontsize=6.7, color=OKABE_VERMILION,
            fontweight="bold" if cap in (2, 3) else "normal",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85), zorder=7,
        )

    # NWS-only labels
    nws_pos = {
        1: (0.14, -1.8, "left"),
        2: (0.04, -5.6, "left"),
        3: (0.00, -7.2, "center"),
        4: (0.04, -6.4, "center"),
        5: (0.02, -6.4, "center"),
        6: (0.00, -6.8, "center"),
    }
    for cap in range(1, 7):
        r = nws.loc[cap]
        dx, dy, ha = nws_pos[cap]
        ax2.annotate(
            f"{int(r.starts)}/14 ({r.ppv_pct:.0f}%)",
            xy=(cap + x_offsets["nws_only"], r.capture_pct),
            xytext=(cap + dx, r.capture_pct + dy),
            ha=ha, fontsize=6.5, color=OKABE_BLUE,
            fontweight="bold" if cap in (2, 3) else "normal",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85), zorder=7,
        )

    # Temperature labels
    tmp_pos = {
        1: (0.14, -3.5, "left"),
        2: (0.12, -4.8, "left"),
        3: (0.00, -12.8, "center"),
        4: (0.04, -12.0, "center"),
        5: (0.02, -12.0, "center"),
        6: (-0.06, 5.2, "center"),
    }
    for cap, (dx, dy, ha) in tmp_pos.items():
        r = tmp.loc[cap]
        ax2.annotate(
            f"{int(r.starts)}/14 ({r.ppv_pct:.0f}%)",
            xy=(cap + x_offsets["nws_plus_temperature"], r.capture_pct),
            xytext=(cap + dx, r.capture_pct + dy),
            ha=ha, fontsize=6.5, color=OKABE_GREEN,
            fontweight="bold" if cap in (2, 3) else "normal",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85), zorder=7,
        )

    ax2.axvline(3.0, color="#999999", lw=1.0, ls=":", zorder=1)
    ax2.text(3.08, 6.5, "Primary 3-week cap", color="#555555", fontsize=7.4)
    ax2.set_xticks(range(1, 7))
    ax2.set_xlim(0.55, 6.55)
    ax2.set_ylim(0, 94)
    ax2.set_xlabel("Seasonal cap (maximum weeks per region and season)")
    ax2.set_ylabel("Episode-start capture (% of 14 starts)")
    ax2.set_title("B. Three-Rule Capture and PPV Across Seasonal Caps (2022–2025)", loc="left", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=7.4)
    ax2.grid(alpha=0.22, lw=0.5)
    ax2.text(
        0.98, 0.03, "Labels: starts captured (PPV %)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.8, color="#555555",
    )

    save_figure(fig, folder, "Figure2", pad_inches=0.14)
    plt.close(fig)
