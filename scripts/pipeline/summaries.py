"""Summarize weekly selections and model diagnostics as tab-separated tables."""

import csv
import math
import pandas as pd

LABELS = ["Reach", "Temperature", "Mortality", "First warnings"]


def save(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def interval(b, n):
    p = b / n
    z = 1.959963984540054
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{p * 100:.1f} ({(m - d) * 100:.1f}–{(m + d) * 100:.1f})"


def generate(folder):
    data = pd.read_csv(folder / "decisions.tsv", sep="\t")
    u = data[data.cap == 3]
    checks = pd.read_csv(folder / "calibration.tsv", sep="\t")
    comp = pd.read_csv(folder / "comparison.tsv", sep="\t")
    primary = comp[
        (comp.window == "local")
        & (comp.model == "base")
        & (comp.target == comp.cap)
        & (~comp.inclusive)
    ]
    rows = []
    for c in (3, 2):
        for label, x in zip(
            LABELS, primary[primary.cap == c].itertuples(), strict=True
        ):
            rows.append(
                [
                    c,
                    label,
                    x.selected,
                    f"{x.captured}/{x.starts}",
                    x.continuing,
                    x.lower,
                    interval(x.captured + x.continuing, x.selected),
                ]
            )
    save(folder / "Table1.tsv", ['Limit', 'Rule', 'Selected weeks', 'Starts captured', 'Continuing high weeks', 'Below threshold', 'High weeks among selections, % (95% CI)'], rows)

    rows = []
    for y, g in list(u.groupby("mmwr_year")) + [("Total", u)]:
        rows.append(
            [
                y,
                len(g),
                int(g.high.sum()),
                int(g.start.sum()),
                int((g.reach > 0).sum()),
                int((g.sev == 2).sum()),
                int((g.start & (g.sev == 2)).sum()),
            ]
        )
    save(folder / "Table2.tsv", ['Year', 'Weeks', 'High weeks', 'Episode starts', 'Any alert', 'Warning', 'Starts with warning'], rows)

    rows = []
    for t in checks[(checks.model == "base") & (checks.year >= 2022)].itertuples():
        rows.append(
            [
                t.region,
                t.year,
                int(t.threshold),
                t.high,
                t.starts,
                t.visible,
                int(t.subtotal),
                f"{int(t.lower)}–{int(t.upper)}",
                f"{t.predicted:.1f}",
            ]
        )
    save(folder / "eTable1.tsv", ['Region', 'Year', 'Threshold', 'High weeks', 'Starts', 'Visible weeks', 'Visible deaths', 'Possible total', 'Predicted total'], rows)

    rows = []
    for t in u[u.start].itertuples():
        reach = f"{100 * t.reach:.1f}%" if t.reach else "0%"
        rows.append(
            [t.region, t.mmwr_year, t.mmwr_week, int(t.deaths), int(t.th), reach]
            + ["Yes" if getattr(t, f"a{i}") else "—" for i in range(4)]
        )
    save(folder / "eTable2.tsv", ['Region', 'Year', 'Week', 'Deaths', 'Threshold', 'Reach', 'Reach rule', 'Temp.', 'Mortality', 'First warnings'], rows)

    rows = []
    for (r, y), g in u.groupby(["region", "mmwr_year"]):
        rows.append(
            [r, y, int(g.start.sum())]
            + [
                f"{int(g['a' + str(j)].sum())} ({int((g['a' + str(j)] & g.start).sum())})"
                for j in range(4)
            ]
        )
    save(folder / "eTable3.tsv", ['Region', 'Year', 'Starts available', 'Reach', 'Temperature', 'Mortality', 'First warnings'], rows)

    rows = []
    for c in range(1, 7):
        line = [c]
        for j in range(4):
            q = data[(data.cap == c) & data[f"a{j}"]]
            line.append(f"{len(q)} ({q.start.sum()}, {(~q.high).sum()})")
        rows.append(line)
    save(folder / "eTable4.tsv", ['Limit', 'Reach', 'Temperature', 'Mortality', 'First warnings'], rows)

    rows = []
    for label, model, win, target, tie in [
        ("Local week", "base", "local", 3, False),
        ("UTC week", "base", "original", 3, False),
        ("Include ties", "base", "local", 3, True),
        ("Target 4", "base", "local", 4, False),
        ("Target 5", "base", "local", 5, False),
        ("No trend", "no_trend", "local", 3, False),
        ("Negative binomial", "nb", "local", 3, False),
        ("Negative binomial, no trend", "nb_no_trend", "local", 3, False),
        ("Alternative percentile", "inverted_cdf", "local", 3, False),
        ("95th percentile", "p95", "local", 3, False),
        ("W92 lower", "w92_low", "local", 3, False),
        ("W92 upper", "w92_high", "local", 3, False),
    ]:
        g = comp[
            (comp.model == model)
            & (comp.target == target)
            & (comp.window == win)
            & (comp.cap == 3)
            & (comp.inclusive == tie)
        ]
        assert len(g) == 4
        rows.append(
            [label, g.starts.iloc[0]]
            + [f"{t.selected} ({t.captured}, {t.lower})" for t in g.itertuples()]
        )
    save(folder / "eTable5.tsv", ['Scenario', 'Total starts'] + LABELS, rows)
