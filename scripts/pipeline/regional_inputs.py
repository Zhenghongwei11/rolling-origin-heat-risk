"""Assemble weekly data from regional counts, observations and state forecasts."""

from pathlib import Path
import csv
import datetime as dt
import json
import gzip
import calendar
import statistics as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "raw"
R = ROOT / "inputs"
rg = {
    "South": "01 05 10 11 12 13 21 22 24 28 37 40 45 47 48 51 54",
    "West": "04 06 08 16 30 32 35 41 49 53 56",
}
W = range(18, 40)
Y = range(2021, 2026)


def date(y, w):
    d = dt.date(y, 1, 4)
    return d + dt.timedelta(days=7 * (w - 1) - (d.weekday() + 1) % 7)


def read(d):
    with gzip.open(d, "rt") if d.suffix == ".gz" else d.open() as f:
        yield from csv.DictReader(f, delimiter="\t")


def wonder(paths):
    out = {}
    for f in paths:
        for t in read(f):
            if not t.get("MMWR Week Code"):
                continue
            if t["MMWR Week Code"].endswith("/99"):
                continue
            y, w = map(int, t["MMWR Week Code"].split("/"))
            r = t[list(t)[1]].split(": ")[-1]
            end = dt.datetime.strptime(
                t["MMWR Week"].split("ending ")[1][:].replace(" (provisional)", ""),
                "%B %d, %Y",
            ).date()
            assert (
                (r, y, w) not in out
                and end == date(y, w) + dt.timedelta(days=6)
                and y == int(t["MMWR Year Code"])
            )
            out[r, y, w] = (
                float("nan") if t["Deaths"] == "Suppressed" else int(t["Deaths"])
            )
    return out


def assemble():
    M, Z = [
        wonder(
            [
                D / f"wonder_mcod_x30_or_t67{tag}_conus_regions_2018_2024.tsv",
                D / f"heldout_2025/wonder_mcod_x30_or_t67{tag}_conus_regions_2025.tsv",
            ]
        )
        for tag in ("", "_and_w92")
    ]
    pop = {
        t["State Code"]: (t["State"], int(t["Population"]))
        for t in read(D / "wonder_state_age65plus_2019.tsv")
        if t.get("State Code")
    }
    temps = {}
    for p in (D / "noaa").glob("*.csv"):
        for row in csv.reader(p.open()):
            if row[0] not in ("ste", "cty"):
                continue
            name = row[2].replace("DC: ", "")
            y, m = map(int, row[3:5])
            assert row[5] == "TMAX"
            for d in range(1, calendar.monthrange(y, m)[1] + 1):
                k = (name, dt.date(y, m, d))
                assert k not in temps and abs(float(row[d + 5])) < 70
                temps[k] = float(row[d + 5])
    rows = []
    for r in rg:
        fips = rg[r].split()

        def wt(v):
            return sum(pop[i][1] * v(i) for i in fips) / sum(pop[i][1] for i in fips)

        for y in range(2018, 2026):
            for w in W:
                d = date(y, w)
                k = r, str(d)

                def av(offset):
                    return wt(
                        lambda i: st.mean(
                            temps[pop[i][0], d + dt.timedelta(days=j)] for j in offset
                        )
                    )

                s = dict(
                    region=r,
                    mmwr_year=y,
                    mmwr_week=w,
                    target_week=str(d),
                    deaths=M[r, y, w],
                    w92=Z[r, y, w],
                    obs=av(range(7)),
                    prior=av(range(-7, -3)),
                )
                if y >= 2021:
                    fc = json.loads(
                        (
                            (R / "heldout_2025" if y == 2025 else R / "as_issued")
                            / "nbm_weeks"
                            / f"{d}.json"
                        ).read_text()
                    )
                    assert fc["target_week"] == str(d) and fc["temperature_unit"] == "C"
                    s.update(fc=wt(lambda i: fc["state_means"][i]))
                rows.append(s)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = ROOT / "run"
    out.mkdir(exist_ok=True)
    assemble().to_csv(out / "regional_weeks.tsv", sep="\t", index=False)
