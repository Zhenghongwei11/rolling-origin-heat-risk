"""Match Saturday bulletin versions to populated block points for the next local week.

The UTC ledger is an independent completeness check. Only expirations between
04 and 07 UTC can depend on the block time zone during these US summer weeks.
"""

from pathlib import Path
from zoneinfo import ZoneInfo
import collections as co
import re
import zipfile
import datetime as dt
import csv
import gzip
import functools
import hashlib
import io
import shapefile
import shapely
import shapely.geometry as geom
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "raw"
R = ROOT / "inputs"
NWS = ROOT / "data/nws"
OUT = ROOT / "run"
geo = D / "as_issued/nws_geometry"


def local_start(date, zone):
    midnight = dt.datetime.fromisoformat(date).replace(tzinfo=ZoneInfo(zone))
    return -midnight.utcoffset().total_seconds() / 3600


def schedules():
    states = "AL AR DC DE FL GA KY LA MD MS NC OK SC TN TX VA WV AZ CA CO ID MT NM NV OR UT WA WY".split()
    zones = re.compile(r"(?m)^([A-Z]{2}[CZ][0-9>\-A-Z\s]+?-\s*\d{6}-)\s*\n/")
    vt = re.compile(
        r"/O\.(\w+)\.K(\w{3})\.(HT\.Y|[EX]H\.[WA])\.(\d{4})\.(\d{6}T\d{4}Z)-(\d{6}T\d{4}Z)/"
    )
    conflicts = set()
    seen = set()
    seq = co.defaultdict(dict)
    members = 0

    @functools.lru_cache(None)
    def valid(t):
        return None if t == "000000T0000Z" else dt.datetime.strptime(t, "%y%m%dT%H%MZ")

    for directory in ["outreach_2021", "as_issued", "heldout_2025"]:
        for path in (D / directory / "nws_original").rglob("*.zip"):
            with zipfile.ZipFile(path) as zi:
                for file in zi.infolist():
                    members += 1
                    content = zi.read(file)
                    sig = hashlib.sha256(content).digest()
                    if sig in seen:
                        continue
                    seen.add(sig)
                    sent = dt.datetime.strptime(
                        re.search(r"_(\d{12})", file.filename)[1], "%Y%m%d%H%M"
                    )
                    raw = content.decode("latin1").replace("\r", "")
                    for part in raw.split("$$"):
                        acts = vt.findall(part)
                        if not acts:
                            continue
                        z = zones.search(part)
                        if not z:
                            print("NOZONE", file.filename, part[:125])
                            continue
                        ugc = set()
                        for tok in "".join(z[1].split()).split("-")[:-2]:
                            if len(tok) >= 3 and tok[:3].isalpha():
                                prefix = tok[:3]
                                tok = tok[3:]
                            if not tok or prefix[:2] not in states:
                                continue
                            nums = tok.split(">")
                            for i in range(int(nums[0]), int(nums[-1]) + 1):
                                ugc.add(prefix + str(i).zfill(3))
                        for action, office, code, event, begin, end in acts:
                            if sent.year == 2021 and code.endswith(".A"):
                                continue
                            for zone in ugc:
                                hist = seq[sent.year, office, code, event, zone]
                                rec = action, valid(begin), valid(end)
                                if hist.setdefault(sent, rec) != rec:
                                    conflicts.add(
                                        (
                                            sent.year,
                                            office,
                                            code,
                                            event,
                                            zone,
                                            str(sent),
                                        )
                                    )
    print(
        "members, distinct, events and changes",
        members,
        len(seen),
        len(seq),
        sum(map(len, seq.values())),
    )
    expiry = {}
    actual = set()
    future = set()
    for key, hist in seq.items():
        y = key[0]
        x = dt.datetime(y, 1, 4)
        wk18 = x + dt.timedelta(days=119 - (x.weekday() + 1) % 7)
        times = sorted(hist)
        for n, sent in enumerate(times):
            action, start, end = hist[sent]
            if action in ("CAN", "UPG"):
                continue
            if not start or action == "EXP":
                start = sent
            t = wk18 + dt.timedelta(
                days=7 * ((sent + dt.timedelta(hours=3) - wk18).days // 7 + 1)
            )
            if sent == t - dt.timedelta(days=7, hours=3):
                t -= dt.timedelta(days=7)
            while t < end and t < wk18 + dt.timedelta(weeks=22):
                cutoff = t - dt.timedelta(hours=3)
                if n + 1 < len(times) and times[n + 1] <= cutoff:
                    break
                if t >= wk18 and sent <= cutoff:
                    k = (*key, str(t.date()), str(sent))
                    if start < t + dt.timedelta(weeks=1):
                        actual.add(k)
                        expiry[k] = (end - t).total_seconds() / 3600
                    elif start < t + dt.timedelta(days=7, hours=8):
                        future.add(k)
                t += dt.timedelta(weeks=1)
    exp = set()
    for folder in [
        NWS / "calibration_2021",
        NWS / "as_issued",
        NWS / "heldout_2025",
    ]:
        with gzip.open(folder / "nws_weekly_notice_ledger.tsv.gz", "rt") as f:
            for t in csv.DictReader(f, delimiter="\t"):
                if t["active_schedule_at_cutoff"] == "True":
                    exp.add(
                        (
                            int(t["year"]),
                            t["office"],
                            t["code"],
                            t["event"],
                            t["ugc"],
                            t["target_week"][:10],
                            t["cutoff_version_utc"][:19],
                        )
                    )

    if future or actual != exp or len(actual) != 21598:
        raise ValueError("Incomplete eligibility ledger or later week-end overlap")
    if any((*k[:5], k[-1]) in conflicts for k in actual):
        raise ValueError("Conflicting versions at cutoff")
    return pd.DataFrame(
        [
            (office, code, event, zone, date, h)
            for (_, office, code, event, zone, date, _), h in sorted(expiry.items())
        ],
        columns=["office", "code", "event", "zone", "target_week", "hours"],
    )


def table(f):
    return pd.read_csv(f, sep="\t", dtype={"event": str, "state_fips": str})


def version(d):
    return (
        "21"
        if d < "2022"
        else "22"
        if d < "2023"
        else "23a"
        if d < "2023-09-20"
        else "23b"
        if d < "2024"
        else "24"
        if d < "2025"
        else "25"
    )


def key(t):
    v = version(t.target_week)
    return (v, t.zone, t.office, t.code, t.event) if v == "22" else (v, t.zone)


def shapes(p):
    with zipfile.ZipFile(p) as arc:
        parts = {
            s[-3:].lower(): io.BytesIO(arc.read(s))
            for s in arc.namelist()
            if s[-3:].lower() in ["dbf", "shx", "shp"]
        }
        with shapefile.Reader(**parts, encoding="latin-1") as f:
            for t in f.iterRecords():
                yield t.as_dict(), f, t.oid


def run():
    from timezonefinder import TimezoneFinder

    finder = TimezoneFinder()
    e = schedules()
    needed = {key(t) for t in e.itertuples()}
    polys = co.defaultdict(list)
    paths = {
        "21": D / "outreach_2021/nws_geometry/z_30mr21.zip",
        "23a": geo / "z_08mr23.zip",
        "23b": geo / "z_19se23.zip",
        "24": geo / "z_05mr24.zip",
        "25": D / "nws_zone_versions/z_18mr25.zip",
    }

    def add(k, f, oid):
        if k not in needed:
            return
        poly = geom.shape(f.shape(oid).__geo_interface__)
        if not poly.is_valid:
            poly = shapely.make_valid(poly)
        if not any(poly.equals_exact(other, 0) for other in polys[k]):
            polys[k].append(poly)

    for v, path in paths.items():
        for attrs, f, i in shapes(path):
            u = attrs["STATE"] + "Z" + attrs["ZONE"].zfill(3)

            add((v, u), f, i)
    for p in geo.glob("iem*2022*.zip"):
        for a, f, i in shapes(p):
            if a["VTEC_YR"] == 2022:
                add(
                    (
                        "22",
                        a["NWS_UGC"],
                        a["WFO"],
                        a["PHENOM"] + "." + a["SIG"],
                        str(a["ETN"]).zfill(4),
                    ),
                    f,
                    i,
                )
    print("maps missing", len(needed - polys.keys()), list(needed - polys.keys())[:5])
    assert needed == polys.keys()

    den = co.Counter()
    reach = co.Counter()
    sev = co.Counter()
    nblock = npos = 0
    zones = table(ROOT / "docs/provenance/nws_population_state_audit.tsv").set_index(
        "state_fips"
    )
    scenarios = ["original", "local", "watch", "utcwatch"]
    timing = co.Counter()
    for t in table(R / "as_issued/census_2020_p12_coverage.tsv").itertuples():
        st = zones.loc[t.state_fips, "state"]
        pp = pq.read_table(
            R / "as_issued/census_2020_block_internal_points.parquet",
            filters=[
                ("geoid", ">=", t.state_fips + "0" * 13),
                ("geoid", "<=", t.state_fips + "9" * 13),
            ],
        ).to_pandas()
        pop = pd.read_csv(
            D / "as_issued/census_2020_p12" / t.file, sep="\t", dtype={"geoid": str}
        )
        b = pp.merge(pop, on="geoid", validate="1:1")
        assert (
            len(pp) == len(pop) == len(b) == t.validated_blocks
            and b.population_age65plus.sum() == t.published_age65plus
        )
        nblock += len(b)
        b = b[b.population_age65plus > 0]
        npos += len(b)
        val = b.population_age65plus.to_numpy()
        den[t.region] += sum(val)
        tree = shapely.STRtree(
            shapely.points(b.intptlon.to_numpy(), b.intptlat.to_numpy())
        )
        ids = {}
        unique = {}
        timezones = {}
        lon = b.intptlon.to_numpy()
        lat = b.intptlat.to_numpy()
        for k, parts in polys.items():
            if k[1][:2] != st:
                continue
            p = shapely.union_all(parts) if len(parts) > 1 else parts[0]
            digest = p.wkb
            if digest not in unique:
                unique[digest] = tree.query(p, predicate="intersects")
            ids[k] = unique[digest]
        for d, g in e[e.zone.str[:2] == st].groupby("target_week"):
            mask = {m: np.zeros(len(b), dtype=bool) for m in scenarios}
            for ev in g.itertuples():
                ix = ids[key(ev)]
                watch = ev.code.endswith(".A")
                level = 1 if ev.code == "HT.Y" else 2
                if ev.hours <= 4:
                    local = ix[:0]
                elif ev.hours > 7:
                    local = ix
                else:
                    # Each point is resolved once per state. Apply the offset for the actual date.
                    for i in ix:
                        if i not in timezones:
                            timezones[i] = finder.timezone_at(
                                lng=float(lon[i]), lat=float(lat[i])
                            )
                    offsets = {
                        zone: local_start(d, zone)
                        for zone in set(timezones[i] for i in ix)
                    }
                    if not set(offsets.values()) <= {4, 5, 6, 7}:
                        raise ValueError((ev.zone, offsets))
                    local = np.array(
                        [i for i in ix if ev.hours > offsets[timezones[i]]], dtype=int
                    )
                    timing[(ev.zone, d, ev.hours, ",".join(sorted(offsets)))] += 1
                for m, sub in [
                    ("utcwatch" if watch else "original", ix),
                    ("watch" if watch else "local", local),
                ]:
                    mask[m][sub] = True
                    if len(sub):
                        sev[t.region, d, m] = max(sev[t.region, d, m], level)
            for m in scenarios:
                reach[t.region, d, m] += int(val[mask[m]].sum())
        print(st, len(ids), len(b), flush=True)
    rows = []
    for folder in [
        NWS / "calibration_2021",
        NWS / "as_issued",
        NWS / "heldout_2025",
    ]:
        for t in table(folder / "nws_weekly_population.tsv").itertuples():
            r, d = t.region, t.target_week[:10]
            if t.product_class == "watch":
                assert reach[r, d, "utcwatch"] == t.age65plus_scheduled_at_cutoff
                continue
            if t.product_class != "action":
                continue
            assert (
                den[r] == t.census_age65plus
                and reach[r, d, "original"] == t.age65plus_scheduled_at_cutoff
            )
            rows.append(
                [
                    r,
                    d,
                    den[r],
                    reach[r, d, "original"],
                    reach[r, d, "local"],
                    sev[r, d, "original"],
                    sev[r, d, "local"],
                    reach[r, d, "watch"] if d[:4] != "2021" else None,
                ]
            )
    q = pd.DataFrame(
        rows,
        columns=[
            "region",
            "target_week",
            "den",
            "original",
            "local",
            "sevoriginal",
            "sevlocal",
            "watch_local",
        ],
    )
    assert (
        len(q) == 220
        and not q.duplicated(["region", "target_week"]).any()
        and (q.local <= q.original).all()
    )
    OUT.mkdir(exist_ok=True, parents=True)
    q.sort_values(["region", "target_week"]).to_csv(
        OUT / "coverage.tsv", sep="\t", index=False
    )
    pd.DataFrame(sorted(timing), columns=["zone", "date", "hours", "zones"]).to_csv(
        OUT / "boundary_cases.tsv", sep="\t", index=False
    )
    print("Verified original and local calendar", nblock, npos, den, len(timing))


if __name__ == "__main__":
    run()
