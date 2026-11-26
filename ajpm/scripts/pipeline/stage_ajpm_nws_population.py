#!/usr/bin/env python3
"""Estimate older-adult warning coverage on the historical region-week calendar."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from rasterio.warp import transform
import shapefile
import shapely

from .fetch_ajpm_census_p12 import DEFAULT_OUT
from .fetch_ajpm_nws_geometry import FOLDER, INVENTORY
from .stage_ajpm_as_issued import METHODS
from .stage_ajpm_census_dhc import STUDY_GEOGRAPHY
from .stage_ajpm_nws_actions import KEYS, OUT, verified_archives
from .stage_ajpm_regional import STATE_REGION, sha256
from .validate_ajpm_2025 import compare

BLOCKS = "census_2020_block_internal_points.parquet"
BLOCK_SOURCE = "census_2020_block_geography_sources.tsv"
NOTICE_LEDGER = "nws_weekly_notice_ledger.tsv.gz"
POINT_CRS = "EPSG:4269"
WGS84 = "EPSG:4326"
REGIONS = ("South", "West")
CLASSES = {"EH.A": "watch", "EH.W": "action", "HT.Y": "action", "XH.W": "action"}
WEEK_KEYS = ["region", "target_week", "product_class"]
COUNTS = ["age65plus_scheduled_at_cutoff", "age65plus_announced_anytime", "age65plus_first_announced_after_cutoff"]
TIMES = ["first_qualifying_notice_utc", "first_qualifying_cutoff_notice_utc"]
NWS_ACTION = "nws_action_at_cutoff"
FORECAST = "season_trend_forecast_tmax"


def polygon_rows(path: Path, datum: str):
    with ZipFile(path) as archive:
        members = {Path(name).suffix.lower(): name for name in archive.namelist()}
        prj = archive.read(members[".prj"]).decode("ascii").strip()
        if not prj.startswith(f'GEOGCS["{datum}"') or 'UNIT["Degree"' not in prj:
            raise ValueError(f"Unexpected coordinate system in {path.name}.")
        with shapefile.Reader(**{suffix[1:]: io.BytesIO(archive.read(members[suffix]))
                                 for suffix in (".dbf", ".shp", ".shx")}, encoding="latin-1") as source:
            for feature in source.iterShapeRecords():
                yield feature.record.as_dict(), feature.shape


def register(shape, crs: str, state: str, catalog: dict, repaired: set):
    points = np.asarray(shape.points, dtype="<f8")
    parts = np.asarray(shape.parts, dtype="<i8")
    key = (state, crs, hashlib.sha256(parts.tobytes() + points.tobytes()).hexdigest())
    if key not in catalog:
        geom = shapely.geometry.shape(shape.__geo_interface__)
        if not geom.is_valid:
            geom = shapely.make_valid(geom, method="structure", keep_collapsed=False)
            repaired.add(key)
        if geom.is_empty or geom.geom_type not in {"Polygon", "MultiPolygon"} or not geom.is_valid:
            raise ValueError(f"Unusable polygon in {state}: {geom.geom_type}.")
        catalog[key] = geom
    return key


def geometry_inputs(ledger: pd.DataFrame, inputs: Path, catalog: dict, repaired: set, *,
                    periods=None, zone_folder=FOLDER):
    expected = set(ledger.loc[ledger.year.eq(2022), KEYS].itertuples(index=False, name=None))
    historic = {}
    archives = verified_archives(inputs / INVENTORY.name, FOLDER) if expected else ()
    for archive, meta in archives:
        nrows = 0
        for attributes, shape in polygon_rows(archive, "GCS_WGS_1984"):
            nrows += 1
            ugc = attributes["NWS_UGC"]
            action = (attributes["VTEC_YR"], attributes["WFO"], f"{attributes['PHENOM']}.{attributes['SIG']}",
                      f"{attributes['ETN']:04d}", ugc)
            if action not in expected:
                continue
            if attributes["GTYPE"] != "C":
                raise ValueError(f"Unexpected geometry type for zone event {action}.")
            geom = register(shape, WGS84, ugc[:2], catalog, repaired)
            previous = historic.setdefault(action, geom)
            if geom != previous and not catalog[geom].equals(catalog[previous]):
                raise ValueError(f"Conflicting 2022 event-zone footprints for {action} in {archive.name}.")
        if nrows != int(meta["polygon_rows"]):
            raise ValueError(f"Unexpected shapefile record count for {archive.name}.")
    if historic.keys() != expected:
        raise ValueError(f"Missing vintage footprints for {len(expected - historic.keys())} 2022 event-zone keys.")

    if periods is None:
        periods = pd.read_csv(inputs / "nws_2023_2024_zone_date_audit.tsv", sep="\t")
    dated = []
    for row in periods.itertuples(index=False):
        path = zone_folder / row.zone_archive
        if sha256(path) != row.zone_sha256:
            raise ValueError(f"Official zone archive fails its fingerprint: {path}.")
        start, end = (pd.Timestamp(value) for value in (row.start_utc_inclusive, row.end_utc_exclusive))
        active = ledger.first_overlap_notice_utc.ge(start) & ledger.first_overlap_notice_utc.lt(end)
        scheduled = ledger.cutoff_version_utc.ge(start) & ledger.cutoff_version_utc.lt(end)
        needed = set(ledger.loc[active | scheduled, "ugc"])
        features = defaultdict(set)
        attributes = defaultdict(set)
        for attrs, shape in polygon_rows(path, "GCS_North_American_1983"):
            state, zone = attrs["STATE"], attrs["ZONE"].zfill(3)
            ugc = f"{state}Z{zone}"
            if ugc not in needed:
                continue
            if attrs["STATE_ZONE"] != state + zone:
                raise ValueError(f"Unexpected official zone identifier for {ugc} in {path.name}.")
            features[ugc].add(register(shape, POINT_CRS, state, catalog, repaired))
            attributes[ugc].add((attrs["CWA"], attrs["NAME"]))
        if features.keys() != needed or any(len(values) > 1 for values in attributes.values()):
            raise ValueError(f"Missing or ambiguous official zone metadata in {path.name}.")
        keyed = {}
        for ugc, parts in features.items():
            ordered = sorted(parts)
            key = ordered[0]
            if len(ordered) > 1:
                digest = hashlib.sha256("".join(part[2] for part in ordered).encode("ascii")).hexdigest()
                key = (ugc[:2], POINT_CRS, digest)
                if key not in catalog:
                    catalog[key] = shapely.union_all([catalog[part] for part in ordered])
                    if parts & repaired:
                        repaired.add(key)
            keyed[ugc] = key
        dated.append((start, end, keyed))
    if any(end != next_start for (_, end, _), (next_start, _, _) in zip(dated, dated[1:])):
        raise ValueError("Official zone vintages have a gap or overlap.")
    return historic, dated


def spatial_notices(ledger: pd.DataFrame, historic, dated) -> pd.DataFrame:
    starts = [start for start, _, _ in dated]
    records = []
    for row in ledger.itertuples(index=False):
        modes = [("late" if row.first_notice_after_cutoff else "early", row.first_overlap_notice_utc)]
        if row.active_schedule_at_cutoff:
            modes.append(("cutoff", row.cutoff_version_utc))
        for mode, issued in modes:
            if row.year == 2022:
                geom = historic[tuple(getattr(row, key) for key in KEYS)]
            else:
                index = bisect_right(starts, issued) - 1
                if index < 0 or issued >= dated[index][1]:
                    raise ValueError(f"No official map vintage for {row.ugc} issued at {issued}.")
                geom = dated[index][2][row.ugc]
            records.append((row.region, row.target_week, CLASSES[row.code], row.ugc[:2], geom, mode,
                            row.first_overlap_notice_utc))
    fields = [*WEEK_KEYS, "state", "geometry", "mode", "first_notice"]
    return pd.DataFrame(records, columns=fields).groupby(fields[:-1], as_index=False).first_notice.min()


def state_blocks(row, points: Path):
    fips = row.state_fips
    coords = pq.read_table(points, filters=[("geoid", ">=", fips + "0" * 13),
                                           ("geoid", "<=", fips + "9" * 13)]).to_pandas()
    source = DEFAULT_OUT / row.file
    if sha256(source) != row.sha256:
        raise ValueError(f"P12 input fingerprint differs for {fips}.")
    population = pd.read_csv(source, sep="\t", dtype={"geoid": str}, usecols=["geoid", "population_age65plus"])
    data = coords.merge(population, on="geoid", how="outer", validate="one_to_one", indicator=True)
    if (not data._merge.eq("both").all() or len(data) != row.validated_blocks
            or data.population_age65plus.sum() != row.published_age65plus
            or data.population_age65plus.lt(0).any()
            or not np.isfinite(data[["intptlon", "intptlat"]]).all().all()):
        raise ValueError(f"Block geography or population does not reconcile for {fips}.")
    return data.loc[data.population_age65plus.gt(0), ["population_age65plus", "intptlon", "intptlat"]]


def point_memberships(data, geometries, catalog):
    x, y = (data[field].to_numpy() for field in ("intptlon", "intptlat"))
    locations = {POINT_CRS: (x, y)}
    if any(key[1] == WGS84 for key in geometries):
        locations[WGS84] = tuple(np.asarray(values) for values in transform(POINT_CRS, WGS84, x, y))
    index = {crs: shapely.STRtree(shapely.points(*xy)) for crs, xy in locations.items()}
    hits = {}
    for key in geometries:
        crs = key[1]
        poly = catalog[key]
        candidates = index[crs].query(poly)
        cx, cy = locations[crs]
        inside = shapely.intersects_xy(poly, cx[candidates], cy[candidates])
        hits[key] = candidates[inside]
    return hits


def coverage_for_state(rows: pd.DataFrame, weights: np.ndarray, membership: dict) -> list[dict]:
    results = []
    for week, group in rows.groupby(WEEK_KEYS):
        marked = {mode: np.zeros(len(weights), dtype=bool) for mode in ("early", "late", "cutoff")}
        first = defaultdict(list)
        for row in group.itertuples(index=False):
            positions = membership[row.geometry]
            marked[row.mode][positions] = True
            if len(positions):
                first[row.mode].append(row.first_notice)
        early, late, cutoff = (marked[mode] for mode in ("early", "late", "cutoff"))
        if np.any(cutoff & ~early):
            raise ValueError(f"Cutoff coverage includes a block with no pre-cutoff qualifying notice: {week}.")
        results.append(dict(zip(WEEK_KEYS, week)) | {
            COUNTS[0]: weights[cutoff].sum(), COUNTS[1]: weights[early | late].sum(),
            COUNTS[2]: weights[late & ~early].sum(), TIMES[0]: min(first["early"] + first["late"], default=pd.NaT),
            TIMES[1]: min(first["cutoff"], default=pd.NaT),
        })
    return results


def coverage_from_notices(ledger: pd.DataFrame, dates: pd.DataFrame, inputs: Path, *,
                          periods=None, zone_folder=FOLDER):
    if (ledger.duplicated([*KEYS, "target_week"]).any()
            or not ledger.first_notice_after_cutoff.eq(ledger.first_overlap_notice_utc.gt(ledger.decision_utc)).all()
            or not ledger.active_schedule_at_cutoff.eq(ledger.cutoff_version_utc.notna()).all()
            or ledger.cutoff_version_utc.gt(ledger.decision_utc).any()):
        raise ValueError("Unexpected duplicate notice, timestamp, or cutoff flag in the verified ledger.")
    catalog, repaired = {}, set()
    historic, dated = geometry_inputs(ledger, inputs, catalog, repaired, periods=periods, zone_folder=zone_folder)
    notices = spatial_notices(ledger, historic, dated)
    print(f"Linked {len(ledger):,} notice rows to historical polygons. Repaired {len(repaired)} distinct inputs.", flush=True)
    if dates.duplicated(WEEK_KEYS).any() or set(dates.region) != set(REGIONS):
        raise ValueError("The target calendar must uniquely cover both study regions.")
    age = pd.read_csv(inputs / "census_2020_p12_coverage.tsv", sep="\t", dtype={"state_fips": str})
    scope = {fips for fips, region in STATE_REGION.items() if region in REGIONS}
    if set(age.state_fips) != scope or len(age) != len(scope) or not age.expected_blocks.eq(age.validated_blocks).all():
        raise ValueError("Population manifests do not cover the two complete study regions.")
    point_manifest = pd.read_csv(inputs / BLOCK_SOURCE, sep="\t")
    point_hash, = point_manifest.loc[point_manifest.file.eq(BLOCKS), "sha256"]
    if sha256(inputs / BLOCKS) != point_hash:
        raise ValueError("The block internal-point table differs from the verified source manifest.")
    states = {feature["properties"]["STATE_FIPS"]: feature["properties"]["abbv"]
              for feature in json.loads(STUDY_GEOGRAPHY.read_text())["features"]}
    state_checks, rows = [], []
    for record in age.itertuples(index=False):
        state = states[record.state_fips]
        selected = notices[notices.state.eq(state)]
        if record.region != STATE_REGION[record.state_fips] or not selected.region.eq(record.region).all():
            raise ValueError(f"Warning and population regions disagree for {state}.")
        data = state_blocks(record, inputs / BLOCKS)
        unique = set(selected.geometry)
        membership = point_memberships(data, unique, catalog)
        rows.extend(coverage_for_state(selected, data.population_age65plus.to_numpy(), membership))
        state_checks.append({"state_fips": record.state_fips, "state": state, "region": record.region,
                             "blocks": record.validated_blocks, "blocks_with_older_residents": len(data),
                             "census_age65plus": record.published_age65plus, "distinct_spatial_inputs": len(unique),
                             "repaired_spatial_inputs": len(unique & repaired),
                             "geometry_without_older_residents": sum(not len(value) for value in membership.values())})
        print(f"{state}: verified {record.validated_blocks:,} blocks and tested {len(unique)} geometries.", flush=True)

    totals = pd.DataFrame(rows).groupby(WEEK_KEYS, as_index=False).agg({name: "sum" for name in COUNTS} |
                                                                    {name: "min" for name in TIMES})
    result = dates.merge(totals, on=WEEK_KEYS, how="outer", validate="one_to_one", indicator=True)
    if len(result) != len(dates) or result._merge.eq("right_only").any():
        raise ValueError("An issued notice lies outside the verified comparison calendar.")
    result = result.drop(columns="_merge").sort_values(WEEK_KEYS)
    result["census_age65plus"] = result.region.map(age.groupby("region").published_age65plus.sum())
    for name in COUNTS:
        result[name] = result[name].fillna(0).astype(int)
        result[name.replace("age65plus", "share_age65plus")] = result[name] / result.census_age65plus
    for count, when in zip(COUNTS[:2], TIMES[::-1]):
        if not result[count].gt(0).eq(result[when].notna()).all():
            raise ValueError(f"Population or notice timing is inconsistent for {when}.")
    if not (result[COUNTS[0]] + result[COUNTS[2]]).le(result[COUNTS[1]]).all() or not result[COUNTS[1]].le(result.census_age65plus).all():
        raise ValueError("Reported warning coverage violates the population union bounds.")
    if result[TIMES[1]].gt(result.target_week - pd.Timedelta(hours=3)).any():
        raise ValueError("A post-cutoff notice entered cutoff coverage.")
    return result, pd.DataFrame(state_checks)


def run(inputs: Path):
    ledger = pd.read_csv(inputs / NOTICE_LEDGER, sep="\t", dtype={"event": str}, parse_dates=[
        "target_week", "decision_utc", "first_overlap_notice_utc", "cutoff_version_utc"])
    dates = pd.read_csv(inputs / "nws_weekly_notice_counts.tsv", sep="\t", usecols=WEEK_KEYS, parse_dates=["target_week"])
    if len(dates) != 264:
        raise ValueError("The historical calendar must contain 132 region-weeks for both product classes.")
    return coverage_from_notices(ledger, dates, inputs)


def paired_benchmark(model_path: Path, coverage: pd.DataFrame):
    ledger = pd.read_csv(model_path, sep="\t", parse_dates=["target_week", "issue_at_utc"])
    ledger["target_week"] = ledger.target_week.dt.tz_localize("UTC")
    keys = ["region", "target_week"]
    labels = ["mmwr_year", "mmwr_week", "status", "high", "onset", "issue_at_utc"]
    observed = ledger[[*keys, *labels]].drop_duplicates()
    if (observed.duplicated(keys).any() or set(ledger.model) != set(METHODS)
            or ledger.duplicated([*keys, "model"]).any()
            or not ledger.groupby(keys).model.nunique().eq(len(METHODS)).all()
            or not observed.issue_at_utc.eq(observed.target_week - pd.Timedelta(hours=3)).all()):
        raise ValueError("Inconsistent decisions or mortality labels in the fixed model ledger.")
    alerts = ledger.pivot(index=keys, columns="model", values="alert").reset_index()
    action = coverage[coverage.product_class.eq("action")].drop(columns="product_class")
    weeks = observed.merge(alerts, on=keys, validate="one_to_one").merge(action, on=keys, how="outer",
                                                                        validate="one_to_one", indicator=True)
    if len(weeks) != 132 or not weeks._merge.eq("both").all():
        raise ValueError("The NWS comparator does not align with the fixed paired model calendar.")
    weeks = weeks.drop(columns="_merge")
    weeks[NWS_ACTION] = weeks[COUNTS[0]].gt(0)
    weeks["nws_action_announced_anytime"] = weeks[COUNTS[1]].gt(0)
    for label, time in zip(("first_announcement", "cutoff_qualifying"), TIMES):
        weeks[f"nws_{label}_hours_before_week"] = (weeks.target_week - weeks[time]).dt.total_seconds() / 3600
    nws = weeks[["region", "mmwr_year", "high", "onset", NWS_ACTION]].rename(columns={NWS_ACTION: "alert"})
    stacked = pd.concat([ledger, nws.assign(model=NWS_ACTION)], ignore_index=True)
    by_season = [compare(group).assign(region=region, year=str(year))
                 for (region, year), group in stacked.groupby(["region", "mmwr_year"])]
    summary = pd.concat([compare(stacked).assign(region="South and West", year="2022–2024"), *by_season],
                        ignore_index=True).rename(columns={"false_alerts": "alerts_in_low_mortality_weeks"})
    summary["onsets_missed"] = summary.episodes_with_known_onset - summary.onsets_captured
    pairs = []
    for name, mask in [("onset", weeks.onset), ("other_high", weeks.high & ~weeks.onset), ("low", ~weeks.high)]:
        forecast, nws_alert = weeks.loc[mask, FORECAST], weeks.loc[mask, NWS_ACTION]
        pairs.append({"week_type": name, "weeks": len(forecast), "both": int((forecast & nws_alert).sum()),
                      "forecast_only": int((forecast & ~nws_alert).sum()), "nws_only": int((~forecast & nws_alert).sum()),
                      "neither": int((~forecast & ~nws_alert).sum())})
    return weeks.sort_values(keys), summary, pd.DataFrame(pairs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    coverage, states = run(args.input)
    weeks, summary, discordances = paired_benchmark(args.input / "model_ledger.tsv", coverage)
    args.output.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(args.output / "nws_weekly_population.tsv", sep="\t", index=False)
    states.to_csv(args.output / "nws_population_state_audit.tsv", sep="\t", index=False)
    weeks.to_csv(args.output / "nws_paired_weeks.tsv", sep="\t", index=False)
    summary.to_csv(args.output / "nws_paired_summary.tsv", sep="\t", index=False)
    discordances.to_csv(args.output / "nws_paired_discordances.tsv", sep="\t", index=False)
    provenance = {name: sha256(args.input / name) for name in (
        BLOCKS, BLOCK_SOURCE, NOTICE_LEDGER, INVENTORY.name, "nws_2023_2024_zone_date_audit.tsv", "nws_weekly_notice_counts.tsv",
        "census_2020_p12_coverage.tsv", "model_ledger.tsv")}
    provenance[STUDY_GEOGRAPHY.name] = sha256(STUDY_GEOGRAPHY)
    versions = {"shapely": shapely.__version__, "geos": shapely.geos_version_string,
                "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__}
    (args.output / "nws_population_provenance.json").write_text(
        json.dumps({"source_sha256": provenance, "software": versions, "block_point_crs": POINT_CRS}, indent=2) + "\n",
        encoding="utf-8")
    print(f"Estimated as-issued population coverage for {len(coverage) // 2} region-weeks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
