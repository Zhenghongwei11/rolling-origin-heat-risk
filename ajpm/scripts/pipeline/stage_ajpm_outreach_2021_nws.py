#!/usr/bin/env python3
"""Reconstruct verified age-65+ NWS heat coverage at each 2021 decision cutoff."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import union_all

from .audit_ajpm_nws_samples import RAW, audit
from .fetch_ajpm_nws_geometry import NAME, source_url, verify
from .stage_ajpm_nws_actions import KEYS, REGION, original_actions
from .stage_ajpm_nws_population import (BLOCKS, BLOCK_SOURCE, NOTICE_LEDGER, POINT_CRS, STUDY_GEOGRAPHY, WGS84,
                                       point_memberships, polygon_rows, register, state_blocks)
from .stage_ajpm_nws_timeline import replay, weeks
from .stage_ajpm_regional import STATE_REGION, sha256
from .stage_ajpm_outreach_2021 import ARCHIVE, OUTPUT, SOURCE, YEAR, calendar, write_json, write_table

CODES = {"HT.Y", "EH.W"}
SPRING_ZONES = "z_30mr21.zip"
SPRING_HASH = "7f1c71a9c9d8cb5020cf80d00be4a3bff4565b2058e3a3946a1871227b033168"
SPRING_URL = ("https://web.archive.org/web/20210320083204id_/"
              "https://www.weather.gov/source/gis/Shapefiles/WSOM/z_30mr21.zip")
SEPTEMBER_CHANGE = pd.Timestamp("2021-09-08T16:00:00Z")
ZONE_CHANGE_RECORDS = (
    "https://www.weather.gov/source/gis/Shapefiles/WSOM/zone_ch_log.txt",
    "https://www.weather.gov/media/notification/pdf2/scn21-62ca_public_forecast_zone_changes.pdf",
    "https://www.weather.gov/media/notification/pdf2/scn21-63wa_public_forecast_zone_changes.pdf",
)
CHANGED_UGCS = ({f"CAZ{number:03d}" for number in (*range(179, 200), *range(300, 340))}
                | {"WAZ042", "WAZ047", "WAZ048", "WAZ049"})
SAMPLES = (
    (RAW / "NPWSEW_20210624_20210701.zip", "SEW", "West", "2021-06-26T21:00:00Z", "EH.W", "0001"),
    (ARCHIVE / "nws_samples/NPWMAF_20210618_20210622.zip", "MAF", "South", "2021-06-19T21:00:00Z", "HT.Y", "0007"),
)


def sample_ledger() -> tuple[pd.DataFrame, pd.DataFrame]:
    samples, ledgers = [], []
    for source, office, region, timestamp, code, event in SAMPLES:
        decision = pd.Timestamp(timestamp).to_pydatetime()
        table = pd.DataFrame(audit(source, office, region, decision)).rename(columns={"region": "office_probe_region"})
        table = table.loc[table.code.eq(code) & table.event.eq(event)].copy()
        table["office"] = office
        samples.append(table)
        zones = table.assign(ugc=table.ugc_codes.str.split(","), year=YEAR).explode("ugc")
        zones["region"] = zones.ugc.str[:2].map(REGION)
        zones = zones.loc[zones.region.notna()]
        zones = zones.rename(columns={"vtec_start_raw": "start_vtec", "vtec_end_raw": "end_vtec"})
        ledger, _ = replay(zones, years=(YEAR,))
        picked = ledger.loc[ledger.decision_utc.eq(decision) & ledger.active_schedule_at_cutoff]
        if picked.empty:
            raise ValueError(f"The independently retrieved event has no cutoff-visible reach: {office} {event}")
        ledgers.append(picked)
    return pd.concat(samples, ignore_index=True), pd.concat(ledgers, ignore_index=True)


def geometry(active: pd.DataFrame, *, inventory: bool = True):
    folder = ARCHIVE / "nws_geometry"
    spring = folder / SPRING_ZONES
    if sha256(spring) != SPRING_HASH:
        raise ValueError("The March 2021 zone archive differs from its verified archive fingerprint.")
    historical = (active.ugc.str[2].ne("Z")
                  | (active.cutoff_version_utc.ge(SEPTEMBER_CHANGE) & active.ugc.isin(CHANGED_UGCS)))
    safe_zones = set(active.loc[~historical, "ugc"])
    event_keys = set(active.loc[historical, KEYS].itertuples(index=False, name=None))
    parts, vintage, event_geometry, event_sources = defaultdict(set), {}, {}, defaultdict(set)
    catalog, repaired = {}, set()
    for attributes, shape in polygon_rows(spring, "GCS_North_American_1983"):
        state = attributes["STATE"]
        zone = attributes["ZONE"].zfill(3)
        ugc = f"{state}Z{zone}"
        if ugc in safe_zones:
            if attributes["STATE_ZONE"] != state + zone:
                raise ValueError(f"Unexpected official zone identifier for {ugc}.")
            parts[ugc].add(register(shape, POINT_CRS, state, catalog, repaired))
    for ugc, items in parts.items():
        if len(items) == 1:
            vintage[ugc], = items
        else:
            combined = (ugc[:2], POINT_CRS, ugc)
            catalog[combined] = union_all([catalog[key] for key in sorted(items)])
            vintage[ugc] = combined

    geo_archives = []
    for path in sorted(folder.glob("iem_*_heat_2021*.zip")) if event_keys and inventory else ():
        scope, start, stop = NAME.fullmatch(path.name).groups()
        polygon_count = verify(path, scope)
        begin, end = (datetime.strptime(value, "%Y%m%d").date() for value in (start, stop))
        geo_archives.append({"file": path.name, "region_filter": scope, "start_utc": str(begin),
                             "stop_exclusive_utc": str(end), "polygon_rows": polygon_count,
                             "sha256": sha256(path), "url": source_url(begin, end, scope)})
        for attrs, shape in polygon_rows(path, "GCS_WGS_1984"):
            ugc = attrs["NWS_UGC"]
            key = (attrs["VTEC_YR"], attrs["WFO"], f"{attrs['PHENOM']}.{attrs['SIG']}", f"{attrs['ETN']:04d}", ugc)
            if key not in event_keys:
                continue
            footprint = register(shape, WGS84, ugc[:2], catalog, repaired)
            previous = event_geometry.setdefault(key, footprint)
            if footprint != previous and not catalog[footprint].equals(catalog[previous]):
                raise ValueError(f"Conflicting archived 2021 polygons for {key}.")
            event_sources[key].add(path.name)

    active = active.copy()
    identifiers = list(active[KEYS].itertuples(index=False, name=None))
    active["geometry"] = [event_geometry.get(key) if changed else vintage.get(key[-1])
                          for key, changed in zip(identifiers, historical)]
    active["geometry_source"] = [", ".join(sorted(event_sources[key])) if changed else SPRING_ZONES
                                 for key, changed in zip(identifiers, historical)]
    active.loc[active.geometry.isna(), "geometry_source"] = ""
    return active, catalog, geo_archives


def coverage(active: pd.DataFrame, catalog: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    age = pd.read_csv(SOURCE / "census_2020_p12_coverage.tsv", sep="\t", dtype={"state_fips": str})
    block_audit = pd.read_csv(SOURCE / BLOCK_SOURCE, sep="\t")
    point_hash, = block_audit.loc[block_audit.file.eq(BLOCKS), "sha256"]
    if sha256(SOURCE / BLOCKS) != point_hash:
        raise ValueError("The block internal-point table fingerprint does not match its source manifest.")
    scope = {fips for fips, region in STATE_REGION.items() if region in ("South", "West")}
    if set(age.state_fips) != scope or len(age) != len(scope) or not age.expected_blocks.eq(age.validated_blocks).all():
        raise ValueError("The P12 manifest does not cover the study's complete population.")
    states = {feature["properties"]["STATE_FIPS"]: feature["properties"]["abbv"]
              for feature in json.loads(STUDY_GEOGRAPHY.read_text())["features"]}
    count = "age65plus_scheduled_at_cutoff"
    reach = []
    active = active.assign(state=active.ugc.str[:2])
    if not set(active.state) <= {states[fips] for fips in scope}:
        raise ValueError("An input geometry falls outside the study jurisdictions.")
    for record in age.itertuples(index=False):
        selected = active.loc[active.state.eq(states[record.state_fips])]
        if record.region != STATE_REGION[record.state_fips] or not selected.region.eq(record.region).all():
            raise ValueError(f"The region assignment disagrees for {record.state_fips}.")
        data = state_blocks(record, SOURCE / BLOCKS)
        membership = point_memberships(data, set(selected.geometry), catalog)
        weights = data.population_age65plus.to_numpy()
        for target, rows in selected.groupby("target_week"):
            blocks = np.unique(np.concatenate([membership[key] for key in set(rows.geometry)]))
            if len(blocks):
                qualifying = rows.geometry.map(lambda key: bool(len(membership[key])))
                reach.append((record.region, target, int(weights[blocks].sum()), rows.loc[qualifying, "first_overlap_notice_utc"].min()))
    first = "first_qualifying_cutoff_notice_utc"
    totals = pd.DataFrame(reach, columns=["region", "target_week", count, first])
    totals = totals.groupby(["region", "target_week"], as_index=False).agg({count: "sum", first: "min"})
    schedule = calendar().assign(target_week=lambda frame: frame.target_week.dt.tz_localize("UTC"))
    result = schedule.merge(totals, on=["region", "target_week"], how="outer", validate="one_to_one")
    if len(result) != len(schedule) or result.mmwr_week.isna().any():
        raise ValueError("An issued notice fell outside the verification calendar.")
    result[count] = result[count].fillna(0).astype(int)
    result["product_class"] = "action"
    result["census_age65plus"] = result.region.map(age.groupby("region").published_age65plus.sum())
    share = "share_age65plus_scheduled_at_cutoff"
    result[share] = result[count] / result.census_age65plus
    if not result[share].between(0, 1).all() or result[first].gt(result.target_week - pd.Timedelta(hours=3)).any():
        raise ValueError("The covered population or its first notice violates the cutoff or population bounds.")
    return result, age


def cutoff_histories(actions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Publication and expiry bounds can establish that a history never contributes
    # to a weekly decision, even when one of its VTEC transitions is malformed.
    expires = pd.to_datetime(actions.end_vtec, format="%y%m%dT%H%MZ", utc=True, errors="coerce")
    span = actions.assign(expiry=expires, unknown_expiry=expires.isna()).groupby(KEYS).agg(
        first_issue=("issue_utc", "min"), last_expiry=("expiry", "max"), unknown_expiry=("unknown_expiry", "any"))
    possibly_active = pd.Series(False, index=span.index)
    for decision, target, _ in weeks((YEAR,))[YEAR]:
        possibly_active |= span.first_issue.le(decision) & (span.last_expiry.gt(target) | span.unknown_expiry)
    scope = pd.MultiIndex.from_frame(actions[KEYS]).isin(span.index[possibly_active])
    return actions.loc[scope], span.loc[~possibly_active].reset_index()


def stage() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT, "nws_2021_provenance.json", {"complete": False})
    samples, sample_active = sample_ledger()
    sample_geometry, _, _ = geometry(sample_active, inventory=False)
    if sample_geometry.geometry.isna().any():
        raise ValueError("A cutoff-active event zone in the independent sample lacks historical geometry.")
    write_table(OUTPUT, "nws_2021_sample_actions.tsv", samples)
    write_table(OUTPUT, "nws_2021_sample_zones.tsv", sample_geometry.drop(columns="geometry"))

    original = OUTPUT / "nws_original_coverage.tsv"
    daily_name = "nws_original_daily_coverage.tsv"
    daily = pd.read_csv(OUTPUT / daily_name, sep="\t", parse_dates=["date_utc"])
    missing_dates = daily.loc[~daily.archive_verified, "date_utc"]
    week_gate = calendar()
    week_gate["unverified_filter_days_in_notice_window"] = week_gate.target_week.map(
        lambda target: int((missing_dates.ge(target - pd.Timedelta(days=14))
                            & missing_dates.lt(target + pd.Timedelta(days=7))).sum()))
    write_table(OUTPUT, "nws_2021_notice_window_gaps.tsv", week_gate)
    status = {"complete": False, "verified_filter_days": int(daily.archive_verified.sum()),
              "expected_filter_days": len(daily),
              "source_sha256": {original.name: sha256(original), daily_name: sha256(OUTPUT / daily_name), SPRING_ZONES: SPRING_HASH},
              "spring_zone_url": SPRING_URL, "spring_zone_archive_sha1_base32": "P4CCUT6I3LBDX7KPKRFABCL7IE35RED7",
              "zone_change_records": ZONE_CHANGE_RECORDS, "code_sha256": sha256(Path(__file__))}
    write_json(OUTPUT, "nws_2021_provenance.json", status)
    if not daily.archive_verified.all():
        raise ValueError(f"Incomplete original-product coverage. See {OUTPUT / 'nws_original_daily_coverage.tsv'}.")
    actions, products = original_actions(original, ARCHIVE / "nws_original", years=(YEAR,), heat_codes=CODES)
    eligible, outside = cutoff_histories(actions)
    write_table(OUTPUT, "nws_2021_event_zones_outside_cutoffs.tsv", outside)
    ledger, schedule_changes = replay(eligible, years=(YEAR,))
    compare_keys = [*KEYS, "target_week", "cutoff_version_utc", "cutoff_product"]
    sample_keys = ledger.merge(samples[["office", "code", "event"]].drop_duplicates(),
                               on=["office", "code", "event"], how="inner")
    sample_keys = sample_keys.loc[sample_keys.active_schedule_at_cutoff & sample_keys.decision_utc.isin(sample_active.decision_utc)]
    if set(sample_keys[compare_keys].itertuples(index=False, name=None)) != set(sample_active[compare_keys].itertuples(index=False, name=None)):
        raise ValueError("The study archive disagrees with the office-specific sample at the weekly cutoff.")
    write_table(OUTPUT, "nws_2021_schedule_changes.tsv", schedule_changes)
    active, catalog, geo_archives = geometry(ledger.loc[ledger.active_schedule_at_cutoff])
    write_table(OUTPUT, "nws_2021_geometry_links.tsv", active.drop(columns="geometry"))
    if geo_archives:
        write_table(OUTPUT, "nws_2021_event_geometry_archives.tsv", pd.DataFrame(geo_archives))
    missing = active.loc[active.geometry.isna()]
    if not missing.empty:
        status["unverified_geometry_weeks"] = missing[["region", "target_week"]].drop_duplicates().astype(str).to_dict("records")
        write_json(OUTPUT, "nws_2021_provenance.json", status)
        raise ValueError(f"{len(missing)} event-zone-weeks lack usable dated geometry.")
    population, age = coverage(active, catalog)
    write_table(OUTPUT, NOTICE_LEDGER, ledger)
    write_table(OUTPUT, "nws_weekly_population.tsv", population)
    status["source_sha256"].update({name: sha256(SOURCE / name) for name in (BLOCKS, BLOCK_SOURCE, "census_2020_p12_coverage.tsv")})
    status.update(complete=True, distinct_original_products=products, source_action_rows=len(actions),
                  cutoff_event_zone_weeks=len(active), region_weeks=len(population),
                  census_jurisdictions=len(age), output_sha256={name: sha256(OUTPUT / name) for name in (
                      NOTICE_LEDGER, "nws_weekly_population.tsv", "nws_2021_geometry_links.tsv", "nws_2021_sample_actions.tsv",
                      "nws_2021_sample_zones.tsv", "nws_2021_schedule_changes.tsv", "nws_2021_event_zones_outside_cutoffs.tsv")})
    write_json(OUTPUT, "nws_2021_provenance.json", status)


if __name__ == "__main__":
    stage()
