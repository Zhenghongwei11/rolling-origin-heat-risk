#!/usr/bin/env python3
"""Turn verified 2026 NWS heat products into outcome-free regional coverage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .ajpm_weekly_input import HEAT_SEASON, mmwr_start, sha256
from .lock_ajpm_outreach import ARCHIVE_AUDIT, LOCK
from .prepare_ajpm_outreach import target_calendar
from .stage_ajpm_nws_actions import KEYS, original_actions
from .stage_ajpm_nws_population import NOTICE_LEDGER, coverage_from_notices
from .stage_ajpm_nws_timeline import replay, valid_time
from .stage_ajpm_outreach import OUT, ROOT, SOURCE

YEAR = 2026
ARCHIVES = ROOT / "data/raw/ajpm_regional/budget_matched_outreach/nws_original_2026"
FILTERS = ("HT.Y", "XH.W")
CONTINUATIONS = {"NPWBMX_202607220509.txt", "NPWLZK_202607030004.txt", "NPWPQR_202608060456.txt",
                 "NPWTFX_202607240521.txt"}


def reconcile_bulletin_fields(actions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    corrected = actions.copy()
    # The same bulletin's headline says 8 p.m. PDT on June 13, matching both adjacent publications.
    mfr = (actions.product_member.eq("NPWMFR_202606131807.txt") & actions.ugc.eq("ORZ022")
           & actions.event.eq("0001") & actions.action.eq("CON"))
    prior_mfr = (actions.product_member.eq("NPWMFR_202606131518.txt") & actions.ugc.eq("ORZ022")
                 & actions.event.eq("0001") & actions.action.eq("CON"))
    if (actions.loc[mfr, "end_vtec"].tolist() != ["260617T0600Z"]
            or actions.loc[prior_mfr, "end_vtec"].tolist() != ["260614T0300Z"]):
        raise ValueError("The reviewed Medford time mismatch has changed.")
    corrected.loc[mfr, "end_vtec"] = "260614T0300Z"

    # Both surrounding bulletins assign the same two zone groups to the opposite event IDs.
    mrx = (actions.product_member.eq("NPWMRX_202609031704.txt") & actions.code.eq("HT.Y")
           & actions.action.eq("CON") & actions.segment.isin([2, 3]))
    transposed = {"0004": "0005", "0005": "0004"}
    context = actions.loc[actions.product_member.isin(["NPWMRX_202609030242.txt", "NPWMRX_202609040354.txt"])
                          & actions.action.eq("CON"), ["ugc", "event", "end_vtec", "product_member"]]
    verified = context.groupby(["ugc", "event", "end_vtec"]).product_member.nunique()
    reviewed = actions.loc[mrx, ["ugc", "event", "end_vtec"]].copy()
    reviewed["event"] = reviewed.event.map(transposed)
    if len(reviewed) != 20 or not verified.reindex(pd.MultiIndex.from_frame(reviewed)).eq(2).all():
        raise ValueError("The reviewed Morristown event-ID transposition fails the adjacent-product check.")
    corrected.loc[mrx, "event"] = reviewed.event
    audit = actions.loc[mfr | mrx].copy()
    audit["replayed_event"] = corrected.loc[audit.index, "event"]
    audit["replayed_end_vtec"] = corrected.loc[audit.index, "end_vtec"]
    audit["source_check"] = "Same product headline and previous published expiry time"
    audit.loc[mrx, "source_check"] = "Same zones and event IDs in both adjacent published bulletins"
    return corrected, audit


def resolve_same_minute(actions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = [*KEYS, "issue_utc"]
    fields = ["action", "start_vtec", "end_vtec"]
    actions = actions.drop_duplicates(key + fields).copy()
    collisions = actions.loc[actions.duplicated(key, keep=False)].copy()
    removed, split = [], []
    for _, rows in collisions.groupby(key, sort=False):
        members = rows.product_member.unique()
        kinds = set(rows.action)
        if len(members) != 1 or rows.product_sha256.nunique() != 1 or rows.segment.nunique() != 1:
            raise ValueError("Colliding actions differ across original bulletins or segments.")
        member = members[0]
        if member in CONTINUATIONS and kinds == {"CAN", "CON"} and len(rows[fields[1:]].drop_duplicates()) == 1:
            removed.extend(rows.index[rows.action.eq("CAN")])
        elif member == "NPWBMX_202608161516.txt" and kinds == {"UPG", "EXT"} and len(rows) == 2:
            extension, = rows.loc[rows.action.eq("EXT"), "end_vtec"]
            warning = actions.loc[actions.product_member.eq(member) & actions.ugc.eq(rows.ugc.iloc[0])
                                  & actions.code.eq("XH.W") & actions.action.eq("NEW")]
            if not warning.start_vtec.tolist() == [extension]:
                raise ValueError("The new warning does not begin where the advisory extension ends.")
            removed.extend(rows.index[rows.action.eq("UPG")])
        elif ((member, kinds) in (("NPWTFX_202607231851.txt", {"NEW"}), ("NPWTFX_202607240521.txt", {"CAN"}))
              and len(rows) == 2):
            split.extend(rows.index)
        else:
            raise ValueError(f"Review the original product before replaying colliding actions in {member}.")

    for _, rows in collisions.loc[split].groupby(KEYS, sort=False):
        opened, cancelled = (rows.loc[rows.action.eq(kind)] for kind in ("NEW", "CAN"))
        windows = sorted(opened[fields[1:]].itertuples(index=False, name=None))
        if (len(windows) != 2 or windows != sorted(cancelled[fields[1:]].itertuples(index=False, name=None))
                or not opened.issue_utc.max() < cancelled.issue_utc.min()
                or not cancelled.issue_utc.max() < valid_time(windows[0][0])
                or not valid_time(windows[0][1]) <= valid_time(windows[1][0])):
            raise ValueError("The two published advisory windows and their cancellations do not reconcile.")
        for number, (start, end) in enumerate(windows, start=1):
            indices = rows.index[rows.start_vtec.eq(start) & rows.end_vtec.eq(end)]
            actions.loc[indices, "event"] = f"{rows.event.iloc[0]}.{number}"
    collisions["retained"] = ~collisions.index.isin(removed)
    collisions["replay_event"] = actions.loc[collisions.index, "event"]
    return actions.drop(index=removed), collisions


def stage(archives: Path, output: Path) -> None:
    audit = json.loads(ARCHIVE_AUDIT.read_text())
    lock = json.loads(LOCK.read_text())
    if sha256(ARCHIVE_AUDIT) != lock["source_sha256"][str(ARCHIVE_AUDIT.relative_to(ROOT))]:
        raise ValueError("The official zone inventory differs from its fingerprint at lock.")
    version, = [item for item in audit["effective_zone_archives"] if item["valid_from"].startswith(str(YEAR))]
    zone = ROOT / version["file"]
    periods = pd.DataFrame([{
        "zone_archive": zone.name, "zone_sha256": version["sha256"],
        "start_utc_inclusive": pd.Timestamp(version["valid_from"], tz="UTC") + pd.Timedelta(hours=21),
        "end_utc_exclusive": mmwr_start(YEAR, HEAT_SEASON.stop).tz_localize("UTC"),
    }])
    inventory = archives / "inventory.tsv"
    actions, distinct = original_actions(inventory, archives, years=(YEAR,), filters=FILTERS, heat_codes=FILTERS)
    corrected, field_audit = reconcile_bulletin_fields(actions)
    resolved, collisions = resolve_same_minute(corrected)
    notice, exceptions = replay(resolved, years=(YEAR,))
    calendar = target_calendar((YEAR,))[["region", "target_week"]]
    calendar["target_week"] = calendar.target_week.dt.tz_localize("UTC")
    population, states = coverage_from_notices(notice, calendar.assign(product_class="action"), SOURCE,
                                               periods=periods, zone_folder=zone.parent)
    output.mkdir(parents=True, exist_ok=False)
    notice.to_csv(output / NOTICE_LEDGER, sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
    tables = {"nws_weekly_population.tsv": population, "nws_population_state_audit.tsv": states,
              "nws_published_schedule_exceptions.tsv": exceptions,
              "nws_same_minute_resolution.tsv": collisions, "nws_bulletin_field_corrections.tsv": field_audit}
    for name, table in tables.items():
        table.to_csv(output / name, sep="\t", index=False)
    provenance = {"year": YEAR, "raw_inventory_sha256": sha256(inventory), "official_zone_sha256": sha256(zone),
                  "distinct_products": distinct, "original_action_rows": len(actions),
                  "active_candidate_region_weeks": int(population.age65plus_scheduled_at_cutoff.gt(0).sum()),
                  "all_region_weeks": len(population),
                  "output_sha256": {name: sha256(output / name) for name in [NOTICE_LEDGER, *tables]}}
    (output / "nws_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument("--output", type=Path, default=OUT / "nws_2026")
    args = parser.parse_args()
    stage(args.archives, args.output)


if __name__ == "__main__":
    main()
