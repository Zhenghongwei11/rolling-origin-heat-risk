#!/usr/bin/env python3
"""Replay the published heat-alert states at the historical weekly decision times."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from itertools import groupby
from operator import attrgetter
from pathlib import Path

import pandas as pd

from .stage_ajpm_nws_actions import ARCHIVE, KEYS, ORIGINAL_INVENTORY, OUT, YEARS, original_actions
from .stage_ajpm_regional import HEAT_SEASON, mmwr_start

OPEN = {"NEW", "EXA", "EXB"}
CLOSE = {"CAN", "UPG"}
UPDATE = {"CON", "EXT", "COR", "EXP"}
ZERO = "000000T0000Z"


@dataclass(frozen=True)
class Version:
    published: datetime
    begins: datetime
    ends: datetime
    action: str
    product: str

    def overlaps(self, start: datetime, stop: datetime) -> bool:
        return max(self.published, self.begins, start) < min(self.ends, stop)


@lru_cache(maxsize=32768)
def valid_time(code: str) -> datetime | None:
    if code == ZERO:
        return None
    return datetime.strptime(code, "%y%m%dT%H%MZ").replace(tzinfo=timezone.utc)


def versions(rows, changes: list[dict]) -> list[Version]:
    history = []
    for row in rows:
        previous = history[-1] if history else None
        sent = row.issue_utc
        begins, ends = valid_time(row.start_vtec), valid_time(row.end_vtec)
        if ends is None:
            raise ValueError(f"Heat event without a stated ending: {row.product_member}")
        if row.action in OPEN:
            begins = begins or sent
        elif previous is None:
            raise ValueError(f"Heat event-zone is missing its opening product: {row.product_member} {row.ugc}")
        elif row.action in CLOSE:
            begins = previous.begins
            ends = min(previous.ends, sent)
        elif row.action in UPDATE:
            begins = begins or previous.begins
            if row.action == "EXP":
                if ends != previous.ends:
                    raise ValueError(f"Expiration changes the scheduled end: {row.product_member} {row.ugc}")
                begins, ends = previous.begins, previous.ends
            elif row.action in {"CON", "COR"} and (begins, ends) != (previous.begins, previous.ends):
                changes.append({key: getattr(row, key) for key in KEYS} | {
                    "issue_utc": sent, "action": row.action, "product_member": row.product_member,
                    "prior_begin_utc": previous.begins, "prior_end_utc": previous.ends,
                    "published_begin_utc": begins, "published_end_utc": ends,
                })
        else:
            raise ValueError(f"Unexpected VTEC action {row.action}: {row.product_member}")
        history.append(Version(sent, begins, ends, row.action, row.product_member))
    return history


def weeks(years=YEARS) -> dict[int, list[tuple[datetime, datetime, datetime]]]:
    targets = {}
    for year in years:
        starts = [mmwr_start(year, week).to_pydatetime().replace(tzinfo=timezone.utc) for week in HEAT_SEASON]
        targets[year] = [(start - timedelta(hours=3), start, start + timedelta(days=7)) for start in starts]
    return targets


def replay(actions: pd.DataFrame, *, years=YEARS) -> tuple[pd.DataFrame, pd.DataFrame]:
    actions = (actions.drop_duplicates([*KEYS, "issue_utc", "action", "start_vtec", "end_vtec"])
               .sort_values([*KEYS, "issue_utc"]))
    if actions.duplicated([*KEYS, "issue_utc"]).any():
        raise ValueError("Different actions for the same event-zone and issue minute require resolution.")
    targets = weeks(years)
    records, changes = [], []
    for event_zone, grouped in groupby(actions.itertuples(index=False), key=attrgetter(*KEYS)):
        group = list(grouped)
        history = versions(group, changes)
        publications = [entry.published for entry in history]
        last_end = max(entry.ends for entry in history)
        region = group[0].region
        for decision, start, stop in targets[event_zone[0]]:
            if start >= last_end or stop <= publications[0]:
                continue
            notice = next((entry for entry in history if entry.overlaps(start, stop)), None)
            if notice is None:
                continue
            index = bisect_right(publications, decision) - 1
            current = history[index] if index >= 0 and history[index].overlaps(start, stop) else None
            records.append((*event_zone, region, start, decision, notice.published, notice.product,
                            notice.published > decision, current is not None,
                            current.published if current else None, current.product if current else None))
    return pd.DataFrame.from_records(records, columns=[
        *KEYS, "region", "target_week", "decision_utc", "first_overlap_notice_utc", "first_notice_product",
        "first_notice_after_cutoff", "active_schedule_at_cutoff", "cutoff_version_utc", "cutoff_product",
    ]), pd.DataFrame.from_records(changes)


def weekly_counts(ledger: pd.DataFrame) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([
        [start for series in weeks().values() for _, start, _ in series], ["South", "West"], ["action", "watch"],
    ], names=["target_week", "region", "product_class"])
    classes = ledger.code.map(lambda code: "watch" if code.endswith(".A") else "action")
    zones = ledger.assign(product_class=classes)
    keys = ["target_week", "region", "product_class"]
    late = zones.groupby([*keys, "ugc"], as_index=False).first_notice_after_cutoff.all()
    definitions = {
        "zones_with_announced_overlap": zones,
        "zones_with_active_schedule_at_cutoff": zones[zones.active_schedule_at_cutoff],
        "zones_with_first_overlap_notice_after_cutoff": late[late.first_notice_after_cutoff],
    }
    counts = pd.DataFrame({name: source.groupby(keys).ugc.nunique() for name, source in definitions.items()})
    return counts.reindex(index).fillna(0).astype(int).reset_index()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    actions, _ = original_actions(ORIGINAL_INVENTORY, ARCHIVE)
    ledger, revisions = replay(actions)
    weekly = weekly_counts(ledger)
    args.output.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(args.output / "nws_weekly_notice_ledger.tsv.gz", sep="\t", index=False,
                  compression={"method": "gzip", "mtime": 0})
    weekly.to_csv(args.output / "nws_weekly_notice_counts.tsv", sep="\t", index=False)
    revisions.to_csv(args.output / "nws_published_schedule_exceptions.tsv", sep="\t", index=False)
    print(f"Replayed {len(ledger):,} event-zone-weeks across {len(weekly) // 2} region-weeks.")
    print(f"Recorded {len(revisions)} explicit time changes in continuation or correction products.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
