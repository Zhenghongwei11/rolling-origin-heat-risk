#!/usr/bin/env python3
"""Extract source times and zone-level VTEC segments from two IEM text archive samples."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd

from .stage_ajpm_regional import DATA, RESULTS, sha256

RAW = DATA / "as_issued" / "nws_samples"
OUT = RESULTS / "as_issued"
SAMPLES = {
    "NPWSEW_20210624_20210701.zip": ("SEW", "West", datetime(2021, 6, 26, 21, tzinfo=timezone.utc)),
    "NPWSJT_20240604_20240606.zip": ("SJT", "South", datetime(2024, 6, 1, 21, tzinfo=timezone.utc)),
}
HEAT = {"HT.Y", "EH.W", "EH.A", "XH.W", "XH.A"}
VTEC = re.compile(r"^/O\.([A-Z]{3})\.(K[A-Z]{3})\.([A-Z]{2}\.[A-Z])\.(\d{4})\."
                  r"(\d{6}T\d{4}Z)-(\d{6}T\d{4}Z)/\s*$", re.MULTILINE)
UGC = re.compile(r"^[A-Z]{2}[CZ]\d{3}(?:>\d{3})?(?:-(?:[A-Z]{2}[CZ])?\d{3}(?:>\d{3})?)*-(?:\d{6}-)?$")


def zones(segment: str) -> list[str]:
    lines = segment.splitlines()
    start = next((i for i, line in enumerate(lines) if UGC.fullmatch(line.strip())), None)
    if start is None:
        raise ValueError("A heat VTEC segment lacks a zone header.")
    header = ""
    for line in lines[start:]:
        header += line.strip()
        if re.search(r"-\d{6}-$", header):
            break
    else:
        raise ValueError("A heat VTEC segment lacks a UGC purge time.")
    prefix = ""
    result = []
    for item in header.rstrip("-").split("-")[:-1]:
        match = re.fullmatch(r"([A-Z]{2}[CZ])?(\d{3})(?:>(\d{3}))?", item)
        if match is None:
            raise ValueError(f"Malformed UGC token: {item}")
        prefix = match[1] or prefix
        first, last = int(match[2]), int(match[3] or match[2])
        if not prefix or last < first:
            raise ValueError(f"Invalid UGC prefix or range: {item}")
        result.extend(f"{prefix}{number:03d}" for number in range(first, last + 1))
    if not result or len(result) != len(set(result)):
        raise ValueError("Expected a nonempty distinct zone list.")
    return result


def audit(path: Path, office: str, region: str, decision: datetime) -> list[dict]:
    records = []
    archive_hash = sha256(path)
    with ZipFile(path) as zipped:
        for member in sorted(zipped.namelist()):
            expected = re.fullmatch(rf"NPW{office}_(\d{{12}})\.txt", member)
            if expected is None:
                raise ValueError(f"Unexpected IEM archive member: {member}")
            sent = datetime.strptime(expected[1], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
            raw = zipped.read(member)
            text = raw.decode("ascii").replace("\r", "")
            header = re.search(rf"^(WW[A-Z0-9]{{4}}) K{office} {sent:%d%H%M}(?: |$)", text, re.MULTILINE)
            if header is None or not re.search(rf"^NPW{office}\s*$", text, re.MULTILINE):
                raise ValueError(f"The WMO and product headers do not match the archive member: {member}")
            digest = hashlib.sha256(raw).hexdigest()
            for segment_number, segment in enumerate(text.split("$$"), start=1):
                actions = [match for match in VTEC.findall(segment) if match[2] in HEAT]
                if not actions:
                    continue
                ugcs = zones(segment)
                for action, issuer, code, event, start, end in actions:
                    if issuer != f"K{office}":
                        raise ValueError(f"VTEC office mismatch: {member}")
                    records.append({"region": region, "product_member": member, "wmo_header": header[1],
                                    "issue_utc": sent, "decision_utc": decision, "available_at_decision": sent <= decision,
                                    "segment": segment_number, "code": code, "event": event, "action": action,
                                    "vtec_start_raw": start, "vtec_end_raw": end, "ugc_count": len(ugcs),
                                    "ugc_codes": ",".join(ugcs), "product_sha256": digest,
                                    "archive_sha256": archive_hash})
    if not records:
        raise ValueError(f"No heat actions found in {path}.")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT / "nws_sample_actions.tsv")
    args = parser.parse_args()
    records = [row for file, settings in SAMPLES.items() for row in audit(args.input / file, *settings)]
    pd.DataFrame(records).to_csv(args.output, sep="\t", index=False)
    print(f"Verified {len(records)} heat VTEC actions in {len({r['product_sha256'] for r in records})} original products.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
