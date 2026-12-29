"""Audit the official ROCO conflict sample without treating it as complete negatives."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/ROCO.zip"
OUTPUT = ROOT / "data/evaluation/roco_source_audit.json"
ROW = re.compile(r"^(\d{4}-\d\d-\d\d_\d\d:\d\d:\d\d),(\d+),(\d+),\((\d*),\s*(\d*)\),(\d+)$")


def main():
    with ZipFile(SOURCE) as archive:
        if archive.testzip() is not None:
            raise ValueError("ROCO ZIP dosyası bozuk.")
        lines = archive.read("ROCO/conflict_label.csv").decode("utf-8-sig").splitlines()
        if lines[0] != "event_time,severity,reason,conflict trajectory pair,effect":
            raise ValueError("ROCO etiket şeması beklenenden farklı.")
        records = []
        for line in lines[1:]:
            match = ROW.fullmatch(line.strip())
            if match is None:
                raise ValueError(f"ROCO etiket satırı çözümlenemedi: {line[:80]}")
            timestamp, severity, reason, first, second, effect = match.groups()
            records.append((timestamp, int(severity), int(reason), first, second, int(effect)))
        folders = {name.split("/")[2] for name in archive.namelist()
                   if name.startswith("ROCO/conflict_trajectories/") and name.endswith(".json")}
        missing_folders = sorted({record[0] for record in records
                                  if record[0].replace(":", "-") not in folders})
        sample = next(name for name in archive.namelist() if name.endswith(".json")
                      and name.startswith("ROCO/conflict_trajectories/"))
        sample_payload = json.loads(archive.read(sample))
        sample_rows = sample_payload.get("fusion") if isinstance(sample_payload, dict) else None
        if not isinstance(sample_rows, list) or not all(
            isinstance(row, dict) and {"id", "uuid", "lat", "lon", "speed"} <= row.keys()
            for row in sample_rows
        ):
            raise ValueError("ROCO yörünge şeması beklenenden farklı.")
        files = len([name for name in archive.namelist() if name.endswith(".json")])
    result = {
        "status": "audited",
        "source": "https://github.com/michigan-traffic-lab/ROCO",
        "archive_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "labelled_conflict_events": len(records),
        "trajectory_folders": len(folders),
        "trajectory_json_frames": files,
        "severity_counts": dict(sorted(Counter(record[1] for record in records).items())),
        "reason_counts": dict(sorted(Counter(record[2] for record in records).items())),
        "missing_pair_ids": sum(not record[3] or not record[4] for record in records),
        "label_times_without_matching_folder": missing_folders,
        "limitations": [
            "Sample contains selected conflict events, not exhaustively reviewed normal intervals.",
            "No video frames or bounding boxes in the ZIP; trajectories use latitude/longitude.",
            "CSV has no time-offset column despite README describing one.",
            "Frame JSON stores trajectories under the fusion key, not as a bare list.",
            "Cannot calculate app precision/recall/F1 or mAP/IDF1/HOTA from this audit.",
        ],
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "status", "labelled_conflict_events", "trajectory_folders", "trajectory_json_frames",
        "severity_counts", "missing_pair_ids", "label_times_without_matching_folder"
    )}, ensure_ascii=False))


if __name__ == "__main__":
    main()
