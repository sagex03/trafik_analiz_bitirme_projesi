"""Acquire a fixed, small OTA event pilot without downloading multi-GB JSONs.

Reads public JSON arrays by validated HTTP byte ranges and binary-searches their
ordered timestamp records. Cached blocks and extracted source records are kept.
All class 19/22/23/30 events in two scenes are selected BEFORE running a model.
The source's YOLOv8 tracks are inputs, not independent detection/identity GT.
"""
import bisect
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/ota_risk"
OUT = ROOT / "data/evaluation/ota_risk"
REPOSITORY = "starwit/overhead-traffic-anomalies"
SCENES = {"RangelineS116thSt": 3343555585, "RangelineSMedicalDr": 1555276449}
TARGETS = {19, 22, 23, 30}
BLOCK = 262144
RECORD_START = re.compile(rb'\n  \{\s*\n    "timestamp":\s*(\d+)')


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def retrieve(url, limit=2_000_000):
    with urllib.request.urlopen(url, timeout=40) as response:
        data = response.read(limit+1)
    if len(data) > limit:
        raise ValueError("Unexpectedly large metadata")
    return data


class RemoteArray:
    def __init__(self, url, size, directory):
        self.url, self.size, self.directory = url, size, directory
        directory.mkdir(parents=True, exist_ok=True)
        self.network_bytes = 0
        self.cache = {}

    def block(self, number):
        if number in self.cache:
            return self.cache[number]
        start, end = number*BLOCK, min(self.size-1, (number+1)*BLOCK-1)
        path = self.directory / f"{start}-{end}.bin"
        if path.exists():
            data = path.read_bytes()
        else:
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=40) as response:
                expected = f"bytes {start}-{end}/{self.size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Invalid byte range response: {response.headers.get('Content-Range')} != {expected}")
                data = response.read(end-start+2)
            if len(data) != end-start+1:
                raise ValueError("Incomplete/oversized range")
            path.write_bytes(data)
            self.network_bytes += len(data)
        self.cache[number] = data
        return data

    def records(self, number):
        # Include the next block to complete the last record; never truncate JSON.
        start = number*BLOCK
        data = self.block(number)
        if start+BLOCK < self.size:
            data += self.block(number+1)
        records = []
        for match in RECORD_START.finditer(data):
            if match.start() >= BLOCK:
                break
            try:
                row, _ = json.JSONDecoder().raw_decode(data[match.start():].decode().lstrip())
            except (ValueError, UnicodeError):
                continue
            records.append((start+match.start(), row))
        if records and any(a[1]["timestamp"] >= b[1]["timestamp"] for a, b in zip(records, records[1:])):
            raise ValueError("Source timestamps are not strictly ordered")
        return records

    def find_block(self, timestamp):
        lo, hi = 0, (self.size-1)//BLOCK
        while lo <= hi:
            mid = (lo+hi)//2
            records = self.records(mid)
            if not records:
                raise ValueError(f"No complete records near byte {mid*BLOCK}")
            first, last = records[0][1]["timestamp"], records[-1][1]["timestamp"]
            if timestamp < first:
                hi = mid-1
            elif timestamp > last:
                lo = mid+1
            else:
                return mid
        return max(0, hi)  # target may fall between the last and next first record

    def window(self, start, end):
        number = self.find_block(start)
        rows = {}
        while number*BLOCK < self.size:
            records = self.records(number)
            for _, row in records:
                if start <= row["timestamp"] <= end:
                    rows[row["timestamp"]] = row
            if records and records[-1][1]["timestamp"] > end:
                break
            number += 1
        return [rows[k] for k in sorted(rows)]

    def next_observed_timestamp(self, timestamp):
        number = self.find_block(timestamp)
        while number*BLOCK < self.size:
            for _, row in self.records(number):
                if row["timestamp"] >= timestamp:
                    return row["timestamp"]
            number += 1
        raise ValueError("No observations after the requested context")


def prepare_scene(scene, size, base):
    directory = RAW / scene
    labels_path = directory / "anomaly-labels.csv"
    directory.mkdir(parents=True, exist_ok=True)
    labels_url = base + scene + "/testdata/anomaly-labels.csv"
    if not labels_path.exists():
        labels_path.write_bytes(retrieve(labels_url))
    labels = [{"object_id": r["object_id"], "start_timestamp": int(r["start_timestamp"]),
               "end_timestamp": int(r["end_timestamp"]), "label": int(r["label"])}
              for r in csv.DictReader(labels_path.read_text().splitlines())]
    selected = sorted((r for r in labels if r["label"] in TARGETS), key=lambda r: r["start_timestamp"])
    # Fixed positive contexts, plus six unlabeled contexts spaced over the label timeline.
    windows = []
    for label in selected:
        windows.append({"start": label["start_timestamp"]-30000,
                        "end": label["end_timestamp"]+30000, "selection": "all target-label events"})
    first, last = min(r["start_timestamp"] for r in labels), max(r["end_timestamp"] for r in labels)
    for part in range(1, 7):
        start = first + (last-first)*part//7
        for shift in range(100):
            candidate = start + shift*120000
            if candidate+60000 > last:
                break
            if not any(r["start_timestamp"] <= candidate+90000 and r["end_timestamp"] >= candidate-30000 for r in labels):
                windows.append({"start": candidate, "end": candidate+60000,
                                "selection": "fixed evenly spaced context without any source anomaly label"})
                break
        else:
            raise ValueError("Cannot find the fixed negative context")
    source = RemoteArray(base + scene + "/testdata/object_detections.json", size, directory / "range_cache")
    manifests = []
    for index, window in enumerate(windows):
        path = directory / f"window_{index:02d}.json"
        if path.exists():
            rows = json.loads(path.read_text())
        else:
            rows = source.window(window["start"], window["end"])
            save(path, rows)
        if not rows and window["selection"].startswith("fixed evenly"):
            # The two recording days are separated by real wall-clock gaps.
            # Move forward to observed source time, without consulting predictions.
            requested_start = window["start"]
            seek_timestamp = requested_start
            for attempt in range(100):
                observed = source.next_observed_timestamp(seek_timestamp)
                seek_timestamp = observed + 120000
                end = observed+60000
                if any(r["start_timestamp"] <= end+30000 and r["end_timestamp"] >= observed-30000 for r in labels):
                    continue
                if any(w["start"] < end and w["end"] > observed for w in manifests):
                    continue
                rows = source.window(observed, end)
                if rows:
                    window = {**window, "requested_start":requested_start, "start":observed, "end":end,
                              "recording_gap_handling":"Moved to next observed, unlabeled, nonoverlapping source minute"}
                    save(path, rows)
                    break
        if not rows:
            raise ValueError(f"No source data in selected window: {scene} {window}")
        # A resumed file may already have resolved a wall-clock gap.
        if rows[0]["timestamp"] > window["end"]:
            window = {**window, "requested_start":window["start"], "start":rows[0]["timestamp"],
                      "end":rows[-1]["timestamp"]+100, "recording_gap_handling":"Resumed resolved source minute"}
        timestamps = [r["timestamp"] for r in rows]
        if any(a >= b for a, b in zip(timestamps, timestamps[1:])):
            raise ValueError("Timestamp order/uniqueness violation")
        matched_labels = [r for r in labels if r["start_timestamp"] <= window["end"] and r["end_timestamp"] >= window["start"]]
        manifests.append({**window, "file": str(path.relative_to(ROOT)), "frame_count": len(rows),
                          "first_timestamp": timestamps[0], "last_timestamp": timestamps[-1],
                          "source_labels": matched_labels,
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        print(f"{scene}: {index+1}/{len(windows)} windows, {source.network_bytes/1e6:.1f} MB fetched", flush=True)
    manifest = {"scene": scene, "source_json_bytes": size, "windows": manifests,
                "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
                "network_bytes_this_run": source.network_bytes,
                "source_target_events": len(selected), "source_labels": labels,
                "note": "Source YOLOv8 boxes/identities are model inputs; human anomaly labels are independent event truth."}
    save(OUT / f"{scene}_manifest.json", manifest)
    return manifest


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = OUT / "source.json"
    if metadata.exists():
        info = json.loads(metadata.read_text())
    else:
        api = json.loads(retrieve("https://huggingface.co/api/datasets/" + REPOSITORY))
        info = {"repository": REPOSITORY, "revision": api["sha"],
                "license": "CC-BY-NC-SA-4.0", "attribution": "H. Lichtenberg / Starwit Technologies GmbH, Overhead Traffic Anomalies, 2025",
                "label_definitions": {"18": "strongly cutting off another traffic agent", "19": "almost collision", "22": "short wrong-way driving", "23": "wrong-way driving", "30": "strong sudden braking"},
                "annotation_scope":"Manual review of a model-ranked candidate pool; not exhaustive full-video review",
                "fully_reviewed_reference":False,"thesis_url":"https://zenodo.org/records/17169738",
                "precision_interpretation":"Approximate under the publisher's unlabeled-normal assumption; unmatched alerts may be unannotated true events",
                "scope": "Actor-level risk-rule diagnostic on provided trajectories; not end-to-end detector/tracker accuracy or complete-stop ground truth"}
        save(metadata, info)
    base = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{info['revision']}/"
    for name in ("README.md", "event_labels.txt", "relevance_mapping.json"):
        path = RAW / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(retrieve(base+name))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(prepare_scene, scene, size, base) for scene, size in SCENES.items()]
        for future in futures:
            manifest = future.result()
            print("Completed", manifest["scene"], flush=True)


if __name__ == "__main__":
    main()
