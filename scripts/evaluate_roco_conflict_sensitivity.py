"""Positive-only ROCO conflict sensitivity of the app's approach rule.

ROCO supplies roadside trajectories, not video boxes or complete normal labels.
The metric-plane adapter uses published lat/lon and an explicitly assumed
1.8 m vehicle width. This is a rule diagnostic, not app end-to-end P/R/F1.
"""

from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
from zipfile import ZipFile

from evaluate_roundabout_tau_risk import load_app_helpers


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/ROCO.zip"
OUTPUT = ROOT / "data/evaluation/roco_conflict_sensitivity.json"
LABEL = re.compile(r"^(\d{4}-\d\d-\d\d_\d\d:\d\d:\d\d),(\d+),(\d+),\((\d*),\s*(\d*)\),(\d+)$")
ZONE = {"polygon": [[-10000, -10000], [10000, -10000], [10000, 10000], [-10000, 10000]],
        "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
FPS = 2.5
ASSUMED_WIDTH_M = 1.8
WINDOWS_SECONDS = (2, 5)  # Declared audit windows; source has an event time, not a start/end.


def timestamp_of_frame(path):
    return datetime.strptime(Path(path).stem, "%Y-%m-%d %H-%M-%S-%f")


def metric_frames(archive, paths):
    raw = [json.loads(archive.read(path))["fusion"] for path in paths]
    anchor = next(row for frame in raw for row in frame if "lat" in row and "lon" in row)
    lat0, lon0 = float(anchor["lat"]), float(anchor["lon"])
    east_per_degree = 111320 * math.cos(math.radians(lat0))
    frames = []
    duplicates = 0
    for items in raw:
        unique = {}
        for row in items:
            identity = str(row["id"])
            if identity in unique:
                duplicates += 1
            if identity not in unique or row.get("confidence", 0) > unique[identity].get("confidence", 0):
                unique[identity] = row
        frame = []
        for identity, row in unique.items():
            x = (float(row["lon"]) - lon0) * east_per_degree
            y = -(float(row["lat"]) - lat0) * 111320
            if not math.isfinite(x) or not math.isfinite(y):
                continue
            frame.append({"track_id": identity,
                          "class_name": "car" if float(row.get("category", 0)) == 0 else "truck",
                          "bbox": [x - ASSUMED_WIDTH_M / 2, y - 4,
                                   x + ASSUMED_WIDTH_M / 2, y]})
        frames.append(frame)
    return frames, duplicates


def main():
    helpers = load_app_helpers()
    from risk_events import extract_risk_events
    with ZipFile(SOURCE) as archive:
        if archive.testzip() is not None:
            raise ValueError("ROCO ZIP bozuk.")
        lines = archive.read("ROCO/conflict_label.csv").decode("utf-8-sig").splitlines()
        if lines[0] != "event_time,severity,reason,conflict trajectory pair,effect":
            raise ValueError("ROCO etiket şeması değişmiş.")
        paths_by_event = {}
        for path in archive.namelist():
            if path.startswith("ROCO/conflict_trajectories/") and path.endswith(".json"):
                paths_by_event.setdefault(path.split("/")[2], []).append(path)
        cases = []
        cadence = []
        duplicate_ids = 0
        for line in lines[1:]:
            match = LABEL.fullmatch(line.strip())
            if match is None:
                raise ValueError("ROCO etiketi çözümlenemedi.")
            event_time, severity, reason, first, second, effect = match.groups()
            paths = sorted(paths_by_event[event_time.replace(":", "-")])
            times = [timestamp_of_frame(path) for path in paths]
            cadence.extend((b - a).total_seconds() for a, b in zip(times, times[1:]))
            frames, duplicated = metric_frames(archive, paths)
            duplicate_ids += duplicated
            _, pair_series = helpers["estimate_approach_risks"](
                frames, FPS, score_threshold=30, limit=20,
                road_plane_calibration=ZONE, include_diagnostics=True, frame_height=1080)
            _, diagnostic_series = helpers["estimate_approach_risks"](
                frames, FPS, score_threshold=0, limit=20,
                road_plane_calibration=ZONE, include_diagnostics=True, frame_height=1080)
            events = extract_risk_events(pair_series, FPS)
            pair = sorted((first, second)) if first and second else None
            event_second = (datetime.strptime(event_time, "%Y-%m-%d_%H:%M:%S") - times[0]).total_seconds()
            visible = sum(pair is not None and all(any(str(item["track_id"]) == identity for item in frame)
                                                        for identity in pair)
                          for frame_time, frame in zip(times, frames)
                          if abs((frame_time - times[0]).total_seconds() - event_second) <= 5)
            matches = [row for row in events if pair is not None and row["track_ids"] == pair]
            threshold_frames = sorted(row["frame_index"] for series in pair_series
                                      if pair is not None and series["track_ids"] == pair
                                      for row in series["observations"]
                                      if abs(row["time_seconds"] - event_second) <= 5)
            largest_persistent_window = max(
                (sum(start <= value <= start + 2 for value in threshold_frames)
                 for start in threshold_frames), default=0)
            raw_scores = [row["score"] for series in diagnostic_series
                          if pair is not None and series["track_ids"] == pair
                          for row in series["observations"]
                          if abs(row["time_seconds"] - event_second) <= 5]
            distances = []
            if pair is not None:
                for frame_time, frame in zip(times, frames):
                    if abs((frame_time - times[0]).total_seconds() - event_second) > 5:
                        continue
                    positions = {str(item["track_id"]):
                                 ((item["bbox"][0] + item["bbox"][2]) / 2, item["bbox"][3])
                                 for item in frame if str(item["track_id"]) in pair}
                    if len(positions) == 2:
                        distances.append(math.dist(positions[pair[0]], positions[pair[1]]))
            hits = {str(window): {str(threshold): any(
                abs(row["peak_seconds"] - event_second) <= window and row["peak_score"] >= threshold
                for row in matches) for threshold in (30, 60)}
                    for window in WINDOWS_SECONDS}
            cases.append({"event_time": event_time, "severity": int(severity),
                          "reason": int(reason), "effect": int(effect),
                          "pair_ids": pair, "pair_visible_frames_near_event": visible,
                          "min_observed_pair_distance_m_near_event": round(min(distances), 2) if distances else None,
                          "raw_geometric_candidate_frames_near_event": len(raw_scores),
                          "max_raw_approach_score_near_event": max(raw_scores, default=None),
                          "score30_candidate_frames_near_event": len(threshold_frames),
                          "max_score30_frames_in_persistence_window": largest_persistent_window,
                          "pair_candidate_episodes": len(matches), "hit": hits})

    known = [case for case in cases if case["pair_ids"] is not None]
    visible = [case for case in known if case["pair_visible_frames_near_event"] >= 3]
    counts = {str(window): {str(threshold): sum(case["hit"][str(window)][str(threshold)] for case in visible)
                            for threshold in (30, 60)} for window in WINDOWS_SECONDS}
    report = {
        "scope": "Positive-only sensitivity of app approach rule on provider trajectories; not video app accuracy",
        "source": "https://github.com/michigan-traffic-lab/ROCO",
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "app_sha256": hashlib.sha256((ROOT / "app.py").read_bytes()).hexdigest(),
        "risk_events_sha256": hashlib.sha256((ROOT / "risk_events.py").read_bytes()).hexdigest(),
        "nominal_fps": FPS, "median_source_interval_seconds": median(cadence),
        "coordinate_adapter": "lat/lon local metres; identity metric transform; assumed 1.8 m width and 4 m box height",
        "selected_conflicts": len(cases), "pair_ids_known": len(known),
        "pair_visible_at_least_three_frames_near_event": len(visible),
        "duplicate_source_ids_in_frame": duplicate_ids,
        "candidate_hits_among_visible": counts,
        "visible_pairs_with_any_geometric_candidate": sum(
            case["raw_geometric_candidate_frames_near_event"] > 0 for case in visible),
        "visible_pairs_with_raw_score_at_least_30": sum(
            (case["max_raw_approach_score_near_event"] or -1) >= 30 for case in visible),
        "visible_pairs_with_three_score30_frames_in_persistence_window": sum(
            case["max_score30_frames_in_persistence_window"] >= 3 for case in visible),
        "limitations": [
            "Source has selected conflicts but no exhaustively reviewed normal intervals; no precision/F1.",
            "Event time is a point, not a published start/end; ±2 and ±5 seconds are audit windows.",
            "Positions are source tracker trajectories, not our detector/tracker or video boxes.",
            "Vehicle dimensions are assumed solely to exercise the calibrated rule; results depend on that width.",
            "2.5 FPS is approximated as a regular frame grid; source timestamp jitter is not used in velocity.",
        ],
        "cases": cases,
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "selected_conflicts", "pair_ids_known", "pair_visible_at_least_three_frames_near_event",
        "median_source_interval_seconds", "candidate_hits_among_visible")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
