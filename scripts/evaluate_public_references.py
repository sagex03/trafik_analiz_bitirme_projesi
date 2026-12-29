"""Evaluate newly acquired independent CADP labels and UTFPR road measurements.

CADP timing is unknown: identity metrics use frames only; risk runs are explicitly
FPS sensitivity diagnostics, not calibrated collision/near-miss accuracy.
UTFPR uses the 30.15 Hz acquisition rate published in the primary paper, not the
raw H.264 demuxer's fabricated 25 Hz. No hyperparameter search or model fitting.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shlex
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from evaluate_roundabout_tau_risk import load_app_helpers
from evaluate_tracking_sample import evaluate_tracking

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/evaluation/public_references"
CLASS_MAP = {"Car": "car", "Bus": "bus", "Person": "person"}
# Digitized from the author's 1920x1080 example-lanes.png (outer polygons),
# clockwise TL,TR,BR,BL. Dimensions: primary paper section VI, 2.0m x 4.8m.
LOOPS = [
    [[269, 48], [523, 39], [495, 268], [177, 291]],
    [[648, 42], [893, 37], [957, 249], [648, 264]],
    [[1017, 33], [1269, 40], [1415, 251], [1113, 249]],
]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(name, paths, helpers):
    path = OUT / f"{name}_capture.json"
    if path.exists():
        saved = json.loads(path.read_text())
        # Captures contain their original full app/weight hashes and final boxes.
        # Reading a frozen benchmark after an unrelated UI edit is not inference.
        print(f"{name}: reusing frozen capture {saved['app_sha256'][:12]}", flush=True)
        return saved
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU inference fallback")
    model = YOLO(str(ROOT / "yolo26s.pt"))
    classes = [k for k, v in model.names.items() if v in helpers["DISPLAY_NAMES"]]
    started, raw, prepared = time.perf_counter(), [], []
    for index, frame in enumerate(paths):
        result = model.track(
            frame, persist=True, device=0, imgsz=640, classes=classes,
            conf=0.01, iou=0.5, agnostic_nms=True, verbose=False,
            tracker=str(ROOT / "tracker_config/bytetrack_traffic.yaml"),
        )[0]
        ids = result.boxes.id
        raw.append([{"track_id": int(ids[j].item()) if ids is not None else None,
                     "class_name": model.names[int(box.cls.item())],
                     "confidence": float(box.conf.item()), "bbox": box.xyxy[0].tolist()}
                    for j, box in enumerate(result.boxes)])
        prepared.append(helpers["prepare_display_detections"](result, model))
        if (index + 1) % 100 == 0:
            print(f"{name}: {index + 1} frames", flush=True)
    final, votes = helpers["postprocess_video_detections"](deepcopy(prepared))
    for items in final:
        helpers["stabilize_track_classes"](items, votes)
    saved = {"app_sha256": sha(ROOT / "app.py"), "weights_sha256": sha(ROOT / "yolo26s.pt"),
             "device": torch.cuda.get_device_name(0), "frame_count": len(raw),
             "seconds": time.perf_counter() - started, "raw": raw, "app": final,
             "inference_settings": {"imgsz": 640, "conf": 0.01, "iou": 0.5}}
    save(path, saved)
    return saved


def intersection_fraction(box, region):
    area = max(0, box[2]-box[0]) * max(0, box[3]-box[1])
    intersection = max(0, min(box[2], region[2])-max(box[0], region[0])) * max(0, min(box[3], region[3])-max(box[1], region[1]))
    return intersection / area if area else 0


def cadp(helpers):
    directory = ROOT / "data/raw/cadp/001407"
    truth_frames, ignores, collisions = defaultdict(list), defaultdict(list), defaultdict(list)
    for line in (directory / "1407.txt").read_text().splitlines():
        row = shlex.split(line)
        track_id, frame = row[0], int(row[5])
        box = list(map(int, row[1:5]))
        if row[6] == "1":  # official VATIC lost/outside flag
            continue
        if row[9] == "FarRegion":
            ignores[frame].append(box)
        elif row[9] in CLASS_MAP:
            truth_frames[frame].append({"track_id": track_id,
                "class_name": CLASS_MAP[row[9]], "bbox_xyxy": box,
                "occluded": row[7] == "1", "vatic_interpolated": row[8] == "1"})
            if "Colliding" in row[10:]:
                collisions[track_id].append(frame)
    truth = {"frame_width": 1280, "frame_height": 720,
             "evaluated_classes": ["car", "bus", "person"],
             "frames": [{"frame_index": i, "objects": truth_frames[i]} for i in range(221)]}
    save(OUT / "cadp_ground_truth.json", truth)
    captured = capture("cadp", (str(directory / f"{i}.jpg") for i in range(221)), helpers)
    metrics = {}
    for stage in ("raw", "app"):
        predictions = {"frame_width": 1280, "frame_height": 720, "frames": []}
        for i, items in enumerate(captured[stage]):
            predictions["frames"].append({"frame_index": i, "objects": [
                {"track_id": str(x["track_id"]) if x["track_id"] is not None else None,
                 "class_name": x["class_name"], "bbox_xyxy": x["bbox"]}
                for x in items if not any(intersection_fraction(x["bbox"], b) >= 0.5 for b in ignores[i])]})
        metrics[stage] = evaluate_tracking(truth, predictions)
        save(OUT / f"cadp_{stage}_metrics.json", metrics[stage])
    # The two human colliding tracks share one exact source-frame interval.
    collision = {"source_track_ids": sorted(collisions),
                 "start_frame": min(min(x) for x in collisions.values()),
                 "end_frame_inclusive": max(max(x) for x in collisions.values()),
                 "event_type": "physical_collision", "fps": None}
    save(OUT / "cadp_collision_reference.json", collision)
    oracle = [[{"track_id": int(x["track_id"]), "class_name": x["class_name"],
                "bbox": x["bbox_xyxy"]} for x in truth_frames[i]] for i in range(221)]
    from risk_events import extract_risk_events
    sensitivity = []
    for fps in (20, 25, 30):
        _, series = helpers["estimate_approach_risks"](oracle, fps, score_threshold=30, include_diagnostics=True)
        events = extract_risk_events(series, fps)
        sensitivity.append({"assumed_fps": fps, "not_verified_source_fps": True,
            "events": events, "collision_pair_candidates": [e for e in events
            if set(e["track_ids"]) == set(collision["source_track_ids"])]})
    from evaluate_tracking_sample import box_iou, maximum_weight_assignment
    counts = defaultdict(int)
    for i, items in enumerate(captured["app"]):
        for gt in truth_frames[i]:
            for item in items:
                if item["track_id"] is not None and item["class_name"] == gt["class_name"] and box_iou(gt["bbox_xyxy"], item["bbox"]) >= 0.5:
                    counts[(gt["track_id"], str(item["track_id"]))] += 1
    gt_ids = sorted({k[0] for k in counts})
    pred_ids = sorted({k[1] for k in counts})
    weights = [[counts[(g, p)] for p in pred_ids] for g in gt_ids]
    mapping = {gt_ids[i]: pred_ids[j] for i, j in maximum_weight_assignment(weights)
               if weights[i][j] >= 10}
    actual_diagnostic = []
    if all(k in mapping for k in collision["source_track_ids"]):
        pair = {mapping[k] for k in collision["source_track_ids"]}
        for fps in (20, 25, 30):
            _, series = helpers["estimate_approach_risks"](captured["app"], fps, score_threshold=30, include_diagnostics=True)
            events = extract_risk_events(series, fps)
            matching = [e for e in events if set(e["track_ids"]) == pair]
            actual_diagnostic.append({"assumed_fps": fps, "mapped_pair": sorted(pair),
                "collision_pair_candidates": matching,
                "pair_reached_score_60": any(e["peak_score"] >= 60 for e in matching),
                "not_risk_precision_recall_f1": True})
    summary = {"frames": 221, "source_tracks": len({x["track_id"] for xs in truth_frames.values() for x in xs}),
        "annotated_boxes": sum(map(len, truth_frames.values())), "classes": truth["evaluated_classes"],
        "device": captured["device"], "collision_reference": collision,
        "scores": {k: {"IDF1": v["overall"]["IDF1"], "HOTA": v["hota"]["per_class"]["overall"]["HOTA"]}
                   for k, v in metrics.items()},
        "risk_fps_sensitivity": sensitivity,
        "capture_app_sha256": captured["app_sha256"],
        "capture_weights_sha256": captured["weights_sha256"],
        "risk_diagnostic_app_sha256": sha(ROOT / "app.py"),
        "collision_source_to_prediction_ids": mapping,
        "actual_collision_warning_diagnostic": actual_diagnostic,
        "limitations": ["Single camera/sequence; includes officially annotated occlusion and interpolation.",
            "FarRegion predictions with >=50% area inside are ignored; lost boxes are excluded.",
            "Human collision labels are not exhaustive near-miss, sudden-stop or wrong-way references.",
            "Original FPS is unverified; no real-time risk P/R/F1 or timing claim is made."]}
    save(OUT / "cadp_summary.json", summary)
    print("CADP", summary["scores"], flush=True)


def utfpr(helpers):
    directory = ROOT / "data/raw/utfpr"
    video = directory / "Set01_video01_first360.mp4"
    def frames():
        cap = cv2.VideoCapture(str(video))
        try:
            for i in range(360):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Incomplete UTFPR video at frame {i}")
                yield frame
        finally:
            cap.release()
    captured = capture("utfpr", frames(), helpers)
    if captured["frame_count"] != 360:
        raise ValueError("Unexpected UTFPR frame count")
    calibrations = [helpers["make_road_plane_calibration"](p, 2.0, 4.8) for p in LOOPS]
    calibration = {"dataset": "UTFPR vehicle-speed Set01_video01", "frame_width": 1920, "frame_height": 1080,
        "source_video_sha256": sha(video), "source_image_sha256": sha(directory / "example-lanes.png"),
        "fps": 30.15, "fps_source": "Primary paper section VII-A; raw H264 timebase is not used",
        "dimensions_source": "Primary paper section VI: inductive-loop markings form 4.8m x 2.0m rectangles",
        "paper_url": "https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/vehicle-speed/Paper_ITS_final.pdf",
        "pixel_points_source": "Manually digitized outer colored polygons in official example-lanes.png; approximately 1-3 px precision",
        "calibrations": calibrations, "source_dimensions_are_measured": True,
        "user_camera_calibration_verified": False,
        "cross_lane_distances_verified": False,
        "note": "Each lane has its own origin. Do not combine these matrices into cross-lane pair distances."}
    save(OUT / "utfpr_calibration.json", calibration)
    by_track = defaultdict(list)
    for i, items in enumerate(captured["app"]):
        for x in items:
            if x["track_id"] is not None and x["class_name"] != "person":
                by_track[x["track_id"]].append((i, x["bbox"]))
    records = []
    for vehicle in ET.parse(directory / "Set01_video01.xml").findall("./gtruth/vehicle"):
        radar, region = vehicle.find("radar"), vehicle.find("region")
        if radar is None or vehicle.get("plate") != "True":
            continue
        iframe = int(vehicle.get("iframe"))
        start, end = int(radar.get("frame_start")), int(radar.get("frame_end"))
        if start < 0 or end >= 360 or not 0 <= iframe < 360:
            continue
        x, y, w, h = (float(region.get(k)) for k in ("x", "y", "w", "h"))
        plate_box = [x, y, x+w, y+h]
        options = [item for item in captured["app"][iframe]
                   if item["track_id"] is not None and item["class_name"] != "person"
                   and intersection_fraction(plate_box, item["bbox"]) >= 0.8
                   and (vehicle.get("moto") != "True" or item["class_name"] == "motorcycle")]
        row = {"source_frame": iframe, "lane": int(vehicle.get("lane")),
               "start_frame": start, "end_frame": end, "reference_speed_kmh": float(radar.get("speed")),
               "match_method": "Unique app vehicle enclosing >=80% of independent annotated plate at iframe"}
        if len(options) != 1:
            row.update({"status": "unmatched" if not options else "ambiguous", "candidate_count": len(options)})
            records.append(row)
            continue
        track_id = options[0]["track_id"]
        observations = [(f, b) for f, b in by_track[track_id] if start <= f <= end]
        if len(observations) < 15 or observations[-1][0] - observations[0][0] < 12:
            row.update({"status": "insufficient_observations", "track_id": track_id})
            records.append(row)
            continue
        feet = np.array([[[(b[0]+b[2])/2, b[3]]] for f, b in observations], dtype=np.float64)
        matrix = np.asarray(calibrations[row["lane"]-1]["matrix"])
        projected = cv2.perspectiveTransform(feet, matrix)[:, 0, :]
        times = np.array([f / 30.15 for f, b in observations])
        velocity = np.linalg.lstsq(np.column_stack([times-times.mean(), np.ones(len(times))]), projected, rcond=None)[0][0]
        speed = float(np.linalg.norm(velocity)*3.6)
        row.update({"status": "measured", "track_id": track_id, "observation_count": len(times),
                    "estimated_speed_kmh": speed, "error_kmh": speed-row["reference_speed_kmh"]})
        records.append(row)
    measured = [r for r in records if r["status"] == "measured"]
    errors = np.array([r["error_kmh"] for r in measured])
    summary = {"source": "UTFPR independent inductive-loop speed ground truth", "frames": 360,
        "device": captured["device"], "eligible_reference_vehicles": len(records),
        "matched_measured_vehicles": len(measured), "records": records,
        "speed_method": "Application vehicle bottom-center projected using published measured loop geometry; linear fit over original GT window",
        "MAE_kmh": float(np.abs(errors).mean()) if len(errors) else None,
        "bias_kmh": float(errors.mean()) if len(errors) else None,
        "within_minus3_plus2_kmh": int(np.sum((errors >= -3) & (errors <= 2))),
        "not_a_certified_speed_meter": True,
        "limitations": ["Small first-360-frame pilot; no tuning on sensor values.",
            "Pixel corners digitized from author's diagram; no original rectangle-point file supplied.",
            "BBox bottom-center can drift; planar assumption, extrapolation and occlusion introduce errors.",
            "Each lane independent; does not calibrate user videos or cross-lane distances."]}
    save(OUT / "utfpr_speed_check.json", summary)
    print("UTFPR", {k: summary[k] for k in ("eligible_reference_vehicles", "matched_measured_vehicles", "MAE_kmh", "bias_kmh")}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cadp", "utfpr", "both"], default="both")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    helpers = load_app_helpers()
    if args.dataset in ("cadp", "both"):
        cadp(helpers)
    if args.dataset in ("utfpr", "both"):
        utfpr(helpers)


if __name__ == "__main__":
    main()
