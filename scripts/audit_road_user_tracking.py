"""Compare road-user tracks with fixed, frame-level references on RTX GPU."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import torch
from ultralytics import YOLO

from evaluate_roundabout_tau_risk import load_app_helpers
from evaluate_tracking_sample import box_iou, evaluate_tracking, maximum_weight_assignment
from prepare_mot17_pedestrian_tracking import box_intersection_over_detection


ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.5


def capture(source, frames_source, mode, helpers):
    detailed = mode == "detailed"
    model = YOLO(str(ROOT / "yolo26s.pt"))
    classes = [i for i, name in model.names.items() if name in {"car", "bus", "truck", "person", "motorcycle"}]
    started = time.perf_counter()
    # A directory has a new filename per frame. One model instance serves the whole sequence.
    stream = model.track(source=str(source), stream=True, device=0, imgsz=1280 if detailed else 640,
                         classes=classes, conf=.01, iou=.5, agnostic_nms=True,
                         tracker=str(helpers["TRACKER_CONFIG"]), persist=True, verbose=False)
    frames = [helpers["prepare_display_detections"](result, model) for result in stream]
    if detailed:
        class Reporter:
            def progress(self, value, text):
                pass

        helpers["refine_pedestrians"](frames_source, frames, model, 0,
                                       helpers["LIVE_MOTORCYCLE_TRACKER"], Reporter(), box_iou)
    frames, votes = helpers["postprocess_video_detections"](frames, detail=detailed)
    predictions = []
    for frame in frames:
        helpers["stabilize_track_classes"](frame, votes)
        predictions.append([{"track_id": str(item["track_id"]) if item["track_id"] is not None else None,
                             "class_name": item["class_name"], "bbox_xyxy": item["bbox"],
                             "interpolated": bool(item.get("interpolated"))} for item in frame])
    return predictions, time.perf_counter() - started


def capture_live(images, truth, detailed, helpers, replay_fps, audit_stages):
    from live_motorcycle import LiveMotorcycleContinuity
    from road_detail import LiveSmallPedestrians

    model = YOLO(str(ROOT / "yolo26s.pt"))
    classes = [i for i, name in model.names.items() if name in helpers["DISPLAY_NAMES"]]
    target_width, target_height = (1280, 720) if detailed else (960, 540)
    source_width, source_height = truth["frame_width"], truth["frame_height"]
    scale = min(target_width / source_width, target_height / source_height)
    frame_width, frame_height = round(source_width * scale), round(source_height * scale)
    x = (target_width - frame_width) // 2
    y = (target_height - frame_height) // 2
    coordinate_offsets = (x, y, x, y)
    coordinate_scales = (frame_width / source_width, frame_height / source_height) * 2

    def box_in_source(bbox):
        return [(value - offset) / factor for value, offset, factor in
                zip(bbox, coordinate_offsets, coordinate_scales)]

    def capture_boxes(result, *, tracked_only):
        if tracked_only and result.boxes.id is None:
            return []
        return [
            {"track_id": None, "class_name": model.names[int(label)],
             "bbox_xyxy": box_in_source(bbox), "interpolated": False}
            for label, bbox in zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist())
        ]

    stages = {"detector": [], "bytetrack_boxes_before_rider_merge": []} if audit_stages else {}
    if audit_stages:
        def before_tracking(predictor):
            stages["detector"].append(capture_boxes(predictor.results[0], tracked_only=False))

        # Appended before Ultralytics installs the ByteTrack postprocess callback.
        model.add_callback("on_predict_postprocess_end", before_tracking)

    motorcycle, pedestrian = LiveMotorcycleContinuity(), LiveSmallPedestrians()
    predictions = []
    started = time.perf_counter()
    for index, path in enumerate(images):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Gece/gündüz karesi okunamadı: {path}")
        frame = cv2.resize(image, (frame_width, frame_height), interpolation=cv2.INTER_LINEAR)
        frame = cv2.copyMakeBorder(frame, y, target_height - y - frame_height,
                                   x, target_width - x - frame_width, cv2.BORDER_CONSTANT)
        result = model.track(frame, device=0, imgsz=960 if detailed else 640, classes=classes,
                             conf=.05, iou=.5, agnostic_nms=True, persist=True, verbose=False,
                             tracker=str(helpers["LIVE_MOTORCYCLE_TRACKER"] if detailed else helpers["TRACKER_CONFIG"]))[0]
        if audit_stages:
            stages["bytetrack_boxes_before_rider_merge"].append(capture_boxes(result, tracked_only=True))
        items = [item for item in helpers["prepare_live_detections"](result, model)
                 if item["track_id"] is not None]
        timestamp = index / replay_fps
        items = motorcycle.update(items, timestamp)
        items = pedestrian.update(items, timestamp, target_height)
        predictions.append([
            {"track_id": str(item["track_id"]), "class_name": item["class_name"],
             "bbox_xyxy": box_in_source(item["bbox"]),
             "interpolated": bool(item.get("interpolated"))} for item in items
        ])
    return predictions, stages, time.perf_counter() - started


def match(gt, preds, same_class):
    weights = []
    for truth in gt:
        row = []
        for pred in preds:
            valid_kind = (truth["class_name"] == pred["class_name"]) == same_class
            iou = box_iou(truth["bbox_xyxy"], pred["bbox_xyxy"]) if valid_kind else 0.0
            row.append(len(gt) + 1 + iou if iou >= THRESHOLD else 0.0)
        weights.append(row)
    return [(i, j) for i, j in maximum_weight_assignment(weights) if weights[i][j]]


def evaluate(truth, predictions, ignored, *, include_tracking=True):
    classes = truth["evaluated_classes"]
    summary = {label: Counter() for label in classes}
    confusions = {label: Counter() for label in classes}
    previous_id = {}
    previously_matched = {}
    reference_ids = {label: set() for label in classes}
    observed_ids = {label: set() for label in classes}
    prediction_frames = []
    for reference in truth["frames"]:
        index = reference["frame_index"]
        gt = reference["objects"]
        ignore = ignored.get(str(index), [])
        preds = [pred for pred in predictions[index]
                 if not any(box_intersection_over_detection(pred["bbox_xyxy"], region) >= .5 for region in ignore)
                 or any(box_iou(pred["bbox_xyxy"], ref["bbox_xyxy"]) >= THRESHOLD for ref in gt)]
        correct = dict(match(gt, preds, same_class=True))
        matched_predictions = set(correct.values())
        remaining_truth = [i for i in range(len(gt)) if i not in correct]
        remaining_preds = [i for i in range(len(preds)) if i not in matched_predictions]
        wrong = {remaining_truth[i]: remaining_preds[j] for i, j in
                 match([gt[i] for i in remaining_truth], [preds[j] for j in remaining_preds], same_class=False)}
        for i, ref in enumerate(gt):
            kind = ref["class_name"]
            identity = kind, ref["track_id"]
            reference_ids[kind].add(identity)
            stats = summary[kind]
            stats["reference_boxes"] += 1
            if i in correct:
                prediction = preds[correct[i]]
                predicted_id = prediction["track_id"]
                stats["matched"] += 1
                observed_ids[kind].add(identity)
                if prediction["interpolated"]:
                    stats["matched_interpolated"] += 1
                if predicted_id is not None and identity in previous_id and previous_id[identity] != predicted_id:
                    stats["id_changes"] += 1
                if predicted_id is not None:
                    previous_id[identity] = predicted_id
                if previously_matched.get(identity) is False:
                    stats["reacquisitions"] += 1
            elif i in wrong:
                stats["wrong_label"] += 1
                confusions[kind][preds[wrong[i]]["class_name"]] += 1
            else:
                stats["missed"] += 1
                if any(pred["class_name"] == kind and .25 <= box_iou(ref["bbox_xyxy"], pred["bbox_xyxy"]) < .5
                       for pred in preds):
                    stats["missed_with_nearby_same_class_box"] += 1
            previously_matched[identity] = i in correct
        for j, pred in enumerate(preds):
            if j not in matched_predictions and pred["class_name"] in summary:
                summary[pred["class_name"]]["false_positive"] += 1
        if include_tracking:
            prediction_frames.append({"frame_index": index, "objects": preds})
    result = {"per_class": {kind: {**counts, "confused_with": dict(confusions[kind]),
                                   "reference_tracks": len(reference_ids[kind]),
                                   "matched_reference_tracks": len(observed_ids[kind])}
                             for kind, counts in summary.items()}}
    if include_tracking:
        metrics = evaluate_tracking(truth, {"frame_width": truth["frame_width"], "frame_height": truth["frame_height"],
                                             "frames": prediction_frames})
        result.update(tracking=metrics["per_class"], hota=metrics["hota"]["per_class"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_directory", type=Path)
    parser.add_argument("--illumination", choices=("day", "night"), required=True)
    parser.add_argument("--mode", choices=("standard", "detailed", "live_standard", "live_detailed"), required=True)
    parser.add_argument("--replay-fps", type=float, default=25.0)
    parser.add_argument("--audit-stages", action="store_true", help="Record detector and tracker box matching in live replay")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA erişilemiyor.")
    torch.set_num_threads(2)
    path = args.reference_directory
    ref = path / "ground_truth.json"
    truth = json.loads(ref.read_text())
    ignored_path = path / "ignored_regions.json"
    ignored = json.loads(ignored_path.read_text()) if ignored_path.is_file() else {}
    images = sorted((path / "images").glob("*.jpg"))
    if not images or len(images) != len(truth["frames"]):
        raise ValueError("Görüntü ve etiket kare sayıları farklı.")
    digits = len(images[0].stem)
    helpers = load_app_helpers()
    stages = {}
    if args.mode.startswith("live_"):
        if args.replay_fps <= 0:
            parser.error("Yeniden oynatma FPS değeri pozitif olmalı.")
        predictions, stages, elapsed = capture_live(
            images, truth, args.mode == "live_detailed", helpers, args.replay_fps, args.audit_stages)
    else:
        if args.audit_stages:
            parser.error("--audit-stages yalnız canlı akış modlarında kullanılabilir.")
        predictions, elapsed = capture(path / "images", path / "images" / f"%0{digits}d.jpg",
                                       args.mode, helpers)
    if len(predictions) != len(images):
        raise ValueError("Tahmin kare sayısı kaynakla uyuşmuyor.")
    result = evaluate(truth, predictions, ignored)
    for label, frames in stages.items():
        if len(frames) != len(images):
            raise ValueError(f"{label} aşamasının kare sayısı kaynakla uyuşmuyor.")
        result.setdefault("stages", {})[label] = evaluate(truth, frames, ignored, include_tracking=False)["per_class"]
    result.update(sequence=path.name, illumination=args.illumination, mode=args.mode,
                  source_reference_sha256=sha256(ref.read_bytes()).hexdigest(),
                  weights_sha256=sha256((ROOT / "yolo26s.pt").read_bytes()).hexdigest(),
                  device=torch.cuda.get_device_name(0), frames=len(images),
                  processing_seconds=round(elapsed, 2),
                  replay_fps=args.replay_fps if args.mode.startswith("live_") else None,
                  protocol="One-to-one IoU>=.50; errors classified after same-class matching. "
                           "Only reviewed classes scored. ID changes compare successive matched detections "
                           "of one reference identity; reacquisition means matched after missed or wrong-label "
                           "visible reference. Nearby same-class box is IoU in [.25,.50).")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(path.name, args.mode, json.dumps(result["per_class"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
