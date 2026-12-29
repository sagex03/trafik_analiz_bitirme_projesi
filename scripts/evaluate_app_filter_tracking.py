"""Measure pedestrian tracking before/after the application's display filters.

Uses complete local MOT17 sequences and existing official ground truth. This is
a project diagnostic, not an official MOTChallenge score or rider validation.
Capture and evaluation are separate, so metric failures never repeat inference.
"""

import argparse
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import cv2
import torch
from ultralytics import YOLO

from evaluate_roundabout_tau_risk import load_app_helpers
from evaluate_tracking_sample import evaluate_tracking
from prepare_mot17_pedestrian_tracking import box_intersection_over_detection

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def capture(sequence, directory, output, helpers):
    if output.exists():
        raise FileExistsError(f"Kayıt zaten var; tekrar inference yapılmadı: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA yok; CPU kullanılmadı.")
    truth = json.loads((directory / "ground_truth.json").read_text())
    if sequence.startswith("MOT17"):
        count = len(truth["frames"])
        source = directory / "images"
        if any(not (source / f"{i:06d}.jpg").is_file() for i in range(1, count + 1)):
            raise FileNotFoundError("Yerel sekans eksik; otomatik veri indirme yapılmadı.")
    else:
        source = ROOT / "data/raw" / truth["video"]
        video = cv2.VideoCapture(str(source))
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        video.release()
        if count <= 0:
            raise FileNotFoundError(source)
    weights = ROOT / "yolo26s.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))
    classes = [k for k, v in model.names.items() if v in helpers["DISPLAY_NAMES"]]
    raw, prepared = [], []
    started = time.perf_counter()
    for index, result in enumerate(model.track(
        source=str(source), stream=True, classes=classes, device=0, imgsz=640,
        conf=0.01, iou=0.5, agnostic_nms=True,
        tracker=str(ROOT / "tracker_config/bytetrack_traffic.yaml"),
        persist=sequence.startswith("MOT17"), verbose=False,
    )):
        ids = result.boxes.id
        raw.append([
            {"track_id": int(ids[i].item()) if ids is not None else None,
             "class_name": model.names[int(box.cls.item())],
             "confidence": float(box.conf.item()), "bbox": box.xyxy[0].tolist(),
             "rider_merged": False}
            for i, box in enumerate(result.boxes)
        ])
        prepared.append(helpers["prepare_display_detections"](result, model))
        if (index + 1) % 200 == 0:
            print(f"{sequence}: {index + 1}/{count} kare", flush=True)
    if len(raw) != count:
        raise ValueError("Giriş/tahmin kare sayısı uyuşmuyor.")
    save(output, {"sequence": sequence, "device": torch.cuda.get_device_name(0),
                  "frame_width": truth["frame_width"], "frame_height": truth["frame_height"],
                  "inference_seconds": time.perf_counter() - started,
                  "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                  "app_sha256": hashlib.sha256((ROOT / "app.py").read_bytes()).hexdigest(),
                  "raw": raw, "prepared": prepared})
    print(f"{sequence}: güven puanları ve tüm beş sınıf kaydedildi", flush=True)


def evaluate(directory, output, helpers, variant):
    saved = json.loads(output.read_text())
    truth = json.loads((directory / "ground_truth.json").read_text())
    ignored_path = directory / "ignored_regions.json"
    ignored = json.loads(ignored_path.read_text()) if ignored_path.is_file() else {}
    baseline_source_sha = None
    if variant == "legacy":
        # This correction did not exist in the recorded baseline pipeline.
        helpers["merge_motorcycle_gap_fragments"] = lambda frames: frames
        snapshot = json.loads((ROOT / "data/evaluation/app_filter_audit/baseline_filters.json").read_text())
        for name, source in snapshot["functions"].items():
            tree = ast.parse(source)
            if name not in {"merge_temporal_riders", "filter_uncertain_tracks"} or len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != name:
                raise ValueError("Eski işlev kaydı beklenen biçimde değil.")
            exec(compile(tree, "baseline_filters.json", "exec"), helpers)
        baseline_source_sha = snapshot["full_app_sha256"]
    final, votes = helpers["postprocess_video_detections"](deepcopy(saved["prepared"]))
    for items in final:
        helpers["stabilize_track_classes"](items, votes)
    scores = {}
    for stage, frames in (("raw", saved["raw"]), ("app", final)):
        baseline = directory / "app_filter_comparison.json"
        if stage == "raw" and variant and baseline.is_file():
            old = json.loads(baseline.read_text())
            if old["capture_app_sha256"] != saved["app_sha256"]:
                raise ValueError("Önceki ölçüm farklı bir tahmin kaydına ait.")
            scores["raw"] = old["scores"]["raw"]
            continue
        predictions = {"frame_width": saved["frame_width"], "frame_height": saved["frame_height"],
                       "frames": []}
        for index, items in enumerate(frames):
            objects = []
            for item in items:
                if any(box_intersection_over_detection(item["bbox"], region) >= 0.5
                       for region in ignored.get(str(index), [])):
                    continue
                objects.append({"track_id": str(item["track_id"]) if item["track_id"] is not None else None,
                                "class_name": item["class_name"], "bbox_xyxy": item["bbox"]})
            predictions["frames"].append({"frame_index": index, "objects": objects})
        metrics = evaluate_tracking(truth, predictions)
        suffix = f"_{variant}" if variant else ""
        save(directory / f"app_filter_{stage}{suffix}_metrics.json", metrics)
        scores[stage] = {"IDF1": metrics["overall"]["IDF1"], **metrics["overall"],
                         "HOTA": metrics["hota"]["per_class"]["overall"]["HOTA"]}
        print(f"{saved['sequence']} {stage}: {scores[stage]}", flush=True)
    mot17 = saved["sequence"].startswith("MOT17")
    summary = {"scope": ("Complete MOT17 sequence; pedestrian-only scoring of five-class tracking; not rider/camera generalization proof"
                         if mot17 else "Selected approximate user-video motorcycle labels; not independent/full-video accuracy"),
               "sequence": saved["sequence"], "frame_count": len(final),
               "annotated_frame_count": len(truth["frames"]), "scores": scores,
               "inference_device": saved["device"], "weights_sha256": saved["weights_sha256"],
               "capture_app_sha256": saved["app_sha256"],
               "evaluation_app_sha256": hashlib.sha256((ROOT / "app.py").read_bytes()).hexdigest(),
               "legacy_filter_source_app_sha256": baseline_source_sha,
               "ignored_region_policy": ("IoA >= 0.5, same existing MOT17 diagnostic protocol; applied after each stage"
                                         if mot17 else "No ignore regions; existing selected motorcycle ground truth scope"),
               "limitations": (["MOT17 pedestrian ground truth only; vehicle classes not scored.",
                                "MOT17 scope is not the user's traffic camera or motorcycle riders.",
                                "All-class raw tracking differs from older person-only baseline."] if mot17 else
                                ["Only selected motorcycle frames are annotated; other frames/classes not scored.",
                                 "Approximate labels have no independent second annotator review."])}
    suffix = f"_{variant}" if variant else ""
    save(directory / f"app_filter_comparison{suffix}.json", summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", choices=["MOT17-02-FRCNN", "MOT17-04-FRCNN",
                                               "traffic_video3_tracking", "traffic_video4_tracking"], required=True)
    parser.add_argument("--phase", choices=["capture", "evaluate"], required=True)
    parser.add_argument("--variant", choices=["revised", "legacy"], default="revised")
    args = parser.parse_args()
    directory = ROOT / "data/evaluation"
    if args.sequence.startswith("MOT17"):
        directory = directory / "mot17_tracking"
    directory = directory / args.sequence
    output = directory / "app_filter_capture.json"
    helpers = load_app_helpers()
    if args.phase == "capture":
        capture(args.sequence, directory, output, helpers)
    else:
        evaluate(directory, output, helpers, args.variant)


if __name__ == "__main__":
    main()
