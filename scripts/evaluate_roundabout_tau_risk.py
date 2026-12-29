#!/usr/bin/env python3
"""Evaluate app risk candidates against Roundabout-TAU test event windows.

This is clip/event-level evaluation, not object-pair risk ground truth.
Runs the same detector, tracker, and app post-processing helpers as app.py.
"""

from __future__ import annotations

import ast
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "roundabout_tau_test"
ANNOTATIONS = ROOT / "data" / "evaluation" / "roundabout_tau" / "annotations"
REPORT_DIR = ROOT / "data" / "evaluation" / "roundabout_tau"
MODEL_OPTIONS = {"yolo26s.pt", "rtdetr-l.pt"}
RISK_THRESHOLD = 60  # app default slider value
MIN_CANDIDATE_SCORE = 5  # wider calibration sweep than the app's current 30-point minimum
VIDEO_STRIDE = 5  # sample every fifth frame; preserve time with effective FPS
ADAPTIVE_SAMPLING = "adaptive"


def choose_video_stride(frame_count: int, fps: float, sampling_mode: str) -> int:
    """Use denser temporal sampling for short clips where stride 5 loses tracks."""
    if sampling_mode == "fixed":
        return VIDEO_STRIDE
    if sampling_mode != ADAPTIVE_SAMPLING:
        raise ValueError(f"Bilinmeyen örnekleme kipi: {sampling_mode}")
    duration = frame_count / fps if fps > 0 and frame_count > 0 else 0
    if duration <= 15:
        return 1
    if duration <= 60:
        return 2
    return 5


def load_app_helpers():
    """Load function definitions from app.py without executing its Streamlit UI."""
    # Direct `python scripts/...` execution puts scripts/, not the project root,
    # on sys.path. app.py now imports project modules from that root.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(ROOT / "app.py"))
    definitions = []
    for node in tree.body:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and isinstance(node.value.func.value, ast.Name)
            and node.value.func.value.id == "st"
            and node.value.func.attr == "set_page_config"
        ):
            break
        definitions.append(node)
    namespace = {"__file__": str(ROOT / "app.py"), "__name__": "traffic_app_helpers"}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(ROOT / "app.py"), "exec"), namespace)
    return namespace


def load_labels(split):
    annotation_split = "train" if split == "validation" else split
    categories = json.loads((ANNOTATIONS / f"category_{annotation_split}.json").read_text(encoding="utf-8"))
    windows = json.loads((ANNOTATIONS / f"time_window_{annotation_split}.json").read_text(encoding="utf-8"))
    windows_by_name = {
        Path(row["video"]).name: json.loads(row["conversations"][-1]["value"])
        for row in windows
    }
    return {
        Path(row["video"]).name: {
            "category": row["conversations"][-1]["value"].strip(),
            "event_window": windows_by_name.get(Path(row["video"]).name),
        }
        for row in categories
        if row["conversations"][-1]["value"].strip() in {"A", "C"}
    }


def infer_video(path: Path, model, helpers, motion_model, sampling_mode, velocity_estimator):
    names = model.names
    target_classes = {"person", "car", "motorcycle", "bus", "truck"}
    class_ids = [class_id for class_id, name in names.items() if name in target_classes]
    device = 0 if torch.cuda.is_available() else "cpu"
    capture = cv2.VideoCapture(str(path))
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    video_stride = choose_video_stride(source_frame_count, source_fps, sampling_mode)
    effective_fps = source_fps / video_stride
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frames = []
    results = model.track(
        source=str(path), stream=True, classes=class_ids, device=device, imgsz=1280,
        conf=0.01, iou=0.5, agnostic_nms=True,
        tracker=str(ROOT / "tracker_config" / "bytetrack_traffic.yaml"),
        vid_stride=video_stride,
        persist=False, verbose=False,
    )
    for result in results:
        frames.append(helpers["prepare_display_detections"](result, model))
    capture.release()
    if not frames:
        raise RuntimeError(f"Videodan kare okunamadı: {path.name}")

    frames = helpers["bridge_supported_person_gaps"](frames)
    frames = helpers["stabilize_person_tracks"](frames)
    frames = helpers["merge_temporal_riders"](frames)
    frames, raw_votes = helpers["filter_uncertain_tracks"](frames)
    frames = helpers["merge_short_motorcycle_tracklets"](frames)
    frames = helpers["suppress_nested_short_motorcycle_tracklets"](frames)

    display_ids = {}
    display_votes = {}
    next_id = 1
    for frame in frames:
        for item in frame:
            raw_id = item["track_id"]
            if raw_id is None:
                continue
            if raw_id not in display_ids:
                display_ids[raw_id] = next_id
                display_votes[next_id] = raw_votes.get(raw_id, Counter())
                next_id += 1
            item["track_id"] = display_ids[raw_id]
        helpers["stabilize_track_classes"](frame, display_votes)

    lane_split_x = int(width * 0.45) if width > 0 else None
    risks = helpers["estimate_approach_risks"](
        frames, effective_fps, score_threshold=MIN_CANDIDATE_SCORE, limit=10000,
        lane_split_x=lane_split_x, motion_model=motion_model,
        velocity_estimator=velocity_estimator,
    )
    return effective_fps, len(frames), risks, device, video_stride


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA bu çalışma bağlamında erişilemiyor; ölçüm başlatılmadı.")
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    motion_model = sys.argv[2] if len(sys.argv) > 2 else "linear"
    model_name = sys.argv[3] if len(sys.argv) > 3 else "yolo26s.pt"
    sampling_mode = sys.argv[4] if len(sys.argv) > 4 else "fixed"
    velocity_estimator = sys.argv[5] if len(sys.argv) > 5 else "pairwise"
    if split not in {"train", "validation", "test"}:
        raise ValueError("Kullanım: evaluate_roundabout_tau_risk.py [train|validation|test]")
    if motion_model not in {"linear", "constant_turn"}:
        raise ValueError("Hareket modeli linear veya constant_turn olmalı.")
    if model_name not in MODEL_OPTIONS:
        raise ValueError(f"Dedektör {model_name!r} desteklenmiyor; seç: {sorted(MODEL_OPTIONS)}")
    if sampling_mode not in {"fixed", ADAPTIVE_SAMPLING}:
        raise ValueError("Örnekleme kipi fixed veya adaptive olmalı.")
    if velocity_estimator not in {"pairwise", "regression"}:
        raise ValueError("Hız kestiricisi pairwise veya regression olmalı.")
    model_path = ROOT / model_name
    if not model_path.exists():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {model_path}")
    data_dir = ROOT / "data" / "raw" / {
        "test": "roundabout_tau_test",
        "train": "roundabout_tau_train_calibration",
        "validation": "roundabout_tau_train_validation",
    }[split]
    report_stem = {
        "test": "risk_evaluation",
        "train": "risk_calibration",
        "validation": "risk_validation",
    }[split]
    suffix = "" if motion_model == "linear" else "_constant_turn"
    if model_name != "yolo26s.pt":
        suffix += "_rtdetr-l"
    if sampling_mode == ADAPTIVE_SAMPLING:
        suffix += "_adaptive"
    if velocity_estimator == "regression":
        suffix += "_regression"
    output_path = REPORT_DIR / f"{report_stem}{suffix}.json"
    labels = load_labels(split)
    if split in {"train", "validation"}:
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        selected_names = {row["file"] for row in manifest["videos"]}
        labels = {name: label for name, label in labels.items() if name in selected_names}
    missing = sorted(name for name in labels if not (data_dir / name).exists())
    if missing:
        raise FileNotFoundError(f"Test videoları eksik ({len(missing)}): {missing[:5]}")

    helpers = load_app_helpers()
    model = YOLO(str(model_path))
    print(
        f"Model: {model_name} | aygıt: {torch.cuda.get_device_name(0)} | eşik: {RISK_THRESHOLD}",
        flush=True,
    )
    details = []
    started = time.perf_counter()
    for index, (name, label) in enumerate(sorted(labels.items()), start=1):
        video_started = time.perf_counter()
        fps, frame_count, risks, device, video_stride = infer_video(
            data_dir / name, model, helpers, motion_model, sampling_mode,
            velocity_estimator,
        )
        in_window = []
        window = label["event_window"]
        for risk in risks:
            seconds = float(risk["Video zamanı"].split()[0])
            risk["time_seconds"] = seconds
            if window and window[0] <= seconds <= window[1]:
                in_window.append(risk)
        details.append({
            "video": name,
            "category": label["category"],
            "event_window_seconds": window,
            "frames": frame_count,
            "fps": fps,
            "frame_stride": video_stride,
            "candidate_count_at_minimum_score": len(risks),
            "candidate_in_event_window_count_at_minimum_score": len(in_window),
            "candidates": risks,
            "runtime_seconds": round(time.perf_counter() - video_started, 2),
            "device": str(device),
        })
        print(
            f"[{index}/{len(labels)}] {label['category']} {name}: "
            f"{frame_count} kare, {len(risks)} aday, pencere içinde {len(in_window)} "
            f"({details[-1]['runtime_seconds']:.1f} sn)",
            flush=True,
        )

    positives = [row for row in details if row["category"] == "C"]
    negatives = [row for row in details if row["category"] == "A"]

    def metrics_at(threshold):
        tp = sum(
            any(risk["Yaklaşık risk puanı"] >= threshold for risk in row["candidates"]
                if row["event_window_seconds"]
                and row["event_window_seconds"][0] <= risk["time_seconds"] <= row["event_window_seconds"][1])
            for row in positives
        )
        fn = len(positives) - tp
        fp = sum(
            any(risk["Yaklaşık risk puanı"] >= threshold for risk in row["candidates"])
            for row in negatives
        )
        tn = len(negatives) - fp
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else 0.0
        )
        return {
            "threshold": threshold,
            "confusion_matrix": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    threshold_sweep = [metrics_at(value) for value in range(5, 101, 5)]
    default_metrics = metrics_at(RISK_THRESHOLD)
    summary = {
        "dataset": (
            "Roundabout-TAU official train split; disjoint project holdout (20 C + 20 A)"
            if split == "validation"
            else f"Roundabout-TAU official {split} split, categories A/C only"
        ),
        "split": split,
        "source": "https://huggingface.co/datasets/yl4300/Roundabout-TAU",
        "model": model_path.name,
        "tracker": "ByteTrack app configuration",
        "motion_model": motion_model,
        "risk_score_threshold": RISK_THRESHOLD,
        "candidate_generation_minimum_score": MIN_CANDIDATE_SCORE,
        "video_frame_stride": (
            "duration-adaptive: 1 at <=15 s, 2 at <=60 s, 5 above 60 s"
            if sampling_mode == ADAPTIVE_SAMPLING else VIDEO_STRIDE
        ),
        "sampling_mode": sampling_mode,
        "velocity_estimator": velocity_estimator,
        "temporal_sampling": (
            "stride 1/2/5 by source duration; risk speed uses effective FPS (source FPS / stride)"
            if sampling_mode == ADAPTIVE_SAMPLING else
            "one in every five frames; risk speed uses effective FPS (source FPS / stride)"
        ),
        "persistence_filter": "candidate must appear in at least 3 frames within 0.5 seconds",
        "metric_scope": "clip-level normal-vs-near-collision event-window hit; not object-pair labels",
        "positive_clips_C": len(positives),
        "negative_clips_A": len(negatives),
        "app_default_metrics": default_metrics,
        "threshold_sweep": threshold_sweep,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "clips": details,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, ensure_ascii=False, indent=2))
    print(f"Sonuç: {output_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Değerlendirme başarısız: {exc}", file=sys.stderr)
        raise
