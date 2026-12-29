"""Measure whether high-score temporal persistence improves risk-event F1."""

import argparse
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "evaluation" / "roundabout_tau"
MODEL_PATH = ROOT / "yolo26s.pt"


def load_evaluator():
    spec = __import__("importlib.util", fromlist=["spec_from_file_location"])
    path = ROOT / "scripts" / "evaluate_roundabout_tau_risk.py"
    module_spec = spec.spec_from_file_location("risk_evaluator", path)
    module = spec.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def event_has_run(pair_series, threshold, min_points, window=None, persistence_seconds=0.5):
    for pair in pair_series:
        observed = pair["observations"]
        start = 0
        for end, row in enumerate(observed):
            while (start < end and
                   row["time_seconds"] - observed[start]["time_seconds"] > persistence_seconds):
                start += 1
            # Preserve the existing gate: three low-threshold candidates must
            # occur within 0.5 s. Then ask how many of those are high-risk.
            window_rows = observed[start:end + 1]
            high_risk = [candidate for candidate in window_rows
                         if candidate["score"] >= threshold
                         and (window is None or
                              window[0] <= candidate["time_seconds"] <= window[1])]
            if len(window_rows) >= 3 and len(high_risk) >= min_points:
                return True
    return False


def score_split(clips, threshold, min_points):
    tp = fp = fn = tn = 0
    for clip in clips:
        label = clip["category"]
        window = clip.get("event_window_seconds") if label == "C" else None
        alerted = event_has_run(clip["pair_series"], threshold, min_points, window)
        if label == "C":
            tp += int(alerted)
            fn += int(not alerted)
        elif label == "A":
            alarm_anywhere = event_has_run(clip["pair_series"], threshold, min_points)
            fp += int(alarm_anywhere)
            tn += int(not alarm_anywhere)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": precision, "recall": recall, "f1": f1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "validation"))
    parser.add_argument("--limit", type=int, help="İlk N kliple pilot; tam ölçümde kullanmayın.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA görünmüyor; ölçüm CPU'da çalıştırılmayacak.")
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Model ağırlığı bulunamadı: {MODEL_PATH}")

    evaluator = load_evaluator()
    split = args.split
    directory = ROOT / "data" / "raw" / (
        "roundabout_tau_train_calibration" if split == "train"
        else "roundabout_tau_train_validation"
    )
    labels = evaluator.load_labels(split)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    selected_names = {row["file"] for row in manifest["videos"]}
    labels = {name: row for name, row in labels.items() if name in selected_names}
    if args.limit:
        labels = dict(list(sorted(labels.items()))[:args.limit])
    missing = [name for name in labels if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Eksik video: {missing[:5]}")

    helpers = evaluator.load_app_helpers()
    original = helpers["estimate_approach_risks"]
    captured = {}

    def capture_pair_series(frames, fps, *positional, **options):
        rows, pair_series = original(frames, fps, *positional,
                                     include_diagnostics=True, **options)
        captured["pair_series"] = pair_series
        return rows

    helpers["estimate_approach_risks"] = capture_pair_series
    model = YOLO(str(MODEL_PATH))
    print(f"GPU: {torch.cuda.get_device_name(0)} | split={split} | klip={len(labels)}", flush=True)
    clips = []
    started = time.perf_counter()
    for index, (name, label) in enumerate(sorted(labels.items()), start=1):
        _, frame_count, _, _, stride = evaluator.infer_video(
            directory / name, model, helpers, "linear", "adaptive", "pairwise"
        )
        clips.append({
            "video": name,
            "category": label["category"],
            "event_window_seconds": label["event_window"],
            "frames": frame_count,
            "stride": stride,
            "pair_series": captured.pop("pair_series", []),
        })
        print(f"[{index}/{len(labels)}] {label['category']} {name}: {frame_count} kare, "
              f"{len(clips[-1]['pair_series'])} iz-çifti serisi", flush=True)

    thresholds = [30, 40, 50, 60, 70]
    min_points_grid = [1, 2, 3, 4, 5, 8, 10, 15]
    results = []
    for threshold in thresholds:
        for min_points in min_points_grid:
            results.append({
                "threshold": threshold,
                "minimum_high_score_points_in_0_5s": min_points,
                "metrics": score_split(clips, threshold, min_points),
            })
    baseline = next(row for row in results if row["threshold"] == 40
                    and row["minimum_high_score_points_in_0_5s"] == 1)
    report = {
        "dataset": "Roundabout-TAU official train split; project calibration or disjoint train holdout",
        "split": split,
        "model": MODEL_PATH.name,
        "device": torch.cuda.get_device_name(0),
        "video_stride": "duration-adaptive 1/2/5; risk speed uses effective FPS",
        "metric_scope": "clip-level C event-window hit vs any A alarm; not object-pair ground truth",
        "scored_clips": len(clips),
        "sampling_window_seconds": 0.5,
        "baseline_threshold_40_minimum_points_1": baseline["metrics"],
        "grid": results,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "clips": clips,
    }
    suffix = f"_pilot_{args.limit}" if args.limit else ""
    output = DATA / f"risk_score_persistence_{split}{suffix}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {output}")
    print(json.dumps({"baseline": report["baseline_threshold_40_minimum_points_1"],
                      "best_f1_on_this_split": max(results, key=lambda row: row["metrics"]["f1"]),
                      "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
