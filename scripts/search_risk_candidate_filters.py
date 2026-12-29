"""Explore train-only filters on saved clip-risk candidates; never edits app defaults."""

import itertools
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "evaluation" / "roundabout_tau"
TRAIN = DATA / "risk_calibration_adaptive.json"
VALIDATION = DATA / "risk_validation_adaptive.json"
OUTPUT = DATA / "risk_candidate_filter_search.json"


def candidate_features(candidate):
    ratio = candidate["Tahmini aralık / kutu boyu"].split("/")[0]
    return (
        int(candidate["Yaklaşık risk puanı"]),
        float(candidate["En yakınlaşma süresi (sn)"]),
        float(ratio.strip().replace("%", "")) / 100,
        int(candidate["Süreklilik doğrulanan kare"]),
    )


def score_split(report, rule):
    threshold, max_ttc, max_ratio, min_frames = rule
    tp = fp = fn = tn = 0
    for clip in report["clips"]:
        window = clip.get("event_window_seconds")
        selected = []
        for row in clip["candidates"]:
            score, ttc, ratio, frames = candidate_features(row)
            if score >= threshold and ttc <= max_ttc and ratio <= max_ratio and frames >= min_frames:
                selected.append(row)
        event_hit = any(
            window and window[0] <= row["time_seconds"] <= window[1]
            for row in selected
        )
        alarm = bool(selected)
        if clip["category"] == "C":
            tp += int(event_hit)
            fn += int(not event_hit)
        elif clip["category"] == "A":
            fp += int(alarm)
            tn += int(not alarm)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": precision, "recall": recall, "f1": f1}


def main():
    train = json.loads(TRAIN.read_text(encoding="utf-8"))
    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))
    rules = itertools.product(
        [5, 15, 25, 35, 45, 55],
        [0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
        [0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
        [3, 5, 8, 12, 16, 24, 32, 48],
    )
    scored = []
    for rule in rules:
        train_metrics = score_split(train, rule)
        scored.append((train_metrics["f1"], rule, train_metrics))
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    best_f1, best_rule, best_train = scored[0]
    baseline_rule = (40, 3.0, 1.0, 3)
    report = {
        "metric_scope": "clip/event-window hit for C vs any alarm for A; not object-pair risk labels",
        "selection_split": "risk_calibration_adaptive.json (20 C + 20 A)",
        "heldout_split": "risk_validation_adaptive.json (disjoint 20 C + 20 A)",
        "search_rule_count": len(scored),
        "features": ["risk score", "TTC", "range/box-size ratio", "confirmed frames"],
        "selection_grid": {
            "score_min": [5, 15, 25, 35, 45, 55],
            "ttc_max_seconds": [0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
            "range_ratio_max": [0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
            "confirmed_frames_min": [3, 5, 8, 12, 16, 24, 32, 48],
        },
        "baseline_train_selected_score_threshold_40": {
            "rule": list(baseline_rule),
            "train": score_split(train, baseline_rule),
            "validation": score_split(validation, baseline_rule),
        },
        "best_train_rule": {
            "rule": list(best_rule),
            "train": best_train,
            "validation": score_split(validation, best_rule),
        },
        "top_train_rules": [
            {"rule": list(rule), "train": train_metrics,
             "validation": score_split(validation, rule)}
            for _, rule, train_metrics in scored[:10]
        ],
        "decision": "Do not deploy from this search: the best training-selected rule has lower F1 on the disjoint holdout.",
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "baseline_train": report["baseline_train_selected_score_threshold_40"]["train"],
        "baseline_validation": report["baseline_train_selected_score_threshold_40"]["validation"],
        "best_rule": report["best_train_rule"],
        "saved": str(OUTPUT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
