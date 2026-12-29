"""Evaluate a seven-frame, manually boxed, target-isolated fixed-camera pilot.

The labels were drawn from raw video before looking at the predictions for
these frames. This is a narrow one-reviewer diagnostic, not project acceptance.
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_tracking_sample import evaluate_tracking

TRUTH = ROOT / "data/evaluation/traffic_video4_tracking_manual_pilot/ground_truth.json"
SOURCES = {
    "YOLO26s_640": ROOT / "runs/analyses/traffic_video4/20261225_224726_035977_yolo26s_f3435f907c03_4186b1a7.json",
    "YOLO26s_1280": ROOT / "runs/yolo1280_31s_predictions.json",
    "RT-DETR-L_640": ROOT / "runs/rtdetr_31s_predictions.json",
}


def in_region(item, region):
    x1, y1, x2, y2 = item["bbox_xyxy"]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def main():
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    assert truth["video_sha256"] == hashlib.sha256(
        (ROOT / "data/raw/traffic_video4.mp4").read_bytes()
    ).hexdigest()
    frame_ids = {row["frame_index"] for row in truth["frames"]}
    assert len(frame_ids) == 7 and not truth["second_reviewer_checked"]
    regions = {"motorcycle": truth["motorcycle_roi_xyxy"],
               "truck": truth["truck_roi_xyxy"]}
    results = {}
    for name, path in SOURCES.items():
        raw = path.read_bytes()
        source = json.loads(raw)
        assert len(source["frames"]) == 938 and source["video"] == truth["video"]
        frames = []
        for frame in source["frames"]:
            if frame["frame_index"] not in frame_ids:
                continue
            objects = [item for item in frame["objects"]
                       if item["class_name"] in regions
                       and in_region(item, regions[item["class_name"]])]
            frames.append({"frame_index": frame["frame_index"], "objects": objects})
        assert len(frames) == len(frame_ids)
        prediction = {"frame_width": 1920, "frame_height": 1080, "frames": frames}
        metrics = evaluate_tracking(truth, prediction, iou_threshold=0.5)
        results[name] = {"prediction_sha256": hashlib.sha256(raw).hexdigest(),
                         "metrics": metrics}
    report = {
        "scope": "Seven manually annotated frames in one known-issue scene; one motorcycle and one truck, each inside a declared ROI",
        "ground_truth_sha256": hashlib.sha256(TRUTH.read_bytes()).hexdigest(),
        "source_video_sha256": truth["video_sha256"],
        "sampling": truth["selection"],
        "reviewer": truth["reviewer"],
        "second_reviewer_checked": False,
        "eligible_for_project_tracking_acceptance": False,
        "important_limits": [
            "Selected scene, seven frames and two identities; not a representative sample.",
            "Only target classes inside declared ROIs are evaluated. Other visible vehicles are outside scope.",
            "Independent second review and a wider fixed-camera set remain required.",
        ],
        "results": results,
    }
    output = TRUTH.with_name("metrics.json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {"IDF1": row["metrics"]["overall"]["IDF1"],
                              "moto_IDF1": row["metrics"]["per_class"][0]["IDF1"],
                              "truck_IDF1": row["metrics"]["per_class"][1]["IDF1"],
                              "moto_HOTA": row["metrics"]["hota"]["per_class"]["motorcycle"]["HOTA"],
                              "truck_HOTA": row["metrics"]["hota"]["per_class"]["truck"]["HOTA"]}
                      for name, row in results.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
