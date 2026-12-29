"""Compare three saved full-video predictions without claiming ground truth."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = {
    "YOLO26s_640": ROOT / "runs/analyses/traffic_video4/20261225_224726_035977_yolo26s_f3435f907c03_4186b1a7.json",
    "YOLO26s_1280": ROOT / "runs/yolo1280_31s_predictions.json",
    "RT-DETR-L_640": ROOT / "runs/rtdetr_31s_predictions.json",
}


def summarize(path):
    data = path.read_bytes()
    payload = json.loads(data)
    assert payload["video"] == "traffic_video4.mp4" and len(payload["frames"]) == 938
    counts = Counter()
    tracks = defaultdict(set)
    rider = Counter()
    for frame in payload["frames"]:
        for item in frame["objects"]:
            kind = item["class_name"]
            counts[kind] += 1
            if item.get("track_id") is not None:
                tracks[kind].add(item["track_id"])
            x1, y1, _, _ = item["bbox_xyxy"]
            if 26 <= frame["time_seconds"] <= 28 and 1000 < x1 < 1200 and y1 > 650:
                if kind in {"person", "motorcycle"}:
                    rider[kind] += 1
    return {
        "prediction_sha256": hashlib.sha256(data).hexdigest(),
        "detector_image_size": payload.get("detector_image_size", 640),
        "frames": len(payload["frames"]),
        "class_detections": dict(sorted(counts.items())),
        "unique_ids_by_class": {key: len(value) for key, value in sorted(tracks.items())},
        "target_region_26_to_28_seconds": dict(rider),
        "approach_candidate_episodes": len(payload["risk_events"]),
    }


def main():
    video = ROOT / "data/raw/traffic_video4.mp4"
    result = {
        "scope": "Same 31-second fixed traffic video; predictions only, no independent class/track/event ground truth",
        "source_video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        "modes": {name: summarize(path) for name, path in PREDICTIONS.items()},
        "limits": [
            "Counts and candidate totals are not mAP, IDF1, HOTA, or risk precision/recall/F1.",
            "The 26-28 s region was visually inspected; it does not validate all objects in 938 frames.",
            "RT-DETR-L produces many more truck labels and approach candidates; the extra labels are not assumed correct.",
        ],
    }
    output = ROOT / "data/evaluation/real_video_three_mode_diagnostic.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {"rider": row["target_region_26_to_28_seconds"],
                              "truck_detections": row["class_detections"].get("truck", 0),
                              "approaches": row["approach_candidate_episodes"]}
                      for name, row in result["modes"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
