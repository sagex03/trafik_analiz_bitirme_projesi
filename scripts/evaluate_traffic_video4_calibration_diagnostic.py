#!/usr/bin/env python3
"""Compare pixel-space and calibrated risk candidates on traffic_video4.

The default calibration is an approximate, manually selected diagnostic and is
not survey-grade ground truth. CUDA is required; this script never falls back
to CPU inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_roundabout_tau_risk import load_app_helpers


DEFAULT_VIDEO = ROOT / "data" / "raw" / "traffic_video4.mp4"
DEFAULT_ZONES = ROOT / "data" / "evaluation" / "traffic_video4_calibration_zones.json"
DEFAULT_OUTPUT = ROOT / "data" / "evaluation" / "traffic_video4_calibrated_risk_diagnostic.json"


class UploadedVideo:
    """Provide the local sample through the app's upload-file interface."""

    def __init__(self, path: Path):
        self.path = path
        self.name = path.name

    def getvalue(self) -> bytes:
        return self.path.read_bytes()


class QuietProgress:
    """No-op progress target for the CLI evaluation run."""

    def progress(self, *_args, **_kwargs) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--zones", type=Path, default=DEFAULT_ZONES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold", type=int, default=30)
    parser.add_argument("--limit", type=int, default=10000)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU görünmüyor; CPU'ya düşmeden değerlendirme durduruldu.")
    if not args.video.is_file():
        raise FileNotFoundError(args.video)

    zone_data = json.loads(args.zones.read_text(encoding="utf-8"))
    helpers = load_app_helpers()
    calibrations = []
    for zone in zone_data["zones"]:
        calibration = helpers["make_road_plane_calibration"](
            zone["points_xy"], zone["width_m_approx"], zone["length_m_approx"]
        )
        calibration["points"] = zone["points_xy"]
        calibrations.append(calibration)

    model = helpers["load_detector"]("yolo26s.pt")
    results = helpers["detect_full_video"](
        UploadedVideo(args.video),
        model,
        QuietProgress(),
        0.72,
        0.45,
        10,
        calibrations,
    )
    tracking = results[17]
    detections_by_frame = []
    for frame in tracking["frames"]:
        detections = []
        for item in frame["objects"]:
            if item["track_id"] is None:
                continue
            detections.append(
                {
                    "track_id": int(item["track_id"]),
                    "class_name": item["class_name"],
                    "bbox": item["bbox_xyxy"],
                }
            )
        detections_by_frame.append(detections)

    options = {
        "score_threshold": args.threshold,
        "limit": args.limit,
        "lane_split_x": int(tracking["frame_width"] * 0.45),
    }
    pixel_rows = helpers["estimate_approach_risks"](
        detections_by_frame, tracking["fps"], **options
    )
    road_rows = helpers["estimate_approach_risks"](
        detections_by_frame,
        tracking["fps"],
        road_plane_calibration=calibrations,
        **options,
    )
    output = {
        "video": str(args.video.relative_to(ROOT)) if args.video.is_relative_to(ROOT) else args.video.name,
        "model": "YOLO26s + ByteTrack + app post-processing",
        "device": torch.cuda.get_device_name(0),
        "processed_frames": results[13],
        "end_to_end_fps": round(results[16], 3),
        "risk_threshold": args.threshold,
        "candidate_limit": args.limit,
        "calibration_note": zone_data.get("note", "Kalibrasyon saha ölçüsüyle doğrulanmamıştır."),
        "zones": zone_data["zones"],
        "pixel_confirmed_track_pair_count": len(pixel_rows),
        "calibrated_confirmed_track_pair_count": len(road_rows),
        "pixel_top20": pixel_rows[:20],
        "calibrated_top20": road_rows[:20],
        "interpretation": "Bu, aynı izler üzerindeki tanılama kıyasıdır. ROI kapsamı değiştiği ve nesne-çifti yer-gerçeği bulunmadığı için aday azalması yanlış alarm azalması veya doğruluk artışı sayılmaz.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "gpu": output["device"],
                "frames": output["processed_frames"],
                "end_to_end_fps": output["end_to_end_fps"],
                "pixel_track_pairs": output["pixel_confirmed_track_pair_count"],
                "calibrated_track_pairs": output["calibrated_confirmed_track_pair_count"],
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
