"""Combine independently annotated UA-DETRAC test sequences without ID collisions."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "data/evaluation/ua_detrac_test"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", nargs="+", default=["MVI_39501", "MVI_40774"])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    output_dir = args.output or args.root / "combined"
    gt_frames = []
    prediction_frames = []
    class_names = set()
    summaries = []
    frame_offset = 0
    frame_width = frame_height = None
    model_name = "YOLO26s + ByteTrack"

    for sequence in args.sequences:
        sequence_dir = args.root / sequence
        ground_truth = read_json(sequence_dir / "ground_truth.json")
        predictions = read_json(sequence_dir / "predictions_yolo26s.json")
        if ground_truth["frame_width"] != predictions["frame_width"] or ground_truth[
            "frame_height"
        ] != predictions["frame_height"]:
            raise ValueError(f"{sequence}: GT ve tahmin çözünürlüğü uyuşmuyor.")
        if frame_width is None:
            frame_width = ground_truth["frame_width"]
            frame_height = ground_truth["frame_height"]
        elif (frame_width, frame_height) != (
            ground_truth["frame_width"],
            ground_truth["frame_height"],
        ):
            raise ValueError("Farklı çözünürlükteki sahneleri aynı piksel düzleminde birleştirmeyin.")

        sequence_gt_tracks = set()
        sequence_pred_tracks = set()
        for frame in ground_truth["frames"]:
            combined_objects = []
            for item in frame["objects"]:
                combined = dict(item)
                combined["track_id"] = f"{sequence}:{item['track_id']}"
                sequence_gt_tracks.add(combined["track_id"])
                class_names.add(combined["class_name"])
                combined_objects.append(combined)
            gt_frames.append(
                {"frame_index": frame_offset + int(frame["frame_index"]), "objects": combined_objects}
            )
        for frame in predictions["frames"]:
            combined_objects = []
            for item in frame["objects"]:
                combined = dict(item)
                if combined["track_id"] is not None:
                    combined["track_id"] = f"{sequence}:{combined['track_id']}"
                    sequence_pred_tracks.add(combined["track_id"])
                combined_objects.append(combined)
            prediction_frames.append(
                {
                    "frame_index": frame_offset + int(frame["frame_index"]),
                    "objects": combined_objects,
                }
            )
        sequence_length = len(ground_truth["frames"])
        frame_offset += sequence_length
        manifest = read_json(sequence_dir / "manifest.json")
        summaries.append(
            {
                "sequence": sequence,
                "frames": sequence_length,
                "gt_tracks": len(sequence_gt_tracks),
                "prediction_tracks": len(sequence_pred_tracks),
                "class_counts": manifest["class_counts"],
                "track_counts_by_class": manifest["track_counts_by_class"],
                "inference_seconds": predictions.get("inference_seconds"),
                "inference_fps": predictions.get("inference_fps"),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    combined_gt = {
        "video": "UA-DETRAC test multi-sequence",
        "source_dataset": "UA-DETRAC official test XML annotations",
        "sequences": args.sequences,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "evaluated_classes": sorted(class_names),
        "frame_numbering": "Frames are concatenated; all track IDs are prefixed with source sequence.",
        "sampling_note": "Every annotated frame is included from each sequence, without temporal subsampling.",
        "frames": gt_frames,
    }
    combined_predictions = {
        "model": model_name,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "frames": prediction_frames,
    }
    (output_dir / "ground_truth.json").write_text(
        json.dumps(combined_gt, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "predictions_yolo26s.json").write_text(
        json.dumps(combined_predictions, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "sequences": summaries,
                "frame_count": len(gt_frames),
                "gt_track_count": sum(row["gt_tracks"] for row in summaries),
                "class_names": sorted(class_names),
                "frame_size": [frame_width, frame_height],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Birleşik test kümesi: {len(gt_frames)} kare, {args.sequences}")
    print(f"GT iz sayısı: {sum(row['gt_tracks'] for row in summaries)}; sınıflar: {sorted(class_names)}")


if __name__ == "__main__":
    main()
