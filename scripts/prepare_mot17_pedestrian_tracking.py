"""Evaluate project pedestrian tracking on one official MOT17 train sequence.

Only the requested sequence is read from the 5.5 GB official image archive by
HTTP byte ranges. The full archive is never downloaded.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import zipfile
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from prepare_ua_detrac_tracking import RemoteRangeFile
from detector_weights import resolve_local_weights


ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "data/raw/mot17/MOT17Labels.zip"
OUTPUT_ROOT = ROOT / "data/evaluation/mot17_tracking"
IMAGE_ARCHIVE_URL = "https://motchallenge.net/data/MOT17.zip"
IMAGE_ARCHIVE_SIZE = 5_860_214_001
DEFAULT_SEQUENCE = "MOT17-02-FRCNN"
SEQUENCE_LENGTHS = {"MOT17-02-FRCNN": 600, "MOT17-04-FRCNN": 1050}


def parse_mot_ground_truth(label_text: str, sequence: str, frame_count: int) -> tuple[dict, dict]:
    frames: dict[int, list[dict]] = {}
    ignored_boxes: dict[str, list[list[float]]] = {}
    person_ids = set()
    total_person_boxes = 0
    for line_number, line in enumerate(label_text.splitlines(), 1):
        fields = line.split(",")
        if len(fields) < 9:
            raise ValueError(f"{sequence} gt.txt:{line_number}: en az 9 alan bekleniyor.")
        frame_number, track_id = int(fields[0]), int(fields[1])
        x, y, width, height = map(float, fields[2:6])
        confidence, class_id = int(float(fields[6])), int(float(fields[7]))
        bbox = [x, y, x + width, y + height]
        frame_index = frame_number - 1
        ignored_boxes.setdefault(str(frame_index), [])
        if confidence == 1 and class_id == 1:
            frames.setdefault(frame_index, []).append(
                {"track_id": str(track_id), "class_name": "person", "bbox_xyxy": bbox}
            )
            person_ids.add(track_id)
            total_person_boxes += 1
        elif confidence == 0:
            # MOTChallenge confidence-zero annotations are not scored as GT.
            ignored_boxes[str(frame_index)].append(bbox)

    ground_truth = {
        "video": sequence,
        "source_dataset": "MOTChallenge official MOT17 train annotations",
        "sequence": sequence,
        "evaluated_classes": ["person"],
        "frame_numbering": "Zero-based JSON frame index corresponds to one-based MOTChallenge frame number.",
        "sampling_note": f"All {frame_count} consecutive frames are evaluated; confidence=1, class=1 pedestrian labels only.",
        "frames": [
            {"frame_index": index, "objects": frames.get(index, [])}
            for index in range(frame_count)
        ],
        "pedestrian_gt_boxes": total_person_boxes,
        "pedestrian_track_count": len(person_ids),
    }
    return ground_truth, ignored_boxes


def extract_sequence(
    image_archive: zipfile.ZipFile, sequence: str, frame_count: int, output_dir: Path
) -> list[Path]:
    prefix = f"MOT17/train/{sequence}/img1/"
    names = [
        name for name in image_archive.namelist()
        if name.startswith(prefix) and re.fullmatch(r"\d{6}\.jpg", Path(name).name)
    ]
    names.sort(key=lambda name: int(Path(name).stem))
    if len(names) != frame_count:
        raise ValueError(f"{sequence}: {frame_count} görüntü bekleniyordu, {len(names)} bulundu.")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, name in enumerate(names, 1):
        path = output_dir / Path(name).name
        if not path.is_file():
            path.write_bytes(image_archive.read(name))
        paths.append(path)
        if index % 100 == 0 or index == len(names):
            print(f"Kareler hazırlandı: {index}/{len(names)}", flush=True)
    return paths


def box_intersection_over_detection(box: list[float], region: list[float]) -> float:
    x1, y1 = max(box[0], region[0]), max(box[1], region[1])
    x2, y2 = min(box[2], region[2]), min(box[3], region[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    return intersection / area if area else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--model", choices=["yolo26s", "yolo26s-adapted"], default="yolo26s")
    parser.add_argument("--sequence", default=DEFAULT_SEQUENCE, choices=sorted(SEQUENCE_LENGTHS))
    parser.add_argument("--imgsz", type=int, choices=[640, 960, 1280], default=640)
    args = parser.parse_args()
    if not ANNOTATIONS.is_file():
        raise FileNotFoundError(f"MOT17Labels.zip yok: {ANNOTATIONS}")
    if not torch.cuda.is_available() and not args.prepare_only:
        raise RuntimeError("CUDA GPU erişilemiyor; MOT17 takip ölçümü CPU'da başlatılmadı.")

    with zipfile.ZipFile(ANNOTATIONS) as labels:
        frame_count = SEQUENCE_LENGTHS[args.sequence]
        gt_name = f"train/{args.sequence}/gt/gt.txt"
        if gt_name not in labels.namelist():
            raise FileNotFoundError(f"MOT17 anotasyonu yok: {gt_name}")
        gt_text = labels.read(gt_name).decode("utf-8")
        info_name = f"train/{args.sequence}/seqinfo.ini"
        seqinfo = labels.read(info_name).decode("utf-8")
    ground_truth, ignored_regions = parse_mot_ground_truth(gt_text, args.sequence, frame_count)
    output_dir = OUTPUT_ROOT / args.sequence
    image_dir = output_dir / "images"
    image_paths = [image_dir / f"{i:06d}.jpg" for i in range(1, frame_count + 1)]
    if not all(path.is_file() for path in image_paths):
        with zipfile.ZipFile(RemoteRangeFile(IMAGE_ARCHIVE_URL, IMAGE_ARCHIVE_SIZE)) as archive:
            image_paths = extract_sequence(archive, args.sequence, frame_count, image_dir)

    first_image = cv2.imread(str(image_paths[0]))
    if first_image is None:
        raise ValueError(f"İlk MOT17 görüntüsü açılamadı: {image_paths[0]}")
    height, width = first_image.shape[:2]
    if len(ground_truth["frames"]) != len(image_paths):
        raise ValueError("Görüntü ve anotasyon kare sayıları uyuşmuyor.")
    ground_truth.update({"frame_width": width, "frame_height": height})
    manifest = {
        "source": "https://motchallenge.net/data/MOT17/",
        "sequence": args.sequence,
        "sequence_info": seqinfo,
        "frames": len(image_paths),
        "frame_size": [width, height],
        "class": "pedestrian",
        "gt_boxes": ground_truth["pedestrian_gt_boxes"],
        "gt_tracks": ground_truth["pedestrian_track_count"],
        "image_archive_size_bytes": IMAGE_ARCHIVE_SIZE,
        "full_image_archive_downloaded": False,
        "extraction_method": "HTTP Range requests; one sequence's ZIP members only",
    }
    (output_dir / "ground_truth.json").write_text(
        json.dumps(ground_truth, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "ignored_regions.json").write_text(
        json.dumps(ignored_regions, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if args.prepare_only:
        return

    weights = resolve_local_weights(args.model)
    if not weights.is_file():
        raise FileNotFoundError(f"Model ağırlığı yok: {weights}")
    model = YOLO(str(weights))
    ignored_by_frame = json.loads((output_dir / "ignored_regions.json").read_text())
    started = time.perf_counter()
    frames = []
    for frame_index, result in enumerate(
        model.track(
            source=str(image_dir),
            stream=True,
            classes=[0],
            device=0,
            quantize=16,
            imgsz=args.imgsz,
            conf=0.01,
            iou=0.5,
            agnostic_nms=True,
            tracker=str(ROOT / "tracker_config/bytetrack_traffic.yaml"),
            persist=True,
            verbose=False,
        )
    ):
        objects = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().tolist()
            ids = result.boxes.id.cpu().tolist() if result.boxes.id is not None else [None] * len(boxes)
            for bbox, track_id in zip(boxes, ids):
                if any(
                    box_intersection_over_detection(bbox, region) >= 0.5
                    for region in ignored_by_frame.get(str(frame_index), [])
                ):
                    continue
                objects.append(
                    {
                        "track_id": str(int(track_id)) if track_id is not None else None,
                        "class_name": "person",
                        "bbox_xyxy": bbox,
                    }
                )
        frames.append({"frame_index": frame_index, "objects": objects})
        if (frame_index + 1) % 100 == 0 or frame_index + 1 == len(image_paths):
            print(f"GPU takip: {frame_index + 1}/{len(image_paths)}", flush=True)
    elapsed = time.perf_counter() - started
    predictions = {
        "model": f"{args.model} + ByteTrack",
        "frame_width": width,
        "frame_height": height,
        "device": torch.cuda.get_device_name(0),
        "inference_seconds": round(elapsed, 3),
        "inference_fps": round(len(frames) / elapsed, 3),
        "imgsz": args.imgsz,
        "frames": frames,
    }
    output_suffix = "" if args.imgsz == 640 else f"_imgsz{args.imgsz}"
    (output_dir / f"predictions_{args.model}{output_suffix}.json").write_text(
        json.dumps(predictions, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / f"run_metadata_{args.model}{output_suffix}.json").write_text(
        json.dumps({key: value for key, value in predictions.items() if key != "frames"}, indent=2) + "\n"
    )
    print(
        f"Tahminler kaydedildi: {len(frames)} kare, "
        f"{predictions['inference_fps']} kare/sn, {predictions['device']}"
    )


if __name__ == "__main__":
    main()
