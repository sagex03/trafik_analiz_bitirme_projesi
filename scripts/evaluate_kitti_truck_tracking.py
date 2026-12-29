"""Truck-only tracking diagnostic on official KITTI training sequences.

Uses byte ranges to extract selected sequences, never the entire 15.8 GB ZIP.
This is a project diagnostic; KITTI's official leaderboard scores car/person.
"""

import argparse
import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO, RTDETR

from prepare_ua_detrac_tracking import RemoteRangeFile
from evaluate_tracking_sample import evaluate_tracking
from detector_weights import MODEL_KEYS, resolve_local_weights

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data/raw/kitti_tracking/data_tracking_label_2.zip"
IMAGES_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_image_2.zip"
IMAGES_BYTES = 15_813_146_295
OUT = ROOT / "data/evaluation/kitti_tracking"


def overlap(box, region, iou=False):
    intersection = max(0, min(box[2], region[2]) - max(box[0], region[0])) * max(
        0, min(box[3], region[3]) - max(box[1], region[1]))
    area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    if iou:
        area += max(0, region[2] - region[0]) * max(0, region[3] - region[1]) - intersection
    return intersection / area if area else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", choices=["0001", "0006"], required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--model", choices=MODEL_KEYS, default="yolo26s")
    args = parser.parse_args()
    if not args.prepare_only and not torch.cuda.is_available():
        raise RuntimeError("CUDA erişilemiyor; değerlendirme CPU'da başlatılmadı.")
    with zipfile.ZipFile(LABELS) as archive:
        text = archive.read(f"training/label_02/{args.sequence}.txt").decode()
    rows = [line.split() for line in text.splitlines() if line.strip()]
    count = max(int(row[0]) for row in rows) + 1
    gt = {index: [] for index in range(count)}
    ignored = {index: [] for index in range(count)}
    for row in rows:
        index, identity, label = int(row[0]), row[1], row[2]
        box = list(map(float, row[6:10]))
        if label == "Truck":
            gt[index].append({"track_id": identity, "class_name": "truck", "bbox_xyxy": box})
        elif label == "DontCare":
            ignored[index].append(box)
    output = OUT / args.sequence
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    expected = [image_dir / f"{index:06d}.png" for index in range(count)]
    if any(not image.is_file() for image in expected):
        remote = RemoteRangeFile(IMAGES_URL, IMAGES_BYTES)
        try:
            with zipfile.ZipFile(remote) as archive:
                prefix = f"training/image_02/{args.sequence}/"
                names = sorted(name for name in archive.namelist() if name.startswith(prefix) and name.endswith('.png'))
                if len(names) != count:
                    raise ValueError(f"Görüntü/etiket kare sayıları farklı: {len(names)}/{count}")
                # Fetch four disjoint ranges concurrently, bounded to one small
                # batch. ZIP extraction remains sequential and checks each CRC.
                def prefetch(batch):
                    blocks = set()
                    for member, target in batch:
                        if target.is_file():
                            continue
                        info = archive.getinfo(member)
                        first = info.header_offset // remote.block_size * remote.block_size
                        # Local filename and extra fields are each <=65535 bytes.
                        end = min(IMAGES_BYTES, info.header_offset + info.compress_size + 30 + 2 * 65535)
                        blocks.update(range(first, end, remote.block_size))
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        pending = {
                            pool.submit(remote._fetch, start, min(IMAGES_BYTES, start + remote.block_size)): start
                            for start in blocks if start not in remote.cache
                        }
                        for future in as_completed(pending):
                            remote.cache[pending[future]] = future.result()
                for index, (name, path) in enumerate(zip(names, expected), 1):
                    if (index - 1) % 32 == 0:
                        remote.cache.clear()
                        prefetch(list(zip(names, expected))[index - 1:index - 1 + 32])
                    if Path(name).name != path.name:
                        raise ValueError("Görüntü sıra numarası beklenenle eşleşmedi.")
                    if not path.is_file():
                        data = archive.read(name)  # ZIP CRC validates each member.
                        temporary = path.with_suffix('.png.tmp')
                        temporary.write_bytes(data)
                        temporary.replace(path)
                    if index % 32 == 0 or index == count:
                        print(f"{args.sequence}: görüntü {index}/{count}", flush=True)
        finally:
            remote.close()
    dimensions = set()
    for path in expected:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Görüntü açılamadı: {path}")
        dimensions.add(tuple(image.shape[:2]))
    if len(dimensions) != 1:
        raise ValueError("Sekans içinde görüntü boyutu değişti.")
    height, width = next(iter(dimensions))
    ground_truth = {
        "video": f"KITTI-{args.sequence}", "evaluated_classes": ["truck"],
        "frame_width": width, "frame_height": height,
        "frames": [{"frame_index": i, "objects": gt[i]} for i in range(count)],
    }
    manifest = {
        "source": "https://www.cvlibs.net/datasets/kitti/eval_tracking.php",
        "split": "official training", "sequence": args.sequence,
        "frames": count, "frame_size": [width, height],
        "truck_tracks": len({item['track_id'] for items in gt.values() for item in items}),
        "truck_boxes": sum(map(len, gt.values())),
        "labels_zip_sha256": hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        "image_archive_url": IMAGES_URL, "image_archive_bytes": IMAGES_BYTES,
        "full_image_archive_downloaded": False,
        "protocol": "All Truck boxes including truncated/occluded ones; no height filter. DontCare prediction IoA>=0.5 ignored only if no truck GT IoU>=0.5. Other classes excluded. Project protocol, not official KITTI leaderboard.",
        "limitations": "Onboard moving camera, 4 truck tracks across two selected train sequences; not a fixed traffic-camera test or a full KITTI benchmark.",
    }
    for name, payload in [("ground_truth.json", ground_truth), ("manifest.json", manifest)]:
        (output/name).write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(manifest), flush=True)
    if args.prepare_only:
        return
    weights = resolve_local_weights(args.model)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = (RTDETR if args.model == "rtdetr-l" else YOLO)(str(weights))
    truck_ids = [index for index, label in model.names.items() if label == "truck"]
    started = time.perf_counter()
    frames = []
    for index, result in enumerate(model.track(
        source=str(image_dir), stream=True, classes=truck_ids, device=0, quantize=16,
        imgsz=640, conf=0.01, iou=0.5, agnostic_nms=True,
        tracker=str(ROOT / "tracker_config/bytetrack_traffic.yaml"), persist=True, verbose=False,
    )):
        if index >= count:
            raise ValueError("Beklenenden fazla kare işlendi.")
        objects = []
        if result.boxes is not None and result.boxes.id is not None:
            for box, identity in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.id.cpu().tolist()):
                matches_truck = any(overlap(box, item['bbox_xyxy'], iou=True) >= 0.5 for item in gt[index])
                if not matches_truck and any(overlap(box, region) >= 0.5 for region in ignored[index]):
                    continue
                objects.append({"track_id": str(int(identity)), "class_name": "truck", "bbox_xyxy": box})
        frames.append({"frame_index": index, "objects": objects})
    elapsed = time.perf_counter() - started
    if len(frames) != count:
        raise ValueError("Tahmin kare sayısı etiketlerle eşleşmedi.")
    predictions = {"model": f"{args.model} + ByteTrack", "frames": frames,
                   "frame_width": width, "frame_height": height,
                   "device": torch.cuda.get_device_name(0), "imgsz": 640,
                   "inference_seconds": elapsed, "inference_fps": count/elapsed}
    metrics = evaluate_tracking(ground_truth, predictions)
    for name, payload in [(f"predictions_{args.model}.json", predictions), (f"tracking_metrics_{args.model}.json", metrics)]:
        (output/name).write_text(json.dumps(payload, indent=2) + '\n')
    (output / f"run_metadata_{args.model}.json").write_text(json.dumps(
        {key: value for key, value in predictions.items() if key != "frames"}, indent=2) + "\n")
    print(json.dumps({"sequence": args.sequence, "IDF1": metrics['overall']['IDF1'],
                      "HOTA": metrics['hota']['per_class']['truck']['HOTA'],
                      "fps": predictions['inference_fps']}), flush=True)


if __name__ == "__main__":
    main()
