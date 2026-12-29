"""Compare both project detectors on a fixed, labeled MIO-TCD traffic-camera holdout."""

import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "raw" / "mio_tcd"
IMAGE_ROOT = DATA_ROOT / "MIO-TCD-Localization" / "train"
GROUND_TRUTH_CSV = DATA_ROOT / "gt_train.csv"
OUTPUT_ROOT = ROOT / "data" / "evaluation" / "mio_tcd_subset"
CLASSES = {0: "car", 1: "bus", 2: "person", 3: "motorcycle", 4: "truck"}
SOURCE_TO_TARGET = {
    "car": 0,
    "bus": 1,
    "pedestrian": 2,
    "motorcycle": 3,
    "articulated_truck": 4,
    "pickup_truck": 4,
    "single_unit_truck": 4,
    "work_van": 4,
}
EXCLUDED_SOURCE_CLASSES = {
    "bicycle", "motorized_vehicle", "non-motorized_vehicle",
}
COCO_TO_TARGET = {2: 0, 5: 1, 0: 2, 3: 3, 7: 4}
IOU_THRESHOLD = 0.50
REPORT_CONFIDENCE = 0.25
SPLIT_SEED = 20261216
HOLDOUT_FRACTION = 0.20


def read_ground_truth(csv_path, image_root):
    """Read official MIO CSV labels and map native labels to project classes."""
    targets = defaultdict(list)
    ignore_boxes = defaultdict(list)
    source_counts = Counter()
    image_names = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        for line_number, row in enumerate(reader, 1):
            if len(row) != 6:
                raise ValueError(f"{csv_path.name}:{line_number}: 6 CSV alanı bekleniyor, {len(row)} bulundu.")
            stem, source_name, *coordinates = row
            source_name = source_name.strip().lower()
            source_counts[source_name] += 1
            try:
                x1, y1, x2, y2 = (float(value) for value in coordinates)
            except ValueError as error:
                raise ValueError(f"{csv_path.name}:{line_number}: kutu koordinatı sayı değil.") from error
            if not stem.strip() or not (x2 >= x1 and y2 >= y1):
                raise ValueError(f"{csv_path.name}:{line_number}: görüntü adı veya kutu geçersiz.")
            # MIO stores inclusive bottom-right pixel coordinates; convert to
            # continuous xyxy coordinates for the IoU implementation below.
            box = [x1, y1, x2 + 1.0, y2 + 1.0]
            image_names.add(stem.strip())
            if source_name in SOURCE_TO_TARGET:
                targets[stem.strip()].append({
                    "class_id": SOURCE_TO_TARGET[source_name], "box": box,
                })
            elif source_name in EXCLUDED_SOURCE_CLASSES:
                ignore_boxes[stem.strip()].append({"source_class": source_name, "box": box})
            else:
                raise ValueError(f"{csv_path.name}:{line_number}: bilinmeyen MIO sınıfı {source_name!r}.")

    all_names = sorted(image_names)
    missing = [name for name in all_names if not (image_root / f"{name}.jpg").is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} anotasyon görüntüsü bulunamadı; örnek: "
            + ", ".join(f"{name}.jpg" for name in missing[:5])
        )
    if not targets:
        raise ValueError("CSV içinde hedef sınıflardan nesne bulunamadı.")
    return all_names, dict(targets), dict(ignore_boxes), dict(source_counts)


def make_holdout(image_names, seed=SPLIT_SEED, fraction=HOLDOUT_FRACTION):
    """Create a repeatable image-disjoint project holdout from labeled train data."""
    if not 0 < fraction < 1:
        raise ValueError("Holdout oranı 0 ile 1 arasında olmalı.")
    shuffled = list(image_names)
    random.Random(seed).shuffle(shuffled)
    count = max(1, round(len(shuffled) * fraction))
    holdout = set(shuffled[:count])
    return sorted(holdout), sorted(set(image_names) - holdout)


def box_iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def average_precision_101(true_positives, false_positives, ground_truth_count):
    if ground_truth_count == 0:
        return None
    if not true_positives:
        return 0.0
    cumulative_tp = cumulative_fp = 0
    points = []
    for hit, false_alarm in zip(true_positives, false_positives):
        cumulative_tp += hit
        cumulative_fp += false_alarm
        recall = cumulative_tp / ground_truth_count
        precision = cumulative_tp / (cumulative_tp + cumulative_fp)
        points.append((recall, precision))
    return sum(
        max((precision for recall, precision in points if recall >= target), default=0.0)
        for target in (index / 100 for index in range(101))
    ) / 101


def score_class(image_names, ground_truth, ignored_regions, predictions, class_id, confidence_threshold):
    selected = sorted(
        (row for row in predictions
         if row["class_id"] == class_id and row["confidence"] >= confidence_threshold),
        key=lambda row: row["confidence"], reverse=True,
    )
    used = {name: set() for name in image_names}
    target_count = sum(
        row["class_id"] == class_id
        for name in image_names for row in ground_truth.get(name, [])
    )
    tp, fp = [], []
    ignored_prediction_count = 0
    for prediction in selected:
        image_name = prediction["image"]
        candidates = [
            (index, row) for index, row in enumerate(ground_truth.get(image_name, []))
            if row["class_id"] == class_id and index not in used[image_name]
        ]
        best_iou, best_index = max(
            ((box_iou(prediction["box"], row["box"]), index) for index, row in candidates),
            default=(0.0, None),
        )
        if best_index is not None and best_iou >= IOU_THRESHOLD:
            used[image_name].add(best_index)
            tp.append(1)
            fp.append(0)
            continue

        # Tiny/uncertain native MIO motorized-vehicle labels are explicitly
        # treated as ignore regions so target detections on them are not false alarms.
        ignore_iou = max(
            (box_iou(prediction["box"], region["box"])
             for region in ignored_regions.get(image_name, [])
             if region["source_class"] == "motorized_vehicle"
             and class_id in {0, 1, 4}),
            default=0.0,
        )
        if ignore_iou >= IOU_THRESHOLD:
            ignored_prediction_count += 1
            continue
        tp.append(0)
        fp.append(1)

    return tp, fp, target_count, ignored_prediction_count


def evaluate_detector(model_name, weights, model_type, image_names, ground_truth, ignored_regions,
                      device, max_images=None, batch_size=4, imgsz=640):
    model = model_type(str(weights))
    selected_names = image_names[:max_images] if max_images else image_names
    paths = [IMAGE_ROOT / f"{name}.jpg" for name in selected_names]
    predictions = []
    inference_started = time.perf_counter()
    processed = 0
    for offset in range(0, len(paths), batch_size):
        image_batch = paths[offset:offset + batch_size]
        result_stream = model.predict(
            source=[str(path) for path in image_batch],
            stream=True,
            batch=len(image_batch),
            imgsz=imgsz,
            conf=0.001,
            classes=sorted(COCO_TO_TARGET),
            device=device,
            quantize=16,
            rect=False,
            verbose=False,
        )
        batch_processed = 0
        for path, result in zip(image_batch, result_stream):
            if result.boxes is not None:
                for box in result.boxes:
                    source_class = int(box.cls.item())
                    if source_class not in COCO_TO_TARGET:
                        continue
                    predictions.append({
                        "image": path.stem,
                        "class_id": COCO_TO_TARGET[source_class],
                        "confidence": float(box.conf.item()),
                        "box": [float(value) for value in box.xyxy[0].tolist()],
                    })
            processed += 1
            batch_processed += 1
            if processed % 1000 == 0 or processed == len(paths):
                print(f"{model_name}: {processed}/{len(paths)} görüntü", flush=True)
        if batch_processed != len(image_batch):
            raise RuntimeError(
                f"{model_name}: {len(image_batch)} görüntüden yalnız {batch_processed} sonuç döndü."
            )

    inference_elapsed = time.perf_counter() - inference_started
    metrics_by_class, aps = {}, []
    ignore_totals = 0
    for class_id, class_name in CLASSES.items():
        tp, fp, gt_count, ignored_count = score_class(
            selected_names, ground_truth, ignored_regions, predictions, class_id, 0.001
        )
        ap = average_precision_101(tp, fp, gt_count)
        if ap is not None:
            aps.append(ap)
        report_tp, report_fp, _, report_ignored = score_class(
            selected_names, ground_truth, ignored_regions, predictions,
            class_id, REPORT_CONFIDENCE,
        )
        true_positive, false_positive = sum(report_tp), sum(report_fp)
        false_negative = gt_count - true_positive
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / gt_count if gt_count else 0.0
        metrics_by_class[class_name] = {
            "ground_truth": gt_count,
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
            "ignored_predictions_over_motorized_vehicle": report_ignored,
            "precision_at_025": precision,
            "recall_at_025": recall,
            "f1_at_025": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "ap50": ap,
        }
        ignore_totals += ignored_count
    return {
        "model": model_name,
        "weights": weights.name,
        "imgsz": imgsz,
        "images": len(selected_names),
        "predictions": len(predictions),
        "map50": sum(aps) / len(aps) if aps else None,
        "iou_threshold": IOU_THRESHOLD,
        "confidence_threshold_for_prf": REPORT_CONFIDENCE,
        "ignored_predictions_over_motorized_vehicle_at_ap_confidence": ignore_totals,
        "per_class": metrics_by_class,
        "inference_seconds": round(inference_elapsed, 2),
        "inference_images_per_second": round(len(paths) / inference_elapsed, 3) if inference_elapsed else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="İlk N holdout görüntüsünde pilot; final ölçümde kullanmayın.")
    parser.add_argument("--batch", type=int, default=4, help="GPU tahmin grubu (varsayılan 4).")
    parser.add_argument("--imgsz", type=int, choices=(640, 960, 1280), default=640,
                        help="Model giriş boyutu; varsayılan 640.")
    parser.add_argument("--model", choices=("both", "yolo26s", "rtdetr-l"), default="both",
                        help="Karşılaştırılacak model; varsayılan iki model.")
    parser.add_argument("--validate-only", action="store_true", help="Etiket ve dosya kapsamını denetle; GPU metriği çalıştırma.")
    args = parser.parse_args()
    if not GROUND_TRUTH_CSV.is_file():
        raise SystemExit(f"Resmî ground-truth yok: {GROUND_TRUTH_CSV}")
    if not IMAGE_ROOT.is_dir():
        raise SystemExit(f"Eğitim görüntü klasörü yok: {IMAGE_ROOT}; MIO-TCD arşivini önce çıkarın.")
    image_names, ground_truth, ignored_regions, source_counts = read_ground_truth(
        GROUND_TRUTH_CSV, IMAGE_ROOT
    )
    holdout_names, calibration_names = make_holdout(image_names)
    if args.limit:
        if args.limit < 1:
            raise SystemExit("--limit en az 1 olmalı.")
        holdout_names = holdout_names[:args.limit]
    present_class_ids = {
        row["class_id"] for image in holdout_names for row in ground_truth.get(image, [])
    }
    missing_classes = [name for class_id, name in CLASSES.items()
                       if class_id not in present_class_ids]
    if missing_classes and not args.limit:
        raise SystemExit("Tam holdout'ta proje sınıfı eksik: " + ", ".join(missing_classes))
    if missing_classes:
        print("Pilot örneklemde bulunmayan sınıflar:", ", ".join(missing_classes), flush=True)
    counts = Counter(
        CLASSES[row["class_id"]]
        for image in holdout_names for row in ground_truth.get(image, [])
    )
    print(f"MIO-TCD train kaynak görüntüleri: {len(image_names)}; sabit holdout: {len(holdout_names)}; "
          f"kalibrasyon havuzu: {len(calibration_names)}", flush=True)
    print("Holdout hedef kutuları:", dict(counts), flush=True)
    if args.validate_only:
        return

    import torch
    from ultralytics import RTDETR, YOLO
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU görünmüyor; değerlendirme CPU'ya düşürülmeyecek.")
    all_models = (
        ("YOLO26s", ROOT / "yolo26s.pt", YOLO),
        ("RT-DETR-L", ROOT / "rtdetr-l.pt", RTDETR),
    )
    model_filter = {"yolo26s": "YOLO26s", "rtdetr-l": "RT-DETR-L"}.get(args.model)
    models = tuple(item for item in all_models if model_filter is None or item[0] == model_filter)
    missing_weights = [str(path) for _, path, _ in models if not path.is_file()]
    if missing_weights:
        raise SystemExit("Yerel model ağırlığı eksik; otomatik indirme yapılmadı: " + ", ".join(missing_weights))
    outputs = []
    device_name = torch.cuda.get_device_name(0)
    print(f"CUDA GPU: {device_name} | quantize=16 (FP16) | imgsz={args.imgsz} | batch={args.batch}", flush=True)
    for name, weights, model_type in models:
        outputs.append(evaluate_detector(
            name, weights, model_type, holdout_names, ground_truth, ignored_regions,
            device=0, max_images=args.limit, batch_size=args.batch, imgsz=args.imgsz,
        ))
    report = {
        "dataset": "MIO-TCD Localization; official labeled train images, fixed project holdout",
        "official_test_split_used": False,
        "source_annotation_rows": sum(source_counts.values()),
        "official_train_images_with_labels": len(image_names),
        "holdout_images": len(holdout_names),
        "calibration_pool_images": len(calibration_names),
        "split_seed": SPLIT_SEED,
        "holdout_fraction": HOLDOUT_FRACTION,
        "inference_imgsz": args.imgsz,
        "model_selection": args.model,
        "device": device_name,
        "target_classes": list(CLASSES.values()),
        "label_mapping": {
            "car": "car", "bus": "bus", "person": "pedestrian", "motorcycle": "motorcycle",
            "truck": ["articulated_truck", "pickup_truck", "single_unit_truck", "work_van"],
        },
        "excluded_native_classes_from_target_ground_truth": sorted(EXCLUDED_SOURCE_CLASSES),
        "motorized_vehicle_ignore_semantics": "For car, bus, and truck only, predictions overlapping an unclassified MIO motorized_vehicle box at IoU >= 0.50 are ignored, following the official small-object convention. Motorcycle and person predictions are not ignored by this rule.",
        "method": "Greedy class-wise IoU=0.50; AP uses 101-point interpolation; P/R/F1 use confidence=0.25.",
        "limitations": [
            "The official MIO-TCD test split is not used; the fixed project holdout is drawn from official labeled train images.",
            "The holdout is image-disjoint but source camera/video grouping is not provided in the public annotation CSV.",
            "The dataset's motorcycle boxes are used as published; whether every rider is included by the native annotation convention must be visually audited.",
            "This external dataset measures traffic-camera object detection, not tracking or risk-event accuracy.",
        ],
        "results": outputs,
    }
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.limit:
        output_name = f"model_comparison_pilot_{args.limit}_imgsz_{args.imgsz}_{args.model}.json"
    elif args.imgsz == 640 and args.model == "both":
        output_name = "model_comparison.json"
    else:
        output_name = f"model_comparison_imgsz_{args.imgsz}_{args.model}.json"
    output_path = OUTPUT_ROOT / output_name
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Kaydedildi:", output_path)


if __name__ == "__main__":
    main()
