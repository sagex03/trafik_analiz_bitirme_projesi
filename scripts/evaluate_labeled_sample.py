"""Run a small, explicitly preliminary car/bus metric comparison."""

import json
from pathlib import Path

import torch
from ultralytics import RTDETR, YOLO


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "evaluation" / "traffic_video4_sample"
IMAGE_DIR = SAMPLE / "images"
LABEL_DIR = SAMPLE / "labels"
EVAL_TO_COCO = {0: 2, 1: 5, 2: 0, 3: 3, 4: 7}
COCO_TO_EVAL = {coco_id: eval_id for eval_id, coco_id in EVAL_TO_COCO.items()}
CLASS_NAMES = {0: "car", 1: "bus", 2: "person", 3: "motorcycle", 4: "truck"}
CLASS_SCOPES = json.loads((SAMPLE / "class_scopes.json").read_text(encoding="utf-8"))
CONFIDENCE_FOR_REPORT = 0.25
IOU_THRESHOLD = 0.50


def box_iou(a, b):
    """Intersection over union for xyxy boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0.0


def read_ground_truth(image_path):
    import cv2

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {image_path}")
    height, width = image.shape[:2]
    label_path = LABEL_DIR / f"{image_path.stem}.txt"
    ground_truth = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        class_id, cx, cy, bw, bh = map(float, line.split())
        ground_truth.append(
            {
                "class_id": int(class_id),
                "box": [
                    (cx - bw / 2) * width,
                    (cy - bh / 2) * height,
                    (cx + bw / 2) * width,
                    (cy + bh / 2) * height,
                ],
            }
        )
    return image, ground_truth


def match_predictions(image_names, ground_truth, predictions, class_id, min_confidence):
    """Match predictions greedily by score within each image and class."""
    filtered = [
        p for p in predictions
        if p["class_id"] == class_id and p["confidence"] >= min_confidence
    ]
    filtered.sort(key=lambda p: p["confidence"], reverse=True)
    matched = {name: set() for name in image_names}
    tp, fp, scores = [], [], []
    gt_total = sum(
        item["class_id"] == class_id
        for rows in ground_truth.values()
        for item in rows
    )
    for prediction in filtered:
        candidates = [
            (idx, item)
            for idx, item in enumerate(ground_truth[prediction["image"]])
            if item["class_id"] == class_id and idx not in matched[prediction["image"]]
        ]
        best_idx, best_iou = None, 0.0
        for idx, item in candidates:
            overlap = box_iou(prediction["box"], item["box"])
            if overlap > best_iou:
                best_idx, best_iou = idx, overlap
        is_true_positive = best_idx is not None and best_iou >= IOU_THRESHOLD
        if is_true_positive:
            matched[prediction["image"]].add(best_idx)
        tp.append(1 if is_true_positive else 0)
        fp.append(0 if is_true_positive else 1)
        scores.append(prediction["confidence"])
    return tp, fp, scores, gt_total


def average_precision_101(tp, fp, gt_total):
    """101-point interpolated AP at the configured IoU threshold."""
    if gt_total == 0:
        return None
    if not tp:
        return 0.0
    tp_cum, fp_cum = [], []
    for index in range(len(tp)):
        tp_cum.append(sum(tp[: index + 1]))
        fp_cum.append(sum(fp[: index + 1]))
    recalls = [value / gt_total for value in tp_cum]
    precisions = [t / (t + f) for t, f in zip(tp_cum, fp_cum)]
    sampled_precision = []
    for target_recall in [i / 100 for i in range(101)]:
        eligible = [p for r, p in zip(recalls, precisions) if r >= target_recall]
        sampled_precision.append(max(eligible, default=0.0))
    return sum(sampled_precision) / len(sampled_precision)


def evaluate_model(model_name, loader, image_paths, ground_truth, device):
    model = loader()
    predictions = []
    for image_path in image_paths:
        image, _ = read_ground_truth(image_path)
        result = model.predict(
            image,
            imgsz=640,
            conf=0.001,
            classes=sorted(COCO_TO_EVAL),
            device=device,
            verbose=False,
        )[0]
        if result.boxes is None:
            continue
        for box in result.boxes:
            coco_id = int(box.cls.item())
            if coco_id not in COCO_TO_EVAL:
                continue
            predictions.append(
                {
                    "image": image_path.name,
                    "class_id": COCO_TO_EVAL[coco_id],
                    "confidence": float(box.conf.item()),
                    "box": [float(v) for v in box.xyxy[0].tolist()],
                }
            )

    ap_by_class = {}
    per_class_at_threshold = {}
    for class_id, class_name in CLASS_NAMES.items():
        scoped_image_names = CLASS_SCOPES[class_name]
        scoped_ground_truth = {name: ground_truth[name] for name in scoped_image_names}
        scoped_predictions = [
            prediction for prediction in predictions
            if prediction["image"] in scoped_image_names
        ]
        tp_all, fp_all, _, gt_total = match_predictions(
            scoped_image_names, scoped_ground_truth, scoped_predictions, class_id, 0.001
        )
        ap_by_class[class_name] = average_precision_101(tp_all, fp_all, gt_total)

        tp, fp, _, _ = match_predictions(
            scoped_image_names, scoped_ground_truth, scoped_predictions,
            class_id, CONFIDENCE_FOR_REPORT
        )
        class_tp, class_fp = sum(tp), sum(fp)
        class_fn = gt_total - class_tp
        precision = class_tp / (class_tp + class_fp) if class_tp + class_fp else 0.0
        recall = class_tp / gt_total if gt_total else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class_at_threshold[class_name] = {
            "images": scoped_image_names,
            "ground_truth": gt_total,
            "tp": class_tp,
            "fp": class_fp,
            "fn": class_fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    car_bus_aps = [ap_by_class[name] for name in ("car", "bus") if ap_by_class[name] is not None]
    return {
        "model": model_name,
        "device": "RTX 2050" if device == 0 else "CPU",
        "image_count": len(image_paths),
        "ground_truth_count": sum(len(rows) for rows in ground_truth.values()),
        "iou_threshold": IOU_THRESHOLD,
        "car_bus_map50_preliminary": round(sum(car_bus_aps) / len(car_bus_aps), 4),
        "per_class_ap50_preliminary": {k: round(v, 4) if v is not None else None for k, v in ap_by_class.items()},
        "confidence_threshold": CONFIDENCE_FOR_REPORT,
        "precision_recall_f1_by_class": per_class_at_threshold,
        "scope_warning": "Her sınıf ayrı, hedef sınıfa özel kesitlerde ölçülür. 5 küçük kesit/10 etiketli nesne: proje geneli mAP değildir.",
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU görünmüyor. Bu betiği bilgisayarın normal terminalinde çalıştırın.")
    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"Örnek görüntü bulunamadı: {IMAGE_DIR}")
    ground_truth = {
        image_path.name: read_ground_truth(image_path)[1]
        for image_path in image_paths
    }
    device = 0
    print("GPU:", torch.cuda.get_device_name(device))
    results = [
        evaluate_model("YOLO26s", lambda: YOLO(ROOT / "yolo26s.pt"), image_paths, ground_truth, device),
        evaluate_model("RT-DETR-L", lambda: RTDETR(ROOT / "rtdetr-l.pt"), image_paths, ground_truth, device),
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    output_path = SAMPLE / "preliminary_metrics.json"
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
