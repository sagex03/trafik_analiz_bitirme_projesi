"""Evaluate both detectors on one exhaustively annotated five-class frame set.

The evaluator intentionally refuses class-scoped or auto-proposed labels. A
human review manifest must affirm that every target object in every listed
frame was checked before any accuracy metric is emitted.
"""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "evaluation" / "traffic_video4_common"
MANIFEST = DATASET / "manifest.json"
REVIEW = DATASET / "annotation_review.json"
LABEL_DIR = DATASET / "labels"
CLASSES = {0: "car", 1: "bus", 2: "person", 3: "motorcycle", 4: "truck"}
EVAL_TO_COCO = {0: 2, 1: 5, 2: 0, 3: 3, 4: 7}
COCO_TO_EVAL = {v: k for k, v in EVAL_TO_COCO.items()}
IOU_THRESHOLD = 0.50
REPORT_CONFIDENCE = 0.25


def read_reviewed_annotations(cv2):
    """Validate the common-scope human review declaration and all labels."""
    if not REVIEW.is_file():
        raise ValueError(f"Etiket inceleme bildirimi yok: {REVIEW}")
    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    if review.get("labels_complete") is not True or review.get("human_reviewed") is not True:
        raise ValueError("Etiketler tamamlanmış ve insan tarafından gözden geçirilmiş olarak işaretli değil.")
    if not str(review.get("reviewer", "")).strip():
        raise ValueError("annotation_review.json içinde reviewer alanı doldurulmalı.")
    if review.get("scope_classes") != list(CLASSES.values()):
        raise ValueError(f"scope_classes tam olarak {list(CLASSES.values())} olmalı.")
    if review.get("annotation_source") != "human":
        raise ValueError("annotation_source='human' olmalı; model önerileri tek başına yer-gerçeği değildir.")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    samples = manifest.get("samples", [])
    if not samples:
        raise ValueError("manifest.json içinde değerlendirme karesi yok.")
    audited = review.get("frames", {})
    expected_names = {Path(item["image"]).name for item in samples}
    if set(audited) != expected_names:
        raise ValueError("Her örnek kare için bir frames kaydı olmalı; eksik/fazla kare var.")

    image_paths, ground_truth = [], {}
    for sample in samples:
        image_path = DATASET / sample["image"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Görüntü okunamadı: {image_path}")
        height, width = image.shape[:2]
        name = image_path.name
        frame_audit = audited[name]
        if frame_audit.get("fully_annotated") is not True:
            raise ValueError(f"{name}: fully_annotated=true onayı yok.")
        label_path = LABEL_DIR / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise ValueError(f"Etiket dosyası eksik: {label_path}")
        rows = []
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"{label_path.name}:{line_number}: YOLO etiketi 5 alan içermeli.")
            values = [float(value) for value in parts]
            class_id = int(values[0])
            cx, cy, bw, bh = values[1:]
            if values[0] != class_id or class_id not in CLASSES:
                raise ValueError(f"{label_path.name}:{line_number}: geçersiz sınıf ID.")
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                raise ValueError(f"{label_path.name}:{line_number}: koordinatlar normalize YOLO biçiminde değil.")
            rows.append({"class_id": class_id, "box": [(cx-bw/2)*width, (cy-bh/2)*height,
                                                            (cx+bw/2)*width, (cy+bh/2)*height]})
        image_paths.append(image_path)
        ground_truth[name] = rows
    missing_classes = [class_name for class_id, class_name in CLASSES.items()
                       if not any(row["class_id"] == class_id
                                  for rows in ground_truth.values() for row in rows)]
    if missing_classes:
        raise ValueError("Ortak kapsamda örneği bulunmayan sınıflar var: " + ", ".join(missing_classes))
    return image_paths, ground_truth


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2-x1) * max(0.0, y2-y1)
    area_a = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    area_b = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_class(image_paths, ground_truth, predictions, class_id, min_confidence):
    names = [path.name for path in image_paths]
    selected = sorted((p for p in predictions if p["class_id"] == class_id and
                       p["confidence"] >= min_confidence), key=lambda p: p["confidence"], reverse=True)
    used = {name: set() for name in names}
    tp, fp, scores = [], [], []
    gt_count = sum(row["class_id"] == class_id for rows in ground_truth.values() for row in rows)
    for pred in selected:
        candidates = [(i, row) for i, row in enumerate(ground_truth[pred["image"]])
                      if row["class_id"] == class_id and i not in used[pred["image"]]]
        best = max(((box_iou(pred["box"], row["box"]), i) for i, row in candidates), default=(0.0, None))
        hit = best[1] is not None and best[0] >= IOU_THRESHOLD
        if hit:
            used[pred["image"]].add(best[1])
        tp.append(int(hit))
        fp.append(int(not hit))
        scores.append(pred["confidence"])
    return tp, fp, scores, gt_count


def ap_101(tp, fp, gt_count):
    if gt_count == 0:
        return None
    if not tp:
        return 0.0
    tp_sum = fp_sum = 0
    points = []
    for hit, miss in zip(tp, fp):
        tp_sum += hit
        fp_sum += miss
        points.append((tp_sum / gt_count, tp_sum / (tp_sum + fp_sum)))
    return sum(max((precision for recall, precision in points if recall >= target), default=0.0)
               for target in (n / 100 for n in range(101))) / 101


def evaluate_model(name, weights, image_paths, ground_truth, device, YOLO, RTDETR):
    model = YOLO(weights) if name == "YOLO26s" else RTDETR(weights)
    predictions = []
    for image_path in image_paths:
        result = model.predict(str(image_path), imgsz=640, conf=0.001,
                               classes=sorted(COCO_TO_EVAL), device=device, verbose=False)[0]
        if result.boxes is None:
            continue
        for box in result.boxes:
            coco_id = int(box.cls.item())
            if coco_id in COCO_TO_EVAL:
                predictions.append({"image": image_path.name, "class_id": COCO_TO_EVAL[coco_id],
                                    "confidence": float(box.conf.item()),
                                    "box": [float(v) for v in box.xyxy[0].tolist()]})
    per_class, aps = {}, []
    for class_id, class_name in CLASSES.items():
        tp_all, fp_all, _, gt_count = match_class(image_paths, ground_truth, predictions, class_id, 0.001)
        ap = ap_101(tp_all, fp_all, gt_count)
        if ap is not None:
            aps.append(ap)
        tp, fp, _, _ = match_class(image_paths, ground_truth, predictions, class_id, REPORT_CONFIDENCE)
        true_positive, false_positive = sum(tp), sum(fp)
        false_negative = gt_count - true_positive
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0
        recall = true_positive / gt_count if gt_count else 0
        per_class[class_name] = {"ground_truth": gt_count, "tp": true_positive, "fp": false_positive,
                                 "fn": false_negative, "precision_at_025": precision,
                                 "recall_at_025": recall,
                                 "f1_at_025": 2*precision*recall/(precision+recall) if precision+recall else 0,
                                 "ap50": ap}
    return {"model": name, "weights": str(weights), "map50": sum(aps)/len(aps) if aps else None,
            "confidence_threshold_for_prf": REPORT_CONFIDENCE, "iou_threshold": IOU_THRESHOLD,
            "per_class": per_class}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Etiket kapsamını doğrula; metrik üretme.")
    args = parser.parse_args()
    try:
        import cv2
        image_paths, ground_truth = read_reviewed_annotations(cv2)
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        raise SystemExit(f"DEĞERLENDİRME DURDURULDU: {error}")
    print(f"Etiket kapsamı geçerli: {len(image_paths)} ortak kare, "
          f"{sum(len(rows) for rows in ground_truth.values())} elle gözden geçirilmiş kutu.")
    if args.validate_only:
        return
    import torch
    from ultralytics import RTDETR, YOLO
    if not torch.cuda.is_available():
        raise SystemExit("GPU yok; ölçüm CPU'ya düşmeyecek. Normal terminalde CUDA erişimini düzeltin.")
    for weights in (ROOT / "yolo26s.pt", ROOT / "rtdetr-l.pt"):
        if not weights.is_file():
            raise SystemExit(f"Model ağırlığı bulunamadı: {weights}. Otomatik indirme yapılmadı.")
    device = 0
    results = [
        evaluate_model("YOLO26s", ROOT / "yolo26s.pt", image_paths, ground_truth, device, YOLO, RTDETR),
        evaluate_model("RT-DETR-L", ROOT / "rtdetr-l.pt", image_paths, ground_truth, device, YOLO, RTDETR),
    ]
    report = {"dataset": str(DATASET.relative_to(ROOT)), "images": len(image_paths),
              "human_reviewed_boxes": sum(len(rows) for rows in ground_truth.values()),
              "device": torch.cuda.get_device_name(device), "scope_classes": list(CLASSES.values()),
              "method": "AP50: IoU 0.50, 101-point interpolation; P/R/F1: confidence 0.25.",
              "results": results}
    output = DATASET / "common_five_class_metrics.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Kaydedildi:", output)


if __name__ == "__main__":
    main()
