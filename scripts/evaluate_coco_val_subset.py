"""Compare the project's YOLO and RT-DETR detectors on the same COCO val subset."""

import json
from pathlib import Path

import torch
from ultralytics import RTDETR, YOLO


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "evaluation" / "coco_val2017_subset"
TARGET_CLASSES = (0, 2, 3, 5, 7)  # COCO: person, car, motorcycle, bus, truck
MODELS = (
    ("YOLO26s", ROOT / "yolo26s.pt", YOLO),
    ("RT-DETR-L", ROOT / "rtdetr-l.pt", RTDETR),
)


def evaluate_model(name, weights, model_class, device_name):
    model = model_class(weights)
    metrics = model.val(
        data=str(DATA / "data.yaml"),
        imgsz=640,
        batch=4,
        device=0,
        classes=list(TARGET_CLASSES),
        workers=4,
        project=str(ROOT / "runs" / "coco_val_subset"),
        name=name.lower().replace(" ", "_"),
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    box_metrics = metrics.box
    ap50_by_class = {
        str(class_id): round(float(ap), 6)
        for class_id, ap in zip(box_metrics.ap_class_index, box_metrics.ap50)
    }
    speed = {key: round(float(value), 4) for key, value in metrics.speed.items()}
    inference_fps = (
        round(1000.0 / speed["inference"], 3) if speed.get("inference", 0) else None
    )
    return {
        "model": name,
        "weights": str(weights.name),
        "device": device_name,
        "images": len(list((DATA / "images" / "val2017").glob("*.jpg"))),
        "ground_truth_classes_coco_ids": [int(class_id) for class_id in box_metrics.ap_class_index],
        "mAP50_project_classes": round(float(box_metrics.map50), 6),
        "mAP50_95_project_classes": round(float(box_metrics.map), 6),
        "per_class_AP50_coco_id": ap50_by_class,
        "mean_precision": round(float(box_metrics.mp), 6),
        "mean_recall": round(float(box_metrics.mr), 6),
        "inference_speed_ms_per_image": speed.get("inference"),
        "inference_fps": inference_fps,
        "speed_components_ms_per_image": speed,
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU görünmüyor; uygulamanın çalıştığı normal ortamda yeniden deneyin.")
    for _, weights, _ in MODELS:
        if not weights.exists():
            raise FileNotFoundError(f"Model dosyası bulunamadı: {weights}")
    manifest_path = DATA / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Değerlendirme verisi yok: {manifest_path}. Önce scripts/prepare_coco_val_subset.py çalıştırın."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    device_name = torch.cuda.get_device_name(0)
    results = [
        evaluate_model(name, weights, model_class, device_name)
        for name, weights, model_class in MODELS
    ]
    report = {
        "benchmark": "COCO 2017 val2017 stratified subset",
        "metric": "Ultralytics COCO mAP@50, IoU=0.50",
        "target_classes": manifest["sampling"]["target_names"],
        "image_count": manifest["image_count"],
        "target_object_counts": manifest["target_object_counts"],
        "sampling_limitations": manifest["limitations"],
        "results": results,
    }
    output = DATA / "model_comparison.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
