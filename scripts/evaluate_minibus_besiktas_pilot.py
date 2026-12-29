"""Check selected Beşiktaş holdout targets; this is not exhaustive detection AP."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/evaluation/minibus_besiktas_pilot/reference.json"
FRAMES = ROOT / "data/training/minibus/holdout/besiktas_akcam"
CLASS_NAMES = {"person", "car", "motorcycle", "bus", "truck", "bicycle",
               "cat", "bird", "dog", "minibus"}
SOURCE_CLASSES = {"2-wheelers", "cargo van", "jeep", "sedan", "suv", "tricycle",
                  "utility vehicle", "van"}
CAR_ALIASES = {"sedan": "car", "suv": "car", "jeep": "car"}


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w*h
    return w*h/union if union else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "yolo26s.pt")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Model ağırlığı bulunamadı.")
    if not torch.cuda.is_available():
        parser.error("CUDA erişimi yok.")
    truth = json.loads(REFERENCE.read_text())
    model = YOLO(str(args.weights))
    classes = [i for i, label in model.names.items() if label in CLASS_NAMES | SOURCE_CLASSES]
    results = []
    for filename, targets in truth["frames"].items():
        path = FRAMES / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != truth["images_sha256"][filename]:
            raise ValueError(f"Test karesi değişmiş: {filename}")
        image = model.predict(str(path), imgsz=640, device=0, classes=classes,
                              conf=0.05, iou=0.5, agnostic_nms=True, verbose=False)[0]
        predictions = [(model.names[int(box.cls.item())], box.xyxy[0].tolist(), box.conf.item())
                       for box in image.boxes]
        edges = sorted(((iou(box, target["bbox_xyxy"]), ti, pi)
                        for ti, target in enumerate(targets)
                        for pi, (_, box, _) in enumerate(predictions)), reverse=True)
        matches = {}
        used_predictions = set()
        for overlap, ti, pi in edges:
            if overlap < 0.5:
                break
            if ti not in matches and pi not in used_predictions:
                label, _, confidence = predictions[pi]
                matches[ti] = {"predicted_class": CAR_ALIASES.get(label, label), "iou": round(overlap, 3),
                               "confidence": round(confidence, 3)}
                used_predictions.add(pi)
        for ti, target in enumerate(targets):
            results.append({"frame": filename, "reference": target["identity"],
                            "expected_class": target["class"],
                            **matches.get(ti, {"predicted_class": None})})
    print(json.dumps({
        "scope": truth["scope"], "device": torch.cuda.get_device_name(0),
        "weights": args.weights.name,
        "supports_minibus": "minibus" in model.names.values(),
        "minibus_target_predictions": dict(Counter(
            row["predicted_class"] or "missed" for row in results if row["expected_class"] == "minibus"
        )), "results": results,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
