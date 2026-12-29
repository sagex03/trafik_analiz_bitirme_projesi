"""Evaluate a minibüs label refinement using the frozen YOLO26s backbone."""
from collections import Counter
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from evaluate_minibus_besiktas_pilot import (
    CLASS_NAMES, FRAMES, REFERENCE, iou,
)
from evaluate_mio_tcd import IMAGE_ROOT

ROOT = Path(__file__).resolve().parents[1]
REPORTS = REFERENCE.parent
FIXED = ROOT / "data/training/minibus/fixed_camera"
WEIGHTS = ROOT / "yolo26s.pt"
ELIGIBLE = {"car", "bus", "truck"}
SIZE = 160


def crop(frame, box):
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]
    x1, x2 = max(0, int(x1)), min(w, int(np.ceil(x2)))
    y1, y2 = max(0, int(y1)), min(h, int(np.ceil(y2)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid crop: {box}")
    roi = frame[y1:y2, x1:x2]
    return cv2.resize(roi, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


@torch.inference_mode()
def features(crops, backbone, device, variant):
    batches = []
    for index in range(0, len(crops), 32):
        rgb = np.ascontiguousarray(np.asarray(crops[index:index+32])[..., ::-1])
        x = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255
        stages = []
        for layer_index, layer in enumerate(backbone):
            x = layer(x)
            layers = (4, 6) if variant == "base" else (4, 6, 8, 10)
            if layer_index in layers:
                grid = F.adaptive_avg_pool2d(x, (3, 3)).flatten(1)
                stages.append(F.normalize(grid))
        batches.append(torch.cat(stages, dim=1).cpu())
    return torch.cat(batches)


def detect_crops(detector, directory, objects):
    grouped = {}
    for row in objects:
        grouped.setdefault(row["frame"], []).append(row)
    rows, crops = [], []
    ids = [i for i, name in detector.names.items() if name in CLASS_NAMES]
    for name, references in grouped.items():
        frame = cv2.imread(str(directory / name))
        prediction = detector.predict(frame, imgsz=640, device=0, classes=ids,
                                      conf=0.05, iou=0.5, agnostic_nms=True,
                                      verbose=False)[0]
        boxes = [(b.xyxy[0].tolist(), detector.names[int(b.cls.item())]) for b in prediction.boxes]
        used = set()
        for ref in references:
            row = dict(ref)
            candidates = [(iou(box, row["bbox_xyxy"]), index)
                          for index, (box, _) in enumerate(boxes) if index not in used]
            overlap, index = max(candidates, default=(0, -1))
            if overlap >= 0.5:
                used.add(index)
                box, original = boxes[index]
                row["yolo_class"] = original
                row["iou"] = round(overlap, 3)
                if original in ELIGIBLE:
                    row["crop_index"] = len(crops)
                    crops.append(crop(frame, box))
            rows.append(row)
    return rows, crops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("base", "deep"), default="base")
    variant = parser.parse_args().variant
    torch.manual_seed(20261228)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA erişimi yok.")
    device = torch.device("cuda:0")
    detector = YOLO(str(WEIGHTS))
    backbone = detector.model.model[:7 if variant == "base" else 11].eval().to(device)
    reference = json.loads((REPORTS / "mio_crop_reference.json").read_text())
    data = {s: [row for row in reference["objects"] if row["split"] == s]
            for s in ("train", "validation")}
    inputs = {}
    for split, rows in data.items():
        crops = [crop(cv2.imread(str(IMAGE_ROOT / (row["stem"] + ".jpg"))), row["bbox_xyxy"])
                 for row in rows]
        if split == "train":
            crops += [cv2.flip(im, 1) for im in crops]
        inputs[split] = features(crops, backbone, device, variant)

    tr = inputs["train"]
    mean = tr.mean(0)
    linear = torch.nn.Linear(tr.size(1), 1)
    torch.nn.init.zeros_(linear.weight)
    torch.nn.init.zeros_(linear.bias)
    targets = torch.tensor([row["class"] == "minibus" for row in data["train"]] * 2).float()
    sample_weight = torch.where(targets > 0, .5 / targets.mean(), .5 / (1 - targets.mean()))
    optimizer = torch.optim.LBFGS(linear.parameters(), max_iter=100, line_search_fn="strong_wolfe")

    def fit():
        optimizer.zero_grad()
        scores = linear((tr - mean) * 10).flatten()
        loss = (F.binary_cross_entropy_with_logits(scores, targets, reduction="none")
                * sample_weight).mean() + .05 * linear.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(fit)

    @torch.inference_mode()
    def scores(x):
        return linear((x - mean) * 10).flatten().sigmoid().tolist()

    # Use a conservative cutoff selected from MIO only. The Besiktas reference
    # and the second fixed-camera sample do not influence the cutoff.
    validation = [{**row, "score": score}
                  for row, score in zip(data["validation"], scores(inputs["validation"]))]
    validation_counts = []
    for threshold in (.50, .60, .70, .80, .90, .95):
        tp = sum(row["class"] == "minibus" and row["score"] >= threshold for row in validation)
        fp = sum(row["class"] != "minibus" and row["score"] >= threshold for row in validation)
        validation_counts.append({"threshold": threshold, "tp": tp, "fp": fp,
                                  "fn": sum(row["class"] == "minibus" for row in validation)-tp})
    threshold_row = max((row for row in validation_counts if row["fp"] == 0 and row["tp"] > 0),
                        key=lambda row: (row["tp"], row["threshold"]), default=None)
    threshold = threshold_row["threshold"] if threshold_row else None
    besiktas = [{**row, "frame": name} for name, rows in json.loads(REFERENCE.read_text())["frames"].items()
                for row in rows]
    fixed = [{**row, "frame": row["image"]} for row in json.loads(
        (REPORTS / "fixed_camera_labels.json").read_text()
    )["objects"]]

    def compare(directory, items):
        rows, crops = detect_crops(detector, directory, items)
        probabilities = scores(features(crops, backbone, device, variant)) if crops else []
        for row in rows:
            index = row.pop("crop_index", None)
            row["refined_class"] = row.get("yolo_class")
            if index is not None:
                row["minibus_score"] = round(probabilities[index], 5)
                if threshold is not None and probabilities[index] >= threshold:
                    row["refined_class"] = "minibus"
        return rows

    report = {"strategy":"Frozen YOLO26s features and a regularized binary crop classifier",
              "variant": variant,
              "device": torch.cuda.get_device_name(0),
              "train_counts": dict(Counter(row["class"] for row in data["train"])),
              "validation_cutoffs": validation_counts, "threshold": threshold,
              "besiktas": compare(FRAMES, besiktas),
              "other_fixed_cameras": compare(FIXED, fixed)}
    name = "refiner_result.json" if variant == "base" else "refiner_deep_result.json"
    (REPORTS / name).write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
