"""Fit a two-label crop refinement and check it on untouched fixed-camera examples."""

from collections import Counter
import json

import cv2
import torch
import torch.nn.functional as F
from ultralytics import RTDETR, YOLO

from train_minibus_refiner import (
    FIXED, FRAMES, IMAGE_ROOT, REFERENCE, REPORTS, ROOT, WEIGHTS, crop, detect_crops, features,
)

TARGETS = ("minibus", "panelvan")
CLASSES = (*TARGETS, "car", "bus", "truck")


def measure(rows, key, label):
    tp = sum(row["class"] == label and row.get(key) == label for row in rows)
    fp = sum(row["class"] != label and row.get(key) == label for row in rows)
    fn = sum(row["class"] == label and row.get(key) != label for row in rows)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None}


def main():
    torch.manual_seed(20261228)
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    yolo = YOLO(str(WEIGHTS))
    detr = RTDETR(str(ROOT / "rtdetr-l.pt"))
    backbone = yolo.model.model[:11].eval().to(device)
    dataset = json.loads((REPORTS / "mio_crop_reference.json").read_text())["objects"]
    training = [row for row in dataset if row["split"] == "train"]
    validation = [row for row in dataset if row["split"] == "validation"]

    def inputs(rows):
        return [crop(cv2.imread(str(IMAGE_ROOT / (row["stem"] + ".jpg"))), row["bbox_xyxy"])
                for row in rows]

    images = inputs(training)
    x = features(images + [cv2.flip(image, 1) for image in images], backbone, device, "deep")
    center = x.mean(0)
    x = (x - center) * 10
    y = torch.tensor([CLASSES.index(row["class"]) for row in training] * 2)
    weights = y.bincount(minlength=len(CLASSES)).float().reciprocal()
    classifier = torch.nn.Linear(x.size(1), len(CLASSES))
    optimizer = torch.optim.LBFGS(classifier.parameters(), max_iter=100, line_search_fn="strong_wolfe")

    def fit():
        optimizer.zero_grad()
        loss = F.cross_entropy(classifier(x), y, weight=weights) + .05 * classifier.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(fit)

    @torch.inference_mode()
    def classify(images):
        encoded = features(images, backbone, device, "deep")
        scores, indices = classifier((encoded - center) * 10).softmax(1).max(1)
        return [(CLASSES[index], score) for index, score in zip(indices.tolist(), scores.tolist())]

    validation_scores = classify(inputs(validation))
    gates = {}
    for label in TARGETS:
        trials = []
        for threshold in (.35, .45, .55, .65, .75, .85, .95):
            rows = [{**row, "candidate": name if score >= threshold else None}
                    for row, (name, score) in zip(validation, validation_scores)]
            trials.append({"threshold": threshold, **measure(rows, "candidate", label)})
        gate = max((row for row in trials if row["tp"] and not row["fp"]),
                   key=lambda row: (row["tp"], row["threshold"]), default=None)
        gates[label] = {"selected": gate, "trials": trials}

    def compare(folder, references):
        rows, images = detect_crops(yolo, folder, references)
        detr_rows, _ = detect_crops(detr, folder, references)
        refined = classify(images) if images else []
        for row, detr_row in zip(rows, detr_rows):
            row["rtdetr_class"] = detr_row.get("yolo_class")
            row["refined_class"] = row.get("yolo_class")
            index = row.pop("crop_index", None)
            if index is None:
                continue
            name, score = refined[index]
            row["crop_class"], row["crop_score"] = name, round(score, 5)
            gate = gates.get(name, {}).get("selected")
            if gate and score >= gate["threshold"]:
                row["refined_class"] = name
        return rows

    besiktas = [{**row, "frame": name} for name, rows in json.loads(REFERENCE.read_text())["frames"].items()
                for row in rows]
    fixed = [{**row, "frame": row["image"], "class": "panelvan" if row["class"] == "cargo_van" else row["class"]}
             for row in json.loads((REPORTS / "fixed_camera_labels.json").read_text())["objects"]]
    groups = {}
    for name, folder, refs in (("besiktas", FRAMES, besiktas), ("harem_tokat", FIXED, fixed)):
        rows = compare(folder, refs)
        groups[name] = {"boxes": len(rows), "rows": rows,
                        "metrics": {key: {label: measure(rows, key, label) for label in TARGETS}
                                    for key in ("yolo_class", "rtdetr_class", "refined_class")}}
    report = {"scope": "Selected boxes; repeats possible; metrics conditional on labeled targets, not frame AP",
              "device": torch.cuda.get_device_name(0),
              "training": dict(Counter(row["class"] for row in training)),
              "validation": dict(Counter(row["class"] for row in validation)),
              "gates": gates, "holdouts": groups}
    path = REPORTS / "minibus_panelvan_refiner.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result["metrics"]["refined_class"] for key, result in groups.items()}, indent=2))


if __name__ == "__main__":
    main()
