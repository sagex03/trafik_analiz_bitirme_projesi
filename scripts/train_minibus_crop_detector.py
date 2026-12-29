"""Train and evaluate an offline YOLO26s candidate for passenger-minibus crops."""
import hashlib
import json
import os
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from evaluate_minibus_besiktas_pilot import FRAMES, REFERENCE
from evaluate_mio_tcd import IMAGE_ROOT
from train_minibus_refiner import FIXED, REPORTS, WEIGHTS, crop, detect_crops

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/training/minibus/mio_crop_detector"
RUN = ROOT / "runs/traffic_training/minibus_crop_detector"
RESULT = REPORTS / "crop_detector_result.json"


def samples():
    return json.loads((REPORTS / "mio_crop_reference.json").read_text())["objects"]


def prepare(rows):
    if (DATA / "data.yaml").is_file():
        return
    for split in ("train", "val"):
        (DATA / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATA / "labels" / split).mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows):
        split = "train" if row["split"] == "train" else "val"
        frame = cv2.imread(str(IMAGE_ROOT / (row["stem"] + ".jpg")))
        if frame is None:
            raise ValueError(row["stem"])
        image = crop(frame, row["bbox_xyxy"])
        # Place the isolated vehicle crop inside a modest, neutral margin.
        image = cv2.copyMakeBorder(image, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(114,)*3)
        name = f"{index:05}_{row['stem']}"
        if not cv2.imwrite(str(DATA / "images" / split / (name + ".jpg")), image):
            raise OSError(name)
        label = "0 0.5 0.5 0.888888889 0.888888889\n" if row["class"] == "minibus" else ""
        (DATA / "labels" / split / (name + ".txt")).write_text(label)
    (DATA / "data.yaml").write_text(
        f"path: {json.dumps(str(DATA))}\ntrain: images/train\nval: images/val\nnames: [minibus]\n"
    )


def evaluate(candidate):
    detector = YOLO(str(WEIGHTS))

    def scores(images):
        padded = [cv2.copyMakeBorder(im, 10, 10, 10, 10, cv2.BORDER_CONSTANT,
                                     value=(114,)*3) for im in images]
        return [round(max((float(box.conf.item()) for box in item.boxes), default=0), 5)
                for item in candidate.predict(padded, imgsz=192, device=0, conf=.01,
                                             batch=12, verbose=False)] if images else []

    validation = [row for row in samples() if row["split"] == "validation"]
    crops = [crop(cv2.imread(str(IMAGE_ROOT / (row["stem"]+".jpg"))), row["bbox_xyxy"])
             for row in validation]
    values = scores(crops)
    positive_count = sum(row["class"] == "minibus" for row in validation)
    cutoffs = []
    for cutoff in (.15, .25, .35, .45, .55, .65, .75, .85):
        tp = sum(r["class"] == "minibus" and s >= cutoff for r,s in zip(validation,values))
        fp = sum(r["class"] != "minibus" and s >= cutoff for r,s in zip(validation,values))
        cutoffs.append({"threshold":cutoff,"tp":tp,"fp":fp,"fn":positive_count-tp})
    accepted = max((row for row in cutoffs if row["tp"] and not row["fp"]),
                   key=lambda row: (row["tp"], row["threshold"]), default=None)
    threshold = accepted["threshold"] if accepted else None

    def compare(root, refs):
        rows, images = detect_crops(detector, root, refs)
        confidence = scores(images)
        for row in rows:
            index = row.pop("crop_index", None)
            row["minibus_score"] = confidence[index] if index is not None else None
            is_minibus = index is not None and threshold is not None and confidence[index] >= threshold
            row["refined_class"] = "minibus" if is_minibus else row.get("yolo_class")
        return rows

    source = json.loads(REFERENCE.read_text())["frames"]
    besiktas = [{**row,"frame":frame} for frame, items in source.items() for row in items]
    fixed = [{**row,"frame":row["image"]} for row in json.loads(
        (REPORTS / "fixed_camera_labels.json").read_text())["objects"]]
    report = {"weights_sha256":hashlib.sha256((RUN/"weights/best.pt").read_bytes()).hexdigest(),
              "device":torch.cuda.get_device_name(0), "validation_cutoffs":cutoffs,
              "threshold":threshold, "besiktas":compare(FRAMES,besiktas),
              "other_fixed_cameras":compare(FIXED,fixed)}
    RESULT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA erişimi yok.")
    os.environ["WANDB_MODE"] = "disabled"
    if (RUN / "weights/best.pt").exists():
        raise FileExistsError(f"Existing training run: {RUN}")
    prepare(samples())
    model = YOLO(str(WEIGHTS))
    model.train(data=str(DATA/"data.yaml"), device=0, imgsz=192, batch=8, workers=0,
                epochs=8, seed=20261228, deterministic=True, optimizer="AdamW",
                lr0=.0007, freeze=6, amp=False, mosaic=0, scale=.23, translate=.06,
                plots=False, project=str(RUN.parent), name=RUN.name)
    evaluate(YOLO(str(RUN/"weights/best.pt")))


if __name__ == "__main__":
    main()
