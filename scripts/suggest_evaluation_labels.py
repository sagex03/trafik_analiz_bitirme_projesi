"""Generate GPU detector proposals to speed up, but not replace, manual labeling."""

import json
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "evaluation" / "traffic_video4_common"
IMAGE_DIR = SAMPLE / "images"
PREVIEW_DIR = SAMPLE / "proposal_previews"
MODEL_PATH = ROOT / "yolo26s.pt"
COCO_TO_LOCAL = {2: 0, 5: 1, 0: 2, 3: 3, 7: 4}
LOCAL_NAMES = {0: "car", 1: "bus", 2: "person", 3: "motorcycle", 4: "truck"}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA görünmüyor; GPU modeli önerisi üretilmedi.")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {MODEL_PATH}")
    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"Örnek kare yok: {IMAGE_DIR}")

    device = 0
    model = YOLO(str(MODEL_PATH))
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    counts = Counter()
    for image_path in image_paths:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Görüntü okunamadı: {image_path}")
        result = model.predict(
            frame,
            imgsz=960,
            conf=0.05,
            classes=sorted(COCO_TO_LOCAL),
            device=device,
            verbose=False,
        )[0]
        boxes = []
        if result.boxes is not None:
            for box in result.boxes:
                coco_id = int(box.cls.item())
                class_id = COCO_TO_LOCAL.get(coco_id)
                if class_id is None:
                    continue
                xyxy = [round(float(value), 1) for value in box.xyxy[0].tolist()]
                confidence = round(float(box.conf.item()), 4)
                boxes.append({"class_id": class_id, "class_name": LOCAL_NAMES[class_id], "confidence": confidence, "xyxy": xyxy})
                counts[LOCAL_NAMES[class_id]] += 1
                color = (0, 220, 255)
                x1, y1, x2, y2 = map(int, xyxy)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                cv2.putText(frame, f"{LOCAL_NAMES[class_id]} {confidence:.2f}", (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        preview_path = PREVIEW_DIR / image_path.name
        cv2.imwrite(str(preview_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"image": image_path.name, "proposal_count": len(boxes), "boxes": boxes})

    output = {
        "model": "YOLO26s",
        "device": torch.cuda.get_device_name(device),
        "imgsz": 960,
        "confidence_threshold": 0.05,
        "class_ids": COCO_TO_LOCAL,
        "warning": "Model önerileridir, yer-gerçeği etiketi değildir. Her kutu elle onaylanmalı/düzeltilmeli ve kaçırılan tüm nesneler ayrıca eklenmelidir.",
        "image_count": len(rows),
        "proposal_counts_by_class": dict(counts),
        "images": rows,
    }
    output_path = SAMPLE / "proposals_yolo26s.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Kare: {len(rows)}; öneriler: {sum(counts.values())}; sınıflar: {dict(counts)}")
    print(f"Öneri JSON: {output_path}")
    print(f"Görsel önizleme: {PREVIEW_DIR}")


if __name__ == "__main__":
    main()
