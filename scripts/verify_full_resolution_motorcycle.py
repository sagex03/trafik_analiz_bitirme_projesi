"""Compare the optional 1280 px detector on a real motorcycle scene.

This is a scene-specific regression check, not a general detection metric.
"""

import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def run_mode(video_bytes, full_resolution, preview_path=None, model_name="YOLO26s"):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    next(item for item in app.radio if item.label == "Video kaynağı").set_value(
        "Bilgisayarımdan yükle"
    ).run()
    app.file_uploader[0].set_value(("motosiklet_sahnesi.mp4", video_bytes, "video/mp4")).run()
    if model_name != "YOLO26s":
        next(item for item in app.selectbox if item.label == "Nesne tespit modeli")\
            .set_value(model_name).run()
    if full_resolution:
        next(item for item in app.checkbox if item.label.startswith("Tüm nesneleri 1280 px"))\
            .set_value(True).run()
    next(item for item in app.button if item.label == "Tüm videoda nesne tespiti ve takibi yap")\
        .click().run(timeout=120)
    assert not app.exception and not app.error
    assert app.session_state["processed_device"] == torch.cuda.get_device_name(0)
    if preview_path is not None:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        preview_path.write_bytes(app.session_state["processed_video"])
    predictions = app.session_state["tracking_predictions"]
    assert predictions["detector_image_size"] == (1280 if full_resolution else 640)
    target = []
    for frame in predictions["frames"]:
        for item in frame["objects"]:
            x1, y1, x2, y2 = item["bbox_xyxy"]
            if 1000 <= x1 <= 1250 and y1 >= 650 and item["class_name"] in ("person", "motorcycle"):
                target.append({"time": frame["time_seconds"], "class": item["class_name"],
                               "id": item["track_id"], "confidence": item["confidence"]})
    return {"model": model_name, "image_size": predictions["detector_image_size"],
            "processed_frames": app.session_state["processed_frames"],
            "end_to_end_fps": app.session_state["end_to_end_fps"],
            "target_detections": target,
            "motorcycle_frames": sum(row["class"] == "motorcycle" for row in target),
            "person_frames": sum(row["class"] == "person" for row in target)}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU yok; bu deneme CPU ile çalıştırılmaz.")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "motosiklet_sahnesi.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "26", "-i",
                        str(ROOT / "data/raw/traffic_video4.mp4"), "-t", "2", "-an", "-c:v",
                        "libx264", "-preset", "ultrafast", str(path)], check=True)
        data = path.read_bytes()
        evidence = {"scope": "2 s real video motorcycle scene; not mAP/recall or all-scene proof",
                    "clip_sha256": hashlib.sha256(data).hexdigest(),
                    "device": torch.cuda.get_device_name(0),
                    "baseline_640": run_mode(data, False),
                    "optional_1280": run_mode(
                        data, True, ROOT / "runs/full_resolution_motorcycle_preview.mp4"
                    ),
                    "rtdetr_640": run_mode(data, False, model_name="RT-DETR-L")}
    output = ROOT / "data/evaluation/full_resolution_motorcycle_check.json"
    output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "640": {k: v for k, v in evidence["baseline_640"].items() if k != "target_detections"},
        "1280": {k: v for k, v in evidence["optional_1280"].items() if k != "target_detections"},
        "rtdetr_640": {k: v for k, v in evidence["rtdetr_640"].items() if k != "target_detections"},
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
