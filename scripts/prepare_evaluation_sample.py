"""Extract the two local preview crops used by the preliminary evaluation."""

from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data" / "raw" / "traffic_video4.mp4"
IMAGE_DIR = ROOT / "data" / "evaluation" / "traffic_video4_sample" / "images"
CROPS = {
    "frame_15s.jpg": (15.0, (1450, 680, 1860, 1060)),
    "frame_28s.jpg": (28.0, (1560, 650, 1800, 920)),
    "frame_12s_person.jpg": (12.0, (140, 610, 245, 725)),
    "frame_12s_moto.jpg": (12.0, (1335, 640, 1430, 770)),
    "frame_12s_trucks.jpg": (12.0, (540, 500, 720, 680)),
}


def main():
    if not VIDEO.exists():
        raise FileNotFoundError(f"Örnek trafik videosu bulunamadı: {VIDEO}")
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise RuntimeError(f"Video açılamadı: {VIDEO}")
    try:
        for filename, (seconds, (x1, y1, x2, y2)) in CROPS.items():
            capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"{seconds} saniye karesi okunamadı.")
            height, width = frame.shape[:2]
            if x2 > width or y2 > height:
                raise ValueError(f"Kesit sınırı video çözünürlüğünü aşıyor: {filename}")
            crop = frame[y1:y2, x1:x2]
            output = IMAGE_DIR / filename
            if not cv2.imwrite(str(output), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Görüntü yazılamadı: {output}")
            print(f"Hazırlandı: {output}")
    finally:
        capture.release()


if __name__ == "__main__":
    main()
