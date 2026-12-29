"""Create a reproducible frame set for manual detector evaluation."""

import argparse
import json
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT / "data" / "raw" / "traffic_video4.mp4"
DEFAULT_OUTPUT = ROOT / "data" / "evaluation" / "traffic_video4_common"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--interval", type=float, default=3.0, help="Saniye cinsinden kare aralığı")
    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval sıfırdan büyük olmalı")
    if not args.video.is_file():
        raise FileNotFoundError(f"Video bulunamadı: {args.video}")

    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Video açılamadı: {args.video}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps else 0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    samples = []
    try:
        seconds = 0.0
        index = 0
        while seconds < duration:
            capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
            ok, frame = capture.read()
            if not ok:
                break
            name = f"frame_{index:03d}_{seconds:05.1f}s.jpg"
            output = image_dir / name
            if not cv2.imwrite(str(output), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Görüntü yazılamadı: {output}")
            samples.append({"image": f"images/{name}", "requested_seconds": round(seconds, 3)})
            index += 1
            seconds += args.interval
    finally:
        capture.release()

    manifest = {
        "source_video": str(args.video.relative_to(ROOT)) if args.video.is_relative_to(ROOT) else str(args.video),
        "fps": fps,
        "frame_count": frame_count,
        "duration_seconds": round(duration, 3),
        "width": width,
        "height": height,
        "interval_seconds": args.interval,
        "sampling_note": "Deterministik örnekleme; kareler henüz yer-gerçeği etiketi içermez.",
        "samples": samples,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(samples)} kare hazırlandı: {image_dir}")
    print(f"Kare boyutu: {width}×{height}; aralık: {args.interval:g} sn")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
