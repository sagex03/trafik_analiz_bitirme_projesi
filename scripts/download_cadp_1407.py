"""Fetch one official, independently annotated CADP sequence; resume verified JPEGs.

The IDs were read from the author's public extracted_frames/001407 folder.
No video soundtrack is fetched. Run with the existing virtual environment.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

import cv2

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/raw/cadp/001407"
FOLDER = "https://drive.google.com/drive/folders/16vpAatZkuLguVMT4n4SMtrf3zu9VR3uE"
ANNOTATION = "https://raw.githubusercontent.com/ankitshah009/CarCrash_forecasting_and_detection/master/data/1407.txt"


def main():
    ids = (ROOT / "data/evaluation/cadp_1407_drive_ids.txt").read_text().splitlines()
    if len(ids) != 221 or len(set(ids)) != 221:
        raise ValueError("Expected 221 unique, consecutively indexed source IDs")
    DEST.mkdir(parents=True, exist_ok=True)

    def fetch(row):
        frame, file_id = row
        path = DEST / f"{frame}.jpg"
        if not path.exists():
            url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
            with urllib.request.urlopen(url, timeout=40) as response:
                data = response.read(2_000_001)
            if len(data) > 2_000_000 or not data.startswith(b"\xff\xd8"):
                raise ValueError(f"Frame {frame}: not a bounded JPEG response")
            temporary = path.with_suffix(".part")
            temporary.write_bytes(data)
            temporary.replace(path)
        image = cv2.imread(str(path))
        if image is None or image.shape != (720, 1280, 3):
            raise ValueError(f"Frame {frame}: unexpected image or dimensions")
        return {"frame": frame, "drive_id": file_id,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        records = []
        for record in pool.map(fetch, enumerate(ids)):
            records.append(record)
            if len(records) % 25 == 0:
                print(f"Verified {len(records)}/221 frames", flush=True)
    label_path = DEST / "1407.txt"
    if not label_path.exists():
        with urllib.request.urlopen(ANNOTATION, timeout=30) as response:
            label_path.write_bytes(response.read(1_000_000))
    manifest = {"dataset": "CADP", "sequence": "001407", "source_folder": FOLDER,
                "annotation_source": ANNOTATION,
                "annotation_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
                "frame_count": len(records), "frames": records,
                "fps": None, "timing_verified": False,
                "license_scope": "Academic research/non-commercial; cite the CADP authors",
                "note": "Official human/VATIC annotations; interpolated rows are not model labels."}
    (ROOT / "data/evaluation/cadp_1407_sources.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    print("Completed all 221 images and official annotations", flush=True)


if __name__ == "__main__":
    main()
