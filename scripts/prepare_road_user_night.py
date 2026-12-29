"""Extract only the annotated VisDrone night street sequence from a VisDrone MOT validation ZIP."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import cv2

SOURCE = "https://github.com/VisDrone/VisDrone-Dataset"
SEQUENCE = "uav0000117_02622_v"
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="VisDrone2019-MOT-val.zip")
    args = parser.parse_args()
    data_root = ROOT / "data/evaluation/road_user_day_night" / SEQUENCE
    images = data_root / "images"
    images.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        prefix = f"VisDrone2019-MOT-val/sequences/{SEQUENCE}/"
        names = sorted(name for name in archive.namelist() if name.startswith(prefix) and name.endswith(".jpg"))
        if len(names) != 349:
            raise ValueError(f"349 gece karesi bekleniyordu, {len(names)} bulundu.")
        label_bytes = archive.read(f"VisDrone2019-MOT-val/annotations/{SEQUENCE}.txt")
        for name in names:
            target = images / Path(name).name
            staged = target.with_suffix(".tmp")
            staged.write_bytes(archive.read(name))
            staged.replace(target)
    width, height = None, None
    for index in range(1, len(names) + 1):
        image = cv2.imread(str(images / f"{index:07d}.jpg"))
        if image is None:
            raise ValueError(f"Gece sekansında {index}. kare okunamadı.")
        h, w = image.shape[:2]
        if width is None:
            width, height = w, h
        if (width, height) != (w, h):
            raise ValueError("Gece sekansının kare boyutu değişken.")
    gt, ignored = defaultdict(list), defaultdict(list)
    labels = {1: "person", 10: "motorcycle"}
    raw_classes = Counter()
    for row in label_bytes.decode().splitlines():
        if not row.strip():
            continue
        frame, identity, x, y, w, h, score, category, *_ = row.split(",")
        index = int(frame) - 1
        x, y, w, h = map(float, (x, y, w, h))
        bbox = [x, y, x + w, y + h]
        category = int(category)
        raw_classes[category] += 1
        if int(score) == 1 and category in labels:
            gt[index].append({"track_id": identity, "class_name": labels[category], "bbox_xyxy": bbox})
        elif int(score) == 0 or category in (0, 2, 11):
            ignored[index].append(bbox)
    payload = {"video": SEQUENCE, "frame_width": width, "frame_height": height,
               "evaluated_classes": list(labels.values()),
               "frames": [{"frame_index": index, "objects": gt[index]} for index in range(len(names))]}
    counts = Counter(item["class_name"] for refs in gt.values() for item in refs)
    tracks = {kind: len({item["track_id"] for refs in gt.values() for item in refs if item["class_name"] == kind})
              for kind in labels.values()}
    if set(counts) != set(labels.values()):
        raise ValueError("Sekansın yaya ve motosiklet etiketleri eksik.")
    manifest = {"source": SOURCE, "split": "official MOT validation", "sequence": SEQUENCE,
                "frames": len(names), "annotation_sha256": sha256(label_bytes).hexdigest(),
                "label_counts": counts, "tracks": tracks, "archive_label_counts": raw_classes,
                "mapping": {"1": "pedestrian", "10": "motorcycle"},
                "ignored": "score=0 and categories 0, 2 (people other than pedestrians), and 11"}
    for name, document in (("ground_truth.json", payload), ("ignored_regions.json", ignored), ("manifest.json", manifest)):
        (data_root / name).write_text(json.dumps(document, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
