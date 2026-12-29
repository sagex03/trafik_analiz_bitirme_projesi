"""Prepare a small, recording-separated YOLO26s diagnostic from Mendeley v2."""
from collections import Counter
from ast import literal_eval
import hashlib
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/training/minibus"
ARCHIVE = DATA / "rear_view_source.zip"
OUTPUT = DATA / "rear_view_pilot"
VALIDATION_GROUPS = {"back_day_recording6", "back_day_recording9"}
GROUP_NAME = re.compile(r"(?P<group>back_day_recording\d+)_\d+_jpg\.rf\.[a-f0-9]+")
DOI = "https://doi.org/10.17632/9bg9326x7j.2"


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Pilot already exists: {OUTPUT}")
    reference = json.loads((ROOT / "data/evaluation/minibus_besiktas_pilot/reference.json").read_text())
    holdout_hashes = set(reference["images_sha256"].values())
    with ZipFile(ARCHIVE) as archive:
        names_line = next(line for line in archive.read("data.yaml").decode().splitlines()
                          if line.startswith("names:"))
        names = literal_eval(names_line.split(":", 1)[1].strip())
        class_id = names.index("minibus")
        rows = {"train": [], "val": []}
        for info in archive.infolist():
            path = Path(info.filename)
            if path.parent.name != "labels" or path.suffix != ".txt":
                continue
            group_match = GROUP_NAME.fullmatch(path.stem)
            if not group_match:
                raise ValueError(f"Unknown recording: {path.name}")
            group = group_match["group"]
            labels = archive.read(info)
            classes = [int(line.split()[0]) for line in labels.splitlines() if line.strip()]
            image = (path.parent.parent / "images" / path.with_suffix(".jpg").name).as_posix()
            split = "val" if group in VALIDATION_GROUPS else "train"
            rows[split].append((group, classes, image, labels))

        rng = random.Random(20261228)
        positives = [row for row in rows["train"] if class_id in row[1]]
        others = [row for row in rows["train"] if class_id not in row[1]]
        vehicle_examples = [row for row in others if set(row[1]) & {names.index("bus"), names.index("truck")}]
        background = [row for row in others if row not in vehicle_examples]
        rows["train"] = positives + vehicle_examples + rng.sample(background, min(320, len(background)))
        if not positives or not any(class_id in row[1] for row in rows["val"]):
            raise ValueError("Both splits require minibuses.")
        seen = {}
        evidence = {}
        # Prefer the validation copy if an exact duplicate spans recordings.
        for split in ("val", "train"):
            (OUTPUT / "images" / split).mkdir(parents=True)
            (OUTPUT / "labels" / split).mkdir(parents=True)
            counts = Counter()
            groups = set()
            unique_minibus_frames = set()
            for group, classes, image_path, labels in rows[split]:
                image = archive.read(image_path)
                digest = hashlib.sha256(image).hexdigest()
                if digest in holdout_hashes:
                    raise ValueError("Beşiktaş holdout leaked into source dataset.")
                if digest in seen:
                    if seen[digest] != labels:
                        raise ValueError(f"Duplicate image with inconsistent labels: {image_path}")
                    continue
                seen[digest] = labels
                filename = Path(image_path).name
                (OUTPUT / "images" / split / filename).write_bytes(image)
                (OUTPUT / "labels" / split / Path(filename).with_suffix(".txt")).write_bytes(labels)
                counts.update(names[index] for index in classes)
                groups.add(group)
                if class_id in classes:
                    unique_minibus_frames.add(filename.split(".rf.")[0])
            evidence[split] = {"images": len(list((OUTPUT / "images" / split).iterdir())),
                               "recordings": sorted(groups), "boxes": dict(counts),
                               "original_minibus_frames": len(unique_minibus_frames)}
        assert set(evidence["train"]["recordings"]).isdisjoint(evidence["val"]["recordings"])
    (OUTPUT / "data.yaml").write_text(
        f"path: {json.dumps(str(OUTPUT))}\ntrain: images/train\nval: images/val\n"
        f"names: {json.dumps(names)}\n"
    )
    report = {"source": DOI, "license": "CC BY 4.0",
              "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
              "splits": evidence, "besiktas_used_for_training": False}
    destination = ROOT / "data/evaluation/minibus_besiktas_pilot/rear_view_preparation.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
