"""Prepare a deterministic, class-stratified COCO2017 val subset for detector comparison."""

import argparse
import io
import json
import random
from collections import Counter, OrderedDict
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen, urlretrieve
from zipfile import ZipFile



ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "evaluation" / "coco_val2017_subset"
LABEL_ARCHIVE_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
)
# Pinned mirror of the unmodified COCO val2017 archive. Range reads let us fetch
# only selected JPEGs; TLS verification and ZIP CRC checks remain enabled.
MIRROR_ARCHIVE_URL = (
    "https://huggingface.co/datasets/pcuenq/coco-2017-mirror/resolve/"
    "fbbee70f52f540987cca6936c9f1d7b1ff969ad1/val2017.zip"
)
COCO_TARGET_IDS = (0, 2, 3, 5, 7)  # person, car, motorcycle, bus, truck
DEFAULT_ARCHIVE = Path("/tmp/coco2017labels.zip")


class HttpRangeFile(io.RawIOBase):
    """Small seekable HTTP range reader, compatible with zipfile.ZipFile."""

    block_size = 256 * 1024
    cache_size = 4

    def __init__(self, url):
        self.url = url
        request = Request(url, method="HEAD")
        with urlopen(request, timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
        self.position = 0
        self.cache = OrderedDict()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.size
        elif whence != io.SEEK_SET:
            raise ValueError("Invalid seek mode")
        if offset < 0:
            raise ValueError("Negative seek position")
        self.position = offset
        return offset

    def _get_block(self, block_number):
        if block_number in self.cache:
            self.cache.move_to_end(block_number)
            return self.cache[block_number]
        start = block_number * self.block_size
        end = min(start + self.block_size, self.size) - 1
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=60) as response:
            content_range = response.headers.get("Content-Range", "")
            expected = f"bytes {start}-{end}/{self.size}"
            if response.status != 206 or content_range != expected:
                raise OSError(
                    f"Server did not honor verified range request: {content_range!r}"
                )
            data = response.read()
        self.cache[block_number] = data
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return data

    def read(self, size=-1):
        if size is None or size < 0:
            size = max(0, self.size - self.position)
        size = min(size, max(0, self.size - self.position))
        chunks = []
        remaining = size
        while remaining:
            block_number = self.position // self.block_size
            block_offset = self.position % self.block_size
            block = self._get_block(block_number)
            chunk = block[block_offset : block_offset + remaining]
            if not chunk:
                break
            chunks.append(chunk)
            self.position += len(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)


def ensure_labels_archive(path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading COCO validation labels to {path}")
    urlretrieve(LABEL_ARCHIVE_URL, path)
    return path


def read_validation_labels(archive_path):
    per_class = {class_id: [] for class_id in COCO_TARGET_IDS}
    negatives = []
    label_texts = {}
    with ZipFile(archive_path) as archive:
        for member in archive.namelist():
            if not member.startswith("coco/labels/val2017/") or not member.endswith(".txt"):
                continue
            image_stem = Path(member).stem
            label_text = archive.read(member).decode("utf-8").strip()
            label_texts[image_stem] = label_text
            present_classes = set()
            for line in label_text.splitlines():
                try:
                    class_id = int(line.split()[0])
                except (IndexError, ValueError):
                    continue
                if class_id in per_class:
                    present_classes.add(class_id)
            for class_id in present_classes:
                per_class[class_id].append(image_stem)
            if not present_classes:
                negatives.append(image_stem)
        license_text = archive.read("coco/LICENSE").decode("utf-8")
    return per_class, negatives, label_texts, license_text


def choose_images(per_class, negatives, labels, per_class_images, negative_images, seed):
    rng = random.Random(seed)
    chosen = set()
    for class_id in COCO_TARGET_IDS:
        candidates = sorted(per_class[class_id])
        if len(candidates) < per_class_images:
            raise ValueError(f"Not enough validation images for COCO class {class_id}")
        chosen.update(rng.sample(candidates, per_class_images))
    chosen.update(rng.sample(sorted(negatives), negative_images))
    return sorted(chosen)


def write_subset(archive_path, per_class_images=25, negative_images=20, seed=2026):
    per_class, negatives, labels, license_text = read_validation_labels(archive_path)
    selected = choose_images(
        per_class, negatives, labels, per_class_images, negative_images, seed
    )
    image_dir = OUTPUT / "images" / "val2017"
    label_dir = OUTPUT / "labels" / "val2017"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    missing_images = [stem for stem in selected if not (image_dir / f"{stem}.jpg").exists()]

    if missing_images:
        print(f"Downloading {len(missing_images)} selected COCO val2017 images by secure range reads...")
        try:
            with HttpRangeFile(MIRROR_ARCHIVE_URL) as remote, ZipFile(remote) as archive:
                for completed, stem in enumerate(missing_images, 1):
                    member = f"val2017/{stem}.jpg"
                    destination = image_dir / f"{stem}.jpg"
                    temporary_path = destination.with_suffix(".jpg.part")
                    with archive.open(member) as source, temporary_path.open("wb") as target:
                        while chunk := source.read(1024 * 1024):
                            target.write(chunk)
                    temporary_path.replace(destination)
                    if completed % 20 == 0 or completed == len(missing_images):
                        print(f"  {completed}/{len(missing_images)}: {destination.name}")
        except Exception:
            for partial in image_dir.glob("*.jpg.part"):
                partial.unlink(missing_ok=True)
            raise

    for stem in selected:
        (label_dir / f"{stem}.txt").write_text(labels[stem] + "\n", encoding="utf-8")

    from ultralytics.utils import ROOT as ULTRALYTICS_ROOT, YAML

    coco_yaml = Path(ULTRALYTICS_ROOT) / "cfg" / "datasets" / "coco.yaml"
    class_names = YAML.load(coco_yaml)["names"]
    yaml_data = {
        "path": str(OUTPUT.resolve()),
        "train": "images/val2017",
        "val": "images/val2017",
        "names": class_names,
    }
    YAML.save(OUTPUT / "data.yaml", yaml_data)
    (OUTPUT / "LICENSE").write_text(license_text, encoding="utf-8")

    class_counts = Counter()
    selected_per_class_images = Counter()
    for stem in selected:
        present = set()
        for line in labels[stem].splitlines():
            class_id = int(line.split()[0])
            if class_id in COCO_TARGET_IDS:
                class_counts[class_id] += 1
                present.add(class_id)
        selected_per_class_images.update(present)
    manifest = {
        "dataset": "COCO 2017 val2017",
        "source": "https://cocodataset.org/#download",
        "image_mirror": MIRROR_ARCHIVE_URL,
        "label_archive": LABEL_ARCHIVE_URL,
        "sampling": {
            "method": "Deterministic stratified selection by target-positive images plus target-negative images.",
            "positive_images_per_class": per_class_images,
            "negative_images": negative_images,
            "seed": seed,
            "target_coco_class_ids": list(COCO_TARGET_IDS),
            "target_names": {str(class_id): class_names[class_id] for class_id in COCO_TARGET_IDS},
        },
        "image_count": len(selected),
        "target_object_counts": {str(k): class_counts[k] for k in COCO_TARGET_IDS},
        "target_positive_image_counts": {
            str(k): selected_per_class_images[k] for k in COCO_TARGET_IDS
        },
        "images": [f"{stem}.jpg" for stem in selected],
        "limitations": [
            "This is a class-stratified general COCO validation subset, not a traffic-camera dataset.",
            "COCO person is not pedestrian-only; motorcycle riders may be labeled as person separately.",
            "The subset is for a controlled detector comparison and does not validate tracking or traffic-risk events.",
        ],
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: manifest[k] for k in ("image_count", "target_object_counts", "target_positive_image_counts")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--positive-images-per-class", type=int, default=25)
    parser.add_argument("--negative-images", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    archive = ensure_labels_archive(args.labels_archive)
    try:
        write_subset(
            archive,
            per_class_images=args.positive_images_per_class,
            negative_images=args.negative_images,
            seed=args.seed,
        )
    except URLError as error:
        parser.exit(
            1,
            "COCO görüntülerine güvenli HTTPS bağlantısı kurulamadı. "
            "Sertifika doğrulamasını kapatmadım; ağ erişimi düzelince betiği yeniden çalıştırın.\n"
            f"Ayrıntı: {error}\n",
        )


if __name__ == "__main__":
    main()
