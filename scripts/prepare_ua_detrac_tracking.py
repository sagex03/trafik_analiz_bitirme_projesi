"""Prepare a reproducible UA-DETRAC test-sequence tracking evaluation.

The official image archive is about 9.2 GB. This tool uses HTTP byte ranges to
read only one sequence from the shared ZIP, without downloading the full file.
It writes all sequence frames and a COCO-compatible tracking ground-truth JSON.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS = ROOT / "data/raw/ua_detrac/DETRAC-Test-Annotations-XML.zip"
OUTPUT_ROOT = ROOT / "data/evaluation/ua_detrac_test"
IMAGE_ARCHIVE_URL = (
    "https://drive.usercontent.google.com/download?"
    "id=1fQC6CEWOeL9pnJ4ZdD7U2gromcnWDRgm&export=download&confirm=t"
    "&uuid=b9443467-a9f1-4222-8a9d-b63774f2ebb3"
)
IMAGE_ARCHIVE_SIZE = 9_849_591_986
IMAGE_ARCHIVE_NAME = "DETRAC-Images.zip"
TARGET_TYPE_TO_CLASS = {"car": "car", "van": "car", "bus": "bus"}


class RemoteRangeFile:
    """Small seekable read-only file that fetches aligned HTTP byte ranges."""

    block_size = 8 * 1024 * 1024

    def __init__(self, url: str, size: int):
        self.url = url
        self.size = size
        self.position = 0
        self.cache: dict[int, bytes] = {}

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def close(self) -> None:
        self.cache.clear()

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self.position + offset
        elif whence == 2:
            position = self.size + offset
        else:
            raise ValueError(f"Geçersiz seek türü: {whence}")
        if position < 0:
            raise ValueError("Arşiv başından önceye gidilemez.")
        self.position = position
        return position

    def _fetch(self, start: int, end: int) -> bytes:
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end - 1}"}
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            content = response.read()
            content_range = response.headers.get("Content-Range", "")
        expected = end - start
        if len(content) != expected or not content_range.startswith(
            f"bytes {start}-{end - 1}/"
        ):
            raise OSError(
                "Sunucu arşiv için istenen HTTP byte range'i döndürmedi; "
                "9,2 GB'lık tam dosyayı indirmekten kaçınıldı. "
                f"Gelen aralık: {content_range or 'yok'}"
            )
        return content

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.position
        start = self.position
        end = min(self.size, start + size)
        if end <= start:
            return b""

        if end - start > self.block_size:
            content = self._fetch(start, end)
            self.position = end
            return content

        pieces = []
        cursor = start
        while cursor < end:
            block_start = (cursor // self.block_size) * self.block_size
            block = self.cache.get(block_start)
            if block is None:
                block_end = min(self.size, block_start + self.block_size)
                block = self._fetch(block_start, block_end)
                self.cache[block_start] = block
            local_start = cursor - block_start
            local_end = min(end - block_start, len(block))
            pieces.append(block[local_start:local_end])
            cursor = block_start + local_end
        self.position = end
        return b"".join(pieces)


def find_annotation(archive: zipfile.ZipFile, sequence: str) -> ElementTree.Element:
    suffix = f"/{sequence}.xml"
    candidates = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Test anotasyon arşivinde {sequence}.xml bulunamadı veya yineleniyor."
        )
    return ElementTree.fromstring(archive.read(candidates[0]))


def parse_ground_truth(root: ElementTree.Element, sequence: str) -> tuple[dict, dict]:
    frames = []
    ignored_by_frame: dict[str, list[list[float]]] = {}
    class_tracks: dict[str, set[str]] = {}
    for frame in root.findall("frame"):
        frame_number = int(frame.attrib["num"])
        objects = []
        ignored_boxes = []
        for box in root.findall("./ignored_region/box"):
            ignored_boxes.append(
                [
                    float(box.attrib["left"]),
                    float(box.attrib["top"]),
                    float(box.attrib["left"]) + float(box.attrib["width"]),
                    float(box.attrib["top"]) + float(box.attrib["height"]),
                ]
            )
        for target in frame.findall("./target_list/target"):
            box = target.find("box")
            attribute = target.find("attribute")
            if box is None or attribute is None:
                continue
            source_type = attribute.attrib.get("vehicle_type", "others")
            x1 = float(box.attrib["left"])
            y1 = float(box.attrib["top"])
            xyxy = [
                x1,
                y1,
                x1 + float(box.attrib["width"]),
                y1 + float(box.attrib["height"]),
            ]
            class_name = TARGET_TYPE_TO_CLASS.get(source_type)
            if class_name is None:
                # The source's 'others' category is outside this two-class score.
                ignored_boxes.append(xyxy)
                continue
            track_id = str(target.attrib["id"])
            class_tracks.setdefault(class_name, set()).add(track_id)
            objects.append(
                {"track_id": track_id, "class_name": class_name, "bbox_xyxy": xyxy}
            )
        frames.append({"frame_index": frame_number - 1, "objects": objects})
        ignored_by_frame[str(frame_number - 1)] = ignored_boxes

    classes = sorted({obj["class_name"] for frame in frames for obj in frame["objects"]})
    ground_truth = {
        "video": f"UA-DETRAC test {sequence}",
        "source_dataset": "UA-DETRAC official test XML annotations",
        "sequence": sequence,
        "frame_numbering": "Zero-based JSON indexes map to one-based imgNNNNN.jpg/XML frame numbers.",
        "evaluated_classes": classes,
        "class_mapping": "UA-DETRAC car+van→COCO car; bus→bus; others excluded and treated as ignore regions.",
        "sampling_note": "Every annotated test frame in this sequence is included; no sparse frame sampling.",
        "frames": frames,
        "track_counts_by_class": {name: len(ids) for name, ids in sorted(class_tracks.items())},
    }
    return ground_truth, ignored_by_frame


def extract_sequence(archive: zipfile.ZipFile, sequence: str, out_dir: Path) -> list[Path]:
    prefix = f"DETRAC-Images/{sequence}/"
    names = [
        name
        for name in archive.namelist()
        if name.startswith(prefix) and re.fullmatch(r"img\d{5}\.jpg", Path(name).name)
    ]
    names.sort()
    if not names:
        raise FileNotFoundError(f"Görüntü arşivinde {sequence} kareleri yok.")
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, name in enumerate(names, 1):
        target = out_dir / Path(name).name
        if not target.is_file():
            target.write_bytes(archive.read(name))
        outputs.append(target)
        if index % 100 == 0 or index == len(names):
            print(f"Kareler hazırlandı: {index}/{len(names)}", flush=True)
    return outputs


def center_in_ignored_region(box: list[float], ignored_boxes: list[list[float]]) -> bool:
    center_x = (box[0] + box[2]) / 2
    center_y = (box[1] + box[3]) / 2
    return any(
        region[0] <= center_x <= region[2] and region[1] <= center_y <= region[3]
        for region in ignored_boxes
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default="MVI_39501", help="Resmî test kamera sekansı")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument(
        "--image-archive",
        type=Path,
        help="İsteğe bağlı yerel DETRAC-Images.zip; verilmezse sadece seçilen sekans HTTP byte range ile okunur.",
    )
    parser.add_argument("--prepare-only", action="store_true", help="Kare ve etiket hazırla; model çalıştırma.")
    args = parser.parse_args()

    if not args.annotations.is_file():
        raise FileNotFoundError(f"Test anotasyon ZIP'i yok: {args.annotations}")
    with zipfile.ZipFile(args.annotations) as annotations:
        annotation_root = find_annotation(annotations, args.sequence)
        ground_truth, ignored = parse_ground_truth(annotation_root, args.sequence)

    sequence_dir = args.output_root / args.sequence
    image_dir = sequence_dir / "images"
    if args.image_archive:
        remote_or_local: object = zipfile.ZipFile(args.image_archive)
    else:
        remote_or_local = RemoteRangeFile(IMAGE_ARCHIVE_URL, IMAGE_ARCHIVE_SIZE)
    try:
        with zipfile.ZipFile(remote_or_local) as images_archive:
            image_paths = extract_sequence(images_archive, args.sequence, image_dir)
    finally:
        if isinstance(remote_or_local, RemoteRangeFile):
            remote_or_local.cache.clear()

    annotated_frames = len(ground_truth["frames"])
    if len(image_paths) != annotated_frames:
        raise ValueError(
            f"Kare/anotasyon adedi uyuşmuyor: {len(image_paths)} görüntü, "
            f"{annotated_frames} anotasyon karesi."
        )
    first_image = image_paths[0]
    try:
        import cv2

        image = cv2.imread(str(first_image))
        if image is None:
            raise ValueError(f"Görüntü okunamadı: {first_image}")
        height, width = image.shape[:2]
    except ImportError as error:
        raise RuntimeError("Kare çözünürlüğünü okumak için OpenCV gerekiyor.") from error
    ground_truth["frame_width"] = width
    ground_truth["frame_height"] = height
    (sequence_dir / "ground_truth.json").write_text(
        json.dumps(ground_truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (sequence_dir / "ignored_regions.json").write_text(
        json.dumps(ignored, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "sequence": args.sequence,
        "source": "https://sites.google.com/view/daweidu/projects/ua-detrac",
        "annotation_archive": args.annotations.name,
        "image_archive": IMAGE_ARCHIVE_NAME,
        "image_archive_size_bytes": IMAGE_ARCHIVE_SIZE,
        "extraction_method": "HTTP Range requests; one sequence's ZIP member data only",
        "full_image_archive_downloaded": False if not args.image_archive else None,
        "image_count": len(image_paths),
        "image_size": [width, height],
        "class_counts": {
            name: sum(obj["class_name"] == name for frame in ground_truth["frames"] for obj in frame["objects"])
            for name in ground_truth["evaluated_classes"]
        },
        "track_counts_by_class": ground_truth["track_counts_by_class"],
        "ignored_region_frames": sum(bool(boxes) for boxes in ignored.values()),
    }
    (sequence_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if args.prepare_only:
        return

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA/GPU bu Python oturumunda görünmüyor. Proje GPU talebine uymak için "
            "CPU'ya düşülmedi ve takip ölçümü başlatılmadı."
        )
    weights = ROOT / "yolo26s.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Model ağırlığı yok: {weights}")
    model = YOLO(str(weights))
    predictions = []
    inference_started = time.perf_counter()
    ignored_regions_by_frame = json.loads(
        (sequence_dir / "ignored_regions.json").read_text(encoding="utf-8")
    )
    for frame_index, result in enumerate(
        model.track(
            # Passing a 540-item Python list makes Ultralytics treat the whole
            # list as one batch. A directory source keeps GPU memory bounded
            # while yielding these zero-padded filenames in frame order.
            source=str(image_dir),
            stream=True,
            classes=[2, 5],
            device=0,
            quantize=16,
            imgsz=640,
            conf=0.01,
            iou=0.5,
            agnostic_nms=True,
            tracker=str(ROOT / "tracker_config/bytetrack_traffic.yaml"),
            persist=True,
            verbose=False,
        )
    ):
        frame_objects = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().tolist()
            classes = result.boxes.cls.cpu().tolist()
            ids = (
                result.boxes.id.cpu().tolist()
                if result.boxes.id is not None
                else [None] * len(boxes)
            )
            confs = result.boxes.conf.cpu().tolist()
            for bbox, class_id, track_id, confidence in zip(boxes, classes, ids, confs):
                class_name = {2: "car", 5: "bus"}.get(int(class_id))
                ignored_boxes = ignored_regions_by_frame.get(str(frame_index), [])
                if class_name and not center_in_ignored_region(bbox, ignored_boxes):
                    frame_objects.append(
                        {
                            "track_id": str(int(track_id)) if track_id is not None else None,
                            "class_name": class_name,
                            "bbox_xyxy": bbox,
                            "confidence": confidence,
                        }
                    )
        predictions.append({"frame_index": frame_index, "objects": frame_objects})
        if (frame_index + 1) % 100 == 0 or frame_index + 1 == len(image_paths):
            print(f"GPU takip: {frame_index + 1}/{len(image_paths)}", flush=True)
    prediction_payload = {
        "model": "YOLO26s + ByteTrack",
        "frame_width": width,
        "frame_height": height,
        "frames": predictions,
    }
    elapsed_seconds = time.perf_counter() - inference_started
    prediction_payload["inference_seconds"] = round(elapsed_seconds, 3)
    prediction_payload["inference_fps"] = round(len(image_paths) / elapsed_seconds, 3)
    prediction_payload["device"] = torch.cuda.get_device_name(0)
    (sequence_dir / "predictions_yolo26s.json").write_text(
        json.dumps(prediction_payload, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Tahminler yazıldı: {sequence_dir / 'predictions_yolo26s.json'}")


if __name__ == "__main__":
    main()
