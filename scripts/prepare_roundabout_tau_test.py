#!/usr/bin/env python3
"""Download only selected Roundabout-TAU A/C clips using HTTP byte ranges.

Uses Python's standard library. It does not fetch the 7 GB archive in full.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


ARCHIVE_URL = (
    "https://huggingface.co/datasets/yl4300/Roundabout-TAU/resolve/main/videos.zip"
)
REPO_URL = "https://huggingface.co/datasets/yl4300/Roundabout-TAU"
ANNOTATION_BASE = (
    "https://huggingface.co/datasets/yl4300/Roundabout-TAU/resolve/main/"
    "splited_annotations/roundabout_vau_"
)
CHUNK_SIZE = 4 * 1024 * 1024


def fetch_json(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "traffic-analysis-project/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


class RangeReader:
    """Seekable read-only view of an HTTP file with a small block cache."""

    def __init__(self, url: str, block_size: int = CHUNK_SIZE):
        self.url = url
        self.block_size = block_size
        self.position = 0
        self.cache_start = -1
        self.cache = b""
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            content_range = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes\s+0-0/(\d+)", content_range)
            if response.status != 206 or not match:
                raise RuntimeError("Sunucu HTTP Range isteğini desteklemiyor; tam arşiv alınmadı.")
            self.size = int(match.group(1))
            self.etag = response.headers.get("ETag")

    def seek(self, offset: int, whence: int = 0):
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self.position + offset
        elif whence == 2:
            position = self.size + offset
        else:
            raise ValueError("Invalid whence")
        if position < 0:
            raise ValueError("Negative seek position")
        self.position = position
        return position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def readable(self):
        return True

    def read(self, size: int = -1):
        if size is None or size < 0:
            size = self.size - self.position
        end = min(self.size, self.position + size)
        output = bytearray()
        while self.position < end:
            block_start = (self.position // self.block_size) * self.block_size
            if not (self.cache_start <= self.position < self.cache_start + len(self.cache)):
                block_end = min(self.size, block_start + self.block_size) - 1
                request = urllib.request.Request(
                    self.url,
                    headers={"Range": f"bytes={block_start}-{block_end}"},
                )
                with urllib.request.urlopen(request, timeout=120) as response:
                    content_range = response.headers.get("Content-Range", "")
                    if response.status != 206 or not content_range.startswith(
                        f"bytes {block_start}-"
                    ):
                        raise RuntimeError(f"Beklenmeyen Range yanıtı: {content_range!r}")
                    self.cache = response.read()
                    self.cache_start = block_start
            cache_offset = self.position - self.cache_start
            take = min(end - self.position, len(self.cache) - cache_offset)
            if take <= 0:
                raise IOError("Range yanıtı eksik veri içeriyor.")
            output.extend(self.cache[cache_offset : cache_offset + take])
            self.position += take
        return bytes(output)


def video_name(record: dict) -> str:
    return Path(record["video"]).name


def answer(record: dict) -> str:
    return record["conversations"][-1]["value"].strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-mb", type=int, default=600)
    parser.add_argument("--positive-count", type=int, default=20, help="Train kalibrasyonunda C sınıfından seçilecek klip sayısı")
    parser.add_argument("--negative-count", type=int, default=20, help="Train kalibrasyonunda A sınıfından seçilecek klip sayısı")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--exclude-manifest", type=Path,
        help="Train seçiminde bu manifestte bulunan klipleri örnekleme dışında tut.",
    )
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()

    split_suffix = "test" if args.split == "test" else "train"
    category_url = f"{ANNOTATION_BASE}category_qa_pairs_{split_suffix}.json"
    window_url = f"{ANNOTATION_BASE}time_window_qa_pairs_{split_suffix}.json"
    output_dir = args.output_dir or Path(
        "data/raw/roundabout_tau_test"
        if args.split == "test"
        else "data/raw/roundabout_tau_train_calibration"
    )
    categories = fetch_json(category_url)
    windows = {video_name(row): answer(row) for row in fetch_json(window_url)}
    eligible = {
        category: [row for row in categories if answer(row) == category]
        for category in ("A", "C")
    }
    if args.split == "test":
        sample = eligible
    else:
        rng = random.Random(args.seed)
        excluded = set()
        if args.exclude_manifest:
            prior = json.loads(args.exclude_manifest.read_text(encoding="utf-8"))
            excluded = {row["file"] for row in prior.get("videos", [])}
        eligible = {
            category: [row for row in rows if video_name(row) not in excluded]
            for category, rows in eligible.items()
        }
        if len(eligible["C"]) < args.positive_count or len(eligible["A"]) < args.negative_count:
            raise RuntimeError("Train bölümünde istenen A/C örnek sayısı yok.")
        sample = {
            "C": rng.sample(eligible["C"], args.positive_count),
            "A": rng.sample(eligible["A"], args.negative_count),
        }
    selected = {video_name(row): answer(row) for group in sample.values() for row in group}
    if args.split == "test" and len(selected) != 27:
        raise RuntimeError(f"Beklenen 27 A/C test klibi yerine {len(selected)} bulundu.")

    remote = RangeReader(ARCHIVE_URL)
    with zipfile.ZipFile(remote) as archive:
        by_name = {Path(info.filename).name: info for info in archive.infolist()}
        missing = sorted(set(selected) - set(by_name))
        if missing:
            raise RuntimeError(f"Arşivde bulunmayan klipler: {missing}")
        total_compressed = sum(by_name[name].compress_size for name in selected)
        total_size = sum(by_name[name].file_size for name in selected)
        if total_compressed > args.max_mb * 1024 * 1024:
            raise RuntimeError(
                f"Seçili arşiv kapsamı {total_compressed / 1024**2:.1f} MB; "
                f"--max-mb sınırı {args.max_mb} MB."
            )
        print(
            f"Seçilen: {len(selected)} klip; arşivden yaklaşık "
            f"{total_compressed / 1024**2:.1f} MB, açılmış {total_size / 1024**2:.1f} MB"
        )
        if args.list_only:
            for name in sorted(selected):
                print(f"{selected[name]}\t{name}")
            return 0

        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "dataset": "Roundabout-TAU",
            "split": args.split,
            "source": REPO_URL,
            "archive": ARCHIVE_URL,
            "selection": (
                "all official test clips from categories A/C"
                if args.split == "test"
                else f"seed {args.seed}; {args.positive_count} train C clips and {args.negative_count} train A clips"
                + (f"; excluding {args.exclude_manifest}" if args.exclude_manifest else "")
            ),
            "category_annotations": category_url,
            "time_window_annotations": window_url,
            "license_claimed_by_dataset_card": "MIT",
            "archive_size_bytes": remote.size,
            "archive_etag": remote.etag,
            "videos": [],
        }
        for index, name in enumerate(sorted(selected), start=1):
            info = by_name[name]
            destination = output_dir / name
            if not destination.exists() or destination.stat().st_size != info.file_size:
                temporary = destination.with_suffix(destination.suffix + ".part")
                try:
                    with archive.open(info) as source, temporary.open("wb") as target:
                        shutil.copyfileobj(source, target, length=CHUNK_SIZE)
                    temporary.replace(destination)
                except Exception:
                    temporary.unlink(missing_ok=True)
                    raise
            manifest["videos"].append(
                {
                    "file": name,
                    "category": selected[name],
                    "event_window": windows.get(name),
                    "archive_compressed_bytes": info.compress_size,
                    "size_bytes": info.file_size,
                }
            )
            print(f"[{index}/{len(selected)}] {name} ({selected[name]})")
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (urllib.error.URLError, TimeoutError, OSError, zipfile.BadZipFile) as error:
        print(f"Hazırlama başarısız: {error}", file=sys.stderr)
        raise SystemExit(2)
