#!/usr/bin/env python3
"""Fetch one official wrong-way test clip without downloading the full archive.

This prepares raw review media only; it never creates a fully reviewed risk label.
"""

from hashlib import sha256
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_roundabout_tau_test import ARCHIVE_URL, REPO_URL, RangeReader  # noqa: E402

NAME = "no4_cat23_sev4.mp4"
DEST = ROOT / "data/raw/roundabout_tau_risk_review" / NAME
EVIDENCE = ROOT / "data/evaluation/roundabout_tau/wrongway_review_source.json"


def main():
    categories = json.loads((ROOT / "data/evaluation/roundabout_tau/annotations/category_test.json").read_text())
    matches = [row for row in categories if Path(row["video"]).name == NAME]
    if len(matches) != 1 or matches[0]["conversations"][-1]["value"].strip() != "B":
        raise ValueError("Official test category B verification failed")
    description_url = (
        "https://huggingface.co/datasets/yl4300/Roundabout-TAU/resolve/main/"
        "splited_annotations/roundabout_vau_simple_description_qa_pairs_test.json"
    )
    descriptions = json.load(urllib.request.urlopen(description_url, timeout=20))
    described = [row["conversations"][-1]["value"] for row in descriptions
                 if Path(row["video"]).name == NAME]
    if len(described) != 1 or not any(
        marker in described[0].lower() for marker in ("wrong way", "against the normal traffic direction")
    ):
        raise ValueError("Official wrong-way description verification failed")
    remote = RangeReader(ARCHIVE_URL)
    with zipfile.ZipFile(remote) as archive:
        infos = [info for info in archive.infolist() if Path(info.filename).name == NAME]
        if len(infos) != 1 or infos[0].file_size > 100 * 1024 * 1024:
            raise ValueError("Clip missing, ambiguous, or unexpectedly large")
        info = infos[0]
        DEST.parent.mkdir(parents=True, exist_ok=True)
        if DEST.exists():
            content = DEST.read_bytes()
            if len(content) != info.file_size:
                raise ValueError("Existing clip size mismatch; not overwritten")
        else:
            content = archive.read(info)  # ZipFile checks CRC.
            temporary = DEST.with_suffix(".mp4.part")
            temporary.write_bytes(content)
            temporary.replace(DEST)
    record = {
        "source": REPO_URL, "archive": ARCHIVE_URL,
        "official_split": "test", "official_category": "B",
        "official_description_source": description_url,
        "official_description": described[0],
        "category_caveat": "B covers several maneuvers; this specific clip is described as wrong-way in the official simple description, but has no track-ID/time reference.",
        "file": str(DEST.relative_to(ROOT)), "bytes": len(content),
        "sha256": sha256(content).hexdigest(),
        "fully_reviewed_risk_reference": False,
    }
    EVIDENCE.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
