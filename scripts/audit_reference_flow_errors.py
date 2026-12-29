"""Explain held-out wrong-way misses without tuning the production rule.

OTA labels are partial and provider YOLOv8 tracks are model estimates. This
audit describes the frozen test result; it does not select thresholds.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_ota_risk_pilot import input_frames
from direction_reference import _samples

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/evaluation/ota_risk"


def supported_vector(votes):
    if len(votes) < 4:
        return None
    array = np.asarray([vote[1:] for vote in votes])
    support = array @ array.T >= .72
    group = array[support[int(np.argmax(support.sum(axis=1)))]]
    if len(group) / len(votes) < .7:
        return None
    vector = group.sum(axis=0)
    return vector / np.linalg.norm(vector)


def main():
    results = json.loads((DIRECTORY / "reference_flow_module_metrics.json").read_text())
    cases = []
    for path in sorted(DIRECTORY.glob("*_manifest.json")):
        manifest = json.loads(path.read_text())
        profile = json.loads((DIRECTORY / f"{manifest['scene']}_flow_reference.json").read_text())
        cells = {tuple(row["cell"]): supported_vector(row["votes"]) for row in profile["cells"]}
        for result in results["windows"]:
            if result["scene"] != manifest["scene"] or not (result["scores"]["reference_iou"]["FP"] or result["scores"]["reference_iou"]["FN"]):
                continue
            window = manifest["windows"][result["window"]]
            rows = json.loads((ROOT / window["file"]).read_text())
            frames, origin, _, _ = input_frames(rows, 1920, 1080)
            references = []
            for label in window["source_labels"]:
                if label["label"] not in (22, 23):
                    continue
                actor = label["object_id"]
                start = (label["start_timestamp"] - origin) / 1000
                end = (label["end_timestamp"] - origin) / 1000
                counts = Counter()
                for identity, sample in _samples(frames, 10, 1080):
                    if identity != actor or not start <= sample["frame"] / 10 <= end:
                        continue
                    counts["observed_motion_samples"] += 1
                    vector = cells.get(sample["cell"])
                    if vector is None:
                        continue
                    counts["supported_reference_samples"] += 1
                    cosine = sample["direction"][0] * vector[0] + sample["direction"][1] * vector[1]
                    if cosine <= -.75:
                        counts["opposite_samples"] += 1
                    elif cosine >= .75:
                        counts["aligned_samples"] += 1
                references.append({"actor_id": actor, "source_label": label["label"],
                                   "label_start_seconds": round(start, 2), "label_end_seconds": round(end, 2),
                                   **counts})
            cases.append({"scene": manifest["scene"], "window": result["window"],
                          "score": {key: result["scores"]["reference_iou"][key] for key in ("TP", "FP", "FN")},
                          "wrong_way_labels": references,
                          "predictions": result["candidate_events"]})
    output = {"scope": "Frozen 27-window optional-reference diagnostic; no threshold tuning",
              "source_exhaustive": False, "input_tracks": "provider YOLOv8 estimates",
              "false_positive_label": "Unmatched to published labels; may include unlabelled real events",
              "case_count": len(cases), "cases": cases}
    path = DIRECTORY / "reference_flow_error_audit.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"case_count": len(cases), "cases": [
        {"scene": case["scene"], "window": case["window"], "score": case["score"],
         "labels": case["wrong_way_labels"]} for case in cases]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
