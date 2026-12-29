"""Evaluate typed reference events (legacy command name retained).

Approaches use two IDs and a risk score; sudden stops/wrong-way use one ID and
their rule decision. Only explicitly reviewed event types are scored.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from risk_events import evaluate_pair_events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=60)
    parser.add_argument("--temporal-iou", type=float, default=0.1)
    args = parser.parse_args()
    truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    if predictions.get("identity_space") != "reference":
        raise ValueError("Tahmin ID'leri bağımsız referans ID'lerine eşlenmeden ölçülemez.")
    if not truth.get("video_sha256") or truth["video_sha256"] != predictions.get("video_sha256"):
        raise ValueError("Yer-gerçeği ve tahmin aynı video SHA256 değerini taşımalı.")
    result = evaluate_pair_events(truth, predictions["events"], args.temporal_iou, args.threshold)
    result["video_sha256"] = truth["video_sha256"]
    result["reviewer"] = truth["reviewer"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
