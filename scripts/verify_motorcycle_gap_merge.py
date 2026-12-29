"""Replay real detections and adversarial identity cases for gap-fragment merging.

The two traffic-video GT sets cover only 17 approximate motorcycle frames.
Synthetic cases below are software checks, not an accuracy measurement.
"""

from copy import deepcopy
import argparse
import json
from pathlib import Path

from evaluate_roundabout_tau_risk import load_app_helpers
from evaluate_tracking_sample import evaluate_tracking

ROOT = Path(__file__).resolve().parents[1]


def verify_gpu_render(helpers):
    import cv2
    import torch

    helpers["require_gpu_device"]()
    class Progress:
        def progress(self, *_args, **_kwargs):
            pass
    source = ROOT / "data/raw/traffic_video3.mp4"
    result = helpers["detect_full_video"](
        helpers["LocalVideo"](source), helpers["load_detector"]("yolo26s.pt"), Progress())
    predictions = result[17]
    motorcycle_ids = {x["track_id"] for f in predictions["frames"] for x in f["objects"]
                      if x["class_name"] == "motorcycle"}
    assert len(motorcycle_ids) == 1
    assert predictions["processing_version"] == helpers["PROCESSING_VERSION"]
    candidates = predictions["event_candidates"]
    assert len(candidates) == len(predictions["risk_events"]) + len(result[9]) + len(result[10])
    for candidate in candidates:
        kind = candidate["event_type"]
        assert len(candidate["track_ids"]) == (2 if kind == "approach" else 1)
        assert 0 <= candidate["start_seconds"] < candidate["end_seconds"] <= 251 / 30
        if kind != "approach":
            assert "peak_score" not in candidate
    assert any(x["gap_fragment_merged"] for f in predictions["frames"] for x in f["objects"])
    assert all({"interpolated", "rider_merged", "gap_fragment_merged"} <= x.keys()
               for f in predictions["frames"] for x in f["objects"])
    directory = ROOT / "data/evaluation/motorcycle_gap_output"
    directory.mkdir(exist_ok=True)
    output = directory / "corrected_traffic_video3.mp4"
    output.write_bytes(result[0])
    capture = cv2.VideoCapture(str(output))
    output_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    assert output_count == result[13] == len(predictions["frames"]) == 251
    (directory / "tracking_predictions.json").write_text(json.dumps(predictions, allow_nan=False) + "\n")
    check = {"scope": "Real GPU rendering integration; not full-video ground-truth accuracy",
             "frames": output_count, "device": torch.cuda.get_device_name(result[14]),
             "end_to_end_fps": result[16], "motorcycle_ids": sorted(motorcycle_ids),
             "processing_version": predictions["processing_version"], "provenance_flags_verified": True,
             "typed_candidate_counts": {kind: sum(row["event_type"] == kind for row in candidates)
                                         for kind in ("approach", "sudden_stop", "wrong_way")}}
    (directory / "gpu_check.json").write_text(json.dumps(check, indent=2) + "\n")
    return check


def metrics(frames, ground_truth, helpers, votes):
    frames = deepcopy(frames)
    for items in frames:
        helpers["stabilize_track_classes"](items, votes)
    predictions = {"frame_width": ground_truth["frame_width"], "frame_height": ground_truth["frame_height"],
                   "frames": [{"frame_index": n, "objects": [
                       {"track_id": str(x["track_id"]) if x["track_id"] is not None else None,
                        "class_name": x["class_name"], "bbox_xyxy": x["bbox"]} for x in items]}
                       for n, items in enumerate(frames)]}
    result = evaluate_tracking(ground_truth, predictions)
    return {**result["overall"], "HOTA": result["hota"]["per_class"]["overall"]["HOTA"]}


def synthetic_checks(merge):
    def item(track_id, box, inferred=False):
        return {"track_id": track_id, "class_name": "motorcycle", "bbox": box[:],
                "confidence": 0.8, "interpolated": inferred}
    fixture = [[item(1, [0, 0, 100, 100], n in (10, 11, 12, 13))] for n in range(30)]
    for n in range(10, 15):
        fixture[n].append(item(2, [20, 10, 80, 90]))
    merged = merge(deepcopy(fixture))
    assert all(len(items) == 1 and items[0]["track_id"] == 1 for items in merged)
    assert all(items[0]["bbox"][2] - items[0]["bbox"][0] >= 100 for items in merged)
    with_person = deepcopy(fixture)
    person = {"track_id": 2, "class_name": "person", "bbox": [300, 0, 320, 80], "confidence": 0.9}
    with_person[0].append(person)
    assert person in merge(with_person)[0]
    # Two directly observed motorcycles remain two even with strongly overlapping boxes.
    observed = deepcopy(fixture)
    for items in observed:
        items[0]["interpolated"] = False
    assert merge(deepcopy(observed)) == observed
    # No actual overlap anchor: uncertainty alone must never join identities.
    no_anchor = deepcopy(fixture)
    no_anchor[14][1]["bbox"] = [200, 0, 250, 100]
    assert merge(deepcopy(no_anchor)) == no_anchor
    # Two plausible parent identities: abstain instead of choosing arbitrarily.
    ambiguous = deepcopy(fixture)
    for n, items in enumerate(ambiguous):
        items.append(item(3, [0, 0, 100, 100], n in (10, 11, 12, 13)))
    assert merge(deepcopy(ambiguous)) == ambiguous


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true", help="Also run the real GPU renderer and save its MP4.")
    args = parser.parse_args()
    helpers = load_app_helpers()
    merge = helpers["merge_motorcycle_gap_fragments"]
    synthetic_checks(merge)
    evidence = {"scope": "Same-detection replay; selected approximate motorcycle GT; not independent/full-video accuracy",
                "synthetic_identity_cases_passed": True, "sequences": []}
    for sequence in ("traffic_video3_tracking", "traffic_video4_tracking",
                     "mot17_tracking/MOT17-02-FRCNN", "mot17_tracking/MOT17-04-FRCNN"):
        directory = ROOT / "data/evaluation" / sequence
        capture = json.loads((directory / "app_filter_capture.json").read_text())
        helpers["merge_motorcycle_gap_fragments"] = lambda frames: frames
        before, before_votes = helpers["postprocess_video_detections"](deepcopy(capture["prepared"]))
        helpers["merge_motorcycle_gap_fragments"] = merge
        after, after_votes = helpers["postprocess_video_detections"](deepcopy(capture["prepared"]))
        assert [[x for x in items if x["class_name"] != "motorcycle"] for items in before] == [
            [x for x in items if x["class_name"] != "motorcycle"] for items in after]
        record = {"sequence": sequence, "frames": len(after), "other_classes_identical": True}
        if not sequence.startswith("mot17"):
            truth = json.loads((directory / "ground_truth.json").read_text())
            record["before"] = metrics(before, truth, helpers, before_votes)
            record["after"] = metrics(after, truth, helpers, after_votes)
            if sequence == "traffic_video3_tracking":
                assert record["after"]["IDF1"] == 1.0
                before_ids = {x["track_id"] for items in before for x in items if x["class_name"] == "motorcycle"}
                after_ids = {x["track_id"] for items in after for x in items if x["class_name"] == "motorcycle"}
                assert len(before_ids) == 2 and len(after_ids) == 1
                before_risk = helpers["estimate_approach_risks"](before, 30, include_diagnostics=True)[1]
                after_risk = helpers["estimate_approach_risks"](after, 30, include_diagnostics=True)[1]
                assert any(set(pair["track_ids"]) == set(map(str, before_ids)) for pair in before_risk)
                assert not any(set(pair["track_ids"]) == set(map(str, before_ids)) for pair in after_risk)
                record["duplicate_motorcycle_risk_pair_removed"] = True
            else:
                assert record["before"] == record["after"]
        evidence["sequences"].append(record)
    if args.render:
        evidence["gpu_render"] = verify_gpu_render(helpers)
    destination = ROOT / "data/evaluation/motorcycle_gap_merge_check.json"
    destination.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(evidence, ensure_ascii=False))


if __name__ == "__main__":
    main()
