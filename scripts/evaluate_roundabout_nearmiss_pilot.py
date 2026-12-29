"""One-clip exploratory approach review using raw video and source time window.

The source category and window are coarse clip annotations, not actor-level
human ground truth. The reference pair was identified by one visual reviewer;
this small, selected pilot must not be used as final risk acceptance.
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pair_annotations import build_reference_review, map_pair_predictions
from risk_events import evaluate_pair_events

VIDEO_NAME = "RangelineSMedicalDr_av_27_30_2.mp4"
VIDEO = ROOT / "data/raw/roundabout_tau_test" / VIDEO_NAME
PREDICTIONS = ROOT / "runs/roundabout_nearmiss_320p_predictions.json"
ANNOTATIONS = ROOT / "data/evaluation/roundabout_tau/annotations"
OUTPUT = ROOT / "data/evaluation/roundabout_tau/nearmiss_pilot.json"


def source_answer(filename):
    rows = json.loads((ANNOTATIONS / filename).read_text(encoding="utf-8"))
    matches = [row for row in rows if row["video"].endswith("/" + VIDEO_NAME)]
    assert len(matches) == 1
    return matches[0]["conversations"][-1]["value"]


def main():
    assert source_answer("category_test.json") == "C"
    assert source_answer("time_window_test.json") == "[1, 3]"
    video_sha = hashlib.sha256(VIDEO.read_bytes()).hexdigest()
    raw_predictions = PREDICTIONS.read_bytes()
    analysis = json.loads(raw_predictions)
    assert analysis["video"] == VIDEO_NAME and len(analysis["frames"]) == 159
    assert analysis["fps"] == 10

    # A full-frame contact sheet was reviewed for all 159 frames. The red car
    # and the foreground white SUV are the visually selected source C pair.
    # Official time window is broad; it is not an exact onset/offset label.
    review = build_reference_review(
        video_sha, "Codex; one visual reviewer", [0, 15.9],
        [{"Olay türü": "approach", "Birinci nesne": "red_car",
          "İkinci nesne": "foreground_white_suv",
          "Başlangıç (sn)": 1.0, "Bitiş (sn)": 3.0}],
        fully_reviewed=True, independent_review=True,
        reviewed_event_types=["approach"],
    )
    review["annotation_source"] = (
        "Roundabout-TAU generated C/time-window metadata plus one raw-video visual reviewer"
    )
    mapped = map_pair_predictions(review, analysis["event_candidates"],
                                  {"1": "red_car", "4": "foreground_white_suv"})
    standard = evaluate_pair_events(review, mapped["events"], score_threshold=60)
    sensitivity = evaluate_pair_events(review, mapped["events"], score_threshold=30)
    matched_candidate = next(event for event in analysis["event_candidates"]
                             if set(event["track_ids"]) == {"1", "4"})
    other_candidates = [event for event in analysis["event_candidates"]
                        if event is not matched_candidate]
    highest_other_score = max((event["peak_score"] for event in other_candidates),
                              default=None)
    report = {
        "scope": "One selected 15.9 s Roundabout-TAU clip, approach type only",
        "video": VIDEO_NAME,
        "video_sha256": video_sha,
        "prediction_sha256": hashlib.sha256(raw_predictions).hexdigest(),
        "source_category": "C (near-collision/collision; generated source annotation)",
        "source_time_window_seconds": [1, 3],
        "reference": review,
        "model_to_reference_identity_mapping": mapped["identity_mapping"],
        "model_candidate_episodes": analysis["event_candidates"],
        "standard_threshold_60": standard,
        "exploratory_threshold_30": sensitivity,
        "score_ranking_diagnostic": {
            "source_window_pair_peak_score": matched_candidate["peak_score"],
            "highest_other_pair_peak_score": highest_other_score,
            "score_threshold_alone_cannot_isolate_source_pair": (
                highest_other_score is not None
                and highest_other_score >= matched_candidate["peak_score"]
            ),
        },
        "eligible_for_final_risk_acceptance": False,
        "limits": [
            "Selected positive clip, one reviewer, no second independent actor/time check.",
            "Source category/time labels are generated annotations, not manually verified actor-level truth.",
            "Source time window [1,3] is broad and may not match precise hazard onset/offset.",
            "Only approach was reviewed; sudden stop and wrong way cannot be scored from this clip.",
            "Threshold 30 is a sensitivity check on this same clip, not a validated new default.",
        ],
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({"threshold_60": standard, "threshold_30": sensitivity},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
