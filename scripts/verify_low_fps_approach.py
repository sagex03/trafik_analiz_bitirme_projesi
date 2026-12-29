"""Check real three-frame persistence at low FPS and a separated safe pair."""

import json
from pathlib import Path
import sys

from evaluate_roundabout_tau_risk import load_app_helpers


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risk_events import extract_risk_events


def scenario(second_y):
    def box(identity, x, y):
        return {"track_id": identity, "class_name": "car",
                "bbox": [x - 5, y - 5, x + 5, y + 5]}
    return [[box(1, 100 + 10 * frame / 2.5, 100),
             box(2, 140 - 10 * frame / 2.5, second_y)]
            for frame in range(8)]


def main():
    rule = load_app_helpers()["estimate_approach_risks"]
    approaching, series = rule(scenario(100), 2.5, include_diagnostics=True)
    safe, safe_series = rule(scenario(130), 2.5, include_diagnostics=True)
    episodes = extract_risk_events(series, 2.5)
    assert len(approaching) == len(episodes) == 1
    assert episodes[0]["track_ids"] == ["1", "2"]
    assert episodes[0]["observed_candidate_frames"] >= 3
    assert safe == [] and safe_series == []
    result = {"status": "passed", "fps": 2.5,
              "continuous_approach_detected": True,
              "separated_safe_pair_ignored": True,
              "scope": "Synthetic timing correctness; not real conflict recall"}
    path = ROOT / "data/evaluation/low_fps_approach_check.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
