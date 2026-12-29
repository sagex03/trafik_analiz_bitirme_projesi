"""Check that inferred boxes cannot become wrong-way motion evidence."""
import json
from pathlib import Path

from evaluate_roundabout_tau_risk import load_app_helpers

ROOT = Path(__file__).resolve().parents[1]


def frames(inferred_reverse):
    result = []
    for frame in range(120):
        items = []
        for identity in range(4):
            x = 100 + identity * 50 + frame * 2
            items.append({"track_id": identity, "class_name": "car",
                          "bbox": [x, 100, x + 20, 120], "interpolated": False})
        x = 900 - frame * 2
        items.append({"track_id": 9, "class_name": "car",
                      "bbox": [x, 100, x + 20, 120], "interpolated": inferred_reverse})
        result.append(items)
    return result


def main():
    rule = load_app_helpers()["estimate_wrong_way_events"]
    observed, _ = rule(frames(False), 30, 960, frame_height=1080)
    inferred, _ = rule(frames(True), 30, 960, frame_height=1080)
    sparse = frames(False)
    for index, items in enumerate(sparse):
        if not (0 <= index < 15 or 90 <= index < 105):
            sparse[index] = [item for item in items if item["track_id"] != 9]
    sparse_events, _ = rule(sparse, 30, 960, frame_height=1080)
    assert [row["Takip ID"] for row in observed] == [9]
    assert inferred == []
    assert sparse_events == []
    result = {"status": "passed", "observed_reverse_detected": True,
              "interpolated_only_reverse_ignored": True,
              "long_observation_gap_not_counted_as_evidence": True,
              "scope": "Software motion evidence, not independent traffic accuracy"}
    path = ROOT / "data/evaluation/wrong_way_observed_only_check.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
