"""Adversarial software checks for typed risk measurement; no accuracy claim."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from evaluate_roundabout_tau_risk import load_app_helpers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pair_annotations import build_reference_review, map_pair_predictions
from risk_events import EVENT_TYPE_LABELS, evaluate_pair_events


def main():
    rows = [
        {"Olay türü": "Tehlikeli yakınlaşma", "Birinci nesne": "a", "İkinci nesne": "b", "Başlangıç (sn)": 1, "Bitiş (sn)": 2},
        {"Olay türü": "Ani durma", "Birinci nesne": "a", "Başlangıç (sn)": 3, "Bitiş (sn)": 4},
        {"Olay türü": "Ters yön", "Birinci nesne": "a", "Başlangıç (sn)": 3, "Bitiş (sn)": 4},
        {"Olay türü": "Ters yön", "Birinci nesne": "b", "Başlangıç (sn)": 7, "Bitiş (sn)": 8},
    ]
    review = build_reference_review("0" * 64, "SOFTWARE FIXTURE; not a human review", [0, 10], rows,
                                    True, True, list(EVENT_TYPE_LABELS))
    def event(kind, ids, start, end, **extra):
        return {"event_type": kind, "track_ids": ids, "start_seconds": start, "end_seconds": end, **extra}
    predictions = [event("approach", ["10", "20"], 1, 2, peak_score=80),
                   event("approach", ["20", "10"], 1, 2, peak_score=90),
                   event("approach", ["10", "20"], 1, 2, peak_score=59),
                   event("sudden_stop", ["10"], 3, 4), event("sudden_stop", ["10"], 3, 4),
                   event("wrong_way", ["30"], 7, 8), event("sudden_stop", ["10"], 12, 13)]
    mapped = map_pair_predictions(review, predictions, {"10": "a", "20": "b"})
    result = evaluate_pair_events(review, mapped["events"])
    assert (result["TP"], result["FP"], result["FN"]) == (2, 3, 2)
    assert result["outside_review_predictions"] == 1
    assert result["per_event_type"]["wrong_way"]["TP"] == 0
    assert result["per_event_type"]["wrong_way"]["FN"] == 2
    high_threshold = evaluate_pair_events(review, mapped["events"], score_threshold=100)
    assert high_threshold["per_event_type"]["sudden_stop"] == result["per_event_type"]["sudden_stop"]
    assert high_threshold["per_event_type"]["approach"]["TP"] == 0
    duplicate_ids = map_pair_predictions(review, predictions[:1], {"10": "a", "20": "a"})
    assert evaluate_pair_events(review, duplicate_ids["events"])["TP"] == 0
    legacy = deepcopy(review)
    legacy.pop("reviewed_event_types")
    legacy["schema_version"] = 1
    legacy["events"] = [{k: v for k, v in review["events"][0].items() if k != "event_type"}]
    legacy_score = evaluate_pair_events(legacy, mapped["events"])
    assert (legacy_score["TP"], legacy_score["FP"], legacy_score["FN"]) == (1, 1, 0)
    assert legacy_score["reviewed_event_types"] == ["approach"]
    assert legacy_score["unreviewed_type_predictions"] == 4
    for invalid in ({**review, "fully_reviewed": False}, {**review, "independent_review_declared": False},
                    {**review, "events": review["events"] + review["events"][:1]}):
        try:
            evaluate_pair_events(invalid, mapped["events"])
        except ValueError:
            pass
        else:
            raise AssertionError("Draft, non-independent or duplicate reference was accepted")
    try:
        build_reference_review("0" * 64, "fixture", [0, 10], [{**rows[1], "İkinci nesne": "b"}],
                               reviewed_event_types=["sudden_stop"])
    except ValueError:
        pass
    else:
        raise AssertionError("Single-object event accepted two objects")
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "truth.json").write_text(json.dumps(review))
        (folder / "predictions.json").write_text(json.dumps(mapped))
        subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_pair_risk.py"),
                        str(folder / "truth.json"), str(folder / "predictions.json"),
                        "--output", str(folder / "metrics.json")], check=True, capture_output=True)
        assert json.loads((folder / "metrics.json").read_text())["per_event_type"] == result["per_event_type"]
    from streamlit.testing.v1 import AppTest
    for saved in (review, legacy):
        prefix = "import pair_annotations\npair_annotations.load_reference_review = lambda *_: " + repr(saved) + "\n"
        source = prefix + "from pathlib import Path\n__file__ = " + repr(str(ROOT / "app.py")) + "\nexec(compile(Path(__file__).read_text(), __file__, 'exec'))"
        app = AppTest.from_string(source, default_timeout=60).run()
        assert not app.exception
        selector = next(w for w in app.multiselect if w.label == "İncelediğim olay türleri")
        expected = [EVENT_TYPE_LABELS[kind] for kind in saved.get("reviewed_event_types", ["approach"])]
        assert selector.value == expected
        editors = [x.value for x in app.dataframe if "Olay türü" in x.value.columns]
        assert len(editors) == 1 and len(editors[0]) == len(saved["events"])
        if saved is review:
            assert editors[0].iloc[1]["İkinci nesne"] == ""
            # Render the actual post-analysis metric table using a synthetic
            # cached measurement; no fixture is saved as a human annotation.
            digest = hashlib.sha256(json.dumps(
                {"review": review, "events": predictions,
                 "analysis": app.session_state["analysis_signature"]},
                sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            state = {"processed_video": (ROOT / "data/raw/traffic_video4.mp4").read_bytes(),
                     "processed_frames": 1, "processed_device": "software fixture; no inference",
                     "end_to_end_fps": 1.0, "analysis_elapsed_seconds": 1.0,
                     "video_summary": [], "risk_summary": [],
                     "tracking_predictions": {"risk_events": [], "event_candidates": predictions},
                     f"pair_risk_result_{digest}": {"metrics": result, "mapped_predictions": mapped}}
            for key, value in state.items():
                app.session_state[key] = value
            app.run()
            assert not app.exception
            tables = [x.value for x in app.dataframe if {"Tür", "TP", "F1"} <= set(x.value.columns)]
            assert len(tables) == 1 and len(tables[0]) == 4
            assert set(tables[0]["Tür"]) == {"Genel", *EVENT_TYPE_LABELS.values()}
    helpers = load_app_helpers()
    payload = {"processed_frames": 1, "processed_device": "fixture", "video_summary": [],
               "flow_summary": [], "density_summary": [], "average_density": 0,
               "lane_density_summary": [], "motion_summary": [], "risk_summary": [],
               "pair_risk_metrics": result, "event_candidates": predictions}
    report = helpers["build_analysis_report"]("fixture.mp4", "0" * 64, {}, payload, {})
    exported = json.loads(json.dumps(report, allow_nan=False))
    assert exported["basari_olcutleri"]["bagimsiz_olay_turu_risk_precision_recall_f1"] == result
    assert exported["basari_olcutleri"]["bagimsiz_cift_zaman_risk_precision_recall_f1"] is None
    assert exported["analiz"]["tum_risk_olay_adaylari"] == predictions
    evidence = {"scope": "Synthetic software and UI/CLI interoperability; NOT real risk precision/recall/F1",
                "typed_matching_and_false_negatives": True, "duplicate_alarm_and_identity_handling": True,
                "approach_only_threshold": True, "legacy_scope_preserved": True,
                "draft_and_invalid_single_object_rejected": True, "reference_editor_UI": True,
                "CLI_roundtrip": True, "metric_table_and_combined_report": True,
                "synthetic_counts": {k: result[k] for k in ("TP", "FP", "FN")}}
    (ROOT / "data/evaluation/typed_risk_evaluation_check.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
