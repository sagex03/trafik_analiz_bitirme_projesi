"""Reference JSON import, history and UI checks using temporary fixtures only."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pair_annotations import (build_reference_review, validate_reference_review,
                              save_reference_review, load_reference_review, reference_review_path)
from risk_events import evaluate_pair_events


def rejected(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("Invalid reference was accepted")


def main():
    video = ROOT / "data/raw/traffic_video4.mp4"
    signature = hashlib.sha256(video.read_bytes()).hexdigest()
    review = build_reference_review(signature, "SOFTWARE FIXTURE; not real human labels", [0, 5], [
        {"Olay türü": "Ani durma", "Birinci nesne": "vehicle-A", "Başlangıç (sn)": 1, "Bitiş (sn)": 2}],
        True, True, ["sudden_stop"])
    assert validate_reference_review(review, signature, 6) == review
    bad_inputs = [[], {**review, "identity_space": "model"}, {**review, "video_sha256": "0" * 64},
                  {**review, "fully_reviewed": "false"}, {**review, "schema_version": 999},
                  {**review, "independent_review_declared": False}, {**review, "reviewer": None},
                  {**review, "events": review["events"] * 2},
                  {**review, "reviewed_interval_seconds": [0, float("nan")]},
                  {**review, "events": [{**review["events"][0], "track_ids": ["A", "B"]}]},
                  {**review, "events": [{**review["events"][0], "event_type": []}]}]
    for invalid in bad_inputs:
        rejected(lambda invalid=invalid: validate_reference_review(invalid, signature, 6))
    rejected(lambda: validate_reference_review(review, signature, 4))
    draft = {**review, "fully_reviewed": False, "independent_review_declared": False}
    assert validate_reference_review(draft, signature)["fully_reviewed"] is False
    rejected(lambda: evaluate_pair_events(draft, []))
    legacy = {**review, "schema_version": 1, "events": [
        {"track_ids": ["A", "B"], "start_seconds": 1, "end_seconds": 2}]}
    legacy.pop("reviewed_event_types")
    assert validate_reference_review(legacy, signature)["reviewed_event_types"] == ["approach"]
    with TemporaryDirectory(prefix="traffic-reference-import-") as folder:
        folder = Path(folder)
        save_reference_review(folder, review)
        path = reference_review_path(folder, signature)
        previous = path.read_bytes()
        rejected(lambda: save_reference_review(folder, {**review, "fully_reviewed": "false"}))
        assert path.read_bytes() == previous
        save_reference_review(folder, draft)
        backups = list((path.parent / "history").glob("*.json"))
        assert len(backups) == 1 and backups[0].read_bytes() == previous
        save_reference_review(folder, draft)
        assert len(list((path.parent / "history").glob("*.json"))) == 1
        assert load_reference_review(folder, signature)["fully_reviewed"] is False
        damaged = b"\xffnot-valid-utf8"
        path.write_bytes(damaged)
        save_reference_review(folder, review)
        assert load_reference_review(folder, signature) == review
        assert any(p.read_bytes() == damaged for p in (path.parent / "history").glob("*.json"))
        # UI writes are redirected to this temporary root, never project labels.
        from streamlit.testing.v1 import AppTest
        ui_root = folder / "ui"
        prefix = ("import importlib, pair_annotations\nimportlib.reload(pair_annotations)\n"
                  "_load = pair_annotations.load_reference_review\n_save = pair_annotations.save_reference_review\n"
                  "pair_annotations.load_reference_review = lambda _root, *args: _load(" + repr(str(ui_root)) + ", *args)\n"
                  "pair_annotations.save_reference_review = lambda _root, value: _save(" + repr(str(ui_root)) + ", value)\n"
                  "from pathlib import Path\n__file__ = " + repr(str(ROOT / "app.py")) + "\n"
                  "exec(compile(Path(__file__).read_text(), __file__, 'exec'))")
        app = AppTest.from_string(prefix, default_timeout=60).run()
        uploader = next(w for w in app.file_uploader if w.label.startswith("Dışarıda hazırlanmış"))
        uploader.set_value(("reference.json", json.dumps(review).encode(), "application/json")).run()
        assert not app.exception
        next(b for b in app.button if b.label == "Bu etiketleri içe aktar").click().run()
        assert not app.exception
        ui_path = reference_review_path(ui_root, signature)
        assert json.loads(ui_path.read_text())["events"] == review["events"]
        for prefix_key in ("reference_independent_", "reference_complete_"):
            next(w for w in app.checkbox if w.key == prefix_key + signature).check()
        app.run()
        next(w for w in app.file_uploader if w.label.startswith("Dışarıda hazırlanmış")).set_value(
            ("draft.json", json.dumps(draft).encode(), "application/json")).run()
        next(b for b in app.button if b.label == "Mevcut kaydı bu dosyayla değiştir").click().run()
        assert not app.exception and json.loads(ui_path.read_text())["fully_reviewed"] is False
        assert not next(w for w in app.checkbox if w.key == "reference_complete_" + signature).value
        unchanged = ui_path.read_bytes()
        for content in (json.dumps({**review, "video_sha256": "0" * 64}).encode(), b"{invalid json"):
            next(w for w in app.file_uploader if w.label.startswith("Dışarıda hazırlanmış")).set_value(
                ("invalid.json", content, "application/json")).run()
            assert not app.exception and ui_path.read_bytes() == unchanged
            assert any("Etiket dosyası içe alınamadı" in error.value for error in app.error)
    evidence = {"scope": "Temporary software fixtures; no real independent labels created",
                "video_binding_and_duration": True, "malformed_references_rejected": len(bad_inputs),
                "draft_remains_draft": True, "legacy_approach_scope_preserved": True,
                "invalid_import_does_not_replace_labels": True, "previous_version_preserved": True,
                "UI_upload_import_replacement_and_errors": True}
    (ROOT / "data/evaluation/reference_import_check.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
