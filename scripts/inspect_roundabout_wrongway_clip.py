"""Run the existing GPU web pipeline on the official wrong-way review clip.

Diagnostic only: the source provides a clip description, not full track/time GT.
"""

import hashlib
import json
from pathlib import Path

import torch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data/raw/roundabout_tau_risk_review/no4_cat23_sev4.mp4"
OUT = ROOT / "data/evaluation/roundabout_tau/wrongway_app_diagnostic.json"


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA erişilemiyor; bu gerçek GPU denemesi CPU'da çalıştırılmaz.")
    data = VIDEO.read_bytes()
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    next(item for item in app.radio if item.label == "Video kaynağı").set_value(
        "Bilgisayarımdan yükle"
    ).run()
    app.file_uploader[0].set_value((VIDEO.name, data, "video/mp4")).run()
    assert not app.exception and not app.error
    next(item for item in app.button if item.label == "Tüm videoda nesne tespiti ve takibi yap")\
        .click().run(timeout=180)
    assert not app.exception and not app.error
    predictions = app.session_state["tracking_predictions"]
    coverage_warning_visible = any(
        "bazı bölgeler değerlendirilemedi" in item.value
        for item in app.warning
    )
    assert coverage_warning_visible
    target_frames = []
    for frame in predictions["frames"]:
        for item in frame["objects"]:
            if item.get("track_id") == "25":
                target_frames.append(frame["time_seconds"])
    preview = ROOT / "runs/roundabout_wrongway_app_preview.mp4"
    preview.parent.mkdir(exist_ok=True)
    preview.write_bytes(app.session_state["processed_video"])
    saved = ROOT / "runs/roundabout_wrongway_app_predictions.json"
    saved.write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")
    evidence = {
        "scope": "Official wrong-way-described clip, app GPU diagnostic; not full GT/F1",
        "video_sha256": hashlib.sha256(data).hexdigest(),
        "official_description": "A car drives toward the roundabout from the inner exit lane against the normal traffic direction.",
        "device": app.session_state["processed_device"],
        "frames": app.session_state["processed_frames"],
        "end_to_end_fps": app.session_state["end_to_end_fps"],
        "detector_image_size": predictions["detector_image_size"],
        "wrong_way_events": app.session_state["wrong_way_events"],
        "official_positive_clip_detected": bool(app.session_state["wrong_way_events"]),
        "wrong_way_diagnostics": app.session_state["wrong_way_diagnostics"],
        "coverage_warning_visible": coverage_warning_visible,
        "visually_marked_target_track_id_in_this_run": "25",
        "target_visible_frames": len(target_frames),
        "target_visible_interval_seconds": [min(target_frames), max(target_frames)] if target_frames else None,
        "preview": str(preview.relative_to(ROOT)),
        "predictions": str(saved.relative_to(ROOT)),
        "complete_track_time_reference": False,
        "eligible_for_final_f1": False,
    }
    OUT.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in evidence.items() if key != "official_description"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
