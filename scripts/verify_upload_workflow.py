"""Exercise real UploadedFile -> GPU analysis -> replacement/removal/invalid input.

Uses Streamlit's installed FileUploader test API, not a mocked upload. It does
not certify a native browser/OS file chooser or detection/risk accuracy.
"""

import hashlib
import json
from pathlib import Path

import torch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA yok; GPU yükleme kontrolü CPU'da çalıştırılmadı.")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    next(w for w in app.radio if w.label == "Video kaynağı").set_value("Bilgisayarımdan yükle").run()
    assert not app.exception and len(app.file_uploader) == 1
    assert {"mp4", "mov", "avi"} <= {extension.lstrip(".") for extension in app.file_uploader[0].allowed_type}
    data = (ROOT / "data/raw/traffic_video3.mp4").read_bytes()
    upload = ("yukleme_kontrolu.mp4", data, "video/mp4")
    app.file_uploader[0].set_value(upload).run()
    assert not app.exception
    assert any("Video seçildi: yukleme_kontrolu.mp4" in message.value for message in app.success)
    next(b for b in app.button if b.label == "Tüm videoda nesne tespiti ve takibi yap").click().run(timeout=90)
    assert not app.exception and not app.error
    assert app.session_state["processed_frames"] == 251
    assert app.session_state["video_signature"] == hashlib.sha256(data).hexdigest()
    assert app.session_state["processed_device"] == torch.cuda.get_device_name(0)
    predictions = app.session_state["tracking_predictions"]
    assert predictions["video"] == upload[0] and len(predictions["frames"]) == 251
    assert len(predictions["event_candidates"]) == (len(predictions["risk_events"])
        + len(app.session_state["sudden_stop_events"]) + len(app.session_state["wrong_way_events"]))
    assert any(b.label == "Birleşik analiz raporunu indir (JSON)" for b in app.get("download_button"))
    old_state = {key: app.session_state[key] for key in (
        "processed_video", "video_summary", "processed_frames", "processed_device", "tracking_predictions",
        "analysis_elapsed_seconds", "end_to_end_fps", "analysis_model_name")}
    def no_stale_results():
        assert not app.exception
        assert not any(key in app.session_state for key in old_state)
        assert not any(b.label in {"Kutulu videoyu indir", "Birleşik analiz raporunu indir (JSON)"}
                       for b in app.get("download_button"))
    next(s for s in app.slider if s.label == "Yatay sayım çizgisinin yüksekliği").set_value(70).run()
    no_stale_results()
    assert app.session_state["analysis_requires_rerun"] is True
    assert any("Eski video ve rapor temizlendi" in item.value for item in app.warning)
    other = (ROOT / "data/raw/traffic_video4.mp4").read_bytes()
    app.file_uploader[0].set_value(("baska_video.mp4", other, "video/mp4")).run()
    no_stale_results()
    assert app.session_state["video_signature"] == hashlib.sha256(other).hexdigest()
    # Restore the actual measured result for the original upload, without
    # repeating inference, then exercise the removal that used to crash.
    app.file_uploader[0].set_value(upload).run()
    for key, value in old_state.items():
        app.session_state[key] = value
    app.file_uploader[0].set_value(None).run()
    no_stale_results()
    assert "analysis_signature" not in app.session_state and "video_signature" not in app.session_state
    app.file_uploader[0].set_value(("bozuk_video.mp4", b"not a video", "video/mp4")).run()
    assert not app.exception and app.error
    assert all(b.disabled for b in app.button if b.label in {
        "İlk karede hızlı tespit", "Tüm videoda nesne tespiti ve takibi yap"})
    app.file_uploader[0].set_value(None).run()
    assert not app.exception
    evidence = {"scope": "Actual Streamlit UploadedFile and GPU pipeline; not native file chooser or model accuracy",
                "video_sha256": hashlib.sha256(data).hexdigest(), "frames": old_state["processed_frames"],
                "device": old_state["processed_device"], "end_to_end_fps": old_state["end_to_end_fps"],
                "uploaded_filename": upload[0], "download_controls_present": True,
                "replacement_clears_results": True, "removal_clears_results_without_exception": True,
                "setting_change_clears_real_gpu_result": True,
                "invalid_video_rejected_analysis_disabled": True,
                "typed_candidates_exported": len(predictions["event_candidates"])}
    directory = ROOT / "data/evaluation/upload_acceptance"
    directory.mkdir(exist_ok=True)
    (directory / "check.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
