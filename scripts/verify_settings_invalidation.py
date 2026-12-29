"""Check that Streamlit never presents an old full analysis under new settings."""
import json
import logging
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def control(app, kind, label):
    return next(item for item in getattr(app, kind) if item.label == label)


def inject_result(app, marker):
    for key, value in {
        "processed_video": marker,
        "processed_frames": 1,
        "processed_device": "test fixture",
        "end_to_end_fps": 1.0,
        "analysis_elapsed_seconds": 1.0,
        "video_summary": [],
        "flow_summary": [],
        "density_summary": [],
        "average_density": 0.0,
        "lane_density_summary": [],
        "motion_summary": [],
        "risk_summary": [],
        "count_line_configuration": {"previous": True},
    }.items():
        app.session_state[key] = value


def change_and_check(app, kind, label, value):
    inject_result(app, b"previous-analysis")
    before = app.session_state["analysis_settings_signature"]
    control(app, kind, label).set_value(value).run()
    assert not app.exception, [str(item) for item in app.exception]
    assert before != app.session_state["analysis_settings_signature"], label
    assert "processed_video" not in app.session_state, label
    assert "count_line_configuration" not in app.session_state, label
    assert any("Eski video ve rapor temizlendi" in item.value for item in app.warning), label
    assert app.session_state["analysis_requires_rerun"] is True, label
    app.run()
    assert not app.exception, [str(item) for item in app.exception]
    assert any("Eski video ve rapor temizlendi" in item.value for item in app.warning), label
    inject_result(app, b"current-analysis")
    app.session_state["analysis_requires_rerun"] = False  # completed analysis fixture
    app.run()
    assert not app.exception, [str(item) for item in app.exception]
    assert app.session_state["processed_video"] == b"current-analysis", label


def main():
    logging.disable(logging.WARNING)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    change_and_check(app, "slider", "Yatay sayım çizgisinin yüksekliği", 70)
    change_and_check(app, "slider", "Sol ve sağ şerit ayırıcı konumu", 48)
    change_and_check(app, "select_slider", "Trafik yoğunluğu zaman aralığı", 30)
    change_and_check(app, "checkbox", "Kayıt başlangıç tarih ve saatini biliyorum; gerçek saat dilimlerine grupla", True)
    change_and_check(app, "checkbox", "Sayım çizgisini iki uçtan hizala", True)
    change_and_check(app, "number_input", "A noktası — y", 100)
    change_and_check(app, "checkbox", "Risk analizi için bu kameranın yol perspektifini kalibre et", True)
    change_and_check(app, "number_input", "Bölge 1 — sol-sağ genişlik (metre)", 8.0)
    report = {"status": "passed", "setting_changes_checked": 8,
              "unchanged_settings_keep_current_result": True,
              "changed_settings_clear_old_video_and_report": True,
              "warning_persists_until_reanalysis": True}
    output = ROOT / "data/evaluation/settings_invalidation_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
