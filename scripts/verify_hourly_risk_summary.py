"""Regression checks for all three hourly candidate types and the rendered report.

Synthetic events verify software behavior, not real event precision/recall.
No detector inference or GPU allocation is required.
"""

import json
from datetime import datetime
from pathlib import Path

from streamlit.testing.v1 import AppTest

from evaluate_roundabout_tau_risk import load_app_helpers

ROOT = Path(__file__).resolve().parents[1]


def main():
    helpers = load_app_helpers()
    summarize = helpers["summarize_risk_candidates_by_hour"]
    start = datetime(2026, 12, 24, 23, 59, 50)
    approaches = [{"start_seconds": 9, "end_seconds": 15, "peak_score": 70},
                  {"start_seconds": 10, "peak_score": 90}]
    stops = [{"Video zamanı": "9.5 sn"}, {"Video zamanı": "10.0 sn"}]
    wrong = [{"Video zamanı": "3610.0 sn"}]
    rows = summarize(approaches, start, stops, wrong)
    assert [r["Saat dilimi"] for r in rows] == [
        "2026-12-24 23:00", "2026-12-25 00:00", "2026-12-25 01:00"]
    assert [r["Aday sayısı"] for r in rows] == [2, 2, 1]
    assert [r["En yüksek puan"] for r in rows] == [70, 90, 0]
    assert all(r["Aday sayısı"] == sum(r[k] for k in ("Yakınlaşma", "Ani durma", "Ters yön")) for r in rows)
    relative = summarize(approaches, None, stops, wrong)
    assert [r["Aday sayısı"] for r in relative] == [4, 1]
    assert summarize([{"Video zamanı": "3.0 sn", "Yaklaşık risk puanı": 60}])[0]["Yakınlaşma"] == 1
    assert summarize([{"start_seconds": float("nan"), "peak_score": 60}]) == []
    assert summarize([], start, [{"Video zamanı": "-1 sn"}], []) == []

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.select_slider[0].value == 10
    clock = next(w for w in app.checkbox if w.label.startswith("Kayıt başlangıç"))
    clock.check().run()
    assert not app.exception and len(app.date_input) == len(app.time_input) == 1

    # No approach candidates: stop/wrong-way chart must still appear.
    stop_only = summarize([], start, stops, wrong)
    state = {
        "processed_video": (ROOT / "data/raw/traffic_video4.mp4").read_bytes(),
        "processed_frames": 1, "processed_device": "software fixture; no inference",
        "end_to_end_fps": 1.0, "analysis_elapsed_seconds": 1.0,
        "video_summary": [], "hourly_risk_summary": stop_only,
        "sudden_stop_events": stops, "wrong_way_events": wrong,
        "risk_summary": [], "recording_start_datetime": start.isoformat(),
    }
    for key, value in state.items():
        app.session_state[key] = value
    app.run()
    assert not app.exception
    assert any("Saatlik olası risk adayı dağılımı" in m.value for m in app.markdown)
    charts = app.get("vega_lite_chart")
    assert len(charts) == 1
    results = {**state, "flow_summary": [], "density_summary": [],
               "average_density": 0, "lane_density_summary": [], "motion_summary": []}
    report = helpers["build_analysis_report"]("fixture.mp4", "fixture", {}, results, {})
    exported = json.loads(json.dumps(report, allow_nan=False))["analiz"]
    assert exported["saatlik_risk_aday_ozeti"] == stop_only
    assert exported["risk_zaman_tabanı"] == start.isoformat()
    evidence = {"scope": "Synthetic software regression; not real risk accuracy",
                "clock_boundary_and_midnight": True, "all_three_event_types": True,
                "legacy_approach_rows": True, "no_approach_chart_rendered": True,
                "clock_available_at_10_second_density": True,
                "report_roundtrip": True, "fixture_hourly_rows": rows}
    (ROOT / "data/evaluation/hourly_risk_summary_check.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=False))


if __name__ == "__main__":
    main()
