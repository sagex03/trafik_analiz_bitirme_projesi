"""Check measured-camera binding when recorded videos are uploaded."""
import hashlib
import json
import logging
from pathlib import Path

from streamlit.testing.v1 import AppTest
from evaluate_roundabout_tau_risk import load_app_helpers

ROOT = Path(__file__).resolve().parents[1]


def main():
    logging.disable(logging.WARNING)
    helpers = load_app_helpers()
    source = ROOT / "data/raw/utfpr/Set01_video01_first360.mp4"
    signature = hashlib.sha256(source.read_bytes()).hexdigest()
    zones = helpers["load_measured_road_preset"](signature)
    assert zones and len(zones) == 3
    assert all(z["road_width_m"] == 2.0 and z["road_length_m"] == 4.8 for z in zones)
    assert helpers["load_measured_road_preset"]("0" * 64) is None
    ordinary_video = ROOT / "data/raw/traffic_video3.mp4"
    assert helpers["load_measured_road_preset"](hashlib.sha256(ordinary_video.read_bytes()).hexdigest()) is None
    description = helpers["describe_risk_coordinates"](zones)
    assert description["source_dimensions_measured"] is True
    assert description["field_measurement_verified"] is False
    manual = helpers["make_road_plane_calibration"](zones[0]["polygon"], 2, 4.8)
    assert helpers["describe_risk_coordinates"](manual)["source_dimensions_measured"] is False
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception, app.exception
    upload_label = "Bilgisayarınızdan bir video seçin"
    next(e for e in app.file_uploader if e.label == upload_label).set_value(
        (source.name, source.read_bytes(), "video/mp4")).run()
    assert not app.exception, app.exception
    preset_label = "Bu UTFPR videosunun yayımlanmış ölçülü kalibrasyonunu kullan"
    assert next(e for e in app.checkbox if e.label == preset_label).value is True
    assert next(e for e in app.checkbox if e.label == "Risk analizi için bu kameranın yol perspektifini kalibre et").disabled
    assert any("Koordinatlar ve ölçüler hazır yüklendi" in e.value for e in app.caption)
    next(e for e in app.file_uploader if e.label == upload_label).set_value(
        (ordinary_video.name, ordinary_video.read_bytes(), "video/mp4")).run()
    assert not app.exception, app.exception
    assert not any(e.label == preset_label for e in app.checkbox)
    result = {"status": "passed", "actual_streamlit_component_test": True,
        "matched_video_sha256": signature, "preset_zones": 3,
        "published_dimensions_loaded": True, "other_camera_preset_rejected": True,
        "video_switch_removed_preset": True, "field_measurement_verified_remains_false": True,
        "note": "UI/camera-binding correctness; independent physical performance is in utfpr_speed_check.json"}
    path = ROOT / "data/evaluation/public_references/ui_check.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
