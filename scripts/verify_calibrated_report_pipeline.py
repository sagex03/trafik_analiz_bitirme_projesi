"""GPU integration check of calibrated coordinates through video and JSON reports.

The road dimensions below are arbitrary test inputs, not surveyed measurements.
"""

import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch

from evaluate_roundabout_tau_risk import load_app_helpers

ROOT = Path(__file__).resolve().parents[1]


class Upload:
    name = "calibration_check.mp4"

    def __init__(self, data):
        self.data = data

    def getvalue(self):
        return self.data


class Progress:
    def progress(self, *_args, **_kwargs):
        pass


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA erişilemiyor; kontrol CPU'da çalıştırılmadı.")
    logging.disable(logging.WARNING)
    helpers = load_app_helpers()
    source = ROOT / "data/raw/traffic_video4.mp4"
    with TemporaryDirectory(prefix="traffic-calibration-check-") as folder:
        folder = Path(folder)
        capture = cv2.VideoCapture(str(source))
        width, height = int(capture.get(3)), int(capture.get(4))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if width <= 0 or height <= 0 or fps <= 0 or width % 2 or height % 2:
            raise ValueError("Test kaynağının boyut veya FPS bilgisi uygun değil.")
        clip = folder / "input.mp4"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Test klibi oluşturulamadı.")
        count = 0
        try:
            for _ in range(30):
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(frame)
                count += 1
        finally:
            capture.release()
            writer.release()
        if count != 30:
            raise ValueError("Gerçek test videosunda 30 kare okunamadı.")
        calibration = helpers["make_road_plane_calibration"](
            [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)], 10, 100
        )
        upload = Upload(clip.read_bytes())
        result = helpers["detect_full_video"](
            upload, helpers["load_detector"]("yolo26s.pt"), Progress(),
            road_plane_calibration=calibration,
        )
        predictions = result[17]
        config = predictions["risk_coordinate_configuration"]
        assert config["mode"] == "road_plane" and config["distance_unit"] == "metre"
        assert config["speed_unit"] == "metre/second"
        assert config["zones"] == [calibration] and config["field_measurement_verified"] is False
        assert result[13] == len(predictions["frames"]) == count
        output = folder / "output.mp4"
        output.write_bytes(result[0])
        output_capture = cv2.VideoCapture(str(output))
        output_frames = int(output_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        output_capture.release()
        assert output_frames == count
        report_results = {
            "risk_coordinate_configuration": config, "risk_events": predictions["risk_events"],
            "processed_frames": result[13], "processed_device": torch.cuda.get_device_name(result[14]),
            "analysis_elapsed_seconds": result[15], "end_to_end_fps": result[16],
            "video_summary": result[1], "flow_summary": result[2], "density_summary": result[3],
            "average_density": result[5], "lane_density_summary": result[6], "motion_summary": result[8],
            "sudden_stop_events": result[9], "wrong_way_events": result[10],
            "wrong_way_diagnostics": result[11], "risk_summary": result[12],
        }
        report = helpers["build_analysis_report"](
            upload.name, hashlib.sha256(upload.data).hexdigest(),
            {"width": width, "height": height, "fps": fps, "duration": count / fps}, report_results, {},
        )
        encoded = json.dumps(report, ensure_ascii=False, allow_nan=False)
        assert json.loads(encoded)["analiz"]["risk_koordinat_ve_kalibrasyon"] == config
        check = {
            "scope": "GPU software integration check; not physical calibration or risk accuracy",
            "source": str(source.relative_to(ROOT)), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "input_frames": count, "prediction_frames": len(predictions["frames"]), "output_frames": output_frames,
            "device": report_results["processed_device"], "end_to_end_fps": result[16],
            "coordinate_configuration_roundtrip_equal": True,
            "field_measurement_verified": False, "test_road_dimensions_m": [10, 100],
        }
        destination = ROOT / "data/evaluation/calibrated_report_pipeline_check.json"
        destination.write_text(json.dumps(check, indent=2) + "\n")
        print(json.dumps(check), flush=True)


if __name__ == "__main__":
    main()
