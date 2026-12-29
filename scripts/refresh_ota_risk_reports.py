"""Rebuild the OTA risk tables in dependency order and check their provenance.

Uses saved provider tracks and partial source labels; no model inference or GPU.
Historical baseline/local-flow files remain historical comparison inputs.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "data/evaluation/ota_risk"
STAGES = (
    ("evaluate_ota_risk_pilot.py", "--normalized"),
    ("compare_ota_risk_pilot.py",),
    ("evaluate_reference_flow.py", "--module"),
    ("evaluate_reference_flow.py",),
    ("audit_reference_flow_errors.py",),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for stage in STAGES:
        command = [sys.executable, str(ROOT / "scripts" / stage[0]), *stage[1:]]
        print("Çalışıyor:", " ".join(stage), flush=True)
        subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)

    normalized = json.loads((EVALUATION / "normalized_metrics.json").read_text())
    comparison = json.loads((EVALUATION / "comparison.json").read_text())
    reference = json.loads((EVALUATION / "reference_flow_module_metrics.json").read_text())
    source_hash = digest(EVALUATION / "normalized_metrics.json")
    app_hash = digest(ROOT / "app.py")
    risk_events_hash = digest(ROOT / "risk_events.py")
    assert normalized["app_sha256"] == comparison["normalized_source_app_sha256"] == app_hash
    assert normalized["risk_events_sha256"] == comparison["normalized_source_risk_events_sha256"] == risk_events_hash
    assert comparison["normalized_metrics_sha256"] == reference["baseline_metrics_sha256"] == source_hash
    assert normalized["window_count"] == comparison["window_count"] == 33
    assert reference["holdout_windows"] == 27 and reference["production_module"] is True
    assert comparison["frame_height_invariance_verified"] is True

    full = comparison["operating_points"]["normalized"]["1080"]["app_30_temporal_iou_0.1"]["wrong_way"]
    separate = reference["summary"]
    print(json.dumps({
        "status": "passed",
        "scope": "Saved provider tracks and partial labels; not end-to-end app accuracy",
        "all_windows": comparison["window_count"],
        "all_wrong_way": {key: full[key] for key in ("TP", "FP", "FN")},
        "separate_windows": reference["holdout_windows"],
        "separate_baseline": {key: separate["baseline_iou"][key] for key in ("TP", "FP", "FN")},
        "separate_camera_reference": {key: separate["reference_iou"][key] for key in ("TP", "FP", "FN")},
        "app_sha256": app_hash,
        "risk_events_sha256": risk_events_hash,
        "normalized_metrics_sha256": source_hash,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
