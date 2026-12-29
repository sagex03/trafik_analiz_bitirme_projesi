"""Build and verify the post-delivery source snapshot without raw media/weights."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OLD_MANIFEST = ROOT / "teslim/paket_manifestosu.json"
ARCHIVE = ROOT / "teslim/trafik_analiz_kaynak_kod_v2.zip"
MANIFEST = ROOT / "teslim/paket_manifestosu_v2.json"
ADDITIONS = {
    "live_camera.py",
    "live_traffic.py",
    "INCELEME_2026-12-25.md", "KULLANIM_KILAVUZU.md",
    "RISK_TERS_YON_INCELEMESI.md", "scripts/audit_reference_flow_errors.py",
    "scripts/build_source_archive_v2.py", "scripts/verify_settings_invalidation.py",
    "data/evaluation/ota_risk/reference_flow_error_audit.json",
    "data/evaluation/settings_invalidation_check.json",
    "data/evaluation/sample_output_isolation_check.json",
    "data/evaluation/wrong_way_observed_only_check.json",
    "data/evaluation/review_2026_12_25.json",
    "data/evaluation/upload_acceptance/check.json",
    "scripts/verify_wrong_way_observed_only.py",
    "scripts/refresh_ota_risk_reports.py",
    "scripts/audit_roco_source.py", "data/evaluation/roco_source_audit.json",
    "scripts/verify_low_fps_approach.py", "data/evaluation/low_fps_approach_check.json",
    "scripts/evaluate_roco_conflict_sensitivity.py", "data/evaluation/roco_conflict_sensitivity.json",
    "ROCO_YAKINLASMA_INCELEMESI.md",
    "RISK_REFERANS_KAPSAMI.md",
    "data/evaluation/risk_review_queue_2026_12_25.json",
    "RISK_DARBOGAZ_ANALIZI.md",
    "scripts/prepare_roundabout_tau_wrongway_review.py",
    "data/evaluation/roundabout_tau/wrongway_review_source.json",
    "scripts/verify_full_resolution_motorcycle.py",
    "data/evaluation/full_resolution_motorcycle_check.json",
    "scripts/compare_real_video_modes.py",
    "data/evaluation/real_video_three_mode_diagnostic.json",
    "scripts/inspect_roundabout_wrongway_clip.py",
    "data/evaluation/roundabout_tau/wrongway_app_diagnostic.json",
    "scripts/evaluate_manual_traffic_tracking_pilot.py",
    "data/evaluation/traffic_video4_tracking_manual_pilot/ground_truth.json",
    "data/evaluation/traffic_video4_tracking_manual_pilot/metrics.json",
    "scripts/evaluate_roundabout_nearmiss_pilot.py",
    "data/evaluation/roundabout_tau/nearmiss_pilot.json",
}


def main():
    old = json.loads(OLD_MANIFEST.read_text())
    names = sorted(({row["path"] for row in old["files"]} | ADDITIONS)
                   - {"scripts/verify_sample_output_isolation.py"})
    forbidden_suffixes = {".mp4", ".pt", ".pth", ".h264", ".pdf"}
    files = []
    for name in names:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.suffix in forbidden_suffixes:
            raise ValueError(f"Unsafe package path: {name}")
        if any(part in {"raw", ".venv", ".git"} for part in relative.parts):
            raise ValueError(f"Excluded directory in package: {name}")
        content = (ROOT / relative).read_bytes()
        files.append({"path": name, "sha256": sha256(content).hexdigest(), "bytes": len(content)})
    metadata = {
        "date": "2026-12-26", "version": 2,
        "contents": "Source code, launcher, guide, journal and selected evaluation evidence",
        "research_acceptance_complete": False, "excluded": old["excluded"], "files": files,
    }
    with ZipFile(ARCHIVE, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for row in files:
            archive.write(ROOT / row["path"], arcname="trafik_analiz/" + row["path"])
        archive.writestr("trafik_analiz/PAKET_MANIFESTOSU.json",
                         json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    with ZipFile(ARCHIVE) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(files) + 1:
            raise ValueError("ZIP integrity check failed")
        for row in files:
            content = archive.read("trafik_analiz/" + row["path"])
            if sha256(content).hexdigest() != row["sha256"]:
                raise ValueError(f"Archive hash mismatch: {row['path']}")
    metadata["archive_sha256"] = sha256(ARCHIVE.read_bytes()).hexdigest()
    metadata["archive_bytes"] = ARCHIVE.stat().st_size
    MANIFEST.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"files": len(files), "archive_bytes": metadata["archive_bytes"],
                      "sha256": metadata["archive_sha256"]}))


if __name__ == "__main__":
    main()
