"""Download a bounded, silent UTFPR reference and produce the fixed 360-frame pilot.

Existing verified files are reused. No package installation and no model inference.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/raw/utfpr"
SOURCE = "https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/vehicle-speed/"
FILES = {
    "Set01_video01_prefix.h264": ("https://drive.usercontent.google.com/download?id=1KqcDiD5ic7FichExp6o0jO-zZbRyuVuR&export=download&confirm=t", 32_000_000),
    "Set01_video01.xml": ("https://drive.usercontent.google.com/download?id=15WrsIT0AQtPz-EdxW3o4R1U-gySzfoWd&export=download&confirm=t", 1_000_000),
    "example-lanes.png": ("https://raw.githubusercontent.com/dluvizon/vehicle-dsm/master/images/example-lanes.png", 4_000_000),
    "lanes.xml": ("https://raw.githubusercontent.com/dluvizon/vehicle-dsm/master/dataset/lanes.xml", 100_000),
    "matrix.txt": ("https://raw.githubusercontent.com/dluvizon/vehicle-dsm/master/dataset/matrix.txt", 100_000),
}


def main():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    files = []
    for name, (url, limit) in FILES.items():
        path = DIRECTORY / name
        if not path.exists():
            headers = {"Range": f"bytes=0-{limit-1}"} if name.endswith(".h264") else {}
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=40) as response:
                if headers and (response.status != 206 or response.headers.get("Content-Range") != "bytes 0-31999999/547659776"):
                    raise ValueError("Expected the bounded first 32 MB of the official 547659776-byte H264")
                data = response.read(limit if headers else limit+1)
                if len(data) > limit or data.startswith(b"<!DOCTYPE html>"):
                    raise ValueError(f"Unexpected response for {name}")
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_bytes(data)
            temporary.replace(path)
        if name == "Set01_video01.xml":
            ET.parse(path)
        if name.endswith(".h264") and path.stat().st_size != 32_000_000:
            raise ValueError("Unexpected H264 prefix size")
        files.append({"name": name, "url": url, "bytes": path.stat().st_size,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    clip = DIRECTORY / "Set01_video01_first360.mp4"
    if not clip.exists():
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-r", "30.15", "-i",
            str(DIRECTORY / "Set01_video01_prefix.h264"), "-frames:v", "360", "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-y", str(clip)], check=True)
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,nb_frames,r_frame_rate,width,height", "-of", "json", str(clip)]))
    stream = info["streams"]
    if len(stream) != 1 or stream[0]["codec_type"] != "video" or int(stream[0]["nb_frames"]) != 360 or stream[0]["r_frame_rate"] != "603/20":
        raise ValueError("Reference must contain exactly 360 silent frames at the published 30.15 Hz")
    manifest = {"dataset": "UTFPR vehicle-speed", "source_page": SOURCE,
        "paper": SOURCE + "Paper_ITS_final.pdf", "files": files,
        "clip_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(), "clip_info": info,
        "acquisition_fps": 30.15, "fps_provenance": "Paper section VII-A",
        "license_scope": "Public academic research dataset; cite Luvizon, Nassu and Minetto",
        "limitation": "Only first 360 frames; no audio downloaded; raw prefix tail intentionally unused"}
    destination = ROOT / "data/evaluation/public_references/utfpr_sources.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    print("UTFPR fixed pilot verified: 360 frames, 30.15 Hz, no audio")


if __name__ == "__main__":
    main()
