"""Local, dependency-free mouse labeling UI for the common traffic frames."""

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "evaluation" / "traffic_video4_common"
MANIFEST_PATH = DATASET / "manifest.json"
REVIEW_PATH = DATASET / "annotation_review.json"
LABEL_DIR = DATASET / "labels"
UI_PATH = Path(__file__).with_name("traffic_annotation_ui.html")
CLASSES = ["car", "bus", "person", "motorcycle", "truck"]


def read_state():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    review = json.loads(REVIEW_PATH.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    frames = []
    for sample in samples:
        image_name = Path(sample["image"]).name
        label_path = LABEL_DIR / f"{Path(image_name).stem}.txt"
        boxes = []
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                class_id, cx, cy, width, height = map(float, line.split())
                boxes.append({"class_id": int(class_id), "cx": cx, "cy": cy,
                              "w": width, "h": height})
        frames.append({
            "image": image_name,
            "seconds": sample["requested_seconds"],
            "boxes": boxes,
            "fully_annotated": review.get("frames", {}).get(image_name, {}).get("fully_annotated", False),
        })
    return {"classes": CLASSES, "frames": frames, "reviewer": review.get("reviewer", ""),
            "labels_complete": review.get("labels_complete", False)}


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, payload, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path == "/":
            self.send_bytes(UI_PATH.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/state":
            body = json.dumps(read_state(), ensure_ascii=False).encode("utf-8")
            self.send_bytes(body, "application/json; charset=utf-8")
        elif path.startswith("/images/"):
            name = Path(path.removeprefix("/images/")).name
            allowed = {Path(row["image"]).name for row in json.loads(MANIFEST_PATH.read_text())["samples"]}
            image_path = DATASET / "images" / name
            if name not in allowed or not image_path.is_file():
                self.send_bytes(b"Not found", "text/plain", 404)
            else:
                self.send_bytes(image_path.read_bytes(), "image/jpeg")
        else:
            self.send_bytes(b"Not found", "text/plain", 404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/save":
            self.send_bytes(b"Not found", "text/plain", 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_000_000:
                raise ValueError("Geçersiz istek boyutu.")
            payload = json.loads(self.rfile.read(length))
            state = read_state()
            known = {row["image"] for row in state["frames"]}
            image_name = payload["image"]
            if image_name not in known:
                raise ValueError("Bu görüntü değerlendirme listesinde yok.")
            reviewer = str(payload.get("reviewer", "")).strip()[:100]
            is_complete = payload.get("fully_annotated") is True
            normalized_boxes = []
            for box in payload.get("boxes", []):
                class_id = int(box["class_id"])
                values = [float(box[key]) for key in ("cx", "cy", "w", "h")]
                if class_id not in range(len(CLASSES)) or not all(math.isfinite(v) for v in values):
                    raise ValueError("Sınıf veya kutu değeri geçersiz.")
                cx, cy, width, height = values
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1
                        and cx-width/2 >= -1e-6 and cy-height/2 >= -1e-6
                        and cx+width/2 <= 1+1e-6 and cy+height/2 <= 1+1e-6):
                    raise ValueError("Kutu görüntü sınırlarının dışında.")
                normalized_boxes.append((class_id, cx, cy, width, height))

            LABEL_DIR.mkdir(parents=True, exist_ok=True)
            label_path = LABEL_DIR / f"{Path(image_name).stem}.txt"
            label_path.write_text("".join(
                f"{cls} {cx:.7f} {cy:.7f} {width:.7f} {height:.7f}\n"
                for cls, cx, cy, width, height in normalized_boxes
            ), encoding="utf-8")

            review = json.loads(REVIEW_PATH.read_text(encoding="utf-8"))
            review["reviewer"] = reviewer
            review.setdefault("frames", {})[image_name] = {"fully_annotated": is_complete}
            all_frames_complete = all(
                review["frames"].get(name, {}).get("fully_annotated") is True for name in known
            )
            classes_present = {cls for frame in known for cls, *_ in read_label_rows(frame)}
            review["human_reviewed"] = bool(reviewer) and all_frames_complete
            review["labels_complete"] = bool(reviewer) and all_frames_complete and classes_present == set(range(5))
            review["annotation_source"] = "human"
            review["scope_classes"] = CLASSES
            review["review_note"] = "Boxes were drawn and reviewed in the local annotation UI. Completion is the annotator's explicit frame-by-frame assertion."
            REVIEW_PATH.write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            self.send_bytes(json.dumps({"ok": True, "state": read_state()}, ensure_ascii=False).encode("utf-8"),
                            "application/json; charset=utf-8")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            self.send_bytes(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False).encode("utf-8"),
                            "application/json; charset=utf-8", 400)

    def log_message(self, format, *args):
        print(f"[{self.log_date_time_string()}] {format % args}")


def read_label_rows(image_name):
    label_path = LABEL_DIR / f"{Path(image_name).stem}.txt"
    if not label_path.exists():
        return []
    rows = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if values:
            rows.append((int(values[0]), *map(float, values[1:])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not UI_PATH.is_file() or not MANIFEST_PATH.is_file() or not REVIEW_PATH.is_file():
        raise SystemExit("Etiket aracı veya değerlendirme dosyaları bulunamadı.")
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Trafik kare etiketleyici: http://127.0.0.1:{args.port}")
    print("Kapatmak için terminalde Ctrl+C kullanın. Sunucu yalnız bu bilgisayarda erişilebilir.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Etiketleyici kapatıldı.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
