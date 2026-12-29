"""Bounded frame acquisition and per-session GPU tracking for live HLS."""

from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlsplit

import cv2
import numpy as np

from live_enhancement import enhance_low_light
from live_motorcycle import LiveMotorcycleContinuity
from live_traffic import LiveTraffic
from live_sign_filter import TokatStaticObjectFilter
from road_detail import LiveSmallPedestrians


TOKAT_HLS = "https://kamera.tokat.bel.tr:8444/Kamera/AtaturkKoprusu.stream/playlist.m3u8"
BESIKTAS_HLS = "https://601a55c88ec6d.streamlock.net/hls/699.stream/playlist.m3u8"
EXTRA_NAMES = {"bicycle": "Bisiklet", "cat": "Kedi", "bird": "Kuş", "dog": "Köpek"}
FRAME_WIDTH, FRAME_HEIGHT = 960, 540
LEASE_SECONDS = 20


def validate_hls_url(url):
    parsed = urlsplit(url.strip())
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username
            or parsed.password or not parsed.path.lower().endswith(".m3u8")):
        raise ValueError("HTTPS ile başlayan ve yolu .m3u8 ile biten yayın adresi girin.")
    return url.strip()


class LiveCamera:
    """Only the latest decoded frame is retained between reader and tracker."""

    PROFILE_API_VERSION = 10

    def __init__(self, url, weights, tracker, classes, profile, prepare_items, render,
                 *, detailed_video=False, night_filter=False, detector_imgsz=640):
        self.url = validate_hls_url(url)
        self.weights = Path(weights)
        self.tracker = tracker
        self.classes = classes
        self.profile = profile
        self.prepare_items = prepare_items
        self.render = render
        self.frame_width, self.frame_height = (1280, 720) if detailed_video else (FRAME_WIDTH, FRAME_HEIGHT)
        self.night_filter = night_filter
        self.detector_imgsz = detector_imgsz
        self.lock = threading.Lock()
        self.halt = threading.Event()
        self.reconnect = threading.Event()
        self.last_poll = time.monotonic()
        self.latest = None
        self.image = None
        self.items = ()
        self.overlays = {}
        self.preview = None
        self.report = {"visible": {}, "passes": {}, "frames_processed": 0,
                       "source_frames_received": 0, "skipped_source_frames": 0}
        self.status = "Kameraya bağlanılıyor"
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def set_night_filter(self, enabled):
        with self.lock:
            self.night_filter = enabled

    def snapshot(self, *, include_overlay=False):
        with self.lock:
            self.last_poll = time.monotonic()
            snapshot = self.status, self.image, self.report.copy()
            if include_overlay:
                return (*snapshot, self.items, self.overlays)
            return snapshot

    def preview_frame(self):
        with self.lock:
            return self.preview

    def stop(self):
        self.halt.set()

    def active(self):
        return not self.halt.is_set() and time.monotonic() - self.last_poll < LEASE_SECONDS

    def _read_frames(self, stream):
        size = self.frame_width * self.frame_height * 3
        sequence = 0
        while self.active():
            data = stream.read(size)
            if len(data) != size:
                break
            sequence += 1
            with self.lock:
                self.latest = (sequence, time.monotonic(), data)

    def _packets(self):
        process = reader = None
        size = f"{self.frame_width}:{self.frame_height}"
        try:
            process = subprocess.Popen(
                ["ffmpeg", "-nostdin", "-loglevel", "error", "-tls_verify", "1",
                 "-rw_timeout", "6000000", "-live_start_index", "-1", "-re",
                 "-protocol_whitelist", "https,tls,tcp,crypto",
                 "-i", self.url, "-map", "0:v:0", "-an",
                 "-vf", f"scale={size}:force_original_aspect_ratio=decrease,pad={size}:(ow-iw)/2:(oh-ih)/2",
                 "-pix_fmt", "bgr24", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
            reader = threading.Thread(target=self._read_frames, args=(process.stdout,), daemon=True)
            reader.start()
            last_seen = time.monotonic()
            previous = 0
            while self.active() and not self.reconnect.is_set():
                with self.lock:
                    packet = self.latest
                if packet is not None and packet[0] != previous:
                    previous, last_seen, _ = packet
                    yield packet
                elif not reader.is_alive() or time.monotonic() - last_seen > 10:
                    break
                else:
                    self.halt.wait(0.015)
        finally:
            if process is not None:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if reader is not None:
                    reader.join(timeout=2)
                process.stdout.close()

    def _run(self):
        try:
            from ultralytics import YOLO

            if not self.weights.is_file():
                raise RuntimeError("YOLO26s ağırlık dosyası bulunamadı.")
            model = YOLO(str(self.weights))
            classes = [key for key, name in model.names.items() if name in self.classes]
            if not classes:
                raise RuntimeError("Modelde canlı takip sınıfları bulunamadı.")
            traffic = LiveTraffic(self.profile, FRAME_WIDTH, FRAME_HEIGHT)
            motorcycle_continuity = LiveMotorcycleContinuity()
            small_people = LiveSmallPedestrians()
            reference_scale = FRAME_WIDTH / self.frame_width
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            processed = skipped = received = failures = 0
            id_offset = max_id = 0
            started = time.monotonic()
            while self.active():
                self.reconnect.clear()
                with self.lock:
                    self.latest = None
                previous_sequence = 0
                static_filter = TokatStaticObjectFilter() if self.url == TOKAT_HLS else None
                for sequence, last_frame_at, data in self._packets():
                    failures = 0
                    delta = sequence - previous_sequence
                    received += delta
                    skipped += delta - 1
                    previous_sequence = sequence
                    frame = np.frombuffer(data, dtype=np.uint8).reshape(self.frame_height, self.frame_width, 3)
                    result = model.track(frame, persist=True, tracker=self.tracker, classes=classes,
                                         device=0, imgsz=self.detector_imgsz, conf=0.05, iou=0.5,
                                         agnostic_nms=True, verbose=False)[0]
                    items = [item for item in self.prepare_items(result, model)
                             if item["track_id"] is not None]
                    if static_filter is not None:
                        items = static_filter.update(frame, items, last_frame_at - started)
                    for item in items:
                        item["track_id"] += id_offset
                        max_id = max(max_id, item["track_id"])
                    items = motorcycle_continuity.update(items, last_frame_at - started)
                    items = small_people.update(items, last_frame_at - started, self.frame_height)
                    traffic_items = items
                    if reference_scale != 1:
                        traffic_items = [{**item, "bbox": tuple(value * reference_scale for value in item["bbox"])}
                                         for item in items]
                    visible, overlays = traffic.update(traffic_items, last_frame_at - started)
                    with self.lock:
                        night_filter = self.night_filter
                    display_frame = enhance_low_light(frame, clahe) if night_filter else frame
                    image = self.render(display_frame, self.profile)
                    processed += 1
                    elapsed = time.monotonic() - started
                    with self.lock:
                        self.image = image
                        self.items = items
                        self.overlays = overlays
                        self.preview = frame
                        self.status = "Canlı takip"
                        self.report = {
                            **traffic.report(visible),
                            "frames_processed": processed,
                            "source_frames_received": received,
                            "skipped_source_frames": skipped,
                            "detector_image_size": self.detector_imgsz,
                            "display_resolution": [self.frame_width, self.frame_height],
                            "night_filter": night_filter,
                            "processing_fps": round(processed / elapsed, 1) if elapsed >= 1 else None,
                        }
                if not self.active():
                    break
                traffic.reset_tracking()
                motorcycle_continuity = LiveMotorcycleContinuity()
                small_people = LiveSmallPedestrians()
                id_offset = max_id
                for tracker in getattr(model.predictor, "trackers", ()):
                    tracker.reset()
                with self.lock:
                    self.image = None
                    self.preview = None
                    self.items = ()
                    self.overlays = {}
                    self.report.update(traffic.report({}))
                    self.status = "Bağlantı yenileniyor · takip kimlikleri yeniden başlar"
                failures += 1
                if not self.reconnect.is_set():
                    deadline = time.monotonic() + min(2 ** min(failures - 1, 4), 15)
                    while self.active() and not self.reconnect.is_set() and time.monotonic() < deadline:
                        self.halt.wait(0.1)
        except Exception as error:
            with self.lock:
                if not self.halt.is_set():
                    self.status = f"Canlı takip durdu. {type(error).__name__}: {error}"
        finally:
            self.halt.set()
