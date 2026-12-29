"""Supplement full-frame pedestrian detections with overlapping road crops."""

import cv2
import numpy as np


def refine_pedestrians(video_path, frames, model, device, tracker_config, progress, overlap):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML

    person_class = next(index for index, name in model.names.items() if name == "person")
    config = YAML.load(str(tracker_config))
    config.update(track_high_thresh=0.16, track_low_thresh=0.07, new_track_thresh=0.22, fuse_score=False)
    tracker = BYTETracker(args=IterableSimpleNamespace(**config))
    capture = cv2.VideoCapture(str(video_path))
    try:
        for index, items in enumerate(frames):
            progress.progress(0.85 + 0.08 * index / len(frames), text="Küçük yayalar aranıyor…")
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Yaya ayrıntı geçişi için video karesi okunamadı.")
            height, width = frame.shape[:2]
            candidates = [(item["bbox"], item["confidence"]) for item in items if item["class_name"] == "person"]
            if index % 2 == 0 and width >= 700 and height >= 400:
                top, tile_width = round(height * 0.36), round(width * 0.58)
                starts = (0, width - tile_width)
                crops = [np.ascontiguousarray(frame[top:, left:left + tile_width]) for left in starts]
                results = model.predict(crops, device=device, imgsz=960, conf=0.08,
                                        classes=[person_class], verbose=False)
                for left, result in zip(starts, results):
                    for x1, y1, x2, y2, confidence, _ in result.boxes.data.cpu().tolist():
                        # A partial detection at an artificial tile edge is covered by the overlap.
                        if (left > 0 and x1 <= 2) or (left == 0 and x2 >= tile_width - 2) or y1 <= 2:
                            continue
                        if y2 - y1 >= max(14, height * 0.012):
                            candidates.append(([x1 + left, y1 + top, x2 + left, y2 + top], confidence))
            unique = []
            for box, confidence in sorted(candidates, key=lambda row: -row[1]):
                if not any(overlap(box, previous[:4]) >= 0.45 for previous in unique):
                    unique.append([*box, confidence, person_class])
            boxes = Boxes(np.asarray(unique, dtype=np.float32).reshape(-1, 6), (height, width))
            tracks = tracker.update(boxes)
            frames[index] = [item for item in items if item["class_name"] != "person"] + [
                {"class_name": "person", "track_id": f"detail_person_{int(identity)}",
                 "bbox": [float(x1), float(y1), float(x2), float(y2)],
                 "confidence": float(confidence), "rider_merged": False}
                for x1, y1, x2, y2, identity, confidence, _, _ in tracks
            ]
    finally:
        capture.release()


class LiveSmallPedestrians:
    """Show tiny pedestrian boxes after repeated observations on one track."""

    def __init__(self):
        self.samples = {}

    def update(self, items, timestamp, frame_height):
        base_height = max(18, round(frame_height * 0.015))
        earliest = timestamp - 0.65
        self.samples = {key: [row for row in rows if row[0] >= earliest]
                        for key, rows in self.samples.items() if rows[-1][0] >= earliest}
        kept = []
        for item in items:
            if item["class_name"] != "person":
                kept.append(item)
                continue
            height = item["bbox"][3] - item["bbox"][1]
            rows = self.samples.setdefault(item["track_id"], [])
            if item["confidence"] >= 0.18:
                rows.append((timestamp, item["confidence"]))
            confirmed = (len(rows) >= 3 and rows[-1][0] - rows[0][0] >= 0.12
                         and max(score for _, score in rows) >= 0.32)
            if height >= base_height or confirmed:
                kept.append(item)
            if not rows:
                self.samples.pop(item["track_id"], None)
        return kept
