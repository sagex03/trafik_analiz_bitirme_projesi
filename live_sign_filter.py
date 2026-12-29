"""Suppress truck boxes on fixed structures in verified Tokat camera views."""

from pathlib import Path

import cv2
import numpy as np


class TokatStaticObjectFilter:
    def __init__(self):
        directory = Path(__file__).parent / "data/annotations"
        self.references = []
        for name in ("tokat_ataturk_signs.npz", "tokat_ataturk_atm.npz"):
            with np.load(directory / name, allow_pickle=False) as data:
                self.references.append((data["points"], data["descriptors"], data["boards"]))
        self.detector = cv2.ORB_create(nfeatures=1500)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reference_signature = None
        self.last_attempt = float("-inf")
        self.regions = ()

    def _locate(self, gray):
        mask = np.zeros_like(gray)
        mask[72:330, :] = 255
        points, descriptors = self.detector.detectAndCompute(gray, mask)
        if descriptors is None or len(descriptors) < 2:
            return ()
        current = np.float32([point.pt for point in points])
        for reference in self.references:
            regions = self._match_view(current, descriptors, reference)
            if regions:
                return regions
        return ()

    def _match_view(self, current_points, descriptors, reference):
        ref_points, ref_descriptors, regions = reference
        matches = self.matcher.knnMatch(ref_descriptors, descriptors, k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance]
        if len(good) < 24:
            return ()
        source = ref_points[[match.queryIdx for match in good]]
        target = current_points[[match.trainIdx for match in good]]
        matrix, support = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                     ransacReprojThreshold=3)
        if matrix is None or support is None:
            return ()
        inliers = support.ravel().astype(bool)
        scale = np.hypot(matrix[0, 0], matrix[1, 0])
        spread = np.ptp(source[inliers], axis=0) if inliers.any() else (0, 0)
        if (inliers.sum() < 24 or inliers.mean() < .62 or spread[0] < 200 or spread[1] < 50
                or not .83 <= scale <= 1.18 or abs(matrix[1, 0]) > .04
                or abs(matrix[0, 2]) > 112 or abs(matrix[1, 2]) > 80):
            return ()
        return tuple(cv2.transform(board[None, :, :], matrix)[0] for board in regions)

    def update(self, frame, items, timestamp):
        if not any(item["class_name"] == "truck" for item in items):
            return items
        height, width = frame.shape[:2]
        signature = cv2.cvtColor(cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)[9:24]
        changed = (self.reference_signature is not None
                   and cv2.absdiff(signature, self.reference_signature).mean() > 7)
        if changed:
            self.regions = ()
        if timestamp - self.last_attempt >= .65:
            gray = cv2.cvtColor(cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            self.regions = self._locate(gray)
            self.reference_signature = signature
            self.last_attempt = timestamp
        if not self.regions:
            return items
        return [item for item in items
                if item["class_name"] != "truck" or not self._matches_structure(item["bbox"], width, height)]

    def _matches_structure(self, bbox, width, height):
        x1, y1, x2, y2 = np.asarray(bbox) * (960 / width, 540 / height, 960 / width, 540 / height)
        area = (x2 - x1) * (y2 - y1)
        if area <= 0:
            return False
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        box = np.float32([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
        for board in self.regions:
            if cv2.pointPolygonTest(board, center, False) < 0:
                continue
            intersection, _ = cv2.intersectConvexConvex(board, box)
            if intersection >= area * .65 and intersection >= cv2.contourArea(board) * .34:
                return True
        return False
