"""Suggest a two-way road profile from observed vehicle tracks."""

from collections import OrderedDict, deque
from dataclasses import dataclass, replace

import numpy as np

from live_traffic import MOTOR_VEHICLES, RoadProfile


MIN_TRACKS = 4
MAX_TRACK_AGE = 120


class RoadSamples:
    """Bounded recent observations in percentages of the original image."""

    def __init__(self):
        self.tracks = OrderedDict()
        self.last_sample = -1.0

    def add_frame(self, items, timestamp, width, height):
        if timestamp - self.last_sample < 0.19:
            return
        self.last_sample = timestamp
        for item in items:
            if item["class_name"] not in MOTOR_VEHICLES or item.get("interpolated"):
                continue
            x1, y1, x2, y2 = item["bbox"]
            if not 0 < x1 < x2 < width - 1 or not 0 < y1 < y2 < height - 1:
                continue
            identity = item["track_id"]
            track = self.tracks.setdefault(identity, deque(maxlen=96))
            track.append((timestamp, 50 * (x1 + x2) / width,
                          100 * y2 / height, 50 * (x2 - x1) / width))
            self.tracks.move_to_end(identity)
        while self.tracks and (len(self.tracks) > 240 or
                timestamp - next(iter(self.tracks.values()))[-1][0] > MAX_TRACK_AGE):
            self.tracks.popitem(last=False)

    def snapshot(self):
        return [tuple(points) for points in self.tracks.values()]


@dataclass(frozen=True)
class RoadSuggestion:
    profile: RoadProfile
    left_support: int
    right_support: int
    left_flow: str
    right_flow: str


def _moving_tracks(samples):
    directions = {1: [], -1: []}
    for points in samples:
        if len(points) < 7:
            continue
        t, x, y, half_width = np.asarray(points).T
        if t[-1] - t[0] < 1 or np.max(np.diff(t)) > 0.8:
            continue
        delta = np.median(y[-3:]) - np.median(y[:3])
        if abs(delta) < 12:
            continue
        sign = 1 if delta > 0 else -1
        steps = np.diff(y)
        if np.sum(np.maximum(-sign * steps, 0)) > 0.24 * np.sum(np.abs(steps)):
            continue
        order = np.argsort(y)
        rows, indices = np.unique(y[order], return_index=True)
        if rows[-1] - rows[0] >= 15:
            directions[sign].append((rows, x[order][indices], half_width[order][indices]))
    return directions


def _section(groups, y):
    sides = []
    for sign, tracks in groups.items():
        samples = [(np.interp(y, rows, centers), np.interp(y, rows, widths))
                   for rows, centers, widths in tracks if rows[0] <= y <= rows[-1]]
        if len(samples) < MIN_TRACKS:
            return None
        x, widths = np.asarray(samples).T
        sides.append((float(np.median(x)), sign, x, widths))
    left, right = sorted(sides, key=lambda side: side[0])
    _, sign, lx, lw = left
    _, _, rx, rw = right
    inner_left = np.quantile(lx + lw, 0.7)
    inner_right = np.quantile(rx - rw, 0.3)
    if inner_right - inner_left < 1.5:
        return None
    edge_left = np.quantile(lx - lw, 0.1) - 2
    edge_right = np.quantile(rx + rw, 0.9) + 2
    divider = (inner_left + inner_right) / 2
    edges = (max(0, round(edge_left)), round(divider), min(100, round(edge_right)))
    return sign, edges, len(lx), len(rx)


def suggest_road_profile(samples, current):
    groups = _moving_tracks(samples)
    if min(map(len, groups.values())) < MIN_TRACKS:
        raise ValueError("Otomatik öneri için ekranda yukarı ve aşağı giden en az dörder kararlı araç izi gerekli.")
    runs = []
    for y in range(16, 97, 2):
        section = _section(groups, y)
        if section is None:
            continue
        if not runs or runs[-1][-1][0] != y - 2 or runs[-1][-1][1][0] != section[0]:
            runs.append([])
        runs[-1].append((y, section))
    if not any(len(run) >= 8 for run in runs):
        raise ValueError("İki akış yeterince uzun bir yol bölümünde ayrı görünmüyor. Biraz daha araç geçmesini bekle.")
    # A turn or merging lane can make the ends of a section unsuitable.
    # Select the longest straight section supported by the observations.
    best = []
    for run in runs:
        for start in range(len(run) - 7):
            for end in range(len(run), start + max(7, len(best)), -1):
                section = run[start:end]
                top_y, (_, top, *_) = section[0]
                bottom_y, (_, bottom, *_) = section[-1]
                samples_at_y = np.asarray([y for y, _ in section])
                fractions = (samples_at_y - top_y) / (bottom_y - top_y)
                expected = np.asarray(top) + fractions[:, None] * (np.asarray(bottom) - top)
                edges = np.asarray([edges for _, (_, edges, *_) in section])
                if np.max(np.abs(expected - edges)) <= 5:
                    best = section
                    break
    if not best:
        raise ValueError("Araç izleri düz yol sınırlarına uymuyor. Bu görünümde çizgileri elle ayarla.")
    run = best
    top_y, (sign, top, *_) = run[0]
    bottom_y, (_, bottom, *_) = run[-1]
    middle = (top_y + bottom_y) / 2
    count_y, (_, _, left_count, right_count) = max(
        run[2:-2], key=lambda row: (min(row[1][2:]), sum(row[1][2:]), -abs(row[0] - middle)))
    candidate = replace(current, count_y=count_y, top_y=top_y, bottom_y=bottom_y,
                        top_x=top, bottom_x=bottom, count_lines=None)
    flows = ("Yukarı", "Aşağı") if sign < 0 else ("Aşağı", "Yukarı")
    return RoadSuggestion(candidate, left_count, right_count, *flows)
