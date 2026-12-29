"""Trafik analiz web uygulamasinin ilk arayuz iskeleti."""

import json
import hashlib
from bisect import bisect_left, bisect_right
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from math import atan2, ceil, cos, hypot, isfinite, sin
import subprocess
import time
from collections import Counter
from fractions import Fraction
from importlib import reload
from itertools import combinations
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import streamlit as st
import torch

import live_camera
from video_job import VideoJob
from video_hud import draw_video_counters
from road_detail import refine_pedestrians
from live_hud import live_hud_markup
from road_line_editor import edit_line_points
from live_camera import BESIKTAS_HLS, EXTRA_NAMES, TOKAT_HLS, validate_hls_url
from live_traffic import RISK_STYLES, SIDES, RoadProfile, load_road_profile, save_road_profile, save_camera_json
from risk_events import EVENT_TYPE_LABELS, collect_risk_candidates, extract_risk_events, evaluate_pair_events
from pair_annotations import (build_reference_review, load_reference_review, save_reference_review,
                              map_pair_predictions, validate_reference_review)
from direction_reference import (build_direction_reference, parse_direction_reference,
                                 match_reference_scene, estimate_reference_wrong_way_events)


class LocalVideo:
    """Projeye eklenmiş örnek videoyu yüklenen dosyayla aynı şekilde sunar."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        self.size = self.path.stat().st_size

    def getvalue(self):
        return self.path.read_bytes()


DISPLAY_NAMES = {
    "person": "Yaya",
    "car": "Otomobil",
    "motorcycle": "Motosiklet (sürücü dahil)",
    "bus": "Otobüs",
    "truck": "Kamyon",
    **EXTRA_NAMES,
}
SHORT_NAMES = {
    "person": "yaya",
    "car": "oto",
    "motorcycle": "moto",
    "bus": "otobüs",
    "truck": "kamyon",
    "bicycle": "bisiklet", "cat": "kedi", "bird": "kus", "dog": "kopek",
}
BOX_COLORS = {
    "person": (235, 180, 90),
    "car": (70, 190, 80),
    "motorcycle": (40, 190, 230),
    "bus": (210, 100, 210),
    "truck": (40, 130, 240),
    "bicycle": (200, 160, 60), "cat": (190, 120, 220),
    "bird": (100, 210, 180), "dog": (190, 140, 90),
}
TRACKER_CONFIG = Path(__file__).parent / "tracker_config" / "bytetrack_traffic.yaml"
LIVE_MOTORCYCLE_TRACKER = TRACKER_CONFIG.with_name("bytetrack_live_motorcycle.yaml")
VEHICLE_CLASSES = ("car", "truck", "bus", "motorcycle")
DETECTOR_IMAGE_SIZE = 640
LIVE_PROFILE_API_VERSION = 10
PROCESSING_VERSION = "gap-fragments-v1-typed-risk-v1-resolution-v1-flow-reference-v1-observed-wrong-way-v1-continuous-segment-v1-low-fps-risk-v1-direction-reference-required"


def calculate_density_by_interval(
    detections_by_frame,
    track_class_votes,
    display_track_ids,
    fps,
    interval_seconds,
    lane_split_x,
    recording_start_datetime=None,
):
    """Video süresine veya kayıt saati biliniyorsa yerel saat dilimine göre yoğunluğu hesaplar."""
    fps = fps if fps > 0 else 25.0
    frame_total = len(detections_by_frame)
    duration_seconds = frame_total / fps
    clock_aligned = (
        recording_start_datetime is not None
        and interval_seconds == 3600
        and frame_total > 0
    )
    if clock_aligned and frame_total:
        first_bucket = recording_start_datetime.replace(minute=0, second=0, microsecond=0)
        last_frame_time = recording_start_datetime + timedelta(seconds=(frame_total - 1) / fps)
        last_bucket = last_frame_time.replace(minute=0, second=0, microsecond=0)
        interval_count = max(
            1,
            int((last_bucket - first_bucket).total_seconds() // interval_seconds) + 1,
        )
    else:
        first_bucket = None
        interval_count = max(1, int((duration_seconds + interval_seconds - 1e-9) // interval_seconds))
    sums_by_interval = [Counter() for _ in range(interval_count)]
    lane_sums_by_interval = [Counter() for _ in range(interval_count)]
    frames_per_interval = [0 for _ in range(interval_count)]
    raw_to_display = display_track_ids
    final_class_by_display_id = {}
    for raw_id, display_id in raw_to_display.items():
        votes = track_class_votes.get(display_id)
        if votes:
            final_class_by_display_id[display_id] = max(votes, key=votes.get)

    for frame_index, frame_items in enumerate(detections_by_frame):
        if clock_aligned:
            frame_time = recording_start_datetime + timedelta(seconds=frame_index / fps)
            hour_bucket = frame_time.replace(minute=0, second=0, microsecond=0)
            interval_index = int((hour_bucket - first_bucket).total_seconds() // interval_seconds)
        else:
            interval_index = min(
                interval_count - 1,
                int((frame_index / fps) // interval_seconds),
            )
        frames_per_interval[interval_index] += 1
        seen_in_frame = set()
        for item_index, item in enumerate(frame_items):
            track_id = item["track_id"]
            class_name = final_class_by_display_id.get(track_id, item["class_name"])
            if class_name not in VEHICLE_CLASSES:
                continue
            unique_key = track_id if track_id is not None else ("untracked", item_index)
            if unique_key in seen_in_frame:
                continue
            seen_in_frame.add(unique_key)
            sums_by_interval[interval_index][class_name] += 1
            center_x = (item["bbox"][0] + item["bbox"][2]) / 2
            lane = "Sol şerit" if center_x < lane_split_x else "Sağ şerit"
            lane_sums_by_interval[interval_index][lane] += 1

    labels = [DISPLAY_NAMES[class_name] for class_name in VEHICLE_CLASSES]
    chart = {"Zaman aralığı": [], **{label: [] for label in labels}}
    lane_chart = {"Zaman aralığı": [], "Sol şerit": [], "Sağ şerit": []}
    rows = []
    lane_rows = []
    all_vehicle_frames = 0
    for interval_index, totals in enumerate(sums_by_interval):
        frame_count = frames_per_interval[interval_index]
        averages = {
            class_name: totals[class_name] / frame_count if frame_count else 0.0
            for class_name in VEHICLE_CLASSES
        }
        average_total = sum(averages.values())
        all_vehicle_frames += sum(totals.values())
        if clock_aligned:
            bucket_start = first_bucket + timedelta(seconds=interval_index * interval_seconds)
            bucket_end = bucket_start + timedelta(seconds=interval_seconds)
            start_label = bucket_start.strftime("%Y-%m-%d %H:%M")
            end_label = bucket_end.strftime("%Y-%m-%d %H:%M")
        else:
            start_seconds = interval_index * interval_seconds
            end_seconds = min(duration_seconds, start_seconds + interval_seconds)
            start_label = f"{int(start_seconds // 60):02d}:{int(start_seconds % 60):02d}"
            end_label = f"{int(end_seconds // 60):02d}:{int(end_seconds % 60):02d}"
        interval_label = f"{start_label}–{end_label}"
        chart["Zaman aralığı"].append(interval_label)
        lane_chart["Zaman aralığı"].append(interval_label)
        for class_name, label in zip(VEHICLE_CLASSES, labels):
            chart[label].append(round(averages[class_name], 2))
        lane_averages = {
            lane: lane_sums_by_interval[interval_index][lane] / frame_count if frame_count else 0.0
            for lane in ("Sol şerit", "Sağ şerit")
        }
        for lane in lane_averages:
            lane_chart[lane].append(round(lane_averages[lane], 2))
        rows.append({
            "Video zamanı": interval_label,
            **{label: round(averages[class_name], 2) for class_name, label in zip(VEHICLE_CLASSES, labels)},
            "Ortalama araç/kare": round(average_total, 2),
        })
        lane_rows.append({
            "Video zamanı": interval_label,
            "Sol şerit araç/kare": round(lane_averages["Sol şerit"], 2),
            "Sağ şerit araç/kare": round(lane_averages["Sağ şerit"], 2),
            "İki şerit toplamı": round(sum(lane_averages.values()), 2),
        })

    overall_average = all_vehicle_frames / frame_total if frame_total else 0.0
    return rows, chart, overall_average, lane_rows, lane_chart


def summarize_risk_candidates_by_hour(
    risk_rows, recording_start_datetime=None, sudden_stop_events=(), wrong_way_events=(),
):
    """Count each candidate once at its start hour, with separate event types."""
    grouped = {}
    candidates = (
        [(row, "Yakınlaşma") for row in risk_rows]
        + [(row, "Ani durma") for row in sudden_stop_events]
        + [(row, "Ters yön") for row in wrong_way_events]
    )
    for row, event_type in candidates:
        try:
            seconds = (float(row["start_seconds"]) if "start_seconds" in row
                       else float(row["Video zamanı"].split()[0]))
            score = (int(row["peak_score"] if "peak_score" in row
                         else row["Yaklaşık risk puanı"]) if event_type == "Yakınlaşma" else 0)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not isfinite(seconds) or seconds < 0:
            continue
        if recording_start_datetime is not None:
            event_time = recording_start_datetime + timedelta(seconds=seconds)
            bucket = event_time.replace(minute=0, second=0, microsecond=0)
            label = bucket.strftime("%Y-%m-%d %H:00")
            key = bucket
        else:
            bucket_seconds = int(seconds // 3600) * 3600
            label = f"Video {bucket_seconds // 3600:02d}:00"
            key = bucket_seconds
        aggregate = grouped.setdefault(key, {
            "Saat dilimi": label, "Aday sayısı": 0, "En yüksek puan": 0,
            "Yakınlaşma": 0, "Ani durma": 0, "Ters yön": 0,
        })
        aggregate["Aday sayısı"] += 1
        aggregate[event_type] += 1
        aggregate["En yüksek puan"] = max(aggregate["En yüksek puan"], score)
    return [grouped[key] for key in sorted(grouped)]


def image_direction_label(vx, vy):
    """Bir hareket vektörünü görüntü koordinatında okunur yöne çevirir."""
    if abs(vx) > abs(vy) * 1.5:
        return "Görüntüde sağa" if vx > 0 else "Görüntüde sola"
    if abs(vy) > abs(vx) * 1.5:
        return "Görüntüde aşağı" if vy > 0 else "Görüntüde yukarı"
    horizontal = "sağa" if vx > 0 else "sola"
    vertical = "aşağı" if vy > 0 else "yukarı"
    return f"Çapraz ({vertical}-{horizontal})"


def summarize_track_motion(detections_by_frame, fps, max_gap_seconds=0.5, limit=30):
    """Takip izlerinden görüntü düzlemindeki yön ve yaklaşık hızı çıkarır."""
    fps = fps if fps > 0 else 25.0
    tracks = {}
    for frame_index, frame_items in enumerate(detections_by_frame):
        for item in frame_items:
            track_id = item["track_id"]
            if track_id is None:
                continue
            x1, y1, x2, y2 = item["bbox"]
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            tracks.setdefault(track_id, []).append(
                (frame_index, center, item["class_name"])
            )

    max_gap_frames = max(1, round(fps * max_gap_seconds))
    rows = []
    for track_id, observations in tracks.items():
        observations.sort(key=lambda row: row[0])
        if len(observations) < 3:
            continue
        vx_values, vy_values, speed_values = [], [], []
        for (frame_a, center_a, _), (frame_b, center_b, _) in zip(
            observations, observations[1:]
        ):
            gap = frame_b - frame_a
            if gap <= 0 or gap > max_gap_frames:
                continue
            seconds = gap / fps
            vx = (center_b[0] - center_a[0]) / seconds
            vy = (center_b[1] - center_a[1]) / seconds
            vx_values.append(vx)
            vy_values.append(vy)
            speed_values.append((vx * vx + vy * vy) ** 0.5)
        if not speed_values:
            continue

        median_vx = median(vx_values)
        median_vy = median(vy_values)
        median_speed = median(speed_values)
        if median_speed < 8:
            direction = "Durağan / çok yavaş"
        else:
            direction = image_direction_label(median_vx, median_vy)

        rows.append(
            {
                "Takip ID": track_id,
                "Sınıf": DISPLAY_NAMES[observations[-1][2]],
                "İz süresi (sn)": round(
                    (observations[-1][0] - observations[0][0] + 1) / fps, 1
                ),
                "Görülen kare": len(observations),
                "Yön (görüntü)": direction,
                "Hareket (piksel/sn)": round(median_speed, 1),
            }
        )

    rows.sort(
        key=lambda row: (row["Görülen kare"], row["İz süresi (sn)"]),
        reverse=True,
    )
    return rows[:limit]


def risk_pixel_scale(frame_height=None):
    """Scale pixel-only noise/distance gates from the 1080p reference canvas."""
    if frame_height is None:
        return 1.0  # preserve existing standalone callers' pixel semantics
    height = float(frame_height)
    if not np.isfinite(height) or height <= 0:
        raise ValueError("Risk hesabında kare yüksekliği pozitif ve sonlu olmalı.")
    return height / 1080.0


def estimate_sudden_stop_events(
    detections_by_frame,
    fps,
    pre_window_seconds=0.8,
    post_window_seconds=0.6,
    max_observation_gap_seconds=0.35,
    frame_height=None,
):
    """Önce hareket edip sonra kısa süre çok yavaşlayan araç izlerini bulur."""
    fps = fps if fps > 0 else 25.0
    pixel_scale = risk_pixel_scale(frame_height)
    vehicle_classes = {"car", "truck", "bus", "motorcycle"}
    tracks = {}
    for frame_index, frame_items in enumerate(detections_by_frame):
        for item in frame_items:
            track_id = item["track_id"]
            if track_id is None or item["class_name"] not in vehicle_classes:
                continue
            x1, y1, x2, y2 = item["bbox"]
            tracks.setdefault(track_id, []).append(
                {
                    "frame": frame_index,
                    "center": ((x1 + x2) / 2, (y1 + y2) / 2),
                    "height": max(pixel_scale, y2 - y1),
                    "class_name": item["class_name"],
                }
            )

    pre_window_frames = max(2, round(pre_window_seconds * fps))
    post_window_frames = max(2, round(post_window_seconds * fps))
    max_gap_frames = max(1, round(max_observation_gap_seconds * fps))
    events = []
    for track_id, observations in tracks.items():
        observations.sort(key=lambda row: row["frame"])
        frame_indices = [row["frame"] for row in observations]
        last_event_frame = -fps * 2
        for pivot in range(2, len(observations) - 2):
            event_frame = observations[pivot]["frame"]
            if event_frame - last_event_frame < fps * 1.5:
                continue
            before_start = bisect_left(
                frame_indices, event_frame - pre_window_frames, 0, pivot + 1
            )
            after_end = bisect_right(
                frame_indices, event_frame + post_window_frames, pivot
            )
            before = observations[before_start : pivot + 1]
            after = observations[pivot:after_end]
            if len(before) < 3 or len(after) < 3:
                continue
            if before[-1]["frame"] - before[0]["frame"] < fps * 0.3:
                continue
            if after[-1]["frame"] - after[0]["frame"] < fps * 0.3:
                continue
            if any(
                second["frame"] - first["frame"] > max_gap_frames
                for segment in (before, after)
                for first, second in zip(segment, segment[1:])
            ):
                continue

            def median_segment_speed(segment):
                speeds = []
                for first, second in zip(segment, segment[1:]):
                    seconds = (second["frame"] - first["frame"]) / fps
                    if seconds <= 0:
                        continue
                    dx = second["center"][0] - first["center"][0]
                    dy = second["center"][1] - first["center"][1]
                    speeds.append((dx * dx + dy * dy) ** 0.5 / seconds)
                return median(speeds) if speeds else 0.0

            speed_before = median_segment_speed(before)
            speed_after = median_segment_speed(after)
            box_height = median([row["height"] for row in before + after])
            moving_threshold = max(18.0 * pixel_scale, box_height * 0.25)
            stopped_threshold = max(8.0 * pixel_scale, box_height * 0.08)
            if (
                speed_before < moving_threshold
                or speed_after > stopped_threshold
                or speed_after / max(speed_before, 1.0) > 0.25
            ):
                continue

            events.append(
                {
                    "Video zamanı": f"{event_frame / fps:.1f} sn",
                    "Olay": "Ani durma adayı",
                    "Başlangıç (sn)": before[0]["frame"] / fps,
                    "Bitiş (sn)": (after[-1]["frame"] + 1) / fps,
                    "Takip ID": track_id,
                    "Sınıf": DISPLAY_NAMES[before[-1]["class_name"]],
                    "Durma öncesi hız (piksel/sn)": round(speed_before, 1),
                    "Durma sonrası hız (piksel/sn)": round(speed_after, 1),
                    "Kanıt süresi (sn)": round(
                        (before[-1]["frame"] - before[0]["frame"]
                         + after[-1]["frame"] - after[0]["frame"])
                        / fps,
                        1,
                    ),
                }
            )
            last_event_frame = event_frame

    return sorted(events, key=lambda row: float(row["Video zamanı"].split()[0]))


def estimate_wrong_way_events(
    detections_by_frame,
    fps,
    lane_split_x,
    minimum_reference_tracks=4,
    minimum_duration_seconds=0.8,
    minimum_speed=12.0,
    direction_cosine=0.72,
    opposite_cosine=-0.75,
    frame_height=None,
):
    """Şerit bölgesindeki ortak akışa ters yöndeki uzun araç izlerini bulur."""
    fps = fps if fps > 0 else 25.0
    minimum_speed = minimum_speed * risk_pixel_scale(frame_height)
    vehicle_classes = {"car", "truck", "bus", "motorcycle"}
    tracks = {}
    for frame_index, frame_items in enumerate(detections_by_frame):
        for item in frame_items:
            track_id = item["track_id"]
            if track_id is None or item["class_name"] not in vehicle_classes or item.get("interpolated"):
                continue
            x1, y1, x2, y2 = item["bbox"]
            tracks.setdefault(track_id, []).append(
                {
                    "frame": frame_index,
                    "center": ((x1 + x2) / 2, (y1 + y2) / 2),
                    "class_name": item["class_name"],
                }
            )

    lane_tracks = {"Sol şerit": [], "Sağ şerit": []}
    max_gap_frames = max(1, round(fps * 0.5))
    for track_id, observations in tracks.items():
        observations.sort(key=lambda row: row["frame"])
        # Görünmeyen uzun aralıkları gözlenmiş hareket süresine ekleme.
        segments = [[observations[0]]]
        for row in observations[1:]:
            if row["frame"] - segments[-1][-1]["frame"] > max_gap_frames:
                segments.append([])
            segments[-1].append(row)
        observations = max(
            segments,
            key=lambda rows: (rows[-1]["frame"] - rows[0]["frame"], len(rows)),
        )
        duration = (observations[-1]["frame"] - observations[0]["frame"]) / fps
        if duration < minimum_duration_seconds:
            continue
        vx_values, vy_values = [], []
        for first, second in zip(observations, observations[1:]):
            gap = second["frame"] - first["frame"]
            if gap <= 0 or gap > max_gap_frames:
                continue
            seconds = gap / fps
            vx_values.append((second["center"][0] - first["center"][0]) / seconds)
            vy_values.append((second["center"][1] - first["center"][1]) / seconds)
        if not vx_values:
            continue
        vx, vy = median(vx_values), median(vy_values)
        speed = hypot(vx, vy)
        if speed < minimum_speed:
            continue
        center_x = median([row["center"][0] for row in observations])
        lane = "Sol şerit" if center_x < lane_split_x else "Sağ şerit"
        lane_tracks[lane].append(
            {
                "track_id": track_id,
                "observations": observations,
                "vx": vx,
                "vy": vy,
                "speed": speed,
                "duration": duration,
                "lane": lane,
            }
        )

    events = []
    diagnostics = []
    for lane, candidates in lane_tracks.items():
        if len(candidates) < minimum_reference_tracks:
            diagnostics.append(
                {
                    "Görüntü bölgesi": lane,
                    "Kararlı araç izi": len(candidates),
                    "Baskın yön": "Belirlenemedi",
                    "Yön uzlaşması": "—",
                    "Durum": f"En az {minimum_reference_tracks} iz gerekli",
                }
            )
            continue
        reference = None
        reference_support = 0
        for candidate in candidates:
            norm = max(candidate["speed"], 1.0)
            support = 0
            for other in candidates:
                other_norm = max(other["speed"], 1.0)
                cosine = (
                    candidate["vx"] * other["vx"]
                    + candidate["vy"] * other["vy"]
                ) / (norm * other_norm)
                if cosine >= direction_cosine:
                    support += 1
            if support > reference_support:
                reference = candidate
                reference_support = support
        support_ratio = reference_support / len(candidates) if candidates else 0.0
        consensus_reached = reference is not None and support_ratio >= 0.70
        diagnostics.append(
            {
                "Görüntü bölgesi": lane,
                "Kararlı araç izi": len(candidates),
                "Baskın yön": (
                    image_direction_label(reference["vx"], reference["vy"])
                    if reference
                    else "Belirlenemedi"
                ),
                "Yön uzlaşması": f"{support_ratio:.0%}",
                "Durum": "Yön belirlendi" if consensus_reached else "Yeterli ortak yön yok",
            }
        )
        if not consensus_reached:
            continue

        ref_norm = max(reference["speed"], 1.0)
        for candidate in candidates:
            if candidate["track_id"] == reference["track_id"]:
                continue
            candidate_norm = max(candidate["speed"], 1.0)
            cosine = (
                candidate["vx"] * reference["vx"]
                + candidate["vy"] * reference["vy"]
            ) / (candidate_norm * ref_norm)
            if cosine > opposite_cosine:
                continue
            observations = candidate["observations"]
            events.append(
                {
                    "Video zamanı": f"{observations[0]['frame'] / fps:.1f} sn",
                    "Olay": "Ters yön hareketi adayı",
                    "Başlangıç (sn)": observations[0]["frame"] / fps,
                    "Bitiş (sn)": (observations[-1]["frame"] + 1) / fps,
                    "Takip ID": candidate["track_id"],
                    "Sınıf": DISPLAY_NAMES[observations[-1]["class_name"]],
                    "Görüntü bölgesi": lane,
                    "İz yönü": image_direction_label(candidate["vx"], candidate["vy"]),
                    "Bölgedeki baskın yön": image_direction_label(
                        reference["vx"], reference["vy"]
                    ),
                    "Yön karşıtlığı": f"{abs(cosine):.0%}",
                    "İz süresi (sn)": round(candidate["duration"], 1),
                }
            )

    return (
        sorted(events, key=lambda row: float(row["Video zamanı"].split()[0])),
        diagnostics,
    )



def summarize_wrong_way_coverage(diagnostics, direction_mode="dominant_image_halves"):
    """State where a missing wrong-way alarm is meaningful under this rule."""
    if direction_mode == "unconfigured":
        return {"durum": "yön referansı gerekli", "degerlendirilemeyen_bolgeler": ["Tüm görüntü"],
                "uyari": "Ters yön değerlendirmesi için bu kameraya ait yön referansı yükleyin."}
    if not diagnostics:
        return {"durum": "değerlendirme yok", "degerlendirilemeyen_bolgeler": [],
                "uyari": "Bu video için yön değerlendirmesi üretilemedi."}
    if direction_mode == "camera_reference":
        supported = sum(int(row.get("Desteklenen yerel hücre", 0)) for row in diagnostics)
        return {
            "durum": "kısmi yerel referans" if supported else "yerel referans yok",
            "desteklenen_yerel_hucre": supported,
            "uyari": (
                "Kamera yön referansı yalnız desteklenen hücrelerde karar verir; "
                "diğer yol bölümlerinde ters yön yokluğu çıkarılamaz."
            ),
        }
    unsupported = [
        str(row.get("Görüntü bölgesi", "Bilinmeyen bölge"))
        for row in diagnostics
        if row.get("Durum") != "Yön belirlendi"
    ]
    return {
        "durum": "kısmi" if unsupported else "iki görüntü bölgesinde kural çalıştı",
        "degerlendirilemeyen_bolgeler": unsupported,
        "uyari": (
            "Baskın akış yönü belirlenemeyen bölgelerde ters yön kararı verilmedi. "
            "Bu bölgelerde alarm olmaması güvenli trafik kanıtı değildir."
            if unsupported else
            "Görüntü bölgeleri gözlenen baskın akışa göre incelendi; "
            "yasal şerit veya dönüş yönü doğrulanmadı."
        ),
    }


def estimate_approach_risks(
    detections_by_frame,
    fps,
    horizon_seconds=3.0,
    score_threshold=35,
    limit=20,
    lane_split_x=None,
    motion_model="linear",
    velocity_estimator="pairwise",
    road_plane_calibration=None,
    include_diagnostics=False,
    frame_height=None,
):
    """İz hareketinden yaklaşma adaylarını puanlar; isteğe bağlı yol düzlemi kullanır."""
    if velocity_estimator not in {"pairwise", "regression"}:
        raise ValueError("Hız kestiricisi pairwise veya regression olmalı.")
    pixel_scale = risk_pixel_scale(frame_height)
    road_zones = []
    if road_plane_calibration:
        calibrations = (
            road_plane_calibration
            if isinstance(road_plane_calibration, list)
            else [road_plane_calibration]
        )
        road_zones = [
            {
                "matrix": np.asarray(row["matrix"], dtype=np.float32).reshape(3, 3),
                "polygon": np.asarray(row["polygon"], dtype=np.float32),
            }
            for row in calibrations
        ]
    fps = fps if fps > 0 else 25.0
    tracks = {}
    road_zone_by_track = {}
    for frame_index, frame_items in enumerate(detections_by_frame):
        for item in frame_items:
            track_id = item["track_id"]
            if track_id is None:
                continue
            x1, y1, x2, y2 = item["bbox"]
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            risk_position = center
            risk_width = None
            road_zone_index = None
            if road_zones:
                foot_point = np.asarray([[[center[0], y2]]], dtype=np.float32)
                for zone_index, zone in enumerate(road_zones):
                    contour = zone["polygon"].reshape((-1, 1, 2))
                    if cv2.pointPolygonTest(
                        contour, (float(center[0]), float(y2)), False
                    ) >= 0:
                        road_zone_index = zone_index
                        break
                if road_zone_index is None:
                    continue
                if track_id in road_zone_by_track and road_zone_by_track[track_id] != road_zone_index:
                    continue
                road_zone_by_track.setdefault(track_id, road_zone_index)
                projected = cv2.perspectiveTransform(
                    foot_point, road_zones[road_zone_index]["matrix"]
                )[0, 0]
                box_feet = np.asarray([[[x1, y2]], [[x2, y2]]], dtype=np.float32)
                projected_feet = cv2.perspectiveTransform(
                    box_feet, road_zones[road_zone_index]["matrix"]
                )
                if not np.isfinite(projected).all() or not np.isfinite(projected_feet).all():
                    continue
                risk_position = (float(projected[0]), float(projected[1]))
                risk_width = float(np.linalg.norm(projected_feet[1, 0] - projected_feet[0, 0]))
                if not np.isfinite(risk_width) or risk_width <= 0:
                    continue
            tracks.setdefault(track_id, []).append(
                {
                    "frame": frame_index,
                    "center": center,
                    "risk_position": risk_position,
                    "risk_width": risk_width,
                    "road_zone": road_zone_index,
                    "bbox": item["bbox"],
                    "class_name": item["class_name"],
                }
            )

    velocities = {}
    turn_rates = {}
    min_history_gap = max(1, round(fps * 0.10))
    max_history_gap = max(min_history_gap, round(fps * 0.60))
    for track_id, observations in tracks.items():
        observations.sort(key=lambda row: row["frame"])
        for index, current in enumerate(observations):
            previous_index = None
            velocity_history = []
            for candidate_index in reversed(range(index)):
                previous = observations[candidate_index]
                gap = current["frame"] - previous["frame"]
                if gap < min_history_gap:
                    continue
                if gap > max_history_gap:
                    break
                velocity_history.append(previous)
                if previous_index is None:
                    previous_index = candidate_index
            if previous_index is None:
                continue
            if velocity_estimator == "regression" and len(velocity_history) >= 2:
                samples = list(reversed(velocity_history)) + [current]
                times = [row["frame"] / fps for row in samples]
                mean_time = sum(times) / len(times)
                denominator = sum((value - mean_time) ** 2 for value in times)
                if denominator > 0:
                    mean_x = sum(row["risk_position"][0] for row in samples) / len(samples)
                    mean_y = sum(row["risk_position"][1] for row in samples) / len(samples)
                    vx = sum(
                        (time_value - mean_time) * (row["risk_position"][0] - mean_x)
                        for time_value, row in zip(times, samples)
                    ) / denominator
                    vy = sum(
                        (time_value - mean_time) * (row["risk_position"][1] - mean_y)
                        for time_value, row in zip(times, samples)
                    ) / denominator
                else:
                    previous = observations[previous_index]
                    seconds = (current["frame"] - previous["frame"]) / fps
                    vx = (current["risk_position"][0] - previous["risk_position"][0]) / seconds
                    vy = (current["risk_position"][1] - previous["risk_position"][1]) / seconds
            else:
                previous = observations[previous_index]
                seconds = (current["frame"] - previous["frame"]) / fps
                vx = (current["risk_position"][0] - previous["risk_position"][0]) / seconds
                vy = (current["risk_position"][1] - previous["risk_position"][1]) / seconds
            velocities[(current["frame"], track_id)] = (vx, vy)
            if previous_index is None or motion_model != "constant_turn":
                continue
            previous = observations[previous_index]
            for older_index in reversed(range(previous_index)):
                older = observations[older_index]
                previous_gap = previous["frame"] - older["frame"]
                if previous_gap < min_history_gap:
                    continue
                if previous_gap > max_history_gap:
                    break
                previous_seconds = previous_gap / fps
                previous_vx = (previous["risk_position"][0] - older["risk_position"][0]) / previous_seconds
                previous_vy = (previous["risk_position"][1] - older["risk_position"][1]) / previous_seconds
                cross = previous_vx * vy - previous_vy * vx
                dot = previous_vx * vx + previous_vy * vy
                angle_change = atan2(cross, dot)
                elapsed = 0.5 * (seconds + previous_seconds)
                turn_rates[(current["frame"], track_id)] = angle_change / elapsed
                break

    observations_by_track_frame = {
        track_id: {row["frame"]: row for row in observations}
        for track_id, observations in tracks.items()
    }
    overlap_lookback = max(2, round(fps * 0.30))

    candidate_observations_by_pair = {}
    # Pixel-space tracking scales its reference 1080p 1 px/s noise gate. In a
    # calibrated road plane velocity is m/s: reusing that gate discarded all
    # approaches below 1 m/s. Only reject numerically zero relative motion.
    minimum_relative_speed_squared = 1e-8 if road_zones else pixel_scale ** 2
    for frame_index, frame_items in enumerate(detections_by_frame):
        objects = [
            item
            for item in frame_items
            if item["track_id"] is not None
            and (frame_index, item["track_id"]) in velocities
        ]
        for first, second in combinations(objects, 2):
            first_id, second_id = first["track_id"], second["track_id"]
            if first_id == second_id:
                continue
            first_observation = observations_by_track_frame[first_id][frame_index]
            second_observation = observations_by_track_frame[second_id][frame_index]
            if road_zones and first_observation["road_zone"] != second_observation["road_zone"]:
                continue
            first_center = (
                (first["bbox"][0] + first["bbox"][2]) / 2,
                (first["bbox"][1] + first["bbox"][3]) / 2,
            )
            second_center = (
                (second["bbox"][0] + second["bbox"][2]) / 2,
                (second["bbox"][1] + second["bbox"][3]) / 2,
            )
            relative_position = (
                second_observation["risk_position"][0]
                - first_observation["risk_position"][0],
                second_observation["risk_position"][1]
                - first_observation["risk_position"][1],
            )
            first_velocity = velocities[(frame_index, first_id)]
            second_velocity = velocities[(frame_index, second_id)]
            relative_velocity = (
                second_velocity[0] - first_velocity[0],
                second_velocity[1] - first_velocity[1],
            )
            speed_squared = (
                relative_velocity[0] ** 2 + relative_velocity[1] ** 2
            )
            if motion_model == "constant_turn":
                first_turn = turn_rates.get((frame_index, first_id), 0.0)
                second_turn = turn_rates.get((frame_index, second_id), 0.0)
                if speed_squared < minimum_relative_speed_squared and abs(first_turn) < 0.02 and abs(second_turn) < 0.02:
                    continue

                def future_position(center, velocity, turn_rate, seconds_ahead):
                    if abs(turn_rate) < 1e-4:
                        return (
                            center[0] + velocity[0] * seconds_ahead,
                            center[1] + velocity[1] * seconds_ahead,
                        )
                    angle = turn_rate * seconds_ahead
                    return (
                        center[0]
                        + (velocity[0] * sin(angle) + velocity[1] * (cos(angle) - 1))
                        / turn_rate,
                        center[1]
                        + (velocity[0] * (1 - cos(angle)) + velocity[1] * sin(angle))
                        / turn_rate,
                    )

                closest_distance = float("inf")
                time_to_closest = None
                for step in range(1, 31):
                    seconds_ahead = horizon_seconds * step / 30
                    first_future = future_position(
                        observations_by_track_frame[first_id][frame_index]["risk_position"],
                        first_velocity, first_turn, seconds_ahead
                    )
                    second_future = future_position(
                        observations_by_track_frame[second_id][frame_index]["risk_position"],
                        second_velocity, second_turn, seconds_ahead
                    )
                    distance = hypot(
                        second_future[0] - first_future[0],
                        second_future[1] - first_future[1],
                    )
                    if distance < closest_distance:
                        closest_distance = distance
                        time_to_closest = seconds_ahead
            else:
                if speed_squared < minimum_relative_speed_squared:
                    continue
                time_to_closest = -(
                    relative_position[0] * relative_velocity[0]
                    + relative_position[1] * relative_velocity[1]
                ) / speed_squared
                if not 0 < time_to_closest <= horizon_seconds:
                    continue
                closest_x = relative_position[0] + relative_velocity[0] * time_to_closest
                closest_y = relative_position[1] + relative_velocity[1] * time_to_closest
                closest_distance = (closest_x * closest_x + closest_y * closest_y) ** 0.5
            if time_to_closest is None:
                continue
            if road_zones:
                proximity_radius = max(
                    0.75,
                    0.5 * ((first_observation["risk_width"] or 0)
                           + (second_observation["risk_width"] or 0)),
                )
            else:
                first_height = max(pixel_scale, first["bbox"][3] - first["bbox"][1])
                second_height = max(pixel_scale, second["bbox"][3] - second["bbox"][1])
                proximity_radius = max(20.0 * pixel_scale, 0.5 * (first_height + second_height))
            proximity_ratio = closest_distance / proximity_radius
            if proximity_ratio >= 1:
                continue

            closeness_score = 1 - proximity_ratio
            urgency_score = 1 - time_to_closest / horizon_seconds
            score = round(100 * closeness_score * urgency_score)
            if score < score_threshold:
                continue

            pair_key = tuple(sorted((first_id, second_id)))
            risk_row = {
                "Video zamanı": f"{frame_index / fps:.1f} sn",
                "Nesneler": (
                    f"{SHORT_NAMES[first['class_name']]} #{first_id} + "
                    f"{SHORT_NAMES[second['class_name']]} #{second_id}"
                ),
                "Yaklaşık risk puanı": score,
                "En yakınlaşma süresi (sn)": round(time_to_closest, 2),
                "Tahmini aralık / kutu boyu": f"{proximity_ratio:.0%}",
            }
            if motion_model == "constant_turn":
                risk_row["Tahmin modeli"] = "Sabit dönüş hızı"
            if road_zones:
                risk_row["Koordinat sistemi"] = "Kalibre yol düzlemi (metre)"
                risk_row["Tahmini aralık / kutu boyu"] = f"{proximity_ratio:.0%} / araç eni"
                risk_row["Kalibre yol bölgesi"] = f"Bölge {first_observation['road_zone'] + 1}"
            if velocity_estimator == "regression":
                risk_row["Hız kestirimi"] = "0,1–0,6 sn doğrusal regresyon"
            if lane_split_x is not None:
                first_side = "sol" if first_center[0] < lane_split_x else "sağ"
                second_side = "sol" if second_center[0] < lane_split_x else "sağ"
                risk_row["Ayırıcıya göre"] = (
                    "Aynı görüntü tarafı"
                    if first_side == second_side
                    else "Ayırıcının iki tarafı"
                )
            shared_history = range(
                max(0, frame_index - overlap_lookback + 1), frame_index + 1
            )
            overlaps = [
                box_iou(
                    observations_by_track_frame[first_id][history_frame]["bbox"],
                    observations_by_track_frame[second_id][history_frame]["bbox"],
                )
                for history_frame in shared_history
                if history_frame in observations_by_track_frame.get(first_id, {})
                and history_frame in observations_by_track_frame.get(second_id, {})
            ]
            overlapping_frames = sum(value >= 0.20 for value in overlaps)
            maximum_overlap = max(overlaps, default=0.0)
            risk_row["Son 0,3 sn kutu örtüşmesi"] = (
                f"IoU {maximum_overlap:.0%} / {overlapping_frames} kare"
                if maximum_overlap >= 0.20
                else "Belirgin örtüşme yok"
            )
            candidate_observations_by_pair.setdefault(pair_key, []).append(
                (frame_index, risk_row)
            )

    # Tek karede oluşan kutu/iz sıçramaları risk diye raporlanmasın. Riskli
    # yakınlaşma en az üç karede ve yarım saniyelik pencerede sürmeli.
    confirmed_by_pair = {}
    # Üç gözlem 2,5 FPS gibi düşük hızda en az iki kare aralığına yayılır.
    persistence_frames = max(2, round(fps * 0.5))
    for pair_key, observations in candidate_observations_by_pair.items():
        confirmed_rows_by_frame = {}
        left = 0
        for right, (frame_index, _) in enumerate(observations):
            while (
                left < right
                and frame_index - observations[left][0] > persistence_frames
            ):
                left += 1
            if right - left + 1 >= 3:
                confirmed_rows_by_frame.update(observations[left : right + 1])
        confirmed_rows = list(confirmed_rows_by_frame.values())
        if confirmed_rows:
            strongest = max(
                confirmed_rows,
                key=lambda row: row["Yaklaşık risk puanı"],
            ).copy()
            strongest["Süreklilik doğrulanan kare"] = len(confirmed_rows)
            confirmed_by_pair[pair_key] = strongest

    risk_rows = sorted(
        confirmed_by_pair.values(),
        key=lambda row: row["Yaklaşık risk puanı"],
        reverse=True,
    )[:limit]
    if not include_diagnostics:
        return risk_rows
    pair_series = []
    for pair_key, observations in candidate_observations_by_pair.items():
        pair_series.append({
            "track_ids": [str(track_id) for track_id in pair_key],
            "observations": [
                {
                    "frame_index": frame_index,
                    "time_seconds": round(frame_index / fps, 3),
                    "score": row["Yaklaşık risk puanı"],
                    "ttc_seconds": row["En yakınlaşma süresi (sn)"],
                    "proximity_ratio": float(
                        row["Tahmini aralık / kutu boyu"].split("/")[0].strip().replace("%", "")
                    ) / 100,
                }
                for frame_index, row in observations
            ],
        })
    return risk_rows, pair_series


def prepare_display_detections(result, model, *, min_person_height=None):
    """Motosiklet yolcularını birleştirir ve uzaktaki küçük kişi kutularını eler."""
    tracked_ids = result.boxes.id
    frame_height = result.orig_img.shape[0]
    # 1080p görüntüde %5 eşiği yürüyen yayaları (yaklaşık 50-60 piksel)
    # haksız yere eliyordu. Küçük, düşük güvenli gürültüyü ayrı süzüyoruz.
    if min_person_height is None:
        min_person_height = max(18, round(frame_height * 0.015))
    items = []
    for index, box in enumerate(result.boxes):
        class_name = model.names[int(box.cls.item())]
        if class_name not in DISPLAY_NAMES:
            continue
        items.append(
            {
                "class_name": class_name,
                "confidence": float(box.conf.item()),
                "bbox": [float(value) for value in box.xyxy[0].tolist()],
                "track_id": int(tracked_ids[index].item()) if tracked_ids is not None else None,
                "rider_merged": False,
            }
        )

    motorcycles = [i for i, item in enumerate(items) if item["class_name"] == "motorcycle"]
    people = [i for i, item in enumerate(items) if item["class_name"] == "person"]
    pair_candidates = []
    for person_index in people:
        px1, py1, px2, py2 = items[person_index]["bbox"]
        person_width = max(1.0, px2 - px1)
        person_center_x = (px1 + px2) / 2
        for motorcycle_index in motorcycles:
            mx1, my1, mx2, my2 = items[motorcycle_index]["bbox"]
            motorcycle_width = max(1.0, mx2 - mx1)
            motorcycle_height = max(1.0, my2 - my1)
            horizontal_overlap = max(0.0, min(px2, mx2) - max(px1, mx1))
            overlap_ratio = horizontal_overlap / min(person_width, motorcycle_width)
            center_in_vehicle = (
                mx1 - 0.5 * motorcycle_width
                <= person_center_x
                <= mx2 + 0.5 * motorcycle_width
            )
            vertically_connected = (
                py2 >= my1 - 0.65 * motorcycle_height
                and py1 <= my2 + 0.2 * motorcycle_height
            )
            centered_on_motorcycle = (
                abs(person_center_x - (mx1 + mx2) / 2) <= 0.55 * motorcycle_width
            )
            if center_in_vehicle and vertically_connected and (overlap_ratio >= 0.2 or centered_on_motorcycle):
                horizontal_distance = abs(person_center_x - (mx1 + mx2) / 2) / motorcycle_width
                pair_candidates.append((horizontal_distance, person_index, motorcycle_index))

    paired_people = set()
    for _, person_index, motorcycle_index in sorted(pair_candidates):
        if person_index in paired_people:
            continue
        person = items[person_index]
        motorcycle = items[motorcycle_index]
        px1, py1, px2, py2 = person["bbox"]
        mx1, my1, mx2, my2 = motorcycle["bbox"]
        motorcycle["bbox"] = [min(px1, mx1), min(py1, my1), max(px2, mx2), max(py2, my2)]
        motorcycle["rider_merged"] = True
        paired_people.add(person_index)

    visible_items = []
    for index, item in enumerate(items):
        if index in paired_people:
            continue
        if item["class_name"] == "person":
            _, py1, _, py2 = item["bbox"]
            person_height = py2 - py1
            if person_height < min_person_height:
                continue
        visible_items.append(item)
    return visible_items



def prepare_live_detections(result, model):
    return prepare_display_detections(result, model,
                                      min_person_height=max(12, round(result.orig_img.shape[0] * 0.012)))


def stabilize_person_tracks(detections_by_frame, weak_person_height=54, weak_confidence=0.20):
    """Zayıf/küçük yaya kutularını yalnızca kısa ve tekil izlerde eler."""
    person_track_frames = Counter()
    weak_track_frames = Counter()
    for frame_items in detections_by_frame:
        for item in frame_items:
            if item["class_name"] == "person" and item["track_id"] is not None:
                person_track_frames[item["track_id"]] += 1
            if item["track_id"] is not None:
                weak_track_frames[(item["class_name"], item["track_id"])] += 1

    for frame_index, frame_items in enumerate(detections_by_frame):
        kept = []
        for item in frame_items:
            if item["confidence"] < 0.05:
                if item["track_id"] is None or weak_track_frames[(item["class_name"], item["track_id"])] < 3:
                    continue
            if item["class_name"] == "person":
                height = item["bbox"][3] - item["bbox"][1]
                is_weak_small = height < weak_person_height and item["confidence"] < weak_confidence
                has_repeated_track = (
                    item["track_id"] is not None
                    and person_track_frames[item["track_id"]] >= 3
                )
                if is_weak_small and not has_repeated_track:
                    continue
            kept.append(item)
        detections_by_frame[frame_index] = kept
    return detections_by_frame


def bridge_supported_person_gaps(detections_by_frame, max_gap=150):
    """Kısa süre örtülen bir yayayı, aradaki zayıf kutular destekliyorsa aynı ID'de tutar."""
    tracks = {}
    for frame_index, frame_items in enumerate(detections_by_frame):
        for item in frame_items:
            if item["class_name"] == "person" and item["track_id"] is not None:
                tracks.setdefault(item["track_id"], []).append((frame_index, item))
    for observations in tracks.values():
        observations.sort(key=lambda pair: pair[0])

    candidates = []
    track_ids = list(tracks)
    for left_id in track_ids:
        left_obs = tracks[left_id]
        left_frame, left = left_obs[-1]
        for right_id in track_ids:
            if right_id == left_id:
                continue
            right_obs = tracks[right_id]
            right_frame, right = right_obs[0]
            gap = right_frame - left_frame
            if gap < 2 or gap > max_gap:
                continue

            def expected_box(frame_index):
                ratio = (frame_index - left_frame) / gap
                return [a + (b - a) * ratio for a, b in zip(left["bbox"], right["bbox"])]

            support = []
            for frame_index in range(left_frame + 1, right_frame):
                predicted = expected_box(frame_index)
                pcx = (predicted[0] + predicted[2]) / 2
                pcy = (predicted[1] + predicted[3]) / 2
                possible = [
                    item for item in detections_by_frame[frame_index]
                    if item["class_name"] == "person"
                    and item["track_id"] is None
                    and item["confidence"] < 0.05
                ]
                if not possible:
                    continue
                nearby = min(
                    possible,
                    key=lambda item: (
                        ((item["bbox"][0] + item["bbox"][2]) / 2 - pcx) ** 2
                        + ((item["bbox"][1] + item["bbox"][3]) / 2 - pcy) ** 2
                    ),
                )
                cx = (nearby["bbox"][0] + nearby["bbox"][2]) / 2
                cy = (nearby["bbox"][1] + nearby["bbox"][3]) / 2
                if (cx - pcx) ** 2 + (cy - pcy) ** 2 <= 55**2:
                    support.append((frame_index, nearby))

            if len(support) >= 2:
                support_span = support[-1][0] - support[0][0]
                if support_span >= min(30, gap * 0.2):
                    candidates.append((len(support), -gap, left_id, right_id, support))

    # Een tracklet mag maximaal één aansluitende tracklet aan elke zijde krijgen.
    used_out, used_in = set(), set()
    links = []
    for _, _, left_id, right_id, support in sorted(candidates, reverse=True):
        if left_id in used_out or right_id in used_in:
            continue
        used_out.add(left_id)
        used_in.add(right_id)
        links.append((left_id, right_id, support))

    parent = {track_id: track_id for track_id in tracks}

    def root(track_id):
        while parent[track_id] != track_id:
            track_id = parent[track_id]
        return track_id

    for left_id, right_id, support in links:
        left_root = root(left_id)
        left = tracks[left_id][-1][1]
        right = tracks[right_id][0][1]
        left_frame = tracks[left_id][-1][0]
        right_frame = tracks[right_id][0][0]
        anchors = [(left_frame, left)] + support + [(right_frame, right)]
        parent[right_id] = left_root
        for _, item in tracks[right_id]:
            item["track_id"] = left_root
        for _, item in support:
            item["track_id"] = left_root

        for (start_frame, start_item), (end_frame, end_item) in zip(anchors, anchors[1:]):
            span = end_frame - start_frame
            for frame_index in range(start_frame + 1, end_frame):
                if any(
                    item["class_name"] == "person" and item["track_id"] == left_root
                    for item in detections_by_frame[frame_index]
                ):
                    continue
                ratio = (frame_index - start_frame) / span
                box = [a + (b - a) * ratio for a, b in zip(start_item["bbox"], end_item["bbox"])]
                detections_by_frame[frame_index].append({
                    "class_name": "person",
                    "confidence": min(start_item["confidence"], end_item["confidence"]),
                    "bbox": box,
                    "track_id": left_root,
                    "rider_merged": False,
                    "interpolated": True,
                })
    for frame_items in detections_by_frame:
        for item in frame_items:
            if item["class_name"] == "person" and item["track_id"] in parent:
                item["track_id"] = root(item["track_id"])
    return detections_by_frame


def interpolate_short_track_gaps(detections_by_frame, max_gap=30):
    """Kısa algılama boşluklarında yaya/moto kutusunu aynı ID ile tamamlar."""
    tracks = {}
    for frame_index, frame_items in enumerate(detections_by_frame):
        for item in frame_items:
            if item["class_name"] in {"person", "motorcycle"} and item["track_id"] is not None:
                tracks.setdefault(item["track_id"], []).append((frame_index, item))

    for track_id, observations in tracks.items():
        observations.sort(key=lambda pair: pair[0])
        for (left_frame, left), (right_frame, right) in zip(observations, observations[1:]):
            gap = right_frame - left_frame
            if gap <= 1 or gap > max_gap or left["class_name"] != right["class_name"]:
                continue
            for frame_index in range(left_frame + 1, right_frame):
                if any(item["track_id"] == track_id for item in detections_by_frame[frame_index]):
                    continue
                ratio = (frame_index - left_frame) / gap
                bbox = [a + (b - a) * ratio for a, b in zip(left["bbox"], right["bbox"])]
                detections_by_frame[frame_index].append(
                    {
                        "class_name": left["class_name"],
                        "confidence": min(left["confidence"], right["confidence"]),
                        "bbox": bbox,
                        "track_id": track_id,
                        "rider_merged": left.get("rider_merged", False) or right.get("rider_merged", False),
                        "interpolated": True,
                    }
                )
    return detections_by_frame


def box_iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def merge_short_motorcycle_tracklets(
    detections_by_frame,
    max_gap=8,
    minimum_predicted_iou=0.25,
    maximum_center_distance_fraction=0.45,
    # YOLO's first frames can produce a larger box; motion and IoU checks still gate relinking.
    maximum_box_scale_ratio=1.75,
):
    """Kısa ID kopmalarında hareketi ve kutu boyutu uyan motosiklet izlerini bağlar."""
    tracks = {}
    for frame_index, frame_items in enumerate(detections_by_frame):
        for item in frame_items:
            if item["class_name"] == "motorcycle" and item["track_id"] is not None:
                tracks.setdefault(item["track_id"], []).append((frame_index, item))

    candidates = []
    track_ids = list(tracks)
    for left_id in track_ids:
        left_observations = tracks[left_id]
        left_observations.sort(key=lambda observation: observation[0])
        left_frame, left_item = left_observations[-1]
        left_box = left_item["bbox"]
        left_center = (
            (left_box[0] + left_box[2]) / 2,
            (left_box[1] + left_box[3]) / 2,
        )
        left_width = max(1.0, left_box[2] - left_box[0])
        left_height = max(1.0, left_box[3] - left_box[1])

        if len(left_observations) >= 2:
            previous_frame, previous_item = left_observations[-2]
            elapsed = left_frame - previous_frame
            previous_box = previous_item["bbox"]
            if elapsed > 0:
                previous_center = (
                    (previous_box[0] + previous_box[2]) / 2,
                    (previous_box[1] + previous_box[3]) / 2,
                )
                velocity = (
                    (left_center[0] - previous_center[0]) / elapsed,
                    (left_center[1] - previous_center[1]) / elapsed,
                )
            else:
                velocity = (0.0, 0.0)
        else:
            velocity = (0.0, 0.0)

        for right_id in track_ids:
            if right_id == left_id:
                continue
            right_observations = tracks[right_id]
            right_observations.sort(key=lambda observation: observation[0])
            right_frame, right_item = right_observations[0]
            gap = right_frame - left_frame
            if gap < 1 or gap > max_gap:
                continue

            right_box = right_item["bbox"]
            right_width = max(1.0, right_box[2] - right_box[0])
            right_height = max(1.0, right_box[3] - right_box[1])
            size_ratio = max(
                left_width / right_width,
                right_width / left_width,
                left_height / right_height,
                right_height / left_height,
            )
            if size_ratio > maximum_box_scale_ratio:
                continue

            predicted_center = (
                left_center[0] + velocity[0] * gap,
                left_center[1] + velocity[1] * gap,
            )
            right_center = (
                (right_box[0] + right_box[2]) / 2,
                (right_box[1] + right_box[3]) / 2,
            )
            center_distance = hypot(
                predicted_center[0] - right_center[0],
                predicted_center[1] - right_center[1],
            )
            distance_limit = max(left_height, right_height) * maximum_center_distance_fraction
            if center_distance > distance_limit:
                continue

            predicted_box = [
                predicted_center[0] - left_width / 2,
                predicted_center[1] - left_height / 2,
                predicted_center[0] + left_width / 2,
                predicted_center[1] + left_height / 2,
            ]
            overlap = box_iou(predicted_box, right_box)
            if overlap < minimum_predicted_iou:
                continue
            candidates.append((overlap, -center_distance, -gap, left_id, right_id))

    # Bir iz parçası en fazla bir sonrakine bağlanır; yakın iki moto yan yana giderken çifte eşleşme önlenir.
    used_out, used_in = set(), set()
    parent = {track_id: track_id for track_id in tracks}
    for _, _, _, left_id, right_id in sorted(candidates, reverse=True):
        if left_id in used_out or right_id in used_in:
            continue
        used_out.add(left_id)
        used_in.add(right_id)
        parent[right_id] = left_id

    def root(track_id):
        while parent[track_id] != track_id:
            track_id = parent[track_id]
        return track_id

    for frame_items in detections_by_frame:
        for item in frame_items:
            if item["class_name"] == "motorcycle" and item["track_id"] in parent:
                item["track_id"] = root(item["track_id"])
    return detections_by_frame


def suppress_nested_short_motorcycle_tracklets(
    detections_by_frame,
    maximum_short_track_frames=12,
    minimum_containment=0.92,
):
    """Gizli kalan aynı motosikletin kısa ve iç içe ikinci ID izini eler."""
    tracks = {}
    for frame_index, frame_items in enumerate(detections_by_frame):
        for item in frame_items:
            if item["class_name"] == "motorcycle" and item["track_id"] is not None:
                tracks.setdefault(item["track_id"], {})[frame_index] = item

    suppress_ids = set()
    track_ids = list(tracks)
    for short_id in track_ids:
        short_track = tracks[short_id]
        if len(short_track) > maximum_short_track_frames:
            continue
        for long_id in track_ids:
            if long_id == short_id or len(tracks[long_id]) < max(3, len(short_track) * 3):
                continue
            shared_frames = short_track.keys() & tracks[long_id].keys()
            if len(shared_frames) < 3:
                continue

            nested_frames = 0
            for frame_index in shared_frames:
                short_box = short_track[frame_index]["bbox"]
                long_box = tracks[long_id][frame_index]["bbox"]
                short_area = max(0.0, short_box[2] - short_box[0]) * max(
                    0.0, short_box[3] - short_box[1]
                )
                if short_area <= 0:
                    continue
                left = max(short_box[0], long_box[0])
                top = max(short_box[1], long_box[1])
                right = min(short_box[2], long_box[2])
                bottom = min(short_box[3], long_box[3])
                intersection = max(0.0, right - left) * max(0.0, bottom - top)
                if intersection / short_area >= minimum_containment:
                    nested_frames += 1

            if nested_frames / len(shared_frames) >= 0.8:
                suppress_ids.add(short_id)
                break

    if not suppress_ids:
        return detections_by_frame
    return [
        [
            item
            for item in frame_items
            if not (item["class_name"] == "motorcycle" and item["track_id"] in suppress_ids)
        ]
        for frame_items in detections_by_frame
    ]


def merge_motorcycle_gap_fragments(detections_by_frame):
    """Join a short rider fragment only inside an inferred gap with an observed anchor.

    Concurrent independently observed motorcycles veto the match when their
    boxes separate. Ambiguous multiple parent tracks are left unchanged.
    """
    tracks = {}
    for frame_index, items in enumerate(detections_by_frame):
        for item in items:
            if item["class_name"] == "motorcycle" and item["track_id"] is not None:
                tracks.setdefault(item["track_id"], {})[frame_index] = item

    def containment(inner, outer):
        area = max(0, inner[2] - inner[0]) * max(0, inner[3] - inner[1])
        intersection = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0])) * max(
            0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
        return intersection / area if area else 0

    removed = set()
    for short_id in sorted(tracks, key=lambda track_id: len(tracks[track_id])):
        short = tracks[short_id]
        if short_id in removed or len(short) > 12:
            continue
        observed_short = {f for f, item in short.items() if not item.get("interpolated", False)}
        if len(observed_short) < 3:
            continue
        candidates = []
        for long_id, long in tracks.items():
            if long_id == short_id or long_id in removed or len(long) < len(short) * 3:
                continue
            shared = short.keys() & long.keys()
            # Both ends must be inside the parent's lifespan, with nearly all
            # fragment frames in a gap rather than two observed parallel tracks.
            if len(shared) != len(short):
                continue
            inferred = {f for f in shared if long[f].get("interpolated", False)}
            if len(inferred) / len(shared) < 0.8:
                continue
            anchors = observed_short - inferred
            if not anchors:
                continue
            if any(containment(short[f]["bbox"], long[f]["bbox"]) < 0.8 for f in anchors):
                continue
            candidates.append(long_id)
        if len(candidates) != 1:
            continue
        long_id = candidates[0]
        # A rider-only fragment must not shrink the established vehicle box.
        # Use the nearest jointly observed anchor to locate the rider within it.
        anchor_frames = [f for f in observed_short if not tracks[long_id][f].get("interpolated", False)]
        for frame_index, fragment in short.items():
            target = tracks[long_id][frame_index]
            if target.get("interpolated", False):
                anchor = min(anchor_frames, key=lambda f: abs(f - frame_index))
                a, b = tracks[long_id][anchor]["bbox"], short[anchor]["bbox"]
                reference = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                full_width = max(1.0, reference[2] - reference[0])
                full_height = max(1.0, reference[3] - reference[1])
                width = max(target["bbox"][2] - target["bbox"][0], fragment["bbox"][2] - fragment["bbox"][0])
                scale_y = (target["bbox"][3] - target["bbox"][1]) / max(1.0, a[3] - a[1])
                height = max(full_height * scale_y, fragment["bbox"][3] - fragment["bbox"][1])
                missing_width = full_width - (b[2] - b[0])
                offset_fraction = ((b[0] - reference[0]) / missing_width if missing_width > 1e-6 else 0.5)
                x1, y1, x2, y2 = fragment["bbox"]
                left = x1 - offset_fraction * max(0.0, width - (x2 - x1))
                bottom = y2 + (reference[3] - b[3]) * scale_y
                corrected_box = [left, min(y1, bottom - height), left + width, max(y2, bottom)]
                target.update(fragment)
                target["track_id"] = long_id
                target["bbox"] = corrected_box
                target["interpolated"] = True
            else:
                a, b = target["bbox"], fragment["bbox"]
                target["bbox"] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
            target["gap_fragment_merged"] = True
        removed.add(short_id)
    return [[item for item in items
             if not (item["class_name"] == "motorcycle" and item["track_id"] in removed)]
            for items in detections_by_frame]


def merge_temporal_riders(detections_by_frame, max_gap=75):
    """Tespit boşluklarında ve moto takibi başlamadan önceki karelerde yolcuyu eşler."""
    motorcycle_tracks = {}
    for frame_index, frame_items in enumerate(detections_by_frame):
        for item in frame_items:
            if item["class_name"] == "motorcycle" and item["track_id"] is not None:
                motorcycle_tracks.setdefault(item["track_id"], []).append(
                    (frame_index, item["bbox"].copy(), item["confidence"])
                )

    def predict_bbox(observations, frame_index):
        """İki komşu moto kutusundan ara konumu bulur; baştaki kısa bölümü geriye uzatır."""
        if len(observations) == 1:
            return observations[0][1]
        if frame_index <= observations[0][0]:
            first = observations[0]
            second = observations[min(4, len(observations) - 1)]
            endpoint = observations[0]
        elif frame_index >= observations[-1][0]:
            first = observations[max(0, len(observations) - 5)]
            second = observations[-1]
            endpoint = observations[-1]
        else:
            for left, right in zip(observations, observations[1:]):
                if left[0] <= frame_index <= right[0]:
                    first, second = left, right
                    break
        span = max(1, second[0] - first[0])
        ratio = (frame_index - first[0]) / span
        if frame_index <= observations[0][0] or frame_index >= observations[-1][0]:
            first_center_x = (first[1][0] + first[1][2]) / 2
            first_center_y = (first[1][1] + first[1][3]) / 2
            second_center_x = (second[1][0] + second[1][2]) / 2
            second_center_y = (second[1][1] + second[1][3]) / 2
            center_x = first_center_x + (second_center_x - first_center_x) * ratio
            center_y = first_center_y + (second_center_y - first_center_y) * ratio
            width = endpoint[1][2] - endpoint[1][0]
            height = endpoint[1][3] - endpoint[1][1]
            return [center_x - width / 2, center_y - height / 2, center_x + width / 2, center_y + height / 2]
        return [a + (b - a) * ratio for a, b in zip(first[1], second[1])]

    for observations in motorcycle_tracks.values():
        observations.sort(key=lambda observation: observation[0])

    for frame_index, frame_items in enumerate(detections_by_frame):
        people = [item for item in frame_items if item["class_name"] == "person"]
        if not people:
            continue

        paired_people = set()
        added_motorcycles = {}
        for person in people:
            px1, py1, px2, py2 = person["bbox"]
            person_center_x = (px1 + px2) / 2
            candidates = []
            for moto_id, observations in motorcycle_tracks.items():
                nearest_observation = min(observations, key=lambda obs: abs(frame_index - obs[0]))
                frame_gap = abs(frame_index - nearest_observation[0])
                # Tek bir moto karesi de sürücü ilişkilendirmesi için ipucu olabilir.
                # Bu durumda sabit kutuyu en fazla 1 saniye kullan; hareket tahmini
                # yapabilen daha uzun izlerde ana 2,5 saniyelik aralığı koru.
                allowed_gap = min(max_gap, 30) if len(observations) < 2 else max_gap
                if frame_gap > allowed_gap:
                    continue
                predicted_bbox = predict_bbox(observations, frame_index)
                mx1, my1, mx2, my2 = predicted_bbox
                moto_width = max(1.0, mx2 - mx1)
                moto_height = max(1.0, my2 - my1)
                centered = mx1 - 0.75 * moto_width <= person_center_x <= mx2 + 0.75 * moto_width
                vertically_connected = (
                    py2 >= my1 - 0.8 * moto_height
                    and py1 <= my2 + 0.3 * moto_height
                )
                if centered and vertically_connected:
                    horizontal_distance = abs(person_center_x - (mx1 + mx2) / 2) / moto_width
                    candidates.append((frame_gap, horizontal_distance, moto_id, predicted_bbox, nearest_observation[2]))

            if not candidates:
                continue

            _, _, moto_id, predicted_bbox, confidence = min(
                candidates, key=lambda candidate: (candidate[0], candidate[1])
            )
            paired_people.add(id(person))
            target = next(
                (item for item in frame_items if item["class_name"] == "motorcycle" and item["track_id"] == moto_id),
                None,
            )
            if target is None:
                target = added_motorcycles.get(moto_id)
            if target is None:
                target = {
                    "class_name": "motorcycle",
                    "confidence": confidence,
                    "bbox": predicted_bbox.copy(),
                    "track_id": moto_id,
                    "rider_merged": True,
                    "interpolated": True,
                }
                added_motorcycles[moto_id] = target
                frame_items.append(target)
            mx1, my1, mx2, my2 = target["bbox"]
            target["bbox"] = [min(px1, mx1), min(py1, my1), max(px2, mx2), max(py2, my2)]
            target["rider_merged"] = True

        if paired_people:
            detections_by_frame[frame_index] = [
                item for item in frame_items if id(item) not in paired_people
            ]

    return interpolate_short_track_gaps(detections_by_frame)


def stabilize_track_classes(items, track_class_votes):
    """Önceden tüm videodan çıkarılan tek sınıfı her karede sabit tutar."""
    for item in items:
        track_id = item["track_id"]
        votes = track_class_votes.get(track_id) if track_id is not None else None
        if votes:
            item["class_name"] = max(votes, key=votes.get)
    return items


def filter_uncertain_tracks(detections_by_frame, *, detail=False):
    """Sınıfı kararsız veya küçük/düşük güvenli izleri çıktıdan gizler."""
    votes_by_track = {}
    scores_by_track = {}
    person_scores_by_track = {}
    person_observations = {}
    for frame_items in detections_by_frame:
        for item in frame_items:
            track_id = item["track_id"]
            if track_id is None or item["confidence"] < 0.12:
                continue
            votes = votes_by_track.setdefault(track_id, Counter())
            votes[item["class_name"]] += item["confidence"]
            scores_by_track.setdefault(track_id, []).append(item["confidence"])
            if item["class_name"] == "person":
                person_scores_by_track.setdefault(track_id, []).append(item["confidence"])
                if detail and not item.get("interpolated") and item["confidence"] >= 0.24:
                    person_observations.setdefault(track_id, []).append(item)

    stable_class_by_track = {}
    supported_tracks = set()
    uncertain_tracks = set()
    for track_id, votes in votes_by_track.items():
        stable_class_by_track[track_id] = max(votes, key=votes.get)
        related_votes = votes["person"] + votes["motorcycle"]
        if related_votes:
            strongest_related_vote = max(votes["person"], votes["motorcycle"])
            if strongest_related_vote / related_votes < 0.72:
                uncertain_tracks.add(track_id)
        scores = scores_by_track[track_id]
        if len(scores) >= 3 and sum(scores) / len(scores) >= 0.25:
            supported_tracks.add(track_id)

    # Uzakta ilk kez görülen belirsiz yayada güçlü kanıt iste. Daha önce
    # güvenilir görülen bir yaya uzaklaşıp küçüldüğünde aynı izdeki kanıtı
    # unutma; güven ortalaması yalnız küçük kutular üzerinden hesaplanmaz.
    confident_small_person_tracks = {
        track_id
        for track_id, scores in person_scores_by_track.items()
        if len(scores) >= 3 and sum(scores) / len(scores) >= 0.50
    }

    supported_walking_people = set()
    for identity, observations in person_observations.items():
        if len(observations) < 6 or max(item["confidence"] for item in observations) < 0.36:
            continue
        first, last = observations[0]["bbox"], observations[-1]["bbox"]
        height = max(1, first[3] - first[1], last[3] - last[1])
        displacement = hypot((first[0] + first[2] - last[0] - last[2]) / 2,
                             (first[1] + first[3] - last[1] - last[3]) / 2)
        average_confidence = sum(item["confidence"] for item in observations) / len(observations)
        if displacement >= 0.22 * height or average_confidence >= 0.44:
            supported_walking_people.add(identity)

    filtered_frames = []
    for frame_items in detections_by_frame:
        kept = []
        for item in frame_items:
            track_id = item["track_id"]
            if track_id in uncertain_tracks:
                continue
            if track_id in stable_class_by_track:
                item["class_name"] = stable_class_by_track[track_id]
            x1, y1, x2, y2 = item["bbox"]
            max_side = max(x2 - x1, y2 - y1)
            is_small = max_side < 110
            if item["class_name"] == "person" and is_small:
                if track_id in supported_walking_people:
                    min_confidence = 0.16
                else:
                    min_confidence = 0.30 if track_id in confident_small_person_tracks else 0.65
            elif is_small:
                min_confidence = 0.12 if track_id in supported_tracks else 0.30
            else:
                min_confidence = 0.15
            if item["confidence"] < min_confidence:
                continue
            kept.append(item)
        filtered_frames.append(kept)
    return filtered_frames, votes_by_track


def postprocess_video_detections(detections_by_frame, *, detail=False):
    """Apply the same temporal display filters in the app and evaluations."""
    detections_by_frame = bridge_supported_person_gaps(detections_by_frame)
    detections_by_frame = stabilize_person_tracks(detections_by_frame)
    detections_by_frame = merge_temporal_riders(detections_by_frame)
    detections_by_frame, votes = (filter_uncertain_tracks(detections_by_frame, detail=True) if detail
                                  else filter_uncertain_tracks(detections_by_frame))
    detections_by_frame = merge_short_motorcycle_tracklets(detections_by_frame)
    detections_by_frame = merge_motorcycle_gap_fragments(detections_by_frame)
    detections_by_frame = suppress_nested_short_motorcycle_tracklets(detections_by_frame)
    return detections_by_frame, votes


def draw_detections(frame, items):
    """Küçük, okunaklı sınıf/ID etiketleriyle kutuları elle çizer."""
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    font_scale = max(0.32, min(0.46, height / 1600))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for item in items:
        x1, y1, x2, y2 = [int(round(value)) for value in item["bbox"]]
        x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width - 1))
        y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height - 1))
        color = BOX_COLORS[item["class_name"]]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

        label = SHORT_NAMES[item["class_name"]]
        if item["track_id"] is not None:
            label += f" #{item['track_id']}"
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, 1)
        tag_y = y1 - text_height - baseline - 3
        if tag_y < 0:
            tag_y = min(height - text_height - baseline - 2, y1 + 2)
        tag_x2 = min(width - 1, x1 + text_width + 6)
        cv2.rectangle(
            annotated,
            (x1, tag_y),
            (tag_x2, tag_y + text_height + baseline + 3),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 3, tag_y + text_height + 1),
            font,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


def line_segment_crossing(previous_point, current_point, line_start, line_end):
    """Return crossing direction and x-position for two intersecting segments."""
    px, py = previous_point
    qx, qy = current_point
    ax, ay = line_start
    bx, by = line_end
    sx, sy = bx - ax, by - ay
    rx, ry = qx - px, qy - py
    previous_side = sx * (py - ay) - sy * (px - ax)
    current_side = sx * (qy - ay) - sy * (qx - ax)
    if not (
        (previous_side <= 0 < current_side)
        or (previous_side < 0 <= current_side)
        or (previous_side >= 0 > current_side)
        or (previous_side > 0 >= current_side)
    ):
        return None, None
    denominator = rx * sy - ry * sx
    if abs(denominator) < 1e-9:
        return None, None
    qpx, qpy = ax - px, ay - py
    travel_ratio = (qpx * sy - qpy * sx) / denominator
    line_ratio = (qpx * ry - qpy * rx) / denominator
    if not (-1e-9 <= travel_ratio <= 1 + 1e-9 and -1e-9 <= line_ratio <= 1 + 1e-9):
        return None, None
    if previous_side <= 0 < current_side or previous_side < 0 <= current_side:
        direction = "Eksi taraf → artı taraf"
    else:
        direction = "Artı taraf → eksi taraf"
    crossing_x = px + travel_ratio * rx
    return direction, crossing_x


def draw_count_line_preview(frame, line_start, line_end, lane_split_x):
    """Preview a slanted count line and the left/right stream split."""
    preview = frame.copy()
    height, width = preview.shape[:2]
    x1, y1 = map(int, line_start)
    x2, y2 = map(int, line_end)
    left_color = (255, 255, 0)
    right_color = (255, 0, 255)
    if x1 < lane_split_x < x2:
        ratio = (lane_split_x - x1) / max(1, x2 - x1)
        split_y = round(y1 + ratio * (y2 - y1))
        cv2.line(preview, (x1, y1), (lane_split_x, split_y), left_color, 4, cv2.LINE_AA)
        cv2.line(preview, (lane_split_x, split_y), (x2, y2), right_color, 4, cv2.LINE_AA)
        cv2.circle(preview, (lane_split_x, split_y), max(5, width // 240), (0, 0, 255), -1)
    else:
        cv2.line(preview, (x1, y1), (x2, y2), (0, 220, 255), 4, cv2.LINE_AA)
    cv2.circle(preview, (x1, y1), max(6, width // 200), (0, 0, 255), -1)
    cv2.circle(preview, (x2, y2), max(6, width // 200), (0, 0, 255), -1)
    cv2.putText(preview, "A", (x1 + 6, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(preview, "B", (x2 - 24, max(20, y2 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return preview


def clear_analysis_results(state):
    """Remove derived results when the source disappears or analysis changes."""
    for key in (
        "annotated_frame", "detections", "processed_video", "video_summary", "flow_summary",
        "density_summary", "density_chart", "average_density", "lane_density_summary",
        "lane_density_chart", "density_time_basis", "recording_start_datetime", "hourly_risk_summary",
        "motion_summary", "sudden_stop_events", "wrong_way_events", "wrong_way_diagnostics",
        "risk_summary", "risk_validation", "processed_frames", "processed_device",
        "tracking_predictions", "count_line_configuration",
        "analysis_elapsed_seconds", "end_to_end_fps", "analysis_model_name",
        "processed_high_resolution_pedestrian_pass", "processed_detector_image_size",
        "risk_candidate_review_index", "camera_direction_export",
    ):
        state.pop(key, None)
    for key in list(state):
        if key.startswith(("risk_review_verdict_", "pair_risk_result_")):
            state.pop(key, None)


def read_video_info(uploaded_file):
    """ffprobe ile yuklenen videonun temel bilgilerini okur."""
    with TemporaryDirectory(prefix="trafik_analiz_") as temp_dir:
        video_path = Path(temp_dir) / Path(uploaded_file.name).name
        video_path.write_bytes(uploaded_file.getvalue())
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,duration:format=duration",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )

    metadata = json.loads(result.stdout)
    streams = metadata.get("streams", [])
    if not streams:
        raise ValueError("Videoda okunabilir bir görüntü akışı bulunamadı.")

    stream = streams[0]
    duration = stream.get("duration") or metadata.get("format", {}).get("duration")
    frame_rate = stream.get("avg_frame_rate", "0/0")
    try:
        fps = float(Fraction(frame_rate))
    except (ValueError, ZeroDivisionError):
        fps = 0.0

    return {
        "width": stream.get("width"),
        "height": stream.get("height"),
        "duration": float(duration) if duration not in (None, "N/A") else None,
        "fps": fps,
    }


def make_road_plane_calibration(points, road_width_m, road_length_m):
    """Map four road-plane corners to approximate metric coordinates."""
    source = np.asarray(points, dtype=np.float32).reshape(4, 2)
    contour = source.reshape((-1, 1, 2))
    if not cv2.isContourConvex(contour) or cv2.contourArea(contour) < 100:
        raise ValueError("Dört yol noktası kesişmeyen, yeterince geniş bir dörtgen oluşturmalı.")
    if road_width_m <= 0 or road_length_m <= 0:
        raise ValueError("Yol genişliği ve kalibrasyon uzunluğu sıfırdan büyük olmalı.")
    destination = np.asarray(
        [[0, 0], [road_width_m, 0], [road_width_m, road_length_m], [0, road_length_m]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    if not np.isfinite(matrix).all() or abs(float(np.linalg.det(matrix))) < 1e-12:
        raise ValueError("Bu dört noktayla kamera dönüşümü hesaplanamadı.")
    return {
        "matrix": matrix.tolist(),
        "polygon": source.tolist(),
        "road_width_m": float(road_width_m),
        "road_length_m": float(road_length_m),
    }


def describe_risk_coordinates(calibrations, frame_height=None):
    """Record the coordinates actually used, without claiming field validation."""
    calibrated = bool(calibrations)
    zones = calibrations if isinstance(calibrations, list) else ([calibrations] if calibrated else [])
    return {
        "mode": "road_plane" if calibrated else "image_plane",
        "position": "bbox_bottom_center" if calibrated else "bbox_center",
        "distance_unit": "metre" if calibrated else "pixel",
        "speed_unit": "metre/second" if calibrated else "pixel/second",
        "minimum_relative_speed_squared": 1e-8 if calibrated else risk_pixel_scale(frame_height) ** 2,
        "input_frame_height": frame_height,
        "pixel_threshold_reference_height": 1080,
        "pixel_threshold_scale": risk_pixel_scale(frame_height),
        "zones": zones,
        "field_measurement_verified": False,
        "source_dimensions_measured": bool(zones) and all(row.get("measurement_source") for row in zones),
        "note": (
            "Published measured dimensions for the matched UTFPR video; image corners digitized from the author's diagram. "
            "Small independent speed pilot; not a field survey of user videos or verified cross-lane distances."
            if zones and all(row.get("measurement_source") for row in zones)
            else "Road dimensions are user estimates; independent field measurements required."
            if calibrated else "Image-space distances are not physical road distances."
        ),
    }


def load_measured_road_preset(video_signature):
    """Bind published geometry to the exact tested video, never to another camera."""
    path = Path(__file__).parent / "data/evaluation/public_references/utfpr_calibration.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("source_video_sha256") != video_signature:
        return None
    zones = []
    for row in data["calibrations"]:
        # Rebuild from the documented source points rather than trusting a stale matrix.
        calibration = make_road_plane_calibration(row["polygon"], row["road_width_m"], row["road_length_m"])
        calibration["points"] = row["polygon"]
        calibration["measurement_source"] = {
            "dataset": data["dataset"], "paper": data["paper_url"],
            "dimensions": data["dimensions_source"], "pixel_registration": data["pixel_points_source"],
        }
        zones.append(calibration)
    return zones


def read_video_first_frame(uploaded_file):
    """Read one frame for the optional camera calibration preview."""
    with TemporaryDirectory(prefix="trafik_kalibrasyon_") as temp_dir:
        video_path = Path(temp_dir) / Path(uploaded_file.name).name
        video_path.write_bytes(uploaded_file.getvalue())
        capture = cv2.VideoCapture(str(video_path))
        success, frame = capture.read()
        capture.release()
    if not success:
        raise ValueError("Kalibrasyon önizlemesi için video karesi okunamadı.")
    return frame


def draw_road_plane_preview(frame, calibrations):
    """Draw a coordinate grid and separately colored calibrated road zones."""
    preview = frame.copy()
    height, width = preview.shape[:2]
    for x in range(width // 4, width, width // 4):
        cv2.line(preview, (x, 0), (x, height - 1), (255, 255, 0), 1)
        cv2.putText(preview, f"x={x}", (x + 5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
    for y in range(height // 4, height, height // 4):
        cv2.line(preview, (0, y), (width - 1, y), (255, 255, 0), 1)
        cv2.putText(preview, f"y={y}", (5, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
    zone_colors = ((0, 255, 255), (255, 120, 0), (255, 0, 220), (0, 200, 80))
    corner_names = ("uzak-sol", "uzak-sağ", "yakın-sağ", "yakın-sol")
    for zone_index, calibration in enumerate(calibrations):
        points = calibration["points"]
        color = zone_colors[zone_index % len(zone_colors)]
        polygon = np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(preview, [polygon], True, color, 3)
        for point_index, (x, y) in enumerate(points):
            point = (int(x), int(y))
            label = f"B{zone_index + 1} {corner_names[point_index]}"
            cv2.circle(preview, point, max(7, width // 180), color, -1)
            cv2.putText(preview, label, (point[0] + 7, point[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return preview


def risk_review_file(video_signature):
    """Bir videoya ait elle risk etiketlerinin kalıcı dosya yolunu döndürür."""
    annotation_dir = Path(__file__).parent / "data" / "annotations"
    return annotation_dir / f"risk_review_{video_signature[:16]}.json"


def load_risk_review_labels(video_signature):
    """Video özeti için önceki elle risk etiketlerini yükler."""
    review_path = risk_review_file(video_signature)
    try:
        labels = json.loads(review_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return labels if isinstance(labels, dict) else {}


def display_pair_reference_review(video_signature, video_info):
    """Collect full-interval visual labels without pre-filling model candidates."""
    import pandas as pd

    duration = video_info.get("duration") if video_info else None
    if duration is None or duration <= 0:
        return
    with st.expander("Tüm videodan bağımsız risk olayı etiketle", expanded=False):
        st.caption("Etiket girmek ve içe almak GPU gerektirmez. Video analizi için GPU gerekir.")
        st.write(
            "Önce yukarıdaki kaynak videoyu seçtiğiniz aralık boyunca izleyin. "
            "Olay türünü seçin. Tehlikeli yakınlaşmada iki, ani durma ve ters yönde bir nesneye kendi adınızı verin "
            "(örnek: beyaz-otomobil-A, yaya-B) ve olayın başlangıç/bitişini girin. "
            "Aynı nesneye her satırda aynı adı verin; model takip numaralarını kullanmayın. "
            "Olay yoksa tabloyu boş bırakabilirsiniz."
        )
        try:
            saved = load_reference_review(Path(__file__).parent, video_signature, duration) or {}
        except (OSError, ValueError, json.JSONDecodeError) as error:
            st.error(f"Önceki bağımsız etiket dosyası okunamadı: {error}")
            saved = {}
        imported_file = st.file_uploader(
            "Dışarıda hazırlanmış bağımsız etiketleri yükle (JSON)", type=["json"],
            key=f"reference_import_{video_signature}",
            help="Dosyanın video SHA256 değeri, olay türleri ve zaman aralığı kontrol edilir. Model tahmin dosyası kabul edilmez.",
        )
        if imported_file is not None:
            try:
                imported = validate_reference_review(
                    json.loads(imported_file.getvalue().decode("utf-8-sig")), video_signature, duration)
            except (UnicodeError, OSError, ValueError, TypeError) as error:
                st.error(f"Etiket dosyası içe alınamadı: {error}")
            else:
                status = "Tam inceleme beyanı" if imported["fully_reviewed"] else "Taslak"
                st.caption(
                    f"Dosya: {imported['reviewer']} · {status} · {len(imported['events'])} olay · "
                    f"{imported['reviewed_interval_seconds']} sn · "
                    + ", ".join(EVENT_TYPE_LABELS[kind] for kind in imported["reviewed_event_types"])
                )
                st.caption("Dosyadaki inceleme beyanı insan kontrolünün doğruluğunu kanıtlamaz. Mevcut kayıt değiştirilirse önceki sürümü yedeklenir.")
                if st.button("Mevcut kaydı bu dosyayla değiştir" if saved else "Bu etiketleri içe aktar",
                             key=f"reference_import_save_{video_signature}"):
                    try:
                        save_reference_review(Path(__file__).parent, imported)
                        for key in (f"typed_reference_editor_{video_signature}",
                                    f"reference_independent_{video_signature}", f"reference_complete_{video_signature}"):
                            st.session_state.pop(key, None)
                        st.rerun()
                    except (OSError, ValueError, TypeError) as error:
                        st.error(f"Etiket dosyası kaydedilemedi: {error}")
        if saved:
            status = "Tam inceleme beyanı var" if saved.get("fully_reviewed") else "Taslak"
            st.caption(f"Kaydedilmiş durum: {status} · {len(saved.get('events', []))} olay")
            st.download_button(
                "Bağımsız risk etiketlerini indir (JSON)",
                json.dumps(saved, ensure_ascii=False, indent=2),
                file_name="risk_referans_etiketleri.json", mime="application/json",
                key=f"pair_reference_download_{video_signature}",
            )
        columns = ["Olay türü", "Birinci nesne", "İkinci nesne", "Başlangıç (sn)", "Bitiş (sn)"]
        table = pd.DataFrame([
            {"Olay türü": EVENT_TYPE_LABELS[row.get("event_type", "approach")],
             "Birinci nesne": row["track_ids"][0],
             "İkinci nesne": row["track_ids"][1] if len(row["track_ids"]) == 2 else "",
             "Başlangıç (sn)": row["start_seconds"], "Bitiş (sn)": row["end_seconds"]}
            for row in saved.get("events", [])
        ], columns=columns)
        with st.form(f"pair_reference_form_{video_signature}"):
            reviewer = st.text_input("Bağımsız etiketleyen", value=saved.get("reviewer", ""), max_chars=100)
            reviewed_labels = st.multiselect(
                "İncelediğim olay türleri", list(EVENT_TYPE_LABELS.values()),
                default=[EVENT_TYPE_LABELS[kind] for kind in saved.get(
                    "reviewed_event_types", ["approach"] if saved else list(EVENT_TYPE_LABELS))],
                help="Seçmediğiniz türler ölçüme alınmaz. Eski etiketler yalnız yakınlaşmayı kapsar.",
            )
            interval = saved.get("reviewed_interval_seconds", [0.0, float(duration)])
            left, right = st.columns(2)
            with left:
                start = st.number_input("İnceleme başlangıcı (sn)", 0.0, float(duration), float(interval[0]), step=0.1)
            with right:
                end = st.number_input("İnceleme bitişi (sn)", 0.0, float(duration), float(interval[1]), step=0.1)
            edited = st.data_editor(
                table, num_rows="dynamic", hide_index=True, width="stretch",
                column_config={
                    "Olay türü": st.column_config.SelectboxColumn(options=list(EVENT_TYPE_LABELS.values()), required=True),
                    "Birinci nesne": st.column_config.TextColumn(required=True),
                    "İkinci nesne": st.column_config.TextColumn(help="Ani durma ve ters yönde boş bırakın."),
                    "Başlangıç (sn)": st.column_config.NumberColumn(min_value=0.0, max_value=float(duration), required=True),
                    "Bitiş (sn)": st.column_config.NumberColumn(min_value=0.0, max_value=float(duration), required=True),
                }, key=f"typed_reference_editor_{video_signature}",
            )
            independent = st.checkbox("Bu etiketleri modelin risk önerilerini kullanmadan kaynak videodan oluşturdum.",
                                      key=f"reference_independent_{video_signature}")
            complete = st.checkbox("Seçtiğim aralığın tamamını izledim ve seçtiğim türlerdeki tüm riskli olayları ekledim.",
                                   key=f"reference_complete_{video_signature}")
            submitted = st.form_submit_button("Bağımsız etiketleri kaydet")
        st.caption(
            "Tamamlandı işaretleri etiketleyenin beyanıdır; doğruluğu ayrıca denetlenmelidir. "
            "Kaydetmeden önce olayları gözden geçirin. Modelin kaçırdığı olayları da ekleyin. "
            "Bu kayıtlar video kimliğiyle saklanır ve model değişince korunur."
        )
        if submitted:
            try:
                review = build_reference_review(
                    video_signature, reviewer, [start, end], edited.to_dict("records"), complete, independent,
                    reviewed_event_types=[kind for kind, label in EVENT_TYPE_LABELS.items() if label in reviewed_labels],
                )
                save_reference_review(Path(__file__).parent, review)
                st.success("Bağımsız risk etiketleri kaydedildi.")
                st.rerun()
            except (OSError, KeyError, TypeError, ValueError) as error:
                st.error(f"Etiketler kaydedilemedi: {error}")


def display_pair_risk_evaluation(video_signature, tracking_predictions, *, show_tools=True):
    """Measure every labeled episode after explicit model-to-reference ID mapping."""
    if not show_tools and not any(key.startswith("pair_risk_result_") for key in st.session_state):
        return None
    panel = st.expander("Bağımsız etiketlerle risk precision / recall / F1") if show_tools else nullcontext()
    with panel:
        try:
            review = load_reference_review(Path(__file__).parent, video_signature)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            if show_tools:
                st.error(f"Referans etiketleri okunamadı: {error}")
            return None
        if not review or not review.get("fully_reviewed") or not review.get("independent_review_declared"):
            if show_tools:
                st.info("Önce doğrulama araçlarındaki bağımsız etiketleme bölümünde incelemeyi tamamlayın. Taslak etiketlerden risk doğruluğu hesaplanmaz.")
            return None
        reviewed_types = review.get("reviewed_event_types", ["approach"])
        if "event_candidates" not in tracking_predictions and any(kind != "approach" for kind in reviewed_types):
            if show_tools:
                st.info("Bu eski analiz yalnız yakınlaşma bölümlerini kaydetmiş. Ani durma/ters yön ölçümü için videoyu yeniden analiz edin.")
            return None
        events = tracking_predictions.get("event_candidates", tracking_predictions.get("risk_events", []))
        digest = hashlib.sha256(json.dumps(
            {"review": review, "events": events, "analysis": st.session_state.get("analysis_signature")}, sort_keys=True, ensure_ascii=False
        ).encode()).hexdigest()
        result_key = f"pair_risk_result_{digest}"
        if not show_tools:
            return st.session_state.get(result_key, {}).get("metrics")

        import pandas as pd
        reference_ids = sorted({identity for event in review["events"] for identity in event["track_ids"]})
        model_ids = sorted({identity for event in events if event.get("event_type", "approach") in reviewed_types
                            for identity in event["track_ids"]})
        st.write(
            "Kutulu videodan takip kimliklerini kontrol edip aynı fiziksel nesnenin referans adını seçin. "
            "Birden fazla takip kimliği aynı referans nesnesine bağlanabilir. "
            "Referansta karşılığı olmayan kimlikleri boş bırakın; bu alarmlar ölçümde korunur. "
            "Bir model kimliği zaman içinde farklı nesnelere geçmişse bu tabloda tek adla eşlemeyin; "
            "zaman aralıklarıyla kimlik eşlemesi gerekir."
        )
        st.caption(f"Referans inceleme: {review['reviewed_interval_seconds']} saniye · etiketleyen: {review['reviewer']}")
        st.caption("İncelenen türler: " + ", ".join(EVENT_TYPE_LABELS[kind] for kind in reviewed_types))
        with st.form(f"pair_risk_mapping_{digest}"):
            table = pd.DataFrame({"Takip ID": model_ids, "Referans nesne": [None] * len(model_ids)})
            edited = st.data_editor(
                table, hide_index=True, width="stretch", disabled=["Takip ID"],
                column_config={"Referans nesne": st.column_config.SelectboxColumn(options=reference_ids)},
                key=f"pair_mapping_editor_{digest}",
            )
            threshold = st.slider("Bağımsız ölçüm için yakınlaşma puanı eşiği", 30, 100, 60, 5,
                                  help="Yalnız yakınlaşmaya uygulanır; ani durma/ters yön adayları kendi kural kararlarıyla değerlendirilir.")
            temporal_iou = st.number_input("Olay zaman aralığı eşleşmesi (IoU)", 0.01, 1.0, 0.1, step=0.05)
            confirmed = st.checkbox("Kimlik eşlemelerini kutulu videodan kontrol ettim; zaman içinde farklı nesnelere geçen bir kimlik yok.")
            submitted = st.form_submit_button("Bağımsız risk ölçümünü hesapla")
        if submitted:
            try:
                if not confirmed:
                    raise ValueError("Kimlik eşlemelerini videodan kontrol ettiğinizi belirtin.")
                mapping = {
                    str(row["Takip ID"]): row["Referans nesne"]
                    for row in edited.to_dict("records")
                    if isinstance(row["Referans nesne"], str) and row["Referans nesne"].strip()
                }
                mapped = map_pair_predictions(review, events, mapping)
                metrics = evaluate_pair_events(review, mapped["events"], temporal_iou, threshold)
                metrics.update({"video_sha256": video_signature, "reviewer": review["reviewer"],
                                "reviewed_interval_seconds": review["reviewed_interval_seconds"],
                                "evidence_sha256": digest,
                                "annotation_source": review.get("annotation_source"),
                                "unmapped_model_ids": mapped["unmapped_model_ids"],
                                "identity_mapping": mapped["identity_mapping"],
                                "model": st.session_state.get("analysis_model_name"),
                                "risk_event_definition": tracking_predictions.get("risk_event_definition"),
                                "event_candidate_definition": tracking_predictions.get("event_candidate_definition")})
                st.session_state[result_key] = {"metrics": metrics, "mapped_predictions": mapped}
            except (KeyError, TypeError, ValueError) as error:
                st.session_state.pop(result_key, None)
                st.error(f"Ölçüm hesaplanamadı: {error}")
        saved_result = st.session_state.get(result_key)
        if not saved_result:
            return None
        metrics = saved_result["metrics"]
        rows = [{
            "Tür": "Genel",
            "TP": metrics["TP"], "FP": metrics["FP"], "FN": metrics["FN"],
            **{name: f"{metrics[key]:.1%}" if metrics[key] is not None else "—"
               for name, key in [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")]},
        }]
        for kind, values in metrics.get("per_event_type", {}).items():
            rows.append({"Tür": EVENT_TYPE_LABELS[kind], "TP": values["TP"], "FP": values["FP"], "FN": values["FN"],
                         **{label: f"{values[key]:.1%}" if values[key] is not None else "—"
                            for label, key in [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")]}})
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            f"Hesaplanan puan eşiği {metrics['score_threshold']}, zaman IoU eşiği {metrics['temporal_iou']}. "
            "Sonuç yalnız belirtilen video/aralık ve insan etiketleri içindir. "
            "Eşik aramak için bu değerlendirme örneğini kullanmak bağımsız test niteliğini bozar. "
            "Etiketlerin ve kimlik eşlemelerinin ayrıca denetlenmesi gerekir."
        )
        return metrics


def evaluate_risk_review_metrics(risk_rows, review_labels, score_threshold):
    """Elle incelenmiş adaylarda seçilen puan eşiğinin sınıflandırmasını özetler."""
    true_positive = false_positive = false_negative = true_negative = 0
    positive_labels = negative_labels = 0
    for row in risk_rows:
        row_key = f"{row['Video zamanı']}|{row['Nesneler']}"
        verdict = review_labels.get(row_key)
        if verdict not in {"Tehlikeli yakınlaşma", "Tehlikeli değil"}:
            continue

        actual_positive = verdict == "Tehlikeli yakınlaşma"
        predicted_positive = row["Yaklaşık risk puanı"] >= score_threshold
        positive_labels += int(actual_positive)
        negative_labels += int(not actual_positive)
        if actual_positive and predicted_positive:
            true_positive += 1
        elif actual_positive:
            false_negative += 1
        elif predicted_positive:
            false_positive += 1
        else:
            true_negative += 1

    has_both_label_classes = positive_labels > 0 and negative_labels > 0
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = (
        true_positive / precision_denominator
        if has_both_label_classes and precision_denominator
        else None
    )
    recall = (
        true_positive / recall_denominator
        if has_both_label_classes and recall_denominator
        else None
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "durum": "hesaplandı" if has_both_label_classes else "yeterli pozitif ve negatif etiket yok",
        "kapsam": "Yalnızca listelenen en fazla 20 risk adayından elle net etiketlenenler; tüm video ve aday dışı zamanlar dahil değildir.",
        "risk_puani_esigi": score_threshold,
        "net_etiketli_aday": positive_labels + negative_labels,
        "pozitif_etiket": positive_labels,
        "negatif_etiket": negative_labels,
        "belirsiz_ve_incelenmemis_haric": True,
        "dogru_pozitif": true_positive,
        "yanlis_pozitif": false_positive,
        "yanlis_negatif": false_negative,
        "dogru_negatif": true_negative,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }


def load_preliminary_detection_metrics():
    """Load the explicitly limited, class-scoped detector evaluation if available."""
    metrics_path = (
        Path(__file__).parent
        / "data"
        / "evaluation"
        / "traffic_video4_sample"
        / "preliminary_metrics.json"
    )
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def load_mio_tcd_model_comparison():
    """Load the full MIO-TCD traffic-camera holdout report, if it exists."""
    report_path = (
        Path(__file__).parent
        / "data"
        / "evaluation"
        / "mio_tcd_subset"
        / "model_comparison.json"
    )
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return report if report.get("official_test_split_used") is False else None
    except (OSError, json.JSONDecodeError):
        return None


def display_mio_tcd_model_comparison():
    """Show traffic-camera detection metrics separately from general COCO results."""
    report = load_mio_tcd_model_comparison()
    if not report or len(report.get("results", [])) != 2:
        return
    results = report["results"]
    names = ["car", "bus", "person", "motorcycle", "truck"]
    with st.expander("MIO-TCD trafik kamerası karşılaştırması", expanded=False):
        st.caption(
            f"Aynı {report['holdout_images']:,} resmî etiketli trafik kamerası görüntüsü; "
            f"sabit train holdout'u, IoU=0,50, 101 noktalı AP. Resmî test bölümü kullanılmadı."
        )
        st.dataframe(
            [
                {
                    "Model": result["model"],
                    "mAP@50": round(result["map50"], 3),
                    "GPU kare/sn": round(result["inference_images_per_second"], 1),
                    "GPU süresi (sn)": result["inference_seconds"],
                }
                for result in results
            ],
            hide_index=True,
            width="stretch",
        )
        yolo, rtdetr = results
        st.dataframe(
            [
                {
                    "Sınıf": name,
                    "Yer-gerçeği kutusu": yolo["per_class"][name]["ground_truth"],
                    "YOLO26s AP@50": round(yolo["per_class"][name]["ap50"], 3),
                    "RT-DETR-L AP@50": round(rtdetr["per_class"][name]["ap50"], 3),
                    "YOLO F1 @0,25": round(yolo["per_class"][name]["f1_at_025"], 3),
                    "RT-DETR F1 @0,25": round(rtdetr["per_class"][name]["f1_at_025"], 3),
                }
                for name in names
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Kamyon alt türleri tek sınıfta birleştirildi; MIO-TCD'nin belirsiz küçük motorlu araç kutuları "
            "otomobil/otobüs/kamyon örtüşmelerinde resmi küçük-nesne kuralına göre yok sayıldı. "
            "Holdout görüntü bazında ayrıdır; kamera grubu bilgisi bulunmadığından kamera-bağımsız test değildir. "
            "Bu sonuç algılama içindir; takip IDF1/HOTA veya risk olayı doğruluğu değildir."
        )


def display_camera_direction_import(video, video_signature):
    """Load an explicitly selected reference and reject another camera/view."""
    profile, valid = None, True
    with st.expander("Kamera yön referansı kullan (isteğe bağlı)", expanded=False):
        st.caption("Normal trafik videosunu analiz edip sonuç bölümünden yön referansını indirin. Aynı sabit kameranın başka videosunda bu JSON'u yükleyin. Referans yoksa ters yön değerlendirmesi yapılmaz.")
        upload = st.file_uploader("Kamera yön referansı (JSON)", type=["json"], key="camera_direction_import")
        if upload is not None:
            try:
                profile = parse_direction_reference(upload.getvalue())
                match = match_reference_scene(profile, read_video_first_frame(video), video_signature)
                if not match["matched"]:
                    raise ValueError(match["reason"])
                st.success(f"Kamera referansı hazır: {profile['camera_name']}")
                st.caption("Görünüm eşleştirmesi geçti. Referans gözlenen normal akıştır; yasal yol yönünün bağımsız doğrulaması değildir.")
            except (ValueError, TypeError, cv2.error) as error:
                profile, valid = None, False
                st.error(f"Yön referansı uygulanmadı: {error} Dosyayı kaldırın veya bu kameraya ait geçerli referansı yükleyin.")
    return profile, valid


def display_camera_direction_export(video, video_signature, predictions):
    with st.expander("Bu kameranın normal yön referansını oluştur", expanded=False):
        st.caption("Bu işlem mevcut takip sonucunu kullanır; modeli tekrar çalıştırmaz. Daha uzun, olağan trafik içeren bir kayıt daha fazla bölgeyi destekler.")
        name = st.text_input("Referans kamera adı", value=Path(video.name).stem[:80], max_chars=80,
                             key=f"direction_name_{video_signature[:12]}")
        normal = st.checkbox("Bu kaydı normal trafik yönü için referans olarak seçiyorum", value=False,
                             key=f"direction_normal_{video_signature[:12]}")
        if st.button("Kamera yön referansını oluştur", disabled=not normal or not name.strip()):
            try:
                frames = [[{"track_id":x["track_id"],"class_name":x["class_name"],
                            "bbox":x["bbox_xyxy"],"interpolated":x.get("interpolated",False)}
                           for x in row["objects"]] for row in predictions["frames"]]
                profile = build_direction_reference(frames, predictions["fps"], predictions["frame_width"],
                    predictions["frame_height"], video_signature, name.strip(), frame=read_video_first_frame(video),
                    model_name=st.session_state.get("analysis_model_name"))
                profile["source_identity_namespace"] = predictions.get("identity_namespace")
                encoded = json.dumps(profile, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                parse_direction_reference(encoded)
                st.session_state["camera_direction_export"] = encoded
            except (ValueError, TypeError, cv2.error) as error:
                st.session_state.pop("camera_direction_export", None)
                st.warning(f"Referans oluşturulamadı: {error}")
        if st.session_state.get("camera_direction_export"):
            st.download_button("Kamera yön referansını indir (JSON)", st.session_state["camera_direction_export"],
                               file_name=f"kamera_yonu_{video_signature[:12]}.json", mime="application/json")


def build_analysis_report(video_name, video_signature, video_info, results, review_labels):
    """Arayüzdeki analiz tablolarını indirilebilir JSON raporunda birleştirir."""
    return {
        "rapor_suru": 1,
        "video": {
            "dosya_adi": video_name,
            "sha256": video_signature,
            "genislik": video_info.get("width") if video_info else None,
            "yukseklik": video_info.get("height") if video_info else None,
            "sure_saniye": video_info.get("duration") if video_info else None,
            "fps": video_info.get("fps") if video_info else None,
        },
        "analiz": {
            "model": results.get("model_name", "YOLO26s"),
            "takipci": "ByteTrack",
            "yuksek_cozunurluk_yaya_ek_gecisi": results.get(
                "high_resolution_pedestrian_pass", False
            ),
            "tespit_giris_boyutu_px": results.get("detector_image_size", DETECTOR_IMAGE_SIZE),
            "bolgesel_yaya_taramasi": results.get("road_detail_pass", False),
            "islenen_kare": results["processed_frames"],
            "islem_donanimi": results["processed_device"],
            "analiz_suresi_saniye": results.get("analysis_elapsed_seconds"),
            "uc_tan_uca_fps": results.get("end_to_end_fps"),
            "dusuk_kare_hizi_risk_uyarisi": (
                "Video 4 kare/sn altında; kısa tehlikeli yakınlaşmalar kaçabilir."
                if video_info and 0 < (video_info.get("fps") or 0) < 4 else None
            ),
            "nesne_ozeti": results["video_summary"],
            "gecis_sayimi": results["flow_summary"],
            "sayim_cizgisi": results.get("count_line_configuration"),
            "risk_koordinat_ve_kalibrasyon": results.get("risk_coordinate_configuration"),
            "ters_yon_referansi": results.get("direction_reference_configuration"),
            "zaman_araligina_gore_yogunluk": results["density_summary"],
            "yogunluk_zaman_tabanı": results.get("density_time_basis", "video süresi"),
            "saatlik_risk_aday_ozeti": results.get("hourly_risk_summary", []),
            "risk_zaman_tabanı": results.get("recording_start_datetime") or "video başlangıcı",
            "tum_yakinlasma_olay_adaylari": results.get("risk_events", []),
            "tum_risk_olay_adaylari": results.get("event_candidates"),
            "ortalama_yogunluk_arac_kare": results["average_density"],
            "sol_sag_yogunluk": results["lane_density_summary"],
            "hareket_ozeti": results["motion_summary"],
            "ani_durma_adaylari": results.get("sudden_stop_events", []),
            "ters_yon_adaylari": results.get("wrong_way_events", []),
            "ters_yon_bolge_ozeti": results.get("wrong_way_diagnostics", []),
            "ters_yon_kapsam_ozeti": summarize_wrong_way_coverage(
                results.get("wrong_way_diagnostics", []),
                (results.get("direction_reference_configuration") or {}).get(
                    "mode", "dominant_image_halves"
                ),
            ),
            "risk_adaylari": [
                {
                    **row,
                    "elle_degerlendirme": review_labels.get(
                        f"{row['Video zamanı']}|{row['Nesneler']}", "İncelenmedi"
                    ),
                }
                for row in results["risk_summary"]
            ],
            "etiketli_model_pilotu": load_preliminary_detection_metrics(),
        },
        "basari_olcutleri": {
            "mAP50": "MIO-TCD resmî train havuzundan sabit, görüntü-bazlı 22.000 görüntü holdout'unda IoU=0.50 ile ölçüldü: YOLO26s=0.3327, RT-DETR-L=0.4934; beş proje sınıfı raporlandı. Kamera grubu anotasyonu bulunmadığından bu kamera-bağımsız genelleme ölçümü değildir. COCO sonucu ve küçük sınıf-özel video pilotları ayrıntı olarak ayrıca listelenir.",
            "IDF1_HOTA": "Bu analiz videosu için tam kapsamlı IDF1/HOTA ölçülmedi. Bağımsız ölçümler: UA-DETRAC testinde iki trafik sahnesi/1.490 kare/44 araç izi için birleşik IDF1=0.8016, HOTA=0.6913 (otomobil/van+otobüs); MOT17'de MOT17-02 ve MOT17-04 yaya sekanslarının tüm 1.650 karesinde 640 px IDF1/HOTA sırasıyla 0.3381/0.2922 ve 0.4075/0.3652; 1280 px'te 0.3934/0.3278 ve 0.5556/0.4789. Bu sonuçlar kullanıcı videosunun ölçümü değildir. İki kısa kullanıcı-video motosiklet pilotu da sınırlıdır.",
            "bagimsiz_cift_zaman_risk_precision_recall_f1": (
                results.get("pair_risk_metrics")
                if (results.get("pair_risk_metrics") or {}).get("reviewed_event_types", ["approach"]) == ["approach"]
                else None
            ),
            "bagimsiz_olay_turu_risk_precision_recall_f1": results.get("pair_risk_metrics"),
            "risk_precision_recall_f1": results.get(
                "risk_validation",
                {"durum": "hesaplanmadı: risk adayları henüz incelenmedi"},
            ),
            "FPS": (
                f"Uygulama analiz hattı: {results['end_to_end_fps']:.2f} kare/sn "
                f"({results['processed_frames']} kare / {results['analysis_elapsed_seconds']:.2f} sn). "
                "Ölçüm, yüklenen video geçici dosyaya yazıldıktan sonra tespit, takip, rapor hesapları ve MP4 kodlamasını kapsar; dosya yükleme ve tarayıcı aktarımı dahil değildir."
                if results.get("end_to_end_fps") is not None
                else "Henüz ölçülmedi."
            ),
            "model_karsilastirmasi": "COCO val2017'nin aynı 142 görüntüsünde, 640px/batch=4 ile YOLO26s mAP50=0.721, mAP50-95=0.540, çıkarım=84.15 kare/sn; RT-DETR-L mAP50=0.748, mAP50-95=0.563, çıkarım=17.32 kare/sn verdi. Bu çıkarım hızıdır, tam video analiz FPS'i değildir ve COCO sonucu trafik kamerasına genellenemez. Video sınıf-özel ön pilotları analiz.etiketli_model_pilotu alanındadır. Bu raporun video sonuçları seçilen analiz.model ile üretilmiştir.",
        },
        "sinirlamalar": [
            "Takip kimliği ve sınıf sayıları model tahminidir; doğruluk ölçütü değildir.",
            "Yakınlaşma puanı kalibre edilmiş kaza olasılığı değildir.",
            "Yoğunluk ve şerit sınıflandırması görüntü koordinatına dayanır.",
            "Etiketli model pilotu 5 küçük kesit/10 nesneden oluşur ve sınıf bazlı farklı kesit kapsamları kullanır.",
            "COCO val2017 mAP altkümesi genel sahne değerlendirmesidir; trafik kamerası alanına özgü başarı metriği değildir.",
            "11 ortak kare için üretilen YOLO kutuları yalnızca etiket önerisidir; elle doğrulanmadıkları için yer-gerçeği metriği değildir.",
            "Bu rapor otomatik oluşturulmuştur; ölçülmeyen başarı metrikleri belirtilmiştir.",
        ],
    }


def save_risk_review_labels(video_signature, labels):
    """Elle risk etiketlerini video parmak izine göre diske yazar."""
    review_path = risk_review_file(video_signature)
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(
        json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8"
    )


@st.cache_data(show_spinner=False, max_entries=10)
def make_risk_review_clip(video_bytes, start_time, duration_seconds=4.0):
    """Seçilen risk zamanı çevresinden kısa ve bağımsız bir MP4 klip üretir."""
    with TemporaryDirectory(prefix="trafik_risk_klip_") as temp_dir:
        input_path = Path(temp_dir) / "processed.mp4"
        output_path = Path(temp_dir) / "risk_review.mp4"
        input_path.write_bytes(video_bytes)
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start_time:.3f}",
                "-i",
                str(input_path),
                "-t",
                f"{duration_seconds:.1f}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "28",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        return output_path.read_bytes()


def load_detector(weights="yolo26s.pt"):
    """Analiz işi için bağımsız tespit ve takip modeli yükler."""
    from ultralytics import RTDETR, YOLO

    if weights.startswith("rtdetr"):
        return RTDETR(weights)
    return YOLO(weights)


def require_gpu_device():
    """GPU bulunmuyorsa CPU'ya düşmek yerine analiz başlatmayı durdurur."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA destekli NVIDIA GPU erişilemiyor. Uygulamayı proje .venv ortamında "
            "çalıştırın ve `torch.cuda.is_available()` sonucunun True olduğunu doğrulayın."
        )
    try:
        torch.empty(1, device="cuda:0")
    except RuntimeError as error:
        raise RuntimeError(f"CUDA aygıtı başlatılamadı: {error}") from error
    return 0


def detect_first_frame(uploaded_file, model):
    """Yuklenen videonun ilk karesinde hedef trafik siniflarini bulur."""
    target_labels = {"person", "car", "motorcycle", "bus", "truck"}
    with TemporaryDirectory(prefix="trafik_tespit_") as temp_dir:
        video_path = Path(temp_dir) / Path(uploaded_file.name).name
        video_path.write_bytes(uploaded_file.getvalue())

        capture = cv2.VideoCapture(str(video_path))
        success, frame = capture.read()
        capture.release()

    if not success:
        raise ValueError("Videonun ilk karesi okunamadı.")

    class_ids = [
        class_id
        for class_id, label in model.names.items()
        if label in target_labels
    ]
    device = require_gpu_device()
    result = model.predict(
        source=frame,
        classes=class_ids,
        device=device,
        imgsz=DETECTOR_IMAGE_SIZE,
        conf=0.05,
        iou=0.5,
        agnostic_nms=True,
        verbose=False,
    )[0]
    display_items = prepare_display_detections(result, model)
    annotated_frame = draw_detections(result.orig_img, display_items)
    detections = [
        {
            "Sınıf": DISPLAY_NAMES[item["class_name"]],
            "Güven": f"{item['confidence']:.0%}",
        }
        for item in display_items
    ]
    return annotated_frame, detections


def detect_full_video(
    uploaded_file,
    model,
    progress_bar,
    line_y_ratio=0.65,
    lane_split_ratio=0.45,
    density_interval_seconds=10,
    road_plane_calibration=None,
    count_line_points=None,
    recording_start_datetime=None,
    high_resolution_pedestrian_pass=False,
    direction_reference=None,
    identity_namespace=None,
    detector_image_size=DETECTOR_IMAGE_SIZE,
    job=None,
    road_detail_pass=False,
):
    """ByteTrack ile videoyu takip eder ve kimlik etiketli MP4 üretir."""
    analysis_started = time.perf_counter()
    target_labels = {"person", "car", "motorcycle", "bus", "truck"}
    class_ids = [
        class_id
        for class_id, label in model.names.items()
        if label in target_labels
    ]
    device = require_gpu_device()

    with TemporaryDirectory(prefix="trafik_video_analiz_") as temp_dir:
        temp_path = Path(temp_dir)
        video_path = temp_path / Path(uploaded_file.name).name
        output_path = temp_path / "trafik_tespit_sonucu.mp4"
        log_path = temp_path / "ffmpeg.log"
        video_path.write_bytes(uploaded_file.getvalue())

        capture = cv2.VideoCapture(str(video_path))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        scene_ok, scene_frame = capture.read() if direction_reference else (False, None)
        capture.release()
        if width <= 0 or height <= 0:
            raise ValueError("Video kare boyutları okunamadı.")
        if fps <= 0:
            fps = 25.0
        direction_configuration = {"mode": "unconfigured", "legal_road_direction_verified": False}
        current_video_sha256 = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
        if direction_reference:
            if not scene_ok:
                raise ValueError("Yön referansı için ilk video karesi okunamadı.")
            scene_match = match_reference_scene(direction_reference, scene_frame, current_video_sha256)
            if not scene_match["matched"]:
                raise ValueError(f"Kamera yön referansı farklı görüntüye ait: {scene_match['reason']}")
            direction_configuration = {"mode":"camera_reference", "camera_name":direction_reference["camera_name"],
                "reference_source_video_sha256":direction_reference["source_video_sha256"],
                "reference_sha256":hashlib.sha256(json.dumps(direction_reference,sort_keys=True).encode()).hexdigest(),
                "source_frames":direction_reference["source_frames"], "scene_match":scene_match,
                "legal_road_direction_verified":False}

        ffmpeg_command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s:v",
            f"{width}x{height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

        track_class_votes = {}
        display_track_ids = {}
        next_display_track_id = 1
        detections_by_frame = []
        processed_frames = 0
        update_every = max(1, total_frames // 100) if total_frames else 10

        results = model.track(
            source=str(video_path),
            stream=True,
            classes=class_ids,
            device=device,
            imgsz=detector_image_size,
            conf=0.01,
            iou=0.5,
            agnostic_nms=True,
            tracker=str(TRACKER_CONFIG),
            # Tek dosya akışında tracker kareler arasında korunur ve
            # ayrı analiz başlatıldığında yeni tracker oluşturulur.
            persist=False,
            verbose=False,
        )
        for result in job.frames(results) if job else results:
            display_items = prepare_display_detections(result, model)
            detections_by_frame.append(display_items)
            processed_frames += 1
            if processed_frames % update_every == 0:
                if total_frames:
                    progress = 0.85 * min(processed_frames / total_frames, 1.0)
                    message = f"Tespit ve takip: {processed_frames}/{total_frames} kare"
                else:
                    progress = 0.5
                    message = f"İşlenen kare: {processed_frames}"
                progress_bar.progress(progress, text=message)

        if not processed_frames:
            raise ValueError("Videodan işlenecek kare alınamadı.")
        if high_resolution_pedestrian_pass:
            person_class_ids = [
                class_id
                for class_id, label in model.names.items()
                if label == "person"
            ]
            if not person_class_ids:
                raise ValueError("Seçili modelde yaya sınıfı bulunamadı.")
            progress_bar.progress(0.85, text="Yüksek çözünürlüklü yaya geçişi hazırlanıyor...")
            high_resolution_person_frames = []
            high_resolution_results = model.track(
                source=str(video_path),
                stream=True,
                classes=person_class_ids,
                device=device,
                imgsz=1280,
                conf=0.01,
                iou=0.5,
                agnostic_nms=True,
                tracker=str(TRACKER_CONFIG),
                persist=False,
                verbose=False,
            )
            for frame_index, result in enumerate(job.frames(high_resolution_results) if job else high_resolution_results):
                high_resolution_person_frames.append(
                    [
                        item
                        for item in prepare_display_detections(result, model)
                        if item["class_name"] == "person"
                    ]
                )
                if (frame_index + 1) % update_every == 0:
                    progress = 0.85 + 0.10 * min(
                        (frame_index + 1) / max(1, total_frames), 1.0
                    )
                    progress_bar.progress(
                        progress,
                        text=f"Yüksek çözünürlüklü yaya geçişi: {frame_index + 1}/{total_frames} kare",
                    )
            if len(high_resolution_person_frames) != len(detections_by_frame):
                raise ValueError(
                    "Yüksek çözünürlüklü yaya geçişinde kare sayısı ilk analizle eşleşmedi."
                )
            for frame_index, person_items in enumerate(high_resolution_person_frames):
                vehicle_items = [
                    item
                    for item in detections_by_frame[frame_index]
                    if item["class_name"] != "person"
                ]
                for item in person_items:
                    if item["track_id"] is not None:
                        item["track_id"] = f"hires_person_{item['track_id']}"
                detections_by_frame[frame_index] = vehicle_items + person_items
            progress_bar.progress(0.95, text="Yaya izleri ana tespitlerle birleştiriliyor...")

        if road_detail_pass:
            refine_pedestrians(video_path, detections_by_frame, model, device,
                               LIVE_MOTORCYCLE_TRACKER, progress_bar, box_iou)

        # Çok düşük güvenli kişi kutuları yalnızca iki kararlı yaya izini
        # birbirine bağlıyorsa geçici destek olarak kullanılır.
        detections_by_frame, raw_track_class_votes = postprocess_video_detections(
            detections_by_frame, detail=road_detail_pass
        )
        line_y = int(height * line_y_ratio)
        if count_line_points is None:
            count_line_points = ((0, line_y), (width - 1, line_y))
        else:
            count_line_points = (
                tuple(map(float, count_line_points[0])),
                tuple(map(float, count_line_points[1])),
            )
        lane_split_x = int(width * lane_split_ratio)
        track_detection_counts = Counter()
        track_confidence_totals = Counter()
        untracked_counts = Counter()
        untracked_confidence_totals = Counter()
        previous_centers = {}
        counted_tracks = {}
        passage_starts = {}
        for frame_index, frame_items in enumerate(detections_by_frame):
            for item in frame_items:
                raw_track_id = item["track_id"]
                if raw_track_id is not None:
                    if raw_track_id not in display_track_ids:
                        display_track_ids[raw_track_id] = next_display_track_id
                        next_display_track_id += 1
                    display_track_id = display_track_ids[raw_track_id]
                    track_class_votes.setdefault(
                        display_track_id,
                        raw_track_class_votes.get(raw_track_id, Counter()),
                    )
                    item["track_id"] = display_track_ids[raw_track_id]
            stabilize_track_classes(frame_items, track_class_votes)
            for item in frame_items:
                label = DISPLAY_NAMES[item["class_name"]]
                if item["track_id"] is not None:
                    track_id = item["track_id"]
                    track_detection_counts[track_id] += 1
                    track_confidence_totals[track_id] += item["confidence"]
                    center_y = (item["bbox"][1] + item["bbox"][3]) / 2
                    center_x = (item["bbox"][0] + item["bbox"][2]) / 2
                    previous_center = previous_centers.get(track_id)
                    if previous_center is not None and track_id not in counted_tracks:
                        if count_line_points is not None and count_line_points != ((0, line_y), (width - 1, line_y)):
                            direction, crossing_x = line_segment_crossing(
                                previous_center,
                                (center_x, center_y),
                                count_line_points[0],
                                count_line_points[1],
                            )
                        else:
                            previous_y = previous_center[1]
                            if previous_y < line_y <= center_y:
                                direction = "Yukarıdan aşağı"
                            elif previous_y >= line_y > center_y:
                                direction = "Aşağıdan yukarı"
                            else:
                                direction = None
                            crossing_x = (previous_center[0] + center_x) / 2
                        if direction:
                            lane = "Sol şerit" if crossing_x < lane_split_x else "Sağ şerit"
                            counted_tracks[track_id] = (lane, direction, item["class_name"])
                            side = "Sol" if lane == "Sol şerit" else "Sağ"
                            passage_starts.setdefault(frame_index, []).append((side, item["class_name"]))
                    previous_centers[track_id] = (center_x, center_y)
                else:
                    untracked_counts[label] += 1
                    untracked_confidence_totals[label] += item["confidence"]

        motion_summary = summarize_track_motion(detections_by_frame, fps)
        sudden_stop_events = estimate_sudden_stop_events(detections_by_frame, fps, frame_height=height)
        if direction_reference:
            wrong_way_events, wrong_way_diagnostics = estimate_reference_wrong_way_events(
                detections_by_frame, fps, height, direction_reference, current_video_sha256, identity_namespace)
            for row in wrong_way_events:
                row["Sınıf"] = DISPLAY_NAMES.get(row["Sınıf"], row["Sınıf"])
        else:
            wrong_way_events, wrong_way_diagnostics = [], []
        risk_summary, risk_pair_series = estimate_approach_risks(
            detections_by_frame,
            fps,
            score_threshold=30,
            lane_split_x=lane_split_x,
            road_plane_calibration=road_plane_calibration,
            include_diagnostics=True,
            frame_height=height,
        )
        if job:
            job.check()
        risk_events = extract_risk_events(risk_pair_series, fps)
        del risk_pair_series

        candidates = collect_risk_candidates(risk_events, sudden_stop_events, wrong_way_events)
        event_starts, event_ends = {}, {}
        for index, event in enumerate(candidates):
            first_frame = event.get("start_frame", round(event["start_seconds"] * fps))
            last_frame = event.get("end_frame", ceil(event["end_seconds"] * fps) - 1)
            first = max(0, min(processed_frames - 1, first_frame))
            last = max(first, min(processed_frames - 1, last_frame))
            midpoint = (first + last) // 2
            ids = set(event["track_ids"])
            # Fall back within the evidence window if a track is occluded at its midpoint.
            sides = {}
            for frame_index in sorted(range(first, last + 1), key=lambda frame: abs(frame - midpoint)):
                for item in detections_by_frame[frame_index]:
                    identity = str(item["track_id"])
                    if identity in ids and identity not in sides:
                        x1, _, x2, _ = item["bbox"]
                        sides[identity] = "Sol" if (x1 + x2) / 2 < lane_split_x else "Sağ"
                if len(sides) == len(ids):
                    break
            regions = set(sides.values())
            event["region"] = ("İki taraf" if len(regions) == 2 else next(iter(regions))
                               if len(sides) == len(ids) and regions else "Belirsiz")
            style = {"approach": "Yakınlaşma", "sudden_stop": "Ani durma", "wrong_way": "Ters yön"}
            event_starts.setdefault(first, []).append((index, ids, style[event["event_type"]]))
            event_ends.setdefault(last + 1, []).append(index)

        # Tüm video görüldükten sonra sınıf oylaması kesinleşir. İkinci geçiş,
        # aynı ID'nin baştan sona aynı sınıf etiketiyle çizilmesini sağlar.
        with log_path.open("wb") as ffmpeg_log:
            encoder = subprocess.Popen(
                ffmpeg_command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=ffmpeg_log,
            )
            capture = cv2.VideoCapture(str(video_path))
            active_events = {}
            seen_classes = set()
            passage_counts = {side: Counter() for side in SIDES[:2]}
            event_counts = {side: Counter() for side in (*SIDES[:3], "Belirsiz")}
            try:
                for render_index, frame_items in enumerate(detections_by_frame, start=1):
                    if job:
                        job.check()
                    success, frame = capture.read()
                    if not success:
                        raise ValueError("Video yeniden okunurken kare eksik geldi.")
                    for item in frame_items:
                        track_id = item["track_id"]
                        if track_id is not None:
                            votes = track_class_votes[track_id]
                            item["class_name"] = max(votes, key=votes.get)
                    left_lane_color = (255, 255, 0)  # cyan (BGR)
                    right_lane_color = (255, 0, 255)  # magenta (BGR)
                    line_a, line_b = count_line_points
                    if line_a[0] < lane_split_x < line_b[0]:
                        split_ratio = (lane_split_x - line_a[0]) / (line_b[0] - line_a[0])
                        split_y = round(line_a[1] + split_ratio * (line_b[1] - line_a[1]))
                        cv2.line(frame, tuple(map(int, line_a)), (lane_split_x, split_y), left_lane_color, 3, cv2.LINE_AA)
                        cv2.line(frame, (lane_split_x, split_y), tuple(map(int, line_b)), right_lane_color, 3, cv2.LINE_AA)
                    else:
                        cv2.line(frame, tuple(map(int, line_a)), tuple(map(int, line_b)), (0, 220, 255), 3, cv2.LINE_AA)
                    frame_index = render_index - 1
                    seen_classes.update(item["class_name"] for item in frame_items)
                    for side, class_name in passage_starts.get(frame_index, ()):
                        passage_counts[side][class_name] += 1
                    for index in event_ends.get(frame_index, ()):
                        active_events.pop(index)
                    for index, identities, kind in event_starts.get(frame_index, ()):
                        active_events[index] = identities, kind
                        event_counts[candidates[index]["region"]][kind] += 1
                    overlays = {}
                    for identities, kind in active_events.values():
                        for identity in identities:
                            overlays.setdefault(identity, set()).add(kind)
                    image = draw_detections(frame, frame_items)
                    draw_risk_boxes(image, frame_items, overlays)
                    draw_video_counters(image, DISPLAY_NAMES, seen_classes, passage_counts, event_counts)
                    encoder.stdin.write(image.tobytes())
                    if render_index % update_every == 0:
                        render_start = 0.95 if high_resolution_pedestrian_pass else 0.93 if road_detail_pass else 0.85
                        progress = min(render_start + (0.99 - render_start) * render_index / processed_frames, 0.99)
                        progress_bar.progress(progress, text=f"Etiketli video oluşturuluyor: {render_index}/{processed_frames} kare")
                capture.release()
                encoder.stdin.close()
                return_code = encoder.wait()
            except Exception:
                capture.release()
                if encoder.poll() is None:
                    encoder.terminate()
                    encoder.wait()
                raise

            if return_code != 0:
                error_text = log_path.read_text(errors="replace").strip()
                raise RuntimeError(error_text or "FFmpeg çıktı videosunu oluşturamadı.")

        if processed_frames == 0 or not output_path.exists():
            raise ValueError("Videodan işlenecek kare alınamadı.")

        output_video = output_path.read_bytes()
        class_counts = Counter()
        confidence_totals = Counter()
        unique_tracks = {}
        for track_id, detection_count in track_detection_counts.items():
            votes = track_class_votes[track_id]
            class_name = max(votes, key=votes.get)
            label = DISPLAY_NAMES[class_name]
            class_counts[label] += detection_count
            confidence_totals[label] += track_confidence_totals[track_id]
            unique_tracks.setdefault(label, set()).add(track_id)
        class_counts.update(untracked_counts)
        confidence_totals.update(untracked_confidence_totals)
        summary = [
            {
                "Sınıf": label,
                "Karelerde tespit": count,
                "Benzersiz takip kimliği": len(unique_tracks.get(label, set())),
                "Ortalama güven": f"{confidence_totals[label] / count:.0%}",
            }
            for label, count in sorted(class_counts.items())
        ]
        flow_counts = Counter(
            (lane, direction, DISPLAY_NAMES[max(track_class_votes[track_id], key=track_class_votes[track_id].get)])
            for track_id, (lane, direction, _) in counted_tracks.items()
        )
        flow_summary = [
            {"Şerit": lane, "Yön": direction, "Sınıf": label, "Geçiş sayısı": count}
            for (lane, direction, label), count in sorted(flow_counts.items())
        ]
        (
            density_summary,
            density_chart,
            average_density,
            lane_density_summary,
            lane_density_chart,
        ) = calculate_density_by_interval(
            detections_by_frame,
            track_class_votes,
            display_track_ids,
            fps,
            density_interval_seconds,
            lane_split_x,
            recording_start_datetime,
        )

    tracking_predictions = {
        "schema_version": 2,
        "processing_version": PROCESSING_VERSION,
        "road_detail_pass": road_detail_pass,
        "detector_image_size": detector_image_size,
        "direction_reference_configuration": direction_configuration,
        "identity_namespace": identity_namespace,
        "risk_coordinate_configuration": describe_risk_coordinates(road_plane_calibration, frame_height=height),
        "risk_events": risk_events,
        "event_candidates": candidates,
        "event_candidate_definition": {
            "approach": "pair episodes; score threshold applies",
            "sudden_stop": "single-track before/after speed evidence window; rule decision",
            "wrong_way": "single-track observed trajectory interval; rule decision",
            "warning": "candidate/evidence intervals, not verified dangerous-event durations",
        },
        "risk_event_definition": {
            "candidate_score_threshold": 30, "minimum_candidate_frames": 3,
            "persistence_seconds": 0.5, "hour_assignment": "episode start",
            "status": "geometric candidates, not confirmed dangerous events",
        },
        "video": Path(uploaded_file.name).name,
        "fps": fps,
        "frame_width": width,
        "frame_height": height,
        "frames": [
            {
                "frame_index": frame_index,
                "time_seconds": round(frame_index / fps, 4),
                "objects": [
                    {
                        "track_id": (
                            str(item["track_id"]) if item["track_id"] is not None else None
                        ),
                        "class_name": item["class_name"],
                        "bbox_xyxy": [round(value, 2) for value in item["bbox"]],
                        "confidence": round(item["confidence"], 4),
                        "interpolated": bool(item.get("interpolated", False)),
                        "rider_merged": bool(item.get("rider_merged", False)),
                        "gap_fragment_merged": bool(item.get("gap_fragment_merged", False)),
                    }
                    for item in frame_items
                ],
            }
            for frame_index, frame_items in enumerate(detections_by_frame)
        ],
    }

    analysis_elapsed_seconds = time.perf_counter() - analysis_started
    end_to_end_fps = processed_frames / analysis_elapsed_seconds if analysis_elapsed_seconds else 0.0
    progress_bar.progress(
        1.0,
        text=f"Tamamlandı: {processed_frames} kare işlendi · {end_to_end_fps:.2f} kare/sn uçtan uca",
    )
    return (
        output_video,
        summary,
        flow_summary,
        density_summary,
        density_chart,
        average_density,
        lane_density_summary,
        lane_density_chart,
        motion_summary,
        sudden_stop_events,
        wrong_way_events,
        wrong_way_diagnostics,
        risk_summary,
        processed_frames,
        device,
        analysis_elapsed_seconds,
        end_to_end_fps,
        tracking_predictions,
    )


def render_live_road(frame, profile, *, show_counting=True, show_boundaries=True):
    image = frame.copy()
    height, width = image.shape[:2]

    def point(x, y):
        return round(x * (width - 1) / 100), round(y * (height - 1) / 100)

    if show_boundaries:
        for top, bottom in zip(profile.top_x, profile.bottom_x):
            cv2.line(image, point(top, profile.top_y), point(bottom, profile.bottom_y),
                     (235, 235, 235), 1, cv2.LINE_AA)
    if not show_counting:
        return image
    colors = ((255, 230, 0), (235, 140, 45))
    for (start, end), side, color, label in zip(profile.counting_segments(), SIDES[:2], colors, ("SOL", "SAG")):
        cv2.line(image, point(*start), point(*end), color, 2, cv2.LINE_AA)
        x, y = point((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        cv2.putText(image, label, (x - 16, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, color, 1, cv2.LINE_AA)
        direction = profile.direction(side)
        if direction:
            dx, dy = direction
            cv2.arrowedLine(image, (x, y - 24), (x + 30 * dx, y - 24 + 30 * dy),
                            color, 2, cv2.LINE_AA, tipLength=0.3)
    return image


def draw_risk_boxes(image, items, overlays):
    height, width = image.shape[:2]
    for item in items:
        kinds = tuple(kind for kind in RISK_STYLES
                      if kind in overlays.get(str(item["track_id"]), ()))
        x1, y1, x2, y2 = map(round, item["bbox"])
        for index, kind in enumerate(kinds):
            color, label = RISK_STYLES[kind]
            pad = 3 + index * 3
            cv2.rectangle(image, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), color, 2)
            (label_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
            x = min(max(0, x1), width - label_width - 7)
            y = min(max(15, y2 + 16), height - len(kinds) * 16 - 2) + index * 16
            cv2.rectangle(image, (x, y - 13), (x + label_width + 6, y + 3), color, -1)
            cv2.putText(image, label, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.43, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def live_road_settings(address):
    directory = Path(__file__).parent / "data/annotations"
    try:
        profile = load_road_profile(directory, address)
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.warning(f"Kamera ayarları okunamadı. Varsayılan yol çizgileri kullanılıyor. {error}")
        profile = RoadProfile()

    with st.expander("Yol ve sayım çizgilerini ayarla"):
        camera_key = hashlib.sha256(address.encode()).hexdigest()
        boundaries = st.radio("Düzenlenecek çizgiler", ("Renkli sayım çizgileri", "Beyaz yol çizgileri"),
                              horizontal=True, key=f"{camera_key}_line_mode") == "Beyaz yol çizgileri"
        draft = st.session_state.get("live_count_line_draft")
        points = [list(point) for line in profile.counting_segments() for point in line]
        road_points = [[x, y] for pair in zip(profile.top_x, profile.bottom_x)
                       for x, y in zip(pair, (profile.top_y, profile.bottom_y))]
        revision = 0
        if draft and draft[0] == address:
            _, points, road_points, revision = draft
        pending = st.session_state.pop("live_count_line_pending", None)
        if pending is not None and pending[0] == address:
            if pending[1]:
                road_points = pending[2]
            else:
                points = pending[2]
                revision += 1

        if not boundaries:
            columns = st.columns(2)
            adjusted = []
            for i, (side, column) in enumerate(zip(SIDES[:2], columns)):
                first, second = points[2 * i:2 * i + 2]
                initial = tuple(sorted((round(float(first[0]), 1), round(float(second[0]), 1))))
                left, right = column.slider(f"{side} sayım çizgisinin uçları (%)", 0.0, 100.0, initial,
                                            step=0.1, key=f"{camera_key}_count_line_span_{revision}_{i}",
                                            help="İki tutamaç çizginin yatay başlangıç ve bitişini ayarlar.")
                if first[0] > second[0]:
                    left, right = right, left
                adjusted.extend([[left, first[1]], [right, second[1]]])
            points = adjusted
        st.session_state.live_count_line_draft = address, points, road_points, revision

        # White guides share a top and bottom row. The two count lines have independent endpoints.
        try:
            top_y, bottom_y = road_points[0][1], road_points[1][1]
            count_y = min(max(profile.count_y, top_y + 1), bottom_y - 1)
            segments = tuple(tuple(tuple(point) for point in points[i:i+2]) for i in (0, 2))
            updated = replace(profile, count_lines=segments, count_y=count_y,
                              top_y=top_y, bottom_y=bottom_y,
                              top_x=tuple(point[0] for point in road_points[::2]),
                              bottom_x=tuple(point[0] for point in road_points[1::2]))
        except ValueError as error:
            updated = None
            st.warning(str(error))
        job = st.session_state.get("live_camera_job")
        frame = job.preview_frame() if job is not None and job.url == address else None
        if frame is not None:
            selected = road_points if boundaries else points
            preview = render_live_road(frame, updated or profile, show_counting=boundaries,
                                       show_boundaries=not boundaries)
            moved = edit_line_points(preview, selected, f"{camera_key}_drag_lines_{boundaries}",
                                     boundaries=boundaries)
            if moved is not None and moved != selected:
                st.session_state.live_count_line_pending = address, boundaries, moved
                st.rerun()

        if st.button("Kamera ayarlarını kaydet", key=f"{camera_key}_save", disabled=updated is None):
            try:
                save_road_profile(directory, address, updated)
            except OSError as error:
                st.error(f"Kamera ayarları kaydedilemedi. {error}")
            else:
                profile = updated
                st.success("Çizgiler kaydedildi. Yeni sayım başlıyor.")
    return profile


def report_groups(objects, passages, density, risk):
    return {"tespit_ve_takip": objects, "geçiş_ve_yön": passages,
            "yoğunluk": density, "risk_olayları": risk}


def show_event_history(events):
    with st.expander("Risk olay geçmişi"):
        if not events:
            st.caption("Henüz risk adayı kaydedilmedi.")
            return
        st.caption("Zamanlar videonun başlangıcına göre gösterilir.")
        rows = [{"Olay": EVENT_TYPE_LABELS[event["event_type"]],
                 "Şerit": event.get("region", "Belirsiz"),
                 "Takip ID": ", ".join(event["track_ids"]),
                 "Başlangıç (sn)": event["start_seconds"],
                 "Bitiş (sn)": event["end_seconds"]} for event in reversed(events)]
        st.dataframe(rows, hide_index=True, width="stretch")


def display_live_camera():
    st.subheader("Canlı MOBESE")
    path = Path(__file__).parent / "data/annotations/live_cameras.json"
    default_source = "Tokat Atatürk Köprüsü"
    custom = "Başka HLS yayını"
    built_in = {default_source: TOKAT_HLS, "Beşiktaş Akçam Caddesi": BESIKTAS_HLS}
    try:
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not isinstance(saved, dict) or not all(isinstance(value, str) for value in saved.values()):
            raise ValueError("Geçersiz kamera listesi.")
    except (OSError, ValueError) as error:
        st.error(f"Kamera listesi okunamadı. {error}")
        saved = {}
    cameras = {**built_in, **{name: address for name, address in saved.items() if name not in built_in}}
    if "live_select_next" in st.session_state:
        st.session_state.live_source = st.session_state.pop("live_select_next")
    source = st.sidebar.selectbox("Kamera", [*cameras, custom], key="live_source")
    url = cameras.get(source, "")
    with st.sidebar.expander("Kamera yönetimi", expanded=source == custom):
        if source not in built_in:
            with st.form(f"live_camera_edit_{source}"):
                name = st.text_input("Kamera adı", value=source if source in saved else "")
                address = st.text_input("Doğrudan HLS adresi (.m3u8)", value=url)
                action = st.form_submit_button("Kamerayı kaydet")
            if action:
                try:
                    name = name.strip()
                    if not name or name in built_in or name == custom or (name in saved and name != source):
                        raise ValueError("Benzersiz bir kamera adı girin.")
                    address = validate_hls_url(address)
                    updated = {key: value for key, value in saved.items() if key != source}
                    save_camera_json(path, {**updated, name: address})
                except (ValueError, OSError) as error:
                    st.error(str(error))
                else:
                    st.session_state.live_select_next = name
                    st.rerun()
            if source in saved and st.button("Kamerayı listeden kaldır"):
                try:
                    save_camera_json(path, {key: value for key, value in saved.items() if key != source})
                except OSError as error:
                    st.error(str(error))
                else:
                    st.session_state.live_select_next = default_source
                    st.rerun()
        else:
            st.caption("Yeni kamera eklemek için listeden Başka HLS yayını seç.")
    profile = RoadProfile()
    if url:
        try:
            url = validate_hls_url(url)
        except ValueError as error:
            st.error(str(error))
            url = ""
        else:
            profile = live_road_settings(url)
    with st.sidebar.expander("Yayın görüntüsü"):
        camera_view_key = hashlib.sha256(url.encode()).hexdigest()
        detailed_video = st.selectbox("Görüntü çözünürlüğü", ["960 × 540", "1280 × 720"],
                                      index=int(url == BESIKTAS_HLS), key=f"live_resolution_{camera_view_key}",
                                      help="Çözünürlük değişince yeni bir takip oturumu başlar.") == "1280 × 720"
        motorcycle_detail = st.checkbox("Uzak motosiklet tespitini güçlendir", value=url == BESIKTAS_HLS,
                                       key=f"live_motorcycle_detail_{camera_view_key}",
                                       help="Model girişini 960 piksele çıkarır. Değişince yeni takip oturumu başlar.")
        night_filter = st.checkbox("Gece filtresi", help="Karanlık bölgeleri video ekranında hafifçe aydınlatır.")
    config = (source, url, profile, detailed_video, motorcycle_detail, LIVE_PROFILE_API_VERSION)

    def start():
        try:
            address = validate_hls_url(url)
            require_gpu_device()
            weights = Path(__file__).parent / "yolo26s.pt"
            camera_class = live_camera.LiveCamera
            if getattr(camera_class, "PROFILE_API_VERSION", None) != LIVE_PROFILE_API_VERSION:
                # Streamlit can rerun app.py while retaining a previously imported class.
                camera_class = reload(live_camera).LiveCamera
            st.session_state.live_camera_job = camera_class(
                address, weights, str(LIVE_MOTORCYCLE_TRACKER if motorcycle_detail else TRACKER_CONFIG),
                set(DISPLAY_NAMES), profile,
                prepare_live_detections, render_live_road,
                detailed_video=detailed_video, night_filter=night_filter,
                detector_imgsz=960 if motorcycle_detail else 640,
            )
            st.session_state.pop("live_camera_report", None)
            st.session_state.live_camera_device = torch.cuda.get_device_name(0)
        except (RuntimeError, ValueError) as error:
            st.error(str(error))

    if st.session_state.get("live_camera_config") != config:
        previous = st.session_state.pop("live_camera_job", None)
        if previous:
            previous.stop()
        st.session_state.live_camera_config = config
        st.session_state.pop("live_camera_report", None)
        if url:
            start()
    job = st.session_state.get("live_camera_job")
    if job is not None:
        job.set_night_filter(night_filter)
    if url and (job is None or job.halt.is_set()):
        if st.button("Canlı takibi başlat"):
            start()
            job = st.session_state.get("live_camera_job")
    elif job is not None and st.button("Canlı takibi durdur"):
        _, _, report = job.snapshot()
        job.stop()
        history = [{**event, "bitiş_saniyesi": event["son_sinyal_saniyesi"], "durum": "Oturum durdu"}
                   if event["bitiş_saniyesi"] is None else event for event in report.get("risk_history", [])]
        st.session_state.live_camera_report = {**report, "risk_history": history,
                                               "recent_risk_events": history[-3:]}
        st.rerun()

    if job is not None and not job.halt.is_set() and st.button("Bağlantıyı yenile"):
        job.reconnect.set()

    show_hud = st.sidebar.checkbox("Video üstünde sayaçları göster", value=True)

    @st.fragment(run_every=0.15 if job is not None and not job.halt.is_set() else None)
    def live_results():
        report = st.session_state.get("live_camera_report")
        image = None
        if job is not None and report is None:
            status, image, report, items, overlays = job.snapshot(include_overlay=True)
            if status.startswith("Canlı takip durdu"):
                st.error(status)
                if st.button("Yeniden bağlan"):
                    start()
                    st.rerun()
            else:
                st.caption(f"{status} · {st.session_state.get('live_camera_device', '')}")
        if image is not None:
            st.html(live_hud_markup(image, report, DISPLAY_NAMES, profile, source,
                                    st.session_state.get("live_camera_device", ""),
                                    items=items, overlays=overlays, box_colors=BOX_COLORS,
                                    show_counters=show_hud))

    live_results()

    report = st.session_state.get("live_camera_report")
    if report is not None:
        grouped_report = {
            "kamera": source, "model": "YOLO26s",
            "donanım": st.session_state.get("live_camera_device"),
            "yol_bölgeleri": asdict(profile), **report,
            "rapor_grupları": report_groups(report.get("visible_by_side", {}),
                                            report.get("passes_by_direction", {}),
                                            report.get("average_density_by_side", {}),
                                            report.get("risk_history", [])),
        }
        st.download_button("Canlı takip raporunu indir (JSON)",
                           json.dumps(grouped_report, ensure_ascii=False, indent=2),
                           file_name="canli_trafik_raporu.json", mime="application/json")


st.set_page_config(
    page_title="Trafik Analiz Sistemi",
    page_icon="🚦",
    layout="wide",
)

st.title("🚦 Trafik Analiz Sistemi")
st.subheader("Görüntü kaynağı")
live_option = "Canlı MOBESE kamerası"
video_source = st.sidebar.radio(
    "Video kaynağı",
    [live_option, "Bilgisayarımdan yükle"],
    index=0,
)
if video_source == live_option:
    previous_upload = st.session_state.pop("video_job", None)
    if previous_upload:
        previous_upload[1].cancel.set()
        clear_analysis_results(st.session_state)
    display_live_camera()
    st.stop()

previous_live = st.session_state.pop("live_camera_job", None)
if previous_live is not None:
    previous_live.stop()
st.session_state.pop("live_camera_config", None)
st.session_state.pop("live_camera_report", None)
st.session_state.pop("live_count_line_draft", None)
st.session_state.pop("live_count_line_pending", None)
show_review_tools = st.sidebar.checkbox("Doğrulama araçlarını göster", key="upload_review_tools")

video = st.file_uploader(
    "Bilgisayarınızdan bir video seçin",
    type=["mp4", "mov", "avi"],
    help="İlk denemelerde kısa bir video kullanacağız.",
)

if video is not None:
    try:
        gpu_device = require_gpu_device()
    except RuntimeError as gpu_error:
        gpu_device = None
        st.error(f"GPU zorunlu; bu oturumda analiz başlatılamıyor. {gpu_error}")
    video_info = None
    try:
        info = read_video_info(video)
    except FileNotFoundError:
        st.warning("Video bilgilerini okumak için FFmpeg/ffprobe bilgisayarda bulunmalı.")
    except (subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        st.error("Video bilgileri okunamadı. Dosyanın bozuk olmadığını kontrol edin.")
    else:
        video_info = info

    video_signature = hashlib.sha256(video.getvalue()).hexdigest()

    with st.sidebar.expander("Video analiz ayarları"):
        selected_model_name = st.selectbox(
            "Nesne tespit modeli",
            options=("YOLO26s", "RT-DETR-L"),
            help="Her iki model de aynı tespit, takip ve rapor akışında çalışır. RT-DETR-L daha ağırdır; uzun videolarda daha yavaş olabilir.",
            key="detector_model_choice",
        )
        model_weights = {"YOLO26s": "yolo26s.pt", "RT-DETR-L": "rtdetr-l.pt"}[
            selected_model_name
        ]
        high_resolution_pedestrian_pass = False
        detector_image_size = DETECTOR_IMAGE_SIZE
        road_detail_pass = False
        if model_weights == "yolo26s.pt":
            detail_mode = st.selectbox(
                "Tespit ayrıntısı",
                ("Ayrıntılı yaya ve motosiklet", "Standart", "Tüm nesneler 1280 px", "Yalnız yayada ek geçiş"),
                help="Ayrıntılı mod küçük motosikletler için 1280 piksel giriş ve yayalar için bölgesel ek tarama kullanır.",
            )
            road_detail_pass = detail_mode == "Ayrıntılı yaya ve motosiklet"
            high_resolution_pedestrian_pass = detail_mode == "Yalnız yayada ek geçiş"
            if road_detail_pass or detail_mode == "Tüm nesneler 1280 px":
                detector_image_size = 1280

        camera_direction_reference, camera_direction_valid = display_camera_direction_import(video, video_signature)
        camera_direction_signature = hashlib.sha256(json.dumps(
            {"profile":camera_direction_reference,"valid":camera_direction_valid},sort_keys=True).encode()).hexdigest()
        detail_signature = ":road-detail-v1" if road_detail_pass else ""
        review_signature = hashlib.sha256(
            f"{video_signature}:{model_weights}:hires-person={high_resolution_pedestrian_pass}:imgsz={detector_image_size}{detail_signature}".encode("utf-8")
        ).hexdigest()
        analysis_signature = (
            f"{PROCESSING_VERSION}:{video_signature}:{model_weights}:hires-person={high_resolution_pedestrian_pass}:imgsz={detector_image_size}:direction={camera_direction_signature}{detail_signature}"
        )
        if st.session_state.get("analysis_signature") != analysis_signature:
            st.session_state["video_signature"] = video_signature
            st.session_state["analysis_signature"] = analysis_signature
            saved_review_labels = load_risk_review_labels(review_signature)
            if (
                not saved_review_labels
                and model_weights == "yolo26s.pt"
                and not high_resolution_pedestrian_pass
                and detector_image_size == DETECTOR_IMAGE_SIZE
            ):
                # Eski video-hash etiketleri yalnızca özgün YOLO/640 ayarına aittir.
                saved_review_labels = load_risk_review_labels(video_signature)
            st.session_state["risk_review_labels"] = saved_review_labels
            clear_analysis_results(st.session_state)

        line_position = st.slider("Yatay sayım çizgisinin yüksekliği", 55, 90, 72, 1, format="%d%%")
        use_custom_count_line = st.checkbox(
            "Sayım çizgisini iki uçtan hizala",
            value=False,
            help="Yatay çizginin uygun olmadığı kavşaklarda çizginin sol ve sağ uçlarını video karesinde ayarlayın.",
        )
        count_line_points = None
        count_line_valid = True
        if use_custom_count_line:
            try:
                count_line_frame = read_video_first_frame(video)
                count_line_height, count_line_width = count_line_frame.shape[:2]
                default_line_y = int(count_line_height * line_position / 100)
                point_columns = st.columns(4)
                with point_columns[0]:
                    line_start_x = st.number_input(
                        "A noktası — x",
                        min_value=0,
                        max_value=count_line_width - 1,
                        value=0,
                        step=max(1, count_line_width // 100),
                        key=f"count_line_ax_{video_signature[:12]}",
                    )
                with point_columns[1]:
                    line_start_y = st.number_input(
                        "A noktası — y",
                        min_value=0,
                        max_value=count_line_height - 1,
                        value=default_line_y,
                        step=max(1, count_line_height // 100),
                        key=f"count_line_ay_{video_signature[:12]}",
                    )
                with point_columns[2]:
                    line_end_x = st.number_input(
                        "B noktası — x",
                        min_value=0,
                        max_value=count_line_width - 1,
                        value=count_line_width - 1,
                        step=max(1, count_line_width // 100),
                        key=f"count_line_bx_{video_signature[:12]}",
                    )
                with point_columns[3]:
                    line_end_y = st.number_input(
                        "B noktası — y",
                        min_value=0,
                        max_value=count_line_height - 1,
                        value=default_line_y,
                        step=max(1, count_line_height // 100),
                        key=f"count_line_by_{video_signature[:12]}",
                    )
                count_line_points = ((line_start_x, line_start_y), (line_end_x, line_end_y))
                count_line_valid = line_start_x < line_end_x and count_line_points[0] != count_line_points[1]
                if not count_line_valid:
                    st.warning("A noktası B noktasının solunda olmalı; iki nokta üst üste gelemez.")
                st.image(
                    draw_count_line_preview(
                        count_line_frame,
                        count_line_points[0],
                        count_line_points[1],
                        int(count_line_width * 0.45),
                    ),
                    channels="BGR",
                    caption="Kırmızı A/B uçlarını hizalayın. Eksi/artı yönleri A→B doğrultusundaki çizginin iki tarafını belirtir; renkler sol/sağ sayım bölgelerini gösterir.",
                    width="stretch",
                )
            except (ValueError, cv2.error) as line_error:
                count_line_valid = False
                st.warning(f"Sayım çizgisi önizlemesi açılamadı: {line_error}")
        lane_split = st.slider("Sol ve sağ şerit ayırıcı konumu", 10, 90, 45, 1, format="%d%%")
        st.caption("Sayım çizgisi iki uçla yatay veya eğik hizalanabilir. Sol bölüm turkuaz, sağ bölüm mor renkle gösterilir; ayırıcıyı yol akışlarının ayrıldığı x konumuna hizalayın.")
        density_interval = st.select_slider(
            "Trafik yoğunluğu zaman aralığı",
            options=[10, 30, 60, 300, 900, 3600],
            value=10,
            format_func=lambda seconds: {
                10: "10 saniye",
                30: "30 saniye",
                60: "1 dakika",
                300: "5 dakika",
                900: "15 dakika",
                3600: "1 saat",
            }[seconds],
        )
        st.caption("Yoğunluk, seçilen her zaman aralığında kare başına ortalama görülen araç sayısıdır.")
        recording_start_datetime = None
        if st.checkbox(
            "Kayıt başlangıç tarih ve saatini biliyorum; gerçek saat dilimlerine grupla",
            value=False,
            help="Kamera kaydının ilk karesindeki yerel tarih ve saati girin. Saatlik grafik 13:00–14:00 gibi duvar saati aralıklarına bölünür.",
        ):
            time_columns = st.columns(2)
            with time_columns[0]:
                recording_date = st.date_input("Kayıt tarihi (yerel)", value=datetime.now().date())
            with time_columns[1]:
                recording_time = st.time_input("İlk karenin saati (yerel)", value=datetime.min.time())
            recording_start_datetime = datetime.combine(recording_date, recording_time)
            st.caption("Başlangıç tarihi ve saati sizin girdiğiniz değerdir; uygulama videodaki zaman damgasını otomatik okumaz.")
        measured_road_preset = load_measured_road_preset(video_signature)
        use_measured_preset = bool(measured_road_preset) and st.checkbox(
            "Bu UTFPR videosunun yayımlanmış ölçülü kalibrasyonunu kullan",
            value=True, key=f"measured_road_preset_{video_signature[:12]}",
        )
        use_road_plane_calibration = st.checkbox(
            "Risk analizi için bu kameranın yol perspektifini kalibre et",
            value=False,
            help="Yalnızca risk puanını etkiler. Dört yol noktası ve yaklaşık yol ölçüsü girilir; sayım çizgisi değişmez.",
            disabled=use_measured_preset,
        )
        road_plane_calibration = measured_road_preset if use_measured_preset else None
        if use_measured_preset:
            st.image(draw_road_plane_preview(read_video_first_frame(video), road_plane_calibration),
                     channels="BGR", width="stretch", caption="Bu videoya ait yayımlanmış 2,0 × 4,8 m ölçüm alanları.")
            st.caption("Koordinatlar ve ölçüler hazır yüklendi. Yalnız renkli bölgelerdeki, aynı bölgeye ait çiftler metre ölçeğinde incelenir. Her şeridin koordinatı bağımsızdır. Diğer videolara uygulanmaz; hız doğrulaması 8 eşleşen araçlık ayrı bir denemedir.")
        elif use_road_plane_calibration:
            st.caption(
                "İlk karede her düz yol bölgesi için köşeleri sırayla seçin: 1 uzak-sol, 2 uzak-sağ, "
                "3 yakın-sağ, 4 yakın-sol. Her bölgenin koordinatı bağımsızdır; bölgeler arası araç çiftleri "
                "karşılaştırılmaz ve bir iz ilk girdiği bölgede tutulur. Yol düz olmalı; ölçü hatası risk hesabına yansır."
            )
            try:
                calibration_frame = read_video_first_frame(video)
                frame_height, frame_width = calibration_frame.shape[:2]
                road_zone_count = st.slider("Kalibre edilecek yol bölgesi sayısı", 1, 4, 1)
                road_plane_calibration = []
                point_labels = ("Uzak-sol", "Uzak-sağ", "Yakın-sağ", "Yakın-sol")
                for zone_index in range(road_zone_count):
                    st.markdown(f"**Yol bölgesi {zone_index + 1}**")
                    top_left = 0.30 + 0.40 * zone_index / road_zone_count
                    top_right = 0.30 + 0.40 * (zone_index + 1) / road_zone_count
                    near_left = 0.10 + 0.80 * zone_index / road_zone_count
                    near_right = 0.10 + 0.80 * (zone_index + 1) / road_zone_count
                    point_defaults = (
                        (int(frame_width * top_left), int(frame_height * 0.25)),
                        (int(frame_width * top_right), int(frame_height * 0.25)),
                        (int(frame_width * near_right), int(frame_height * 0.90)),
                        (int(frame_width * near_left), int(frame_height * 0.90)),
                    )
                    point_columns = st.columns(4)
                    calibration_points = []
                    for point_index, (label, (default_x, default_y), column) in enumerate(
                        zip(point_labels, point_defaults, point_columns), start=1
                    ):
                        with column:
                            point_x = st.number_input(
                                f"{label} — x",
                                min_value=0,
                                max_value=frame_width - 1,
                                value=default_x,
                                step=max(1, frame_width // 100),
                                key=f"road_cal_x_{video_signature[:12]}_{zone_index}_{point_index}",
                            )
                            point_y = st.number_input(
                                f"{label} — y",
                                min_value=0,
                                max_value=frame_height - 1,
                                value=default_y,
                                step=max(1, frame_height // 100),
                                key=f"road_cal_y_{video_signature[:12]}_{zone_index}_{point_index}",
                            )
                            calibration_points.append((point_x, point_y))
                    road_measure_col, road_length_col = st.columns(2)
                    with road_measure_col:
                        road_width_m = st.number_input(
                            f"Bölge {zone_index + 1} — sol-sağ genişlik (metre)",
                            min_value=2.0,
                            max_value=40.0,
                            value=7.0,
                            step=0.5,
                            key=f"road_width_{video_signature[:12]}_{zone_index}",
                            help="Uzak-sol ile uzak-sağ arasındaki (veya yakın kenardaki) yaklaşık mesafe.",
                        )
                    with road_length_col:
                        road_length_m = st.number_input(
                            f"Bölge {zone_index + 1} — uzak-yakın uzunluk (metre)",
                            min_value=0.5,
                            max_value=200.0,
                            value=50.0,
                            step=5.0,
                            key=f"road_length_{video_signature[:12]}_{zone_index}",
                        )
                    calibration = make_road_plane_calibration(
                        calibration_points, road_width_m, road_length_m
                    )
                    calibration["points"] = calibration_points
                    road_plane_calibration.append(calibration)
                calibration_preview = draw_road_plane_preview(
                    calibration_frame, road_plane_calibration
                )
                st.image(
                    calibration_preview,
                    channels="BGR",
                    caption="Koordinat ızgarası ve bölgeler renklerle gösterilmiştir; her dörtgenin köşelerini yol kenarlarına hizalayın.",
                    width="stretch",
                )
                st.success(
                    f"{road_zone_count} kalibrasyon bölgesi geçerli. Bölge dışındaki nesneler risk hesabına alınmaz; "
                    "ayrı bölgelerdeki çiftler birbirleriyle karşılaştırılmaz. Metre ölçeği girdiğiniz ölçülere bağlıdır; "
                    "saha ölçüsüyle doğrulanmış değildir."
                )
            except (ValueError, cv2.error) as calibration_error:
                road_plane_calibration = None
                st.warning(f"Kalibrasyon uygulanmadı: {calibration_error}")
    settings_signature = hashlib.sha256(json.dumps({
        "analysis": analysis_signature,
        "line_position": line_position,
        "custom_count_line": use_custom_count_line,
        "count_line_points": count_line_points,
        "lane_split": lane_split,
        "density_interval": density_interval,
        "recording_start_datetime": recording_start_datetime.isoformat() if recording_start_datetime else None,
        "road_plane_calibration": road_plane_calibration,
    }, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
    if st.session_state.get("analysis_settings_signature") != settings_signature:
        clear_analysis_results(st.session_state)
        st.session_state["analysis_settings_signature"] = settings_signature
    def run_uploaded_analysis(progress_bar):
        output = {}
        if count_line_points is None:
            count_line_width = int(video_info["width"])
            count_line_height = int(video_info["height"])
            count_line_y = int(count_line_height * line_position / 100)
            analysis_count_line_points = (
                (0, count_line_y),
                (count_line_width - 1, count_line_y),
            )
        else:
            analysis_count_line_points = tuple(
                tuple(map(int, point)) for point in count_line_points
            )
        detector = load_detector(model_weights)
        (
            output_video,
            summary,
            flow_summary,
            density_summary,
            density_chart,
            average_density,
            lane_density_summary,
            lane_density_chart,
            motion_summary,
            sudden_stop_events,
            wrong_way_events,
            wrong_way_diagnostics,
            risk_summary,
            processed_frames,
            device,
            analysis_elapsed_seconds,
            end_to_end_fps,
            tracking_predictions,
        ) = detect_full_video(
            video,
            detector,
            progress_bar,
            line_position / 100,
            lane_split / 100,
            density_interval,
            road_plane_calibration,
            analysis_count_line_points,
            recording_start_datetime,
            high_resolution_pedestrian_pass,
            direction_reference=camera_direction_reference,
            identity_namespace=hashlib.sha256(f"{PROCESSING_VERSION}:{review_signature}".encode()).hexdigest(),
            detector_image_size=detector_image_size,
            job=progress_bar,
            road_detail_pass=road_detail_pass,
        )
        output["processed_video"] = output_video
        output["video_summary"] = summary
        output["flow_summary"] = flow_summary
        output["density_summary"] = density_summary
        output["density_time_basis"] = (
            f"yerel saat, başlangıç {recording_start_datetime.isoformat(timespec='minutes')}"
            if recording_start_datetime and density_interval == 3600
            else "video süresi"
        )
        output["recording_start_datetime"] = (
            recording_start_datetime.isoformat(timespec="seconds")
            if recording_start_datetime
            else None
        )
        output["density_chart"] = density_chart
        output["average_density"] = average_density
        output["lane_density_summary"] = lane_density_summary
        output["lane_density_chart"] = lane_density_chart
        output["motion_summary"] = motion_summary
        output["sudden_stop_events"] = sudden_stop_events
        output["wrong_way_events"] = wrong_way_events
        output["wrong_way_diagnostics"] = wrong_way_diagnostics
        output["risk_summary"] = risk_summary
        output["hourly_risk_summary"] = summarize_risk_candidates_by_hour(
            tracking_predictions["risk_events"],
            recording_start_datetime,
            sudden_stop_events=sudden_stop_events,
            wrong_way_events=wrong_way_events,
        )
        output["processed_frames"] = processed_frames
        output["processed_device"] = (
            torch.cuda.get_device_name(device)
        )
        output["analysis_elapsed_seconds"] = analysis_elapsed_seconds
        output["end_to_end_fps"] = end_to_end_fps
        output["tracking_predictions"] = tracking_predictions
        output["count_line_configuration"] = {
            "noktalar_xy": [list(point) for point in analysis_count_line_points],
            "yontem": "iki_uclu_egik" if use_custom_count_line else "yatay",
            "yon_tanimi": "A-B dogrusunun bir tarafindan diger tarafina gecis",
            "sol_sag_ayirici_x_yuzde": lane_split,
            "sinir": "Her iz analiz boyunca en fazla bir kez sayilir; bu sonuçlar yer-gerçeği doğruluğu değildir.",
        }
        output["analysis_model_name"] = selected_model_name
        output["processed_high_resolution_pedestrian_pass"] = (
            high_resolution_pedestrian_pass
        )
        output["processed_detector_image_size"] = detector_image_size
        return output

    current = st.session_state.get("video_job")
    if current is None or current[0] != settings_signature:
        if current:
            current[1].cancel.set()
        st.session_state.pop("video_job", None)
        if gpu_device is not None and video_info and count_line_valid and camera_direction_valid:
            st.session_state.video_job = (settings_signature, VideoJob(run_uploaded_analysis))
    current = st.session_state.get("video_job")
    if current and "processed_video" not in st.session_state:
        job = current[1]

        if job.thread.is_alive() and not job.cancel.is_set():
            if st.sidebar.button("Analizi durdur"):
                job.cancel.set()
                st.rerun()

        @st.fragment(run_every=0.3)
        def uploaded_progress():
            result, error, fraction = job.snapshot()
            if result is not None and not job.cancel.is_set():
                st.session_state.update(result)
                st.rerun()
            if error:
                st.error(f"Video analizi tamamlanamadı. {error}")
            elif job.cancel.is_set():
                st.info("Video analizi durduruldu.")
            else:
                percent = min(99, int(fraction * 100))
                st.progress(percent, text=f"Video hazırlanıyor… %{percent}")
            if (error or job.cancel.is_set()) and not job.thread.is_alive():
                if st.button("Analizi yeniden başlat"):
                    st.session_state.pop("video_job", None)
                    st.rerun()

        uploaded_progress()
    elif current is None and show_review_tools:
        display_pair_reference_review(video_signature, video_info)

else:
    previous_upload = st.session_state.pop("video_job", None)
    if previous_upload:
        previous_upload[1].cancel.set()
    clear_analysis_results(st.session_state)
    for key in ("video_signature", "analysis_signature", "analysis_settings_signature", "risk_review_labels"):
        st.session_state.pop(key, None)
    st.info("Başlamak için MP4, MOV veya AVI biçiminde bir video seçin.")

if "processed_video" in st.session_state:
    st.video(st.session_state["processed_video"])
    downloads = st.container()
    predictions = st.session_state.get("tracking_predictions", {})
    if show_review_tools:
        display_pair_reference_review(video_signature, video_info)
        display_mio_tcd_model_comparison()
        if video_info is not None:
            display_camera_direction_export(video, video_signature, predictions)
        show_event_history(predictions.get("event_candidates", []))
    pair_risk_metrics = display_pair_risk_evaluation(video_signature, predictions, show_tools=show_review_tools)
    risk_summary = st.session_state.get("risk_summary", [])
    if show_review_tools and risk_summary:
        st.dataframe(risk_summary, hide_index=True, width="stretch")
        selected_risk_index = st.selectbox(
            "Kutulu videoda incelenecek adayı seç",
            options=range(len(risk_summary)),
            format_func=lambda index: (
                f"{risk_summary[index]['Video zamanı']} — "
                f"{risk_summary[index]['Nesneler']} "
                f"(puan {risk_summary[index]['Yaklaşık risk puanı']})"
            ),
            key="risk_candidate_review_index",
        )
        selected_risk = risk_summary[selected_risk_index]
        candidate_time = float(selected_risk["Video zamanı"].split()[0])
        review_start = max(0.0, candidate_time - 1.0)
        st.caption(
            f"Seçilen aday {selected_risk['Video zamanı']} civarında. "
            "Aşağıdaki 4 saniyelik kutulu klip adaydan yaklaşık 1 saniye önce başlar."
        )
        try:
            review_clip = make_risk_review_clip(
                st.session_state["processed_video"], review_start
            )
            st.video(review_clip, muted=True)
        except (OSError, subprocess.SubprocessError) as error:
            st.warning(f"Kısa klip hazırlanamadı; tam videoyu zamanından açıyorum: {error}")
            st.video(
                st.session_state["processed_video"],
                start_time=review_start,
                muted=True,
            )
        review_key = f"{selected_risk['Video zamanı']}|{selected_risk['Nesneler']}"
        verdict_options = [
            "İncelenmedi",
            "Tehlikeli yakınlaşma",
            "Tehlikeli değil",
            "Belirsiz",
        ]
        review_labels = st.session_state.setdefault("risk_review_labels", {})
        previous_verdict = review_labels.get(review_key, "İncelenmedi")
        verdict = st.selectbox(
            "Bu aday için gözlemin",
            verdict_options,
            index=verdict_options.index(previous_verdict),
            key=f"risk_review_verdict_{review_signature[:12]}_{selected_risk_index}",
        )
        if verdict != previous_verdict:
            if verdict == "İncelenmedi":
                review_labels.pop(review_key, None)
            else:
                review_labels[review_key] = verdict
            save_risk_review_labels(review_signature, review_labels)

        current_review_keys = {
            f"{risk_row['Video zamanı']}|{risk_row['Nesneler']}"
            for risk_row in risk_summary
        }
        stale_review_count = sum(
            1
            for row_key, saved_verdict in review_labels.items()
            if saved_verdict in {"Tehlikeli yakınlaşma", "Tehlikeli değil"}
            and row_key not in current_review_keys
        )
        if stale_review_count:
            st.warning(
                f"Bu videoya ait {stale_review_count} kesin risk etiketi mevcut "
                f"{len(risk_summary)} risk adayıyla eşleşmiyor "
                "(ör. takip ID'leri yeniden analizde değişmiş olabilir). Eski etiketler saklandı; "
                "bu analizdeki precision/recall/F1 hesabına katılmıyor. Ölçüm yapacaksanız ilgili adayı yeniden inceleyin."
            )
        st.session_state.setdefault("risk_score_threshold", 60)
        score_threshold = st.slider(
            "Risk puanı karar eşiği",
            min_value=30,
            max_value=100,
            step=5,
            help="Bu eşiğin üzerindeki adaylar model tahmini olarak ‘risk var’ sayılır. Etiketli adaylar için eşiği değiştirerek ölçütlerin nasıl değiştiğini inceleyin.",
            key="risk_score_threshold",
        )
        risk_validation = evaluate_risk_review_metrics(
            risk_summary, review_labels, score_threshold
        )
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        metric_col1.metric("Net etiketli aday", risk_validation["net_etiketli_aday"])
        metric_col2.metric(
            "Precision",
            f"{risk_validation['precision']:.0%}" if risk_validation["precision"] is not None else "—",
        )
        metric_col3.metric(
            "Recall",
            f"{risk_validation['recall']:.0%}" if risk_validation["recall"] is not None else "—",
        )
        metric_col4.metric(
            "F1",
            f"{risk_validation['f1']:.0%}" if risk_validation["f1"] is not None else "—",
        )
        st.caption(
            f"Bu ölçümler seçilen {score_threshold} puan eşiğinde yalnızca net etiketlenmiş risk adaylarını kapsar; "
            "belirsiz ve incelenmemiş adaylar dışarıda bırakılır. Aday listesi en yüksek puanlı 20 çifti içerdiği "
            "için bunlar tüm video precision/recall/F1 değerleri değildir. Etiketler bilgisayarda video bazlı dosyaya kaydedilir."
        )
        st.session_state["risk_validation"] = risk_validation
    elif risk_summary and "risk_validation" not in st.session_state:
        st.session_state["risk_validation"] = evaluate_risk_review_metrics(
            risk_summary, st.session_state.get("risk_review_labels", {}),
            st.session_state.get("risk_score_threshold", 60),
        )
    report_results = {
        "road_detail_pass": predictions.get("road_detail_pass", False),
        "direction_reference_configuration": predictions.get("direction_reference_configuration"),
        "risk_coordinate_configuration": st.session_state.get("tracking_predictions", {}).get(
            "risk_coordinate_configuration", {"mode": "unknown", "note": "Legacy analysis did not record calibration."}
        ),
        "risk_events": st.session_state.get("tracking_predictions", {}).get("risk_events", []),
        "event_candidates": st.session_state.get("tracking_predictions", {}).get("event_candidates"),
        "pair_risk_metrics": pair_risk_metrics,
        "model_name": st.session_state.get("analysis_model_name", selected_model_name),
        "processed_frames": st.session_state["processed_frames"],
        "processed_device": st.session_state["processed_device"],
        "analysis_elapsed_seconds": st.session_state.get("analysis_elapsed_seconds"),
        "end_to_end_fps": st.session_state.get("end_to_end_fps"),
        "video_summary": st.session_state.get("video_summary", []),
        "flow_summary": st.session_state.get("flow_summary", []),
        "count_line_configuration": st.session_state.get("count_line_configuration"),
        "density_summary": st.session_state.get("density_summary", []),
        "density_time_basis": st.session_state.get("density_time_basis", "video süresi"),
        "hourly_risk_summary": st.session_state.get("hourly_risk_summary", []),
        "recording_start_datetime": st.session_state.get("recording_start_datetime"),
        "average_density": st.session_state.get("average_density"),
        "lane_density_summary": st.session_state.get("lane_density_summary", []),
        "motion_summary": st.session_state.get("motion_summary", []),
        "sudden_stop_events": st.session_state.get("sudden_stop_events", []),
        "wrong_way_events": st.session_state.get("wrong_way_events", []),
        "wrong_way_diagnostics": st.session_state.get("wrong_way_diagnostics", []),
        "risk_summary": st.session_state.get("risk_summary", []),
        "risk_validation": st.session_state.get("risk_validation"),
        "high_resolution_pedestrian_pass": st.session_state.get(
            "processed_high_resolution_pedestrian_pass", False
        ),
        "detector_image_size": st.session_state.get(
            "processed_detector_image_size", DETECTOR_IMAGE_SIZE
        ),
    }
    report = build_analysis_report(
        video.name,
        video_signature,
        video_info,
        report_results,
        st.session_state.get("risk_review_labels", {}),
    )
    report["rapor_grupları"] = report_groups(report_results["video_summary"], report_results["flow_summary"],
                                            report_results["density_summary"], report_results["event_candidates"])
    video_download, report_download = downloads.columns(2)
    video_download.download_button(
        "Kutulu videoyu indir",
        data=st.session_state["processed_video"],
        file_name="trafik_tespit_sonucu.mp4",
        mime="video/mp4",
    )
    report_download.download_button(
        "Birleşik analiz raporunu indir (JSON)",
        data=json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="trafik_analiz_raporu.json",
        mime="application/json",
        help="Tespit/takip, sayım, yoğunluk, hareket, risk adayları ve ölçüm sınırlamalarını içerir.",
    )
