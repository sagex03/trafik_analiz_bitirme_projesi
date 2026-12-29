"""Validate and persist video-bound reference risk annotations."""

import json
import hashlib
import math
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from risk_events import EVENT_TYPE_LABELS, event_type, evaluate_pair_events


def build_reference_review(video_sha256, reviewer, interval, rows, fully_reviewed=False,
                           independent_review=False, reviewed_event_types=None):
    if not re.fullmatch(r"[0-9a-f]{64}", video_sha256):
        raise ValueError("Video SHA256 değeri geçersiz.")
    reviewer = str(reviewer).strip()
    if not reviewer or len(reviewer) > 100:
        raise ValueError("Etiketleyen adı 1–100 karakter olmalı.")
    start, end = map(float, interval)
    if not all(math.isfinite(t) for t in (start, end)) or not 0 <= start < end:
        raise ValueError("İnceleme başlangıcı bitişten küçük olmalı.")
    reviewed_event_types = list(reviewed_event_types) if reviewed_event_types is not None else ["approach"]
    if (not reviewed_event_types or len(set(reviewed_event_types)) != len(reviewed_event_types)
            or any(kind not in EVENT_TYPE_LABELS for kind in reviewed_event_types)):
        raise ValueError("İncelediğiniz olay türlerini seçin.")
    label_to_kind = {label: kind for kind, label in EVENT_TYPE_LABELS.items()}
    events = []
    for index, row in enumerate(rows, 1):
        label = row.get("Olay türü", EVENT_TYPE_LABELS["approach"])
        kind = label_to_kind.get(label, label)
        if kind not in reviewed_event_types:
            raise ValueError(f"Satır {index}: olay türü inceleme kapsamına dahil değil.")
        first = row.get("Birinci nesne", "")
        second = row.get("İkinci nesne", "")
        first = first.strip() if isinstance(first, str) else ""
        second = second.strip() if isinstance(second, str) else ""
        pair = kind == "approach"
        if (not first or max(len(first), len(second)) > 100
                or (pair and (not second or first == second)) or (not pair and second)):
            raise ValueError(f"Satır {index}: yakınlaşmada iki farklı nesne; ani durma/ters yönde yalnız birinci nesneyi girin.")
        a, b = float(row["Başlangıç (sn)"]), float(row["Bitiş (sn)"])
        if not all(math.isfinite(t) for t in (a, b)) or not start <= a < b <= end:
            raise ValueError(f"Satır {index}: olay incelenen zaman aralığı içinde olmalı.")
        events.append({"event_type": kind, "track_ids": sorted((first, second)) if pair else [first],
                       "start_seconds": a, "end_seconds": b})
    fingerprints = {(e["event_type"], tuple(e["track_ids"]), e["start_seconds"], e["end_seconds"]) for e in events}
    if len(fingerprints) != len(events):
        raise ValueError("Aynı olay iki kez girilmiş; yinelenen satırı silin.")
    if fully_reviewed and not independent_review:
        raise ValueError("Tam inceleme için model önerilerinden bağımsız inceleme beyanı gerekli.")
    review = {"schema_version": 2, "video_sha256": video_sha256,
              "identity_space": "reference", "reviewer": reviewer,
              "reviewed_interval_seconds": [start, end],
              "fully_reviewed": bool(fully_reviewed),
              "independent_review_declared": bool(independent_review),
              "reviewed_event_types": reviewed_event_types,
              "annotation_source": "user-declared visual review",
              "events": events}
    if fully_reviewed:
        evaluate_pair_events(review, [])  # Same contract as the measurement CLI.
    return review


def validate_reference_review(review, expected_video_sha256, video_duration=None):
    """Validate imported/stored declarations without treating them as verified truth."""
    if not isinstance(review, dict) or review.get("identity_space") != "reference":
        raise ValueError("Dosya bağımsız referans etiketlerini içermeli; model tahmini içe alınamaz.")
    if review.get("video_sha256") != expected_video_sha256:
        raise ValueError("Etiket dosyası seçili videoya ait değil (SHA256 uyuşmuyor).")
    version = review.get("schema_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Desteklenmeyen referans dosyası sürümü.")
    if not isinstance(review.get("reviewer"), str):
        raise ValueError("Etiketleyen adı metin olmalı.")
    for key in ("fully_reviewed", "independent_review_declared"):
        if type(review.get(key, False)) is not bool:
            raise ValueError(f"{key} alanı true/false olmalı.")
    interval = review.get("reviewed_interval_seconds")
    if not isinstance(interval, list) or len(interval) != 2:
        raise ValueError("İnceleme aralığı iki saniye değeri içermeli.")
    if any(type(value) not in (int, float) for value in interval):
        raise ValueError("İnceleme aralığı sayılardan oluşmalı.")
    types = review.get("reviewed_event_types", ["approach"])
    if not isinstance(types, list) or any(not isinstance(kind, str) for kind in types):
        raise ValueError("İncelenen olay türleri liste olmalı.")
    events = review.get("events")
    if not isinstance(events, list):
        raise ValueError("Olaylar liste biçiminde olmalı.")
    rows = []
    for index, event in enumerate(events, 1):
        if not isinstance(event, dict):
            raise ValueError(f"Olay {index}: nesne biçimi bekleniyor.")
        kind = event.get("event_type", "approach")
        if not isinstance(kind, str) or kind not in EVENT_TYPE_LABELS:
            raise ValueError(f"Olay {index}: bilinmeyen olay türü.")
        ids = event.get("track_ids")
        expected = 2 if kind == "approach" else 1
        if not isinstance(ids, list) or len(ids) != expected or any(not isinstance(identity, str) for identity in ids):
            raise ValueError(f"Olay {index}: olay türüne uygun referans nesne adları gerekli.")
        if "start_seconds" not in event or "end_seconds" not in event:
            raise ValueError(f"Olay {index}: başlangıç ve bitiş gerekli.")
        if any(type(event[key]) not in (int, float) for key in ("start_seconds", "end_seconds")):
            raise ValueError(f"Olay {index}: zamanlar sayı olmalı.")
        rows.append({"Olay türü": EVENT_TYPE_LABELS[kind], "Birinci nesne": ids[0],
                     "İkinci nesne": ids[1] if expected == 2 else "",
                     "Başlangıç (sn)": event["start_seconds"], "Bitiş (sn)": event["end_seconds"]})
    try:
        normalized = build_reference_review(
            expected_video_sha256, review["reviewer"], interval, rows,
            review.get("fully_reviewed", False), review.get("independent_review_declared", False), types)
    except (TypeError, OverflowError) as error:
        raise ValueError("Referans dosyasının değerleri geçersiz.") from error
    if video_duration is not None:
        duration = float(video_duration)
        if not math.isfinite(duration) or duration <= 0 or normalized["reviewed_interval_seconds"][1] > duration:
            raise ValueError("Etiket inceleme aralığı seçili videonun süresini aşıyor.")
    source = review.get("annotation_source", normalized["annotation_source"])
    if not isinstance(source, str) or not source.strip() or len(source) > 200:
        raise ValueError("Etiket kaynağı kısa bir açıklama olmalı.")
    normalized["annotation_source"] = source
    return normalized


def reference_review_path(root, signature):
    if not re.fullmatch(r"[0-9a-f]{64}", signature):
        raise ValueError("Geçersiz video kimliği.")
    return Path(root) / "data" / "annotations" / f"pair_reference_{signature}.json"


def save_reference_review(root, review):
    review = validate_reference_review(review, review.get("video_sha256") if isinstance(review, dict) else None)
    path = reference_review_path(root, review["video_sha256"])
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(review, ensure_ascii=False, indent=2) + "\n"
    previous = path.read_bytes() if path.exists() else None
    if previous is not None and previous != encoded.encode("utf-8"):
        history = path.parent / "history"
        history.mkdir(exist_ok=True)
        backup = history / f"{review['video_sha256']}_{hashlib.sha256(previous).hexdigest()[:16]}.json"
        if not backup.exists():
            backup.write_bytes(previous)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=path.stem + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_reference_review(root, signature, video_duration=None):
    path = reference_review_path(root, signature)
    if not path.exists():
        return None
    return validate_reference_review(json.loads(path.read_text(encoding="utf-8")), signature, video_duration)


def map_pair_predictions(review, events, identity_mapping):
    """Map known objects; preserve unmatched and duplicate-ID alarms as FP candidates."""
    reference_ids = {str(identity) for event in review["events"] for identity in event["track_ids"]}
    model_ids = {str(identity) for event in events for identity in event["track_ids"]}
    mapping = {}
    for model_id, reference_id in identity_mapping.items():
        model_id, reference_id = str(model_id), str(reference_id).strip()
        if model_id not in model_ids:
            raise ValueError(f"Analizde bulunmayan takip kimliği: {model_id}")
        if reference_id and reference_id not in reference_ids:
            raise ValueError(f"Referansta bulunmayan nesne adı: {reference_id}")
        if reference_id:
            mapping[model_id] = reference_id
    prefix = "__unmatched_model_"
    while any(identity.startswith(prefix) for identity in reference_ids):
        prefix = "_" + prefix
    mapped = []
    for event in events:
        original_ids = list(map(str, event["track_ids"]))
        kind = event_type(event)
        expected = 2 if kind == "approach" else 1
        if len(original_ids) != expected or len(set(original_ids)) != expected:
            raise ValueError("Tahmin kimlik sayısı olay türüne uygun olmalı.")
        identities = [mapping.get(identity, prefix + identity) for identity in original_ids]
        duplicate_identity = len(identities) == 2 and identities[0] == identities[1]
        if duplicate_identity:
            # Two tracker IDs for one physical object cannot be a true pair event.
            identities[1] = prefix + original_ids[1]
        mapped.append({**event, "event_type": kind, "track_ids": identities,
                       "source_track_ids": original_ids,
                       "duplicate_reference_identity": duplicate_identity})
    return {"video_sha256": review["video_sha256"], "identity_space": "reference",
            "events": mapped, "identity_mapping": mapping,
            "unmapped_model_ids": sorted(model_ids - mapping.keys())}
