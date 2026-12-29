"""Structured approach-event episodes, independent of the display's top-20 limit."""

import math

EVENT_TYPE_LABELS = {"approach": "Tehlikeli yakınlaşma", "sudden_stop": "Ani durma", "wrong_way": "Ters yön"}


def event_type(event):
    kind = event.get("event_type", "approach")
    if kind not in EVENT_TYPE_LABELS:
        raise ValueError("Bilinmeyen risk olay türü.")
    return kind


def collect_risk_candidates(approaches, stops, wrong_way):
    """Preserve pair episodes and rule evidence windows without invented scores."""
    candidates = [{**row, "event_type": "approach"} for row in approaches]
    for kind, rows in (("sudden_stop", stops), ("wrong_way", wrong_way)):
        for index, row in enumerate(rows, 1):
            start, end = float(row["Başlangıç (sn)"]), float(row["Bitiş (sn)"])
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                raise ValueError("Kural tabanlı olayın kanıt zaman aralığı geçersiz.")
            candidates.append({"event_id": f"{kind}-{index}", "event_type": kind,
                               "track_ids": [str(row["Takip ID"])],
                               "start_seconds": start, "end_seconds": end,
                               "decision_basis": "rule-based evidence window; no calibrated risk score"})
    return sorted(candidates, key=lambda row: (row["start_seconds"], row["event_type"], row["track_ids"]))


def extract_risk_events(pair_series, fps, persistence_seconds=0.5, minimum_points=3):
    """Keep observations supported by the same sliding-window gate as the app.

    Distinct episodes of one pair are split after a gap longer than the gate.
    Times delimit observed candidate frames, not the physical accident duration.
    """
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("FPS pozitif ve sonlu olmalı.")
    # En az üç ayrı kareyi kapsayan aralık, düşük FPS'te de erişilebilir olmalı.
    window = max(minimum_points - 1, round(fps * persistence_seconds))
    events = []
    for pair in pair_series:
        ids = sorted(map(str, pair["track_ids"]))
        if len(ids) != 2 or ids[0] == ids[1]:
            raise ValueError("Risk olayı iki farklı takip kimliği içermeli.")
        rows = sorted(pair["observations"], key=lambda row: row["frame_index"])
        if len({row["frame_index"] for row in rows}) != len(rows):
            raise ValueError("Aynı çift ve kare için yinelenen risk puanı var.")
        supported = set()
        left = 0
        for right, row in enumerate(rows):
            while row["frame_index"] - rows[left]["frame_index"] > window:
                left += 1
            if right - left + 1 >= minimum_points:
                supported.update(range(left, right + 1))
        episodes = []
        for index in sorted(supported):
            row = rows[index]
            if not episodes or row["frame_index"] - episodes[-1][-1]["frame_index"] > window:
                episodes.append([])
            episodes[-1].append(row)
        for episode in episodes:
            peak = max(episode, key=lambda row: row["score"])
            events.append({
                "track_ids": ids,
                "start_frame": episode[0]["frame_index"],
                "end_frame": episode[-1]["frame_index"],
                "start_seconds": episode[0]["frame_index"] / fps,
                "end_seconds": (episode[-1]["frame_index"] + 1) / fps,
                "peak_seconds": peak["frame_index"] / fps,
                "peak_score": peak["score"],
                "observed_candidate_frames": len(episode),
            })
    events.sort(key=lambda event: (event["start_frame"], event["track_ids"]))
    for index, event in enumerate(events, 1):
        event["event_id"] = f"approach-{index}"
    return events


def evaluate_pair_events(truth, predictions, temporal_iou=0.1, score_threshold=60):
    """Type-aware one-to-one episode matching (legacy reviews cover approaches).

    Ground truth must contain every dangerous episode in a fully reviewed
    interval. Predictions must use the same independently assigned identities.
    This function deliberately refuses a review of model-selected candidates.
    """
    if truth.get("fully_reviewed") is not True or not truth.get("reviewer"):
        raise ValueError("Tüm değerlendirme aralığı bağımsız olarak etiketlenmeli.")
    if truth.get("identity_space") != "reference":
        raise ValueError("Tahmin kimlikleri referans kimliklere eşlenmeli.")
    start, end = map(float, truth["reviewed_interval_seconds"])
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError("İncelenen zaman aralığı geçersiz.")
    if not 0 < temporal_iou <= 1 or not 0 <= score_threshold <= 100:
        raise ValueError("Eşleştirme IoU veya puan eşiği geçersiz.")
    reviewed_types = truth.get("reviewed_event_types", ["approach"])
    if (not isinstance(reviewed_types, list) or not reviewed_types
            or len(set(reviewed_types)) != len(reviewed_types)
            or any(kind not in EVENT_TYPE_LABELS for kind in reviewed_types)):
        raise ValueError("İncelenen olay türleri geçersiz.")
    if "reviewed_event_types" in truth and truth.get("independent_review_declared") is not True:
        raise ValueError("Tür bazlı ölçüm için bağımsız inceleme beyanı gerekli.")

    def validate(event):
        kind = event_type(event)
        a, b = float(event["start_seconds"]), float(event["end_seconds"])
        ids = tuple(sorted(map(str, event["track_ids"])))
        expected = 2 if kind == "approach" else 1
        if (len(ids) != expected or len(set(ids)) != expected or any(not identity.strip() for identity in ids)
                or not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b)):
            raise ValueError("Geçersiz olay aralığı veya olay türüne ait nesne kimlikleri.")
        return kind, ids, a, b

    gt = [validate(event) for event in truth["events"]]
    if len(set(gt)) != len(gt):
        raise ValueError("Referansta aynı tür/nesne/zaman olayı yinelenmiş.")
    if any(kind not in reviewed_types for kind, _, _, _ in gt):
        raise ValueError("Referans olayı incelenmemiş bir türe ait.")
    if any(a < start or b > end for _, _, a, b in gt):
        raise ValueError("Referans olayı incelenen aralığın dışında.")
    pred = []
    excluded = 0
    unreviewed = 0
    for event in predictions:
        kind, ids, a, b = validate(event)
        score = float(event["peak_score"]) if kind == "approach" else None
        if score is not None and (not math.isfinite(score) or not 0 <= score <= 100):
            raise ValueError("Geçersiz risk puanı.")
        if kind not in reviewed_types:
            unreviewed += 1
            continue
        if b <= start or a >= end:
            excluded += 1
        elif score is None or score >= score_threshold:
            pred.append((kind, ids, max(a, start), min(b, end)))
    edges = []
    for kind, ids, a, b in pred:
        matches = []
        for index, (gt_kind, gt_ids, ga, gb) in enumerate(gt):
            intersection = max(0, min(b, gb) - max(a, ga))
            union = max(b, gb) - min(a, ga)
            if kind == gt_kind and ids == gt_ids and intersection / union >= temporal_iou:
                matches.append(index)
        edges.append(matches)
    assignment = {}

    def augment(index, seen):
        for target in edges[index]:
            if target in seen:
                continue
            seen.add(target)
            if target not in assignment or augment(assignment[target], seen):
                assignment[target] = index
                return True
        return False

    for index in range(len(pred)):
        augment(index, set())
    tp = len(assignment)
    fp, fn = len(pred) - tp, len(gt) - tp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    per_type = {}
    for kind in reviewed_types:
        kind_tp = sum(gt[index][0] == kind for index in assignment)
        kind_fp = sum(row[0] == kind for row in pred) - kind_tp
        kind_fn = sum(row[0] == kind for row in gt) - kind_tp
        per_type[kind] = {
            "TP": kind_tp, "FP": kind_fp, "FN": kind_fn,
            "precision": kind_tp / (kind_tp + kind_fp) if kind_tp + kind_fp else None,
            "recall": kind_tp / (kind_tp + kind_fn) if kind_tp + kind_fn else None,
            "f1": 2 * kind_tp / (2 * kind_tp + kind_fp + kind_fn) if 2 * kind_tp + kind_fp + kind_fn else None,
        }
    return {
        "scope": "reference-identity typed episodes over fully reviewed interval",
        "TP": tp, "FP": fp, "FN": fn,
        "precision": precision, "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "temporal_iou": temporal_iou, "score_threshold": score_threshold,
        "outside_review_predictions": excluded,
        "reviewed_event_types": reviewed_types, "per_event_type": per_type,
        "unreviewed_type_predictions": unreviewed,
        "score_threshold_applies_to": "approach only; sudden_stop/wrong_way use their rule decisions",
    }
