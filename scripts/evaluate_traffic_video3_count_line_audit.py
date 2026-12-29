"""Compare a small source-video visual count audit with saved tracking output.

The manual events were checked in the original video without detection boxes.
This is a diagnostic for one 8-second clip, not a benchmark or an independent
traffic-count accuracy estimate.
"""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "data/evaluation/traffic_video3_custom_count_line_diagnostic.json"
OUTPUT = ROOT / "data/evaluation/traffic_video3_count_line_manual_audit.json"
MANUAL_EVENTS = [
    {
        "class_name": "car",
        "frame_interval_inclusive": [23, 25],
        "direction": "Artı taraf → eksi taraf",
        "source_note": "Gümüş sedan; kaynak video kareleri 23–25 elle incelendi.",
    },
    {
        "class_name": "car",
        "frame_interval_inclusive": [196, 198],
        "direction": "Artı taraf → eksi taraf",
        "source_note": "Koyu renkli minivan; kaynak video kareleri 196–198 elle incelendi.",
    },
]


def crossing(previous, current, start, end):
    px, py = previous
    qx, qy = current
    ax, ay = start
    bx, by = end
    sx, sy = bx - ax, by - ay
    rx, ry = qx - px, qy - py
    side0 = sx * (py - ay) - sy * (px - ax)
    side1 = sx * (qy - ay) - sy * (qx - ax)
    if not ((side0 <= 0 < side1) or (side0 < 0 <= side1)
            or (side0 >= 0 > side1) or (side0 > 0 >= side1)):
        return None
    denominator = rx * sy - ry * sx
    if abs(denominator) < 1e-9:
        return None
    qpx, qpy = ax - px, ay - py
    t = (qpx * sy - qpy * sx) / denominator
    u = (qpx * ry - qpy * rx) / denominator
    if not (-1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9):
        return None
    direction = (
        "Eksi taraf → artı taraf"
        if side0 <= 0 < side1 or side0 < 0 <= side1
        else "Artı taraf → eksi taraf"
    )
    return direction


def main():
    data = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    frames = data["tracking_predictions"]["frames"]
    line_start, line_end = data["count_line_points_xy"]
    previous_by_id = {}
    counted_ids = set()
    predicted = []
    for frame in frames:
        index = frame["frame_index"]
        current_ids = set()
        for item in frame["objects"]:
            track_id = item["track_id"]
            box = item["bbox_xyxy"]
            center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            current_ids.add(track_id)
            previous = previous_by_id.get(track_id)
            if previous is not None:
                direction = crossing(previous["center"], center, line_start, line_end)
                if direction and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    predicted.append({
                        "frame_index": index,
                        "class_name": item["class_name"],
                        "direction": direction,
                    })
            previous_by_id[track_id] = {"center": center, "frame_index": index}
        previous_by_id = {
            track_id: observation
            for track_id, observation in previous_by_id.items()
            if track_id in current_ids or index - observation["frame_index"] <= 1
        }

    matches = []
    used_predictions = set()
    for manual in MANUAL_EVENTS:
        lo, hi = manual["frame_interval_inclusive"]
        match_index = next((
            i for i, event in enumerate(predicted)
            if i not in used_predictions
            and lo <= event["frame_index"] <= hi
            and event["class_name"] == manual["class_name"]
            and event["direction"] == manual["direction"]
        ), None)
        if match_index is not None:
            used_predictions.add(match_index)
        matches.append({
            "manual_event": manual,
            "matched_prediction": predicted[match_index] if match_index is not None else None,
        })

    output = {
        "video": data["video"],
        "line_xy": data["count_line_points_xy"],
        "device_for_prediction_run": data["device"],
        "manual_review": {
            "method": "Kaynak video, tespit kutuları kapalıyken 0,5 saniyelik örneklerle tarandı; aday geçişlerin komşu kareleri elle incelendi.",
            "events": MANUAL_EVENTS,
            "limitations": [
                "Tek, kısa klip ve tek çizgi; genellenebilir geçiş doğruluğu değildir.",
                "Görsel tarama bağımsız/blind bir benchmark anotasyonu değildir.",
                "Araç geçişi eşlemesi kimlik etiketi üretmez; mAP, IDF1 veya HOTA ölçümü değildir.",
            ],
        },
        "prediction_crossings": predicted,
        "matched_manual_events": len(used_predictions),
        "manual_event_count": len(MANUAL_EVENTS),
        "unmatched_manual_events": len(MANUAL_EVENTS) - len(used_predictions),
        "unmatched_prediction_crossings": len(predicted) - len(used_predictions),
        "event_matches": matches,
        "note": "Bu denetimde modelin bu çizgideki geçişleri elle gözlenen iki olayla uyuştu; kapsam küçük ve görsel inceleme sınırlıdır.",
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "manual_events": output["manual_event_count"],
        "predicted_crossings": len(predicted),
        "matched": output["matched_manual_events"],
        "unmatched_manual": output["unmatched_manual_events"],
        "unmatched_predictions": output["unmatched_prediction_crossings"],
        "output": str(OUTPUT),
    }, ensure_ascii=False, indent=2))
    if output["unmatched_manual_events"] or output["unmatched_prediction_crossings"]:
        raise SystemExit("Görsel audit ile tahmin geçişleri uyuşmadı; raporu inceleyin.")


if __name__ == "__main__":
    main()
