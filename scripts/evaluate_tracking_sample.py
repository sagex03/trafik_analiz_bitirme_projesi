"""Compute IDF1 and HOTA for manually annotated video frames and predictions."""

import argparse
import json
from collections import Counter
from pathlib import Path


def box_iou(first, second):
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def maximum_weight_assignment(weights):
    """Return row/column pairs maximizing a rectangular nonnegative matrix."""
    if not weights or not weights[0]:
        return []
    original_rows, original_columns = len(weights), len(weights[0])
    transposed = original_rows > original_columns
    matrix = [list(row) for row in weights]
    if transposed:
        matrix = [list(row) for row in zip(*matrix)]

    row_count, column_count = len(matrix), len(matrix[0])
    maximum = max(max(row) for row in matrix)
    costs = [[maximum - value for value in row] for row in matrix]
    u = [0.0] * (row_count + 1)
    v = [0.0] * (column_count + 1)
    matched_row = [0] * (column_count + 1)
    previous_column = [0] * (column_count + 1)

    for row in range(1, row_count + 1):
        matched_row[0] = row
        current_column = 0
        minimum_cost = [float("inf")] * (column_count + 1)
        used = [False] * (column_count + 1)
        while True:
            used[current_column] = True
            current_row = matched_row[current_column]
            delta = float("inf")
            next_column = 0
            for column in range(1, column_count + 1):
                if used[column]:
                    continue
                reduced = costs[current_row - 1][column - 1] - u[current_row] - v[column]
                if reduced < minimum_cost[column]:
                    minimum_cost[column] = reduced
                    previous_column[column] = current_column
                if minimum_cost[column] < delta:
                    delta = minimum_cost[column]
                    next_column = column
            for column in range(column_count + 1):
                if used[column]:
                    u[matched_row[column]] += delta
                    v[column] -= delta
                else:
                    minimum_cost[column] -= delta
            current_column = next_column
            if matched_row[current_column] == 0:
                break
        while True:
            next_column = previous_column[current_column]
            matched_row[current_column] = matched_row[next_column]
            current_column = next_column
            if current_column == 0:
                break

    pairs = [
        (matched_row[column] - 1, column - 1)
        for column in range(1, column_count + 1)
        if matched_row[column]
    ]
    if transposed:
        return [(column, row) for row, column in pairs]
    return pairs


def evaluate_class(
    ground_truth_frames,
    prediction_frames,
    frame_indices,
    class_name,
    iou_threshold,
    included_classes=None,
):
    ground_truth_total = 0
    prediction_total = 0
    truth_counts = Counter()
    prediction_counts = Counter()
    potential_matches = Counter()

    for frame_index in frame_indices:
        truth_objects = [
            item
            for item in ground_truth_frames.get(frame_index, [])
            if item["class_name"] == class_name
        ]
        prediction_objects = [
            item
            for item in prediction_frames.get(frame_index, [])
            if item["class_name"] == class_name
        ]
        ground_truth_total += len(truth_objects)
        prediction_total += len(prediction_objects)
        for item in truth_objects:
            truth_counts[str(item["track_id"])] += 1
        for item in prediction_objects:
            if item.get("track_id") is not None:
                prediction_counts[str(item["track_id"])] += 1

        # TrackEval's Identity metric counts every IoU-qualified GT/tracker
        # pair per frame before solving the global identity assignment.
        for truth in truth_objects:
            for prediction in prediction_objects:
                if prediction.get("track_id") is None:
                    continue
                if box_iou(truth["bbox_xyxy"], prediction["bbox_xyxy"]) >= iou_threshold:
                    potential_matches[(str(truth["track_id"]), str(prediction["track_id"]))] += 1

    truth_ids = sorted(truth_counts)
    prediction_ids = sorted(prediction_counts)
    association_weights = [
        [potential_matches[(truth_id, prediction_id)] for prediction_id in prediction_ids]
        for truth_id in truth_ids
    ]
    id_true_positive = sum(
        association_weights[row][column]
        for row, column in maximum_weight_assignment(association_weights)
    )
    id_false_negative = ground_truth_total - id_true_positive
    id_false_positive = prediction_total - id_true_positive
    denominator = 2 * id_true_positive + id_false_positive + id_false_negative
    idf1 = 2 * id_true_positive / denominator if denominator else None
    return {
        "sinif": class_name,
        "yer_gercegi_tespit": ground_truth_total,
        "takip_tahmini": prediction_total,
        "IDTP": id_true_positive,
        "IDFP": id_false_positive,
        "IDFN": id_false_negative,
        "IDF1": round(idf1, 4) if idf1 is not None else None,
    }


def evaluate_hota_class(ground_truth_frames, prediction_frames, frame_indices, class_name,
                        iou_threshold):
    """Compute a single-class HOTA result using TrackEval's global alignment."""
    alignment_matches = Counter()
    gt_track_detections = Counter()
    pred_track_detections = Counter()
    gt_total = pred_total = 0
    frame_data = []
    for frame_index in frame_indices:
        truths = [obj for obj in ground_truth_frames.get(frame_index, [])
                  if obj["class_name"] == class_name]
        predictions = [obj for obj in prediction_frames.get(frame_index, [])
                       if obj["class_name"] == class_name]
        gt_total += len(truths)
        pred_total += len(predictions)
        for obj in truths:
            gt_track_detections[str(obj["track_id"])] += 1
        for obj in predictions:
            if obj.get("track_id") is not None:
                pred_track_detections[str(obj["track_id"])] += 1
        similarities = [
            [box_iou(gt["bbox_xyxy"], pred["bbox_xyxy"])
             if pred.get("track_id") is not None else 0.0 for pred in predictions]
            for gt in truths
        ]
        frame_data.append((truths, predictions, similarities))

        # TrackEval's alignment potential is the IoU-normalized similarity
        # accumulated across the full sequence, not a per-frame IoU match count.
        if truths and predictions:
            row_sums = [sum(row) for row in similarities]
            col_sums = [sum(similarities[row][col] for row in range(len(truths)))
                        for col in range(len(predictions))]
            for row, truth in enumerate(truths):
                for col, prediction in enumerate(predictions):
                    if prediction.get("track_id") is None:
                        continue
                    similarity = similarities[row][col]
                    denominator = row_sums[row] + col_sums[col] - similarity
                    if denominator > 0:
                        alignment_matches[(str(truth["track_id"]), str(prediction["track_id"]))] += (
                            similarity / denominator
                        )

    alignment = {}
    for (gt_id, pred_id), match_score in alignment_matches.items():
        union = gt_track_detections[gt_id] + pred_track_detections[pred_id] - match_score
        alignment[(gt_id, pred_id)] = match_score / union if union > 0 else 0.0

    true_positive = 0
    pair_matches = Counter()
    for truths, predictions, similarities in frame_data:
        if not truths or not predictions:
            continue
        scores = [[
            alignment.get((str(gt["track_id"]), str(pred["track_id"])), 0.0)
            * similarities[row][col]
            if pred.get("track_id") is not None else 0.0
            for col, pred in enumerate(predictions)
        ] for row, gt in enumerate(truths)]
        for row, col in maximum_weight_assignment(scores):
            if similarities[row][col] + 1e-12 < iou_threshold:
                continue
            true_positive += 1
            pair_matches[(str(truths[row]["track_id"]), str(predictions[col]["track_id"]))] += 1

    detection_accuracy = true_positive / (gt_total + pred_total - true_positive) if gt_total + pred_total - true_positive else 0.0
    association_sum = 0.0
    for (gt_id, pred_id), pair_count in pair_matches.items():
        union = gt_track_detections[gt_id] + pred_track_detections[pred_id] - pair_count
        if union:
            association_sum += pair_count * pair_count / union
    association_accuracy = association_sum / true_positive if true_positive else 0.0
    return {"HOTA": (detection_accuracy * association_accuracy) ** 0.5,
            "DetA": detection_accuracy, "AssA": association_accuracy,
            "TP": true_positive, "FP": pred_total - true_positive,
            "FN": gt_total - true_positive}


def evaluate_hota(ground_truth_frames, prediction_frames, frame_indices, class_names):
    """Average official-reference HOTA components over the 0.05..0.95 grid."""
    thresholds = [index / 100 for index in range(5, 100, 5)]
    per_class = {}
    for class_name in class_names:
        rows = [evaluate_hota_class(ground_truth_frames, prediction_frames, frame_indices,
                                   class_name, threshold) for threshold in thresholds]
        per_class[class_name] = {
            key: round(sum(row[key] for row in rows) / len(rows), 4)
            for key in ("HOTA", "DetA", "AssA")
        }
        per_class[class_name]["thresholds_iou_005_to_095"] = thresholds
    # The project reports the class-averaged multi-class result. Evaluating
    # classes independently prevents a box of the wrong class from matching.
    per_class["overall"] = {
        key: round(sum(per_class[name][key] for name in class_names) / len(class_names), 4)
        for key in ("HOTA", "DetA", "AssA")
    }
    per_class["overall"]["thresholds_iou_005_to_095"] = thresholds
    return {"metric": "HOTA", "per_class": per_class,
            "note": "TrackEval referansındaki küresel iz hizalaması kullanıldı; her sınıfta HOTA, DetA ve AssA 0.05–0.95 IoU eşiklerinde hesaplanıp ortalandı. Overall sınıf ortalamasıdır."}


def evaluate_tracking(ground_truth, predictions, iou_threshold=0.5):
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU eşiği 0 ile 1 arasında olmalı.")
    if ground_truth.get("frame_width") != predictions.get("frame_width") or ground_truth.get("frame_height") != predictions.get("frame_height"):
        raise ValueError("Referans ve tahmin görüntü boyutları aynı olmalı.")

    ground_truth_frames = {
        int(frame["frame_index"]): frame.get("objects", [])
        for frame in ground_truth.get("frames", [])
    }
    prediction_frames = {
        int(frame["frame_index"]): frame.get("objects", [])
        for frame in predictions.get("frames", [])
    }
    if not ground_truth_frames:
        raise ValueError("Yer-gerçeği dosyasında en az bir kare bulunmalı.")

    frame_indices = sorted(ground_truth_frames)
    class_names = ground_truth.get("evaluated_classes") or sorted(
        {
            item["class_name"]
            for objects in ground_truth_frames.values()
            for item in objects
        }
    )
    if not class_names:
        raise ValueError("Değerlendirilecek sınıf belirtilmemiş.")
    for frame in ground_truth.get("frames", []):
        for item in frame.get("objects", []):
            if item.get("track_id") is None or not item.get("class_name") or "bbox_xyxy" not in item:
                raise ValueError("Her referans nesnesinde track_id, class_name ve bbox_xyxy bulunmalı.")

    per_class = [
        evaluate_class(
            ground_truth_frames,
            prediction_frames,
            frame_indices,
            class_name,
            iou_threshold,
        )
        for class_name in class_names
    ]
    class_rows = [row for row in per_class]
    overall_totals = {
        key: sum(row[key] for row in class_rows)
        for key in ("yer_gercegi_tespit", "takip_tahmini", "IDTP", "IDFP", "IDFN")
    }
    denominator = 2 * overall_totals["IDTP"] + overall_totals["IDFP"] + overall_totals["IDFN"]
    overall = {
        "sinif": None,
        **overall_totals,
        "IDF1": round(2 * overall_totals["IDTP"] / denominator, 4) if denominator else None,
    }
    hota = evaluate_hota(ground_truth_frames, prediction_frames, frame_indices, class_names)
    return {
        "metric": "IDF1",
        "iou_threshold": iou_threshold,
        "annotated_frame_count": len(frame_indices),
        "frame_indices": frame_indices,
        "evaluated_classes": class_names,
        "overall": overall,
        "per_class": per_class,
        "hota": hota,
        "limitations": [
            "Yalnızca yer-gerçeği dosyasında listelenen kareleri ve sınıfları ölçer.",
            "Kareler arası ID eşleşmesi global en iyi atamayla hesaplanır; kutu eşleşmesi sınıf ve IoU eşiğine bağlıdır.",
            "Örnek küçük veya seçilmişse sonuç proje geneli takip başarısı değildir.",
        ],
    }


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", required=True, help="Elle etiketlenmiş kare/iz JSON dosyası")
    parser.add_argument("--predictions", required=True, help="Uygulamadan indirilen takip_tahminleri.json")
    parser.add_argument("--iou", type=float, default=0.5, help="Kutu eşleşme IoU eşiği (varsayılan: 0.50)")
    parser.add_argument("--output", help="Sonuç JSON dosyası; belirtilmezse ekrana yazılır")
    args = parser.parse_args()

    result = evaluate_tracking(
        load_json(args.ground_truth),
        load_json(args.predictions),
        iou_threshold=args.iou,
    )
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
