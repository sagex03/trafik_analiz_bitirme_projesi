"""Frozen actor/time risk-rule benchmark on independent OTA event annotations.

Provider YOLOv8 tracks are inputs. This is not our YOLO26/ByteTrack pipeline's
end-to-end F1. A reference names the offending actor, not its interaction partner.
Strong-braking labels are an explicitly named proxy for the sudden-stop rule.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_roundabout_tau_risk import load_app_helpers
from risk_events import extract_risk_events, collect_risk_candidates

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/evaluation/ota_risk"
CLASSES = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
TASK_LABELS = {"dangerous_interaction": {18, 19}, "wrong_way": {22, 23}, "strong_braking_proxy": {30}}
TASK_PREDICTIONS = {"dangerous_interaction": "approach", "wrong_way": "wrong_way", "strong_braking_proxy": "sudden_stop"}


def summarize(tp, fp, fn):
    return {"TP": tp, "FP": fp, "FN": fn,
            "precision": tp/(tp+fp) if tp+fp else None,
            "recall": tp/(tp+fn) if tp+fn else None,
            "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}


def evaluate_actor_scoped_events(labels, predictions, start_ms, end_ms, threshold=60, tiou=0.1):
    """Maximum-cardinality 1:1 actor-membership/time matching, with FP/FN.

    Does not invent the unannotated second party of a dangerous interaction.
    A pair prediction is compatible if it contains the source offending actor.
    Detection/tracking artifacts labelled -1 are excluded using time+identity.
    """
    def interval(label):
        return (max(start_ms, label["start_timestamp"])-start_ms)/1000, (min(end_ms, label["end_timestamp"])-start_ms)/1000
    ignored = [r for r in labels if r["label"] == -1]
    result = {}
    for task, source_ids in TASK_LABELS.items():
        truth = [r for r in labels if r["label"] in source_ids]
        eligible, ignored_count = [], 0
        for event in predictions:
            if event["event_type"] != TASK_PREDICTIONS[task]:
                continue
            if event["event_type"] == "approach" and event["peak_score"] < threshold:
                continue
            a, b = max(0, event["start_seconds"]), min((end_ms-start_ms)/1000, event["end_seconds"])
            if a >= b:
                continue
            if any(r["object_id"] in event["track_ids"] and max(a, interval(r)[0]) < min(b, interval(r)[1]) for r in ignored):
                ignored_count += 1
                continue
            eligible.append({**event, "start_seconds": a, "end_seconds": b})
        edges = []
        for event in eligible:
            a, b = event["start_seconds"], event["end_seconds"]
            choices = []
            for index, reference in enumerate(truth):
                ga, gb = interval(reference)
                overlap = max(0, min(b, gb)-max(a, ga))
                union = max(b, gb)-min(a, ga)
                timing_matches = overlap > 0 if tiou is None else union > 0 and overlap/union >= tiou
                if reference["object_id"] in event["track_ids"] and timing_matches:
                    choices.append(index)
            edges.append(choices)
        matched = {}
        def augment(index, seen):
            for target in edges[index]:
                if target in seen:
                    continue
                seen.add(target)
                if target not in matched or augment(matched[target], seen):
                    matched[target] = index
                    return True
            return False
        for index in range(len(eligible)):
            augment(index, set())
        tp = len(matched)
        result[task] = {**summarize(tp, len(eligible)-tp, len(truth)-tp),
                        "source_label_ids": sorted(source_ids),
                        "ignored_artifact_predictions": ignored_count,
                        "matched_source_actors": [truth[i]["object_id"] for i in sorted(matched)]}
    return result


def input_frames(rows, width, height):
    origin = rows[0]["timestamp"]
    frames = [[] for _ in range(round((rows[-1]["timestamp"]-origin)/100)+1)]
    end = origin+len(frames)*100
    selected = {}
    for row in rows:
        index = round((row["timestamp"]-origin)/100)
        if not 0 <= index < len(frames):
            raise ValueError("Invalid source timestamp grid index")
        # Source timestamps drift ~100-200 ms per minute with small jitter.
        # Retain the observation nearest each 100-ms grid time; report collisions.
        previous = selected.get(index)
        if previous is None or abs(row["timestamp"]-(origin+index*100)) < abs(previous["timestamp"]-(origin+index*100)):
            selected[index] = row
    for index, row in selected.items():
        for box in row["detections"]:
            if box["class_id"] not in CLASSES:
                continue
            x1, y1, x2, y2 = box["boundingbox"]
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                continue
            frames[index].append({"track_id": box["object_id"], "class_name": CLASSES[box["class_id"]],
                "bbox": [x1*width, y1*height, x2*width, y2*height], "confidence": box["confidence"]})
    gaps = [b["timestamp"]-a["timestamp"] for a, b in zip(rows, rows[1:])]
    if not 95 <= statistics.median(gaps) <= 105:
        raise ValueError("Expected nominal 10-Hz timestamp sampling")
    return frames, origin, end, {"median_interval_ms": statistics.median(gaps),
        "largest_interval_ms": max(gaps), "missing_grid_frames": len(frames)-len(selected),
        "discarded_duplicate_grid_rows":len(rows)-len(selected),
        "max_grid_alignment_error_ms":max(abs(r["timestamp"]-(origin+i*100)) for i,r in selected.items()),
        "resampling":"Nearest source observation on 100-ms grid; no interpolation of labels or missing boxes"}


def run_rules(helpers, frames, height, normalized, local_flow=False):
    parameters = {"frame_height": height} if normalized else {}
    _, series = helpers["estimate_approach_risks"](frames, 10, score_threshold=30, include_diagnostics=True, **parameters)
    approaches = extract_risk_events(series, 10)
    stops = helpers["estimate_sudden_stop_events"](frames, 10, **parameters)
    wrong_function = "estimate_local_wrong_way_events" if local_flow else "estimate_wrong_way_events"
    wrong, _ = helpers[wrong_function](frames, 10, height*16/9*0.45, **parameters)
    return collect_risk_candidates(approaches, stops, wrong)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normalized", action="store_true", help="Use frame-height-aware risk rules")
    parser.add_argument("--local-flow", action="store_true", help="Evaluate the local leave-one-track-out flow rule")
    args = parser.parse_args()
    if args.local_flow:
        args.normalized=True
    helpers = load_app_helpers()
    if args.local_flow:
        candidate = json.loads((DIRECTORY/"rejected_local_flow_functions.json").read_text())
        tree = ast.parse(candidate["function"])
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "estimate_local_wrong_way_events":
            raise ValueError("Unexpected rejected experiment snapshot")
        exec(compile(tree,"rejected_local_flow_functions.json","exec"),helpers)
    baseline_sha = None
    if not args.normalized:
        baseline = json.loads((DIRECTORY/"baseline_risk_functions.json").read_text())
        baseline_sha = baseline["app_sha256"]
        for name, source in baseline["functions"].items():
            tree = ast.parse(source)
            if name not in {"estimate_approach_risks", "estimate_wrong_way_events", "estimate_sudden_stop_events"} or len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
                raise ValueError("Unexpected baseline snapshot")
            exec(compile(tree, "baseline_risk_functions.json", "exec"), helpers)
    manifests = [json.loads(p.read_text()) for p in sorted(DIRECTORY.glob("*_manifest.json"))]
    if len(manifests) != 2:
        raise ValueError("Both frozen source manifests required")
    all_results = []
    totals = {str(height): {task: Counter() for task in TASK_LABELS} for height in (180, 1080)}
    for manifest in manifests:
        for wi, window in enumerate(manifest["windows"]):
            rows = json.loads((ROOT/window["file"]).read_text())
            case = {"scene":manifest["scene"],"window":wi,"file":window["file"],"sizes":{}}
            for height in (180,1080):
                frames,origin,end,timing = input_frames(rows,round(height*16/9),height)
                events = run_rules(helpers,frames,height,args.normalized,args.local_flow)
                labels = [r for r in window["source_labels"] if r["start_timestamp"] < end and r["end_timestamp"] > origin]
                scores = evaluate_actor_scoped_events(labels,events,origin,end)
                case["sizes"][str(height)]={"frame_count":len(frames),"time_grid":timing,
                    "scores":scores,"candidate_counts":dict(Counter(e["event_type"] for e in events)),"events":events}
                for task, score in scores.items():
                    totals[str(height)][task].update({k:score[k] for k in ("TP","FP","FN")})
            all_results.append(case)
            print(f"{manifest['scene']}: evaluated window {wi+1}/{len(manifest['windows'])}",flush=True)
    summary = {size:{task:summarize(**{k.lower():counts[k] for k in ("TP","FP","FN")})
                    for task,counts in tasks.items()} for size,tasks in totals.items()}
    result = {"status":"complete frozen pilot",
        "scope":"Actor-membership and temporal-IoU event matching on provided YOLOv8 trajectories",
        "end_to_end_application_metric":False,"full_pair_identity_metric":False,
        "strong_braking_is_complete_stop_ground_truth":False,
        "approach_score_threshold":60,"temporal_iou":0.1,"nominal_timestamp_grid_hz":10,
        "frame_height_aware_rules":args.normalized,
        "wrong_way_flow_mode":"local" if args.local_flow else "global_two_image_halves",
        "app_sha256":hashlib.sha256((ROOT/"app.py").read_bytes()).hexdigest(),
        "risk_events_sha256":hashlib.sha256((ROOT/"risk_events.py").read_bytes()).hexdigest(),
        "baseline_app_sha256":baseline_sha,
        "source":json.loads((DIRECTORY/"source.json").read_text()),"window_count":len(all_results),
        "summary":summary,"windows":all_results,
        "limitations":["Human event labels are independent; input boxes/IDs/geo-mapping are provider model estimates.",
            "Source labels come from manual review of a model-ranked candidate pool, not exhaustive full-video review; precision/FP are approximate.",
            "A dangerous interaction reference names only one actor. Partner identity correctness is not established.",
            "Labels 18/19 cover dangerous cut-off/almost collision; label30 is strong braking, not verified complete stop.",
            "Event-enriched bounded contexts and fixed normal windows do not establish continuous-stream real-world precision.",
            "10-Hz source samples have millisecond jitter and occasional gaps, recorded on an explicit nearest 100-ms grid."]}
    variant = "local_flow" if args.local_flow else "normalized" if args.normalized else "baseline"
    filename = f"{variant}_metrics.json"
    (DIRECTORY/filename).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"window_count":len(all_results),"summary":summary},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
