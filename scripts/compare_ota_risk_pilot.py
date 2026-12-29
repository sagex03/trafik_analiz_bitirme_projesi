"""Compare frozen risk outputs under fixed, clearly named operating points."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from evaluate_ota_risk_pilot import evaluate_actor_scoped_events, summarize, TASK_LABELS

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT/"data/evaluation/ota_risk"


def main():
    runs = {name:json.loads((DIRECTORY/f"{name}_metrics.json").read_text())
            for name in ("baseline","normalized","local_flow")}
    app_sha256=hashlib.sha256((ROOT/"app.py").read_bytes()).hexdigest()
    risk_events_sha256=hashlib.sha256((ROOT/"risk_events.py").read_bytes()).hexdigest()
    normalized_sha256=hashlib.sha256((DIRECTORY/"normalized_metrics.json").read_bytes()).hexdigest()
    if runs["normalized"].get("app_sha256")!=app_sha256:
        raise RuntimeError("Güncel uygulama için OTA normalleştirilmiş ölçümünü yeniden çalıştırın.")
    if runs["normalized"].get("risk_events_sha256")!=risk_events_sha256:
        raise RuntimeError("Güncel risk olay kuralı için OTA ölçümünü yeniden çalıştırın.")
    totals={}
    for name,run in runs.items():
        totals[name]={}
        for size in ("180","1080"):
            totals[name][size]={}
            for setting,threshold,tiou in (("strict_60_temporal_iou_0.1",60,0.1),
                                          ("app_30_temporal_iou_0.1",30,0.1),
                                          ("app_30_event_overlap",30,None)):
                counts={task:Counter() for task in TASK_LABELS}
                for case in run["windows"]:
                    manifest=json.loads((DIRECTORY/(case["scene"]+"_manifest.json")).read_text())
                    window=manifest["windows"][case["window"]]
                    rows=json.loads((ROOT/window["file"]).read_text())
                    origin=rows[0]["timestamp"]
                    end=origin+case["sizes"][size]["frame_count"]*100
                    scores=evaluate_actor_scoped_events(window["source_labels"],case["sizes"][size]["events"],origin,end,threshold,tiou)
                    for task,score in scores.items():
                        counts[task].update({k:score[k] for k in ("TP","FP","FN")})
                totals[name][size][setting]={task:summarize(counts[task]["TP"],counts[task]["FP"],counts[task]["FN"]) for task in TASK_LABELS}
    assert totals["normalized"]["180"]==totals["normalized"]["1080"]
    def signatures(events):
        return sorted((e["event_type"],tuple(sorted(e["track_ids"])),e["start_seconds"],
                       e["end_seconds"],e.get("peak_score")) for e in events)
    legacy_signatures_match=True
    for before,after in zip(runs["baseline"]["windows"],runs["normalized"]["windows"]):
        assert (before["scene"],before["window"])==(after["scene"],after["window"])
        assert signatures(after["sizes"]["180"]["events"])==signatures(after["sizes"]["1080"]["events"])
        legacy_signatures_match &= (signatures(before["sizes"]["1080"]["events"])
                                    ==signatures(after["sizes"]["1080"]["events"]))
    source=json.loads((DIRECTORY/"source.json").read_text())
    manifests=[json.loads(p.read_text()) for p in DIRECTORY.glob('*_manifest.json')]
    windows=[w for m in manifests for w in m["windows"]]
    original_targets=Counter(r["label"] for m in manifests for r in m["source_labels"] if r["label"] in (19,22,23,30))
    result={"status":"completed diagnostic; not acceptance approval","source":source,
        "window_count":len(windows),"normal_contexts":sum(w["selection"].startswith('fixed evenly') for w in windows),
        "source_target_events":dict(original_targets),
        "source_frame_records":sum(w["frame_count"] for w in windows),
        "source_duration_seconds":sum((w["last_timestamp"]-w["first_timestamp"]+100)/1000 for w in windows),
        "frame_height_invariance_verified":True,
        "1080p_legacy_results_preserved":bool(legacy_signatures_match and totals["normalized"]["1080"]==totals["baseline"]["1080"]),
        "normalized_source_app_sha256":app_sha256,
        "normalized_source_risk_events_sha256":risk_events_sha256,
        "normalized_metrics_sha256":normalized_sha256,
        "event_identity_time_score_signatures_compared":True,
        "local_flow_promoted":False,
        "local_flow_rejection":"Historical trial missed all seven wrong-way references; 30 unmatched versus 31 in its historical baseline. Not promoted.",
        "operating_points":totals,
        "metric_definitions":{
            "strict_60_temporal_iou_0.1":"Prior independent-review widget's default threshold; actor membership and interval IoU>=0.1",
            "app_30_temporal_iou_0.1":"Application candidate threshold30; actor membership and interval IoU>=0.1",
            "app_30_event_overlap":"Application threshold30; alarm overlaps the annotated actor event at least once; not interval segmentation quality"},
        "limitations":["The source was manually labelled after model-ranked candidate selection, so unlabelled anomalies may remain.",
            "FP/precision/F1 use the publisher's unlabelled-normal assumption and are approximate; not exhaustive human acceptance.",
            "Only offending-actor identity is supplied; the other party of a pair is unverified.",
            "Strong sudden braking is a proxy, not ground truth for coming to a complete stop.",
            "Provider YOLOv8 inputs; not our detector/tracker's end-to-end accuracy.",
            "Settings are fixed application/review settings, not a parameter sweep or tuned test threshold."]}
    (DIRECTORY/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ("window_count","normal_contexts","source_target_events","source_frame_records","source_duration_seconds")},ensure_ascii=False))
    print(json.dumps(totals["normalized"]["1080"],ensure_ascii=False))


if __name__=='__main__':main()
