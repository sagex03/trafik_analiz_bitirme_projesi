"""Evaluate a spatial flow reference fitted to separate normal-context windows.

The first three fixed normal contexts per camera calibrate the reference.
All annotated event windows and the remaining normal contexts are held out.
No risk labels, test vectors or threshold search enter reference fitting.
"""
from collections import Counter
import ast
import argparse
import hashlib
import json
from pathlib import Path

from evaluate_roundabout_tau_risk import load_app_helpers
from evaluate_ota_risk_pilot import input_frames, evaluate_actor_scoped_events, summarize
from direction_reference import build_direction_reference, estimate_reference_wrong_way_events

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT/"data/evaluation/ota_risk"


def load_candidate(helpers):
    original=json.loads((DIRECTORY/"rejected_local_flow_functions.json").read_text())["function"]
    source=original.replace("def estimate_local_wrong_way_events(","def estimate_reference_flow_wrong_way_events(",1)
    source=source.replace("opposite_cosine=-0.75, frame_height=None,", "opposite_cosine=-0.75, frame_height=None, reference_frames=None,",1)
    source=source.replace("    tracks = {}\n", "    primary_length = len(detections_by_frame)\n    reference_start = primary_length + max(1, round(fps))\n    combined_frames = detections_by_frame + ([[] for _ in range(max(1, round(fps)))] + reference_frames if reference_frames is not None else [])\n    tracks = {}\n",1)
    source=source.replace("enumerate(detections_by_frame)","enumerate(combined_frames)",1)
    source=source.replace("            votes.setdefault(cell,{}).setdefault(identity,[]).append(direction)","            if reference_frames is None or current['frame'] >= reference_start:\n                votes.setdefault(cell,{}).setdefault(identity,[]).append(direction)",1)
    source=source.replace("    for identity, points in samples.items():\n", "    for identity, points in samples.items():\n        points = [point for point in points if point['frame'] < primary_length]\n",1)
    tree=ast.parse(source)
    assert len(tree.body)==1 and tree.body[0].name=="estimate_reference_flow_wrong_way_events"
    exec(compile(tree,"reference_flow_candidate","exec"),helpers)
    return helpers["estimate_reference_flow_wrong_way_events"],source


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--module',action='store_true',help='Verify the production module and resolution invariance')
    args=parser.parse_args()
    helpers=load_app_helpers()
    candidate,source=load_candidate(helpers)
    frozen_bytes=(DIRECTORY/"normalized_metrics.json").read_bytes()
    frozen=json.loads(frozen_bytes)
    by_window={(case["scene"],case["window"]):case for case in frozen["windows"]}
    totals={mode:Counter() for mode in ("baseline_iou","reference_iou","baseline_overlap","reference_overlap")}
    scenes=[]
    results=[]
    for path in sorted(DIRECTORY.glob('*_manifest.json')):
        manifest=json.loads(path.read_text())
        normal=[i for i,w in enumerate(manifest["windows"]) if w["selection"].startswith("fixed evenly")]
        calibration=normal[:3]
        assert len(calibration)==3
        reference=[]
        calibration_ranges=[]
        for index in calibration:
            window=manifest["windows"][index]
            assert not window["source_labels"], "Calibration context unexpectedly has source anomaly labels"
            rows=json.loads((ROOT/window["file"]).read_text())
            frames,start,end,_=input_frames(rows,1920,1080)
            calibration_ranges.append((start,end))
            reference.extend(frames)
            reference.extend([[] for _ in range(10)])
        scenes.append({"scene":manifest["scene"],"calibration_windows":calibration,
                       "calibration_frame_slots":len(reference),"ranges_ms":calibration_ranges})
        profile=None
        if args.module:
            signature=hashlib.sha256(''.join(manifest['windows'][i]['sha256'] for i in calibration).encode()).hexdigest()
            profile=build_direction_reference(reference,10,1920,1080,signature,manifest['scene'],model_name='provider_YOLOv8')
            (DIRECTORY/(manifest['scene']+'_flow_reference.json')).write_text(json.dumps(profile,indent=2)+'\n')
        for index,window in enumerate(manifest["windows"]):
            if index in calibration:
                continue
            rows=json.loads((ROOT/window["file"]).read_text())
            frames,start,end,timing=input_frames(rows,1920,1080)
            assert not any(a<end and b>start for a,b in calibration_ranges)
            if args.module:
                wrong,diagnostics=estimate_reference_wrong_way_events(frames,10,1080,profile,window['sha256'])
                small,_,_,_=input_frames(rows,320,180)
                small_wrong,_=estimate_reference_wrong_way_events(small,10,180,profile,window['sha256'])
                def signature(events):return [(r['Takip ID'],r['Başlangıç (sn)'],r['Bitiş (sn)']) for r in events]
                assert signature(wrong)==signature(small_wrong),'Direction reference changed with image scale'
            else:
                wrong,diagnostics=candidate(frames,10,864,frame_height=1080,reference_frames=reference)
            predicted=[{"event_type":"wrong_way","track_ids":[str(r["Takip ID"])],
                        "start_seconds":r["Başlangıç (sn)"],"end_seconds":r["Bitiş (sn)"]} for r in wrong]
            baseline=[e for e in by_window[(manifest["scene"],index)]["sizes"]["1080"]["events"] if e["event_type"]=="wrong_way"]
            scores={}
            for name,events,tiou in (("baseline_iou",baseline,0.1),("reference_iou",predicted,0.1),
                                      ("baseline_overlap",baseline,None),("reference_overlap",predicted,None)):
                score=evaluate_actor_scoped_events(window["source_labels"],events,start,end,30,tiou)["wrong_way"]
                totals[name].update({k:score[k] for k in ("TP","FP","FN")})
                scores[name]=score
            results.append({"scene":manifest["scene"],"window":index,"scores":scores,
                            "candidate_events":predicted,"diagnostics":diagnostics})
        print(manifest["scene"],"calibration",calibration,"evaluated",len(manifest["windows"])-len(calibration),flush=True)
    summary={k:summarize(v["TP"],v["FP"],v["FN"]) for k,v in totals.items()}
    output={"scope":"Separate camera-reference calibration; held-out actor/time partial-label diagnostic",
            "baseline_metrics_sha256":hashlib.sha256(frozen_bytes).hexdigest(),
            "source_exhaustive":False,"calibration_test_time_overlap":False,
            "risk_labels_used_to_fit_vectors":False,"threshold_search_performed":False,
            "calibration":scenes,"holdout_windows":len(results),"summary":summary,
            "function":source if not args.module else None,"windows":results,"promoted":False,
            "production_module":args.module,"frame_height_invariance_checked":args.module}
    (DIRECTORY/("reference_flow_module_metrics.json" if args.module else "reference_flow_metrics.json")).write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
