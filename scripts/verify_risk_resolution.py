"""Check that isotropic image resizing cannot alone change the risk decision.

Includes approaching vs safely passing vehicles, a stop and counterflow traffic.
The scenarios test coordinate semantics; they are not real-world risk accuracy.
"""
from copy import deepcopy
import json
from pathlib import Path

from evaluate_roundabout_tau_risk import load_app_helpers
from evaluate_ota_risk_pilot import evaluate_actor_scoped_events

ROOT = Path(__file__).resolve().parents[1]


def resize(frames, factor):
    result = deepcopy(frames)
    for frame in result:
        for item in frame:
            item["bbox"] = [x*factor for x in item["bbox"]]
    return result


def main():
    h = load_app_helpers()
    def box(identity,x,y,height=10):
        return {"track_id":identity,"class_name":"car","bbox":[x-5,y-height/2,x+5,y+height/2]}
    near = [[box(1,100+10*i/30,100),box(2,140-10*i/30,102)] for i in range(90)]
    safe = [[box(1,100+10*i/30,100),box(2,140-10*i/30,118)] for i in range(90)]
    stop = [[box(1,100+25*min(i/30,2),100)] for i in range(180)]
    flow = [[box(j,100+j*40+(20 if j<5 else -20)*i/30,100+j*25)
             for j in range(1,6)] for i in range(90)]
    records=[]
    for height in (180,360,720,1080,2160):
        factor=height/1080
        counts={}
        for name,frames in (("approaching",near),("safe_passing",safe)):
            rows=h["estimate_approach_risks"](resize(frames,factor),30,frame_height=height)
            counts[name]=len(rows)
        counts["stop"]=len(h["estimate_sudden_stop_events"](resize(stop,factor),30,frame_height=height))
        wrong,_=h["estimate_wrong_way_events"](resize(flow,factor),30,960*factor,frame_height=height)
        counts["wrong_way"]=[row["Takip ID"] for row in wrong]
        assert counts["approaching"] and not counts["safe_passing"] and counts["stop"] and counts["wrong_way"]==[5],counts
        if records:
            assert counts==records[0]["counts"],(height,counts,records[0])
        records.append({"height":height,"counts":counts})
    old_safe=h["estimate_approach_risks"](resize(safe,1/6),30)
    assert old_safe, "Expected the legacy fixed-20px false alert at 180p"
    for height in (0,-1,float('nan'),float('inf')):
        try:h["risk_pixel_scale"](height)
        except ValueError:pass
        else:raise AssertionError("Invalid image height accepted")
    # The scoped matcher must count a missed annotated event and duplicate alarm.
    labels=[{"object_id":"a","label":19,"start_timestamp":1000,"end_timestamp":2000},
            {"object_id":"missed","label":23,"start_timestamp":1000,"end_timestamp":2000}]
    prediction={"event_type":"approach","track_ids":["a","unannotated-partner"],"start_seconds":1,"end_seconds":2,"peak_score":80}
    scores=evaluate_actor_scoped_events(labels,[prediction,deepcopy(prediction)],0,3000)
    assert scores["dangerous_interaction"]["TP"]==1 and scores["dangerous_interaction"]["FP"]==1
    assert scores["wrong_way"]["FN"]==1
    result={"status":"passed","resolutions":records,"legacy_low_resolution_false_alert_reproduced":True,
            "actor_matcher_duplicate_FP_and_missed_FN_checked":True,
            "note":"Coordinate and matcher correctness; real OTA proxy metrics are separate evidence."}
    path=ROOT/"data/evaluation/ota_risk/resolution_unit_check.json"
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
