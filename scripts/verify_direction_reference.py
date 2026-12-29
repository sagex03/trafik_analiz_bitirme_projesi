"""Verify profile validation, camera rejection, UI import, and GPU report wiring.

Toy vectors are temporary software fixtures, not independent traffic labels.
The real held-out accuracy is in reference_flow_module_metrics.json.
"""
from copy import deepcopy
import hashlib
import json
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
from streamlit.testing.v1 import AppTest
from direction_reference import (build_direction_reference, parse_direction_reference,
    match_reference_scene, estimate_reference_wrong_way_events)
from evaluate_roundabout_tau_risk import load_app_helpers

ROOT=Path(__file__).resolve().parents[1]


def main():
    logging.disable(logging.WARNING)
    helpers=load_app_helpers()
    source=ROOT/'data/raw/traffic_video3.mp4'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    cap=cv2.VideoCapture(str(source));ok,frame=cap.read();cap.release();assert ok
    frames=[[{'track_id':str(j),'class_name':'car','bbox':[190+8*j+i*2/3,95,200+8*j+i*2/3,105]}
             for j in range(1,5)] for i in range(120)]
    profile=build_direction_reference(frames,30,1280,720,digest,'Software test only',frame=frame)
    encoded=json.dumps(profile).encode()
    assert parse_direction_reference(encoded)==profile
    assert match_reference_scene(profile,frame,'b'*64)['matched']
    cap=cv2.VideoCapture(str(ROOT/'data/raw/traffic_video4.mp4'));ok,other=cap.read();cap.release();assert ok
    assert not match_reference_scene(profile,other,'c'*64)['matched']
    moved=cv2.warpAffine(frame,cv2.getRotationMatrix2D((640,360),4,1),(1280,720))
    assert not match_reference_scene(profile,moved,'d'*64)['matched']
    for mutate in ('bad_vector','duplicate','bad_scene'):
        bad=deepcopy(profile)
        if mutate=='bad_vector':bad['cells'][0]['votes'][0][1]=float('nan')
        elif mutate=='duplicate':bad['cells'].append(deepcopy(bad['cells'][0]))
        else:bad['scene_features']['descriptors_base64']='invalid'
        try:parse_direction_reference(json.dumps(bad).encode())
        except ValueError:pass
        else:raise AssertionError(mutate)
    # Reused IDs across different videos must not remove valid reference votes.
    simple=deepcopy(profile);simple['source_width']=1920;simple['source_height']=1080;simple['scene_features']=None
    simple['cells']=[{'cell':[5,2],'votes':[[str(i),1.,0.] for i in range(1,5)]}]
    reverse=[[{'track_id':'1','class_name':'car','bbox':[354-i*2/3,145,364-i*2/3,155]}] for i in range(60)]
    assert estimate_reference_wrong_way_events(reverse,30,1080,simple,'b'*64)[0]
    assert not estimate_reference_wrong_way_events(reverse,30,1080,simple,digest)[0]
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
    assert not app.exception
    upload_label = "Bilgisayarınızdan bir video seçin"
    next(e for e in app.file_uploader if e.label == upload_label).set_value(
        (source.name, source.read_bytes(), "video/mp4")).run()
    uploader=next(e for e in app.file_uploader if e.label=='Kamera yön referansı (JSON)')
    uploader.set_value(('test_reference.json',encoded,'application/json')).run()
    assert not app.exception
    assert not next(e for e in app.button if e.label=='Tüm videoda nesne tespiti ve takibi yap').disabled
    other_source = ROOT / "data/raw/traffic_video4.mp4"
    next(e for e in app.file_uploader if e.label == upload_label).set_value(
        (other_source.name, other_source.read_bytes(), "video/mp4")).run()
    assert not app.exception
    assert next(e for e in app.button if e.label=='Tüm videoda nesne tespiti ve takibi yap').disabled
    next(e for e in app.file_uploader if e.label=='Kamera yön referansı (JSON)').set_value(None).run()
    assert not app.exception
    assert not next(e for e in app.button if e.label=='Tüm videoda nesne tespiti ve takibi yap').disabled
    app.session_state['processed_video']=b'old-result'
    app.session_state['video_summary']=[]
    next(e for e in app.file_uploader if e.label=='Kamera yön referansı (JSON)').set_value(('bad.json',b'{invalid','application/json')).run()
    assert not app.exception and 'processed_video' not in app.session_state
    next(e for e in app.file_uploader if e.label=='Kamera yön referansı (JSON)').set_value(None).run()
    class Progress:
        def progress(self,*args,**kwargs):pass
    with TemporaryDirectory(prefix='direction-reference-check-') as folder:
        path=Path(folder)/'clip.mp4';cap=cv2.VideoCapture(str(source));writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),30,(1280,720))
        for _ in range(30):
            ok,image=cap.read();assert ok;writer.write(image)
        cap.release();writer.release()
        result=helpers['detect_full_video'](helpers['LocalVideo'](path),helpers['load_detector']('yolo26s.pt'),Progress(),direction_reference=profile)
        predictions=result[17];config=predictions['direction_reference_configuration']
        assert config['mode']=='camera_reference' and config['scene_match']['matched']
        assert result[13]==len(predictions['frames'])==30
        report_results={'direction_reference_configuration':config,'risk_coordinate_configuration':predictions['risk_coordinate_configuration'],
            'processed_frames':result[13],'processed_device':'NVIDIA GeForce RTX 2050',
            'analysis_elapsed_seconds':result[15],'end_to_end_fps':result[16],
            'risk_events':predictions['risk_events'],'event_candidates':predictions['event_candidates'],
            'video_summary':result[1],'flow_summary':result[2],'density_summary':result[3],'average_density':result[5],
            'lane_density_summary':result[6],'motion_summary':result[8],'sudden_stop_events':result[9],
            'wrong_way_events':result[10],'wrong_way_diagnostics':result[11],'risk_summary':result[12]}
        report=helpers['build_analysis_report']('clip.mp4',hashlib.sha256(path.read_bytes()).hexdigest(),{'width':1280,'height':720,'fps':30,'duration':1},report_results,{})
        assert report['analiz']['ters_yon_referansi']==config
    check={'status':'passed','scope':'Software/GPU integration; toy vectors are not real accuracy evidence',
        'different_camera_rejected':True,'moved_camera_rejected':True,'reused_id_namespace_checked':True,
        'invalid_profiles_rejected':True,'actual_streamlit_import_and_remove_passed':True,
        'gpu_frames':30,'profile_configuration_in_report':True}
    (ROOT/'data/evaluation/ota_risk/reference_ui_gpu_check.json').write_text(json.dumps(check,indent=2)+'\n')
    print(json.dumps(check))


if __name__=='__main__':main()
