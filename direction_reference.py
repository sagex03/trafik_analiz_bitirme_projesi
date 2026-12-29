"""Camera-bound local flow references learned from observed normal traffic.

Reference vectors describe observed traffic, not independently surveyed legal
directions. Individual source tracks have one vote per spatial cell.
"""
import base64
from bisect import bisect_right
from collections import defaultdict
import math
import re
import json

import cv2
import numpy as np

VEHICLES={"car","truck","bus","motorcycle"}
MAX_PROFILE_BYTES=2_000_000


def _samples(frames, fps, height):
    scale=1080/height
    tracks=defaultdict(list)
    for index,items in enumerate(frames):
        for item in items:
            if item.get("track_id") is None or item["class_name"] not in VEHICLES or item.get("interpolated"):
                continue
            x1,y1,x2,y2=item["bbox"]
            tracks[str(item["track_id"])].append({"frame":index,"center":((x1+x2)*scale/2,(y1+y2)*scale/2),
                                                 "class_name":item["class_name"]})
    desired,max_gap=max(1,round(fps*.4)),max(1,round(fps*.6))
    for identity,observations in tracks.items():
        indices=[r["frame"] for r in observations]
        for i,row in enumerate(observations):
            j=bisect_right(indices,row["frame"]-desired,0,i)-1
            if j<0:continue
            previous=observations[j];gap=row["frame"]-previous["frame"]
            if gap>max_gap:continue
            dx,dy=row["center"][0]-previous["center"][0],row["center"][1]-previous["center"][1]
            distance=math.hypot(dx,dy)
            if distance*fps/gap<12:continue
            yield identity,{**row,"direction":(dx/distance,dy/distance),
                            "cell":(int(row["center"][0]//60),int(row["center"][1]//60))}


def scene_features(frame):
    height,width=frame.shape[:2]
    image=cv2.resize(frame,(640,round(640*height/width)))
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    points,descriptors=cv2.ORB_create(nfeatures=500).detectAndCompute(gray,None)
    if descriptors is None or len(points)<30:
        raise ValueError("Bu karede kamera eşleştirmesi için yeterli sabit görsel ayrıntı yok.")
    return {"width":gray.shape[1],"height":gray.shape[0],
            "points":[list(p.pt) for p in points],
            "descriptors_base64":base64.b64encode(descriptors.tobytes()).decode("ascii")}


def build_direction_reference(frames,fps,width,height,video_sha256,name,frame=None,model_name=None,identity_namespace=None):
    if fps<=0 or width<=0 or height<=0 or not math.isfinite(fps):
        raise ValueError("Referans video boyutu ve kare hızı geçersiz.")
    votes=defaultdict(lambda:defaultdict(list))
    for identity,row in _samples(frames,fps,height):
        votes[row["cell"]][identity].append(row["direction"])
    cells=[]
    for cell,identities in sorted(votes.items()):
        entries=[]
        for identity,directions in identities.items():
            if len(directions)<2:continue
            dx,dy=sum(d[0] for d in directions),sum(d[1] for d in directions)
            length=math.hypot(dx,dy)
            if length/len(directions)>=.7:
                entries.append([identity,dx/length,dy/length])
        if entries:
            cells.append({"cell":list(cell),"votes":entries[:200]})
    if not any(len(cell["votes"])>=4 for cell in cells):
        raise ValueError("Yerel yön için en az dört farklı araçla desteklenen bölge yok. Daha uzun bir normal trafik kaydı kullanın.")
    result={"schema_version":1,"kind":"camera_direction_reference","camera_name":str(name).strip()[:80],
        "source_video_sha256":video_sha256,"source_width":int(width),"source_height":int(height),
        "source_fps":float(fps),"source_frames":len(frames),"source_model":model_name,
        "source_identity_namespace":identity_namespace,
        "cell_size_reference_pixels":60,"reference_height":1080,
        "reference_kind":"observed_normal_flow","legal_road_direction_verified":False,
        "scene_features":scene_features(frame) if frame is not None else None,"cells":cells}
    return validate_direction_reference(result)


def parse_direction_reference(data):
    if not isinstance(data,bytes) or len(data)>MAX_PROFILE_BYTES:
        raise ValueError("Kamera referansı en fazla 2 MB'lık JSON dosyası olmalı.")
    try:profile=json.loads(data.decode("utf-8-sig"))
    except (ValueError,UnicodeError) as error:raise ValueError("Kamera referansı geçerli UTF-8 JSON değil.") from error
    return validate_direction_reference(profile,require_scene=True)


def validate_direction_reference(profile,require_scene=False):
    if not isinstance(profile,dict) or type(profile.get("schema_version")) is not int or profile.get("schema_version")!=1 or profile.get("kind")!="camera_direction_reference":
        raise ValueError("Desteklenmeyen kamera yön referansı biçimi.")
    if not isinstance(profile.get("camera_name"),str) or not 1<=len(profile["camera_name"])<=80:
        raise ValueError("Referansın kamera adı eksik/geçersiz.")
    if not isinstance(profile.get("source_video_sha256"),str) or not re.fullmatch('[0-9a-f]{64}',profile["source_video_sha256"]):
        raise ValueError("Referansın kaynak video kimliği geçersiz.")
    for key in ("source_width","source_height","source_frames"):
        value=profile.get(key)
        if isinstance(value,bool) or not isinstance(value,int) or not 1<=value<=1_000_000:
            raise ValueError("Referans video boyutu/kare sayısı geçersiz.")
    if not .2<=profile["source_width"]/profile["source_height"]<=5:
        raise ValueError("Referans en-boy oranı desteklenmiyor.")
    namespace=profile.get("source_identity_namespace")
    if namespace is not None and (not isinstance(namespace,str) or not re.fullmatch('[0-9a-f]{64}',namespace)):
        raise ValueError("Referans kimlik uzayı geçersiz.")
    fps=profile.get("source_fps")
    if isinstance(fps,bool) or not isinstance(fps,(int,float)) or not math.isfinite(fps) or not 0<fps<=1000:
        raise ValueError("Referans kare hızı geçersiz.")
    if profile.get("reference_height")!=1080 or profile.get("cell_size_reference_pixels")!=60:
        raise ValueError("Referans koordinat ölçeği desteklenmiyor.")
    if profile.get("reference_kind")!="observed_normal_flow" or profile.get("legal_road_direction_verified") is not False:
        raise ValueError("Bu referans gözlenen normal akıştır; yasal yol yönü doğrulaması olarak kullanılamaz.")
    cells=profile.get("cells")
    if not isinstance(cells,list) or not 1<=len(cells)<=1800:
        raise ValueError("Referans bölge sayısı geçersiz.")
    seen=set()
    columns=math.ceil(profile["source_width"]*18/profile["source_height"])
    for row in cells:
        if not isinstance(row,dict):raise ValueError("Geçersiz referans hücresi.")
        cell=row.get("cell")
        if not isinstance(cell,list) or len(cell)!=2 or any(isinstance(v,bool) or not isinstance(v,int) for v in cell):
            raise ValueError("Geçersiz hücre koordinatı.")
        if not 0<=cell[0]<columns or not 0<=cell[1]<18 or tuple(cell) in seen:
            raise ValueError("Tekrarlanan veya görüntü dışındaki referans hücresi.")
        seen.add(tuple(cell))
        votes=row.get("votes")
        if not isinstance(votes,list) or not 1<=len(votes)<=200:raise ValueError("Referans oy sayısı geçersiz.")
        identities=set()
        for vote in votes:
            if not isinstance(vote,list) or len(vote)!=3 or not isinstance(vote[0],str) or not 1<=len(vote[0])<=128 or vote[0] in identities:
                raise ValueError("Referans iz kimliği geçersiz veya tekrarlanıyor.")
            identities.add(vote[0])
            if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in vote[1:]) or abs(math.hypot(*vote[1:])-1)>.001:
                raise ValueError("Referans yönü sonlu birim vektör olmalı.")
    features=profile.get("scene_features")
    if require_scene and not features:
        raise ValueError("Bu dosyada kamera görüntüsünü doğrulayacak görsel referans bulunmuyor.")
    if features is not None:
        try:
            points=np.asarray(features["points"],dtype=float)
            data=base64.b64decode(features["descriptors_base64"],validate=True)
            valid=(points.ndim==2 and points.shape[1]==2 and 30<=len(points)<=500 and np.isfinite(points).all()
                   and features["width"]==640 and features["height"]==round(640*profile["source_height"]/profile["source_width"])
                   and len(data)==len(points)*32 and np.all(points>=0)
                   and np.all(points[:,0]<640) and np.all(points[:,1]<features["height"]))
        except (KeyError,TypeError,ValueError):valid=False
        if not valid:raise ValueError("Kamera görsel referansı geçersiz.")
    return profile


def match_reference_scene(profile,frame,video_sha256):
    validate_direction_reference(profile,require_scene=True)
    height,width=frame.shape[:2]
    if abs(width/height-profile["source_width"]/profile["source_height"])>.01:
        return {"matched":False,"reason":"Görüntünün en-boy oranı referansla farklı."}
    if video_sha256==profile["source_video_sha256"]:
        return {"matched":True,"method":"same_source_video","inliers":None}
    try:current=scene_features(frame)
    except ValueError as error:return {"matched":False,"reason":str(error)}
    original=profile["scene_features"]
    source=np.frombuffer(base64.b64decode(original["descriptors_base64"]),dtype=np.uint8).reshape(-1,32)
    target=np.frombuffer(base64.b64decode(current["descriptors_base64"]),dtype=np.uint8).reshape(-1,32)
    matches=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(source,target,k=2)
    good=[pair[0] for pair in matches if len(pair)==2 and pair[0].distance<.75*pair[1].distance]
    if len(good)<20:return {"matched":False,"reason":"Aynı kamera için yeterli ortak görsel ayrıntı bulunamadı."}
    src=np.float32([original["points"][m.queryIdx] for m in good])
    dst=np.float32([current["points"][m.trainIdx] for m in good])
    matrix,mask=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3)
    inliers=int(mask.sum()) if mask is not None else 0
    if matrix is None:return {"matched":False,"reason":"Kamera hizalaması hesaplanamadı."}
    a,b,tx=matrix[0];c,d,ty=matrix[1]
    scale=math.hypot(a,c);angle=abs(math.degrees(math.atan2(c,a)))
    matched=(inliers>=20 and inliers/len(good)>=.6 and .99<=scale<=1.01 and angle<=.5
             and abs(tx)<=640*.005 and abs(ty)<=current["height"]*.005)
    return {"matched":bool(matched),"method":"static_scene_feature_alignment","inliers":inliers,
            "good_matches":len(good),"scale":scale,"rotation_degrees":angle,
            "reason":"Kamera görünümü referansla yeterince hizalı." if matched else "Kamera farklı veya görüntü konumu/ölçeği değişmiş; referans uygulanmadı."}


def estimate_reference_wrong_way_events(frames,fps,frame_height,profile,current_video_sha256=None,current_identity_namespace=None):
    validate_direction_reference(profile)
    if not math.isfinite(fps) or fps<=0 or not math.isfinite(frame_height) or frame_height<=0:
        raise ValueError("Analiz kare hızı/yüksekliği pozitif ve sonlu olmalı.")
    cells={tuple(row["cell"]):row["votes"] for row in profile["cells"]}
    same_source=(profile["source_video_sha256"]==current_video_sha256
                 and (not profile.get("source_identity_namespace") or profile["source_identity_namespace"]==current_identity_namespace))
    cache={}
    def reference(cell,identity):
        key=(cell,identity if same_source else None)
        if key in cache:return cache[key]
        others=[v[1:] for v in cells.get(cell,[]) if not same_source or v[0]!=identity]
        result=None
        if len(others)>=4:
            array=np.asarray(others)
            support=array@array.T>=.72
            best=int(np.argmax(support.sum(axis=1)))
            group=array[support[best]]
            if len(group)/len(others)>=.7:
                vector=group.sum(axis=0);vector/=np.linalg.norm(vector)
                result=(float(vector[0]),float(vector[1]),len(group))
        cache[key]=result
        return result
    episodes=defaultdict(list);supported=set()
    for identity,row in _samples(frames,fps,frame_height):
        ref=reference(row["cell"],identity)
        if ref is None:continue
        supported.add(row["cell"])
        cosine=row["direction"][0]*ref[0]+row["direction"][1]*ref[1]
        if cosine>-.75:continue
        rows=episodes[identity]
        if not rows or row["frame"]-rows[-1][-1]["frame"]>max(1,round(fps*.3)):
            rows.append([])
        rows[-1].append({**row,"cosine":cosine,"reference_tracks":ref[2]})
    events=[]
    for identity,groups in episodes.items():
        for group in groups:
            start,end=group[0]["frame"]/fps,(group[-1]["frame"]+1)/fps
            if end-start<.8 or len(group)<max(3,round(fps*.8*.7)):continue
            events.append({"Video zamanı":f"{start:.1f} sn","Olay":"Ters yön hareketi adayı",
                "Başlangıç (sn)":start,"Bitiş (sn)":end,"Takip ID":identity,
                "Sınıf":group[0]["class_name"],"Görüntü bölgesi":"Kamera yön referansı",
                "İz süresi (sn)":round(end-start,1),"Yön karşıtlığı":f"{abs(float(np.median([r['cosine'] for r in group]))):.0%}",
                "En az bağımsız referans izi":min(r["reference_tracks"] for r in group)})
    diagnostics=[{"Görüntü bölgesi":"Kamera yön referansı","Kamera":profile["camera_name"],
        "Desteklenen yerel hücre":len(supported),"Durum":"En az dört referans izi ve %70 uzlaşma; belirsiz bölgelerde karar verilmez"}]
    return sorted(events,key=lambda r:r["Başlangıç (sn)"]),diagnostics
