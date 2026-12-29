"""Motor-only tracking diagnostic from official VisDrone2019-MOT val labels.

The official MOT leaderboard excludes motor; these are separate project metrics.
"""

import argparse
import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO, RTDETR

from prepare_ua_detrac_tracking import RemoteRangeFile
from evaluate_kitti_truck_tracking import overlap
from evaluate_tracking_sample import evaluate_tracking
from detector_weights import MODEL_KEYS, resolve_local_weights

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/visdrone_tracking"
OUT = ROOT / "data/evaluation/visdrone_tracking"
URL = "https://drive.usercontent.google.com/download?id=1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu&export=download&confirm=t"
SIZE = 1_602_397_759
SEQUENCES = ["uav0000137_00458_v", "uav0000305_00000_v"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", choices=SEQUENCES, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--model", choices=MODEL_KEYS, default="yolo26s")
    parser.add_argument("--imgsz", type=int, choices=[640, 1280], default=640)
    args = parser.parse_args()
    if not args.prepare_only and not torch.cuda.is_available():
        raise RuntimeError("CUDA erişilemiyor; CPU değerlendirmesi yapılmadı.")
    label_path = RAW / f"{args.sequence}.txt"
    data = label_path.read_bytes()
    rows = [line.split(',') for line in data.decode().splitlines() if line.strip()]
    count = max(int(row[0]) for row in rows)
    gt = {index: [] for index in range(count)}
    ignored = {index: [] for index in range(count)}
    classes_by_id = {}
    for row in rows:
        frame = int(row[0]) - 1
        identity = str(int(row[1]))
        x, y, width, height = map(float, row[2:6])
        score, category = int(float(row[6])), int(row[7])
        box = [x, y, x + width, y + height]
        if category != 0:
            classes_by_id.setdefault(identity, set()).add(category)
        if category == 10 and score == 1:
            gt[frame].append({"track_id": identity, "class_name": "motorcycle", "bbox_xyxy": box})
        elif score == 0 or category in (0, 11):
            ignored[frame].append(box)
    if any(10 in classes and len(classes) > 1 for classes in classes_by_id.values()):
        raise ValueError("Motosiklet kimliği farklı sınıflara atanmış.")
    output = OUT / args.sequence
    images = output / "images"
    images.mkdir(parents=True, exist_ok=True)
    expected = [images / f"{index:07d}.jpg" for index in range(1, count + 1)]
    if any(not path.exists() for path in expected):
        remote = RemoteRangeFile(URL, SIZE)
        try:
            with zipfile.ZipFile(remote) as archive:
                prefix = f"VisDrone2019-MOT-val/sequences/{args.sequence}/"
                names = sorted(name for name in archive.namelist() if name.startswith(prefix) and name.endswith('.jpg'))
                if len(names) != count:
                    raise ValueError("Görüntü/etiket kare sayıları farklı.")
                pairs = list(zip(names, expected))
                for offset in range(0, count, 32):
                    batch = pairs[offset:offset + 32]
                    blocks = set()
                    remote.cache.clear()
                    for name, target in batch:
                        if target.exists():
                            continue
                        info = archive.getinfo(name)
                        start = info.header_offset // remote.block_size * remote.block_size
                        stop = min(SIZE, info.header_offset + info.compress_size + 30 + 2*65535)
                        blocks.update(range(start, stop, remote.block_size))
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        pending = {pool.submit(remote._fetch, start, min(SIZE, start+remote.block_size)): start for start in blocks}
                        for future in as_completed(pending):
                            remote.cache[pending[future]] = future.result()
                    for name, target in batch:
                        if Path(name).name != target.name:
                            raise ValueError("Kare numarası eşleşmedi.")
                        if not target.exists():
                            temporary = target.with_suffix('.jpg.tmp')
                            temporary.write_bytes(archive.read(name))
                            temporary.replace(target)
                    print(f"{args.sequence}: hazır {min(offset+32,count)}/{count}", flush=True)
        finally:
            remote.close()
    dimensions = set()
    for path in expected:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Görüntü açılamadı: {path}")
        dimensions.add(tuple(image.shape[:2]))
    if len(dimensions) != 1:
        raise ValueError("Sekans görüntü boyutları değişiyor.")
    height, width = next(iter(dimensions))
    truth = {"video": args.sequence, "frame_width": width, "frame_height": height,
             "evaluated_classes": ["motorcycle"],
             "frames": [{"frame_index": index, "objects": gt[index]} for index in range(count)]}
    manifest = {"source": "https://github.com/VisDrone/VisDrone-Dataset", "split": "official MOT validation",
                "sequence": args.sequence, "frames": count, "frame_size": [width,height],
                "gt_tracks": len({o['track_id'] for items in gt.values() for o in items}),
                "gt_boxes": sum(map(len,gt.values())), "annotation_sha256": hashlib.sha256(data).hexdigest(),
                "full_image_archive_downloaded": False, "image_archive_bytes": SIZE,
                "protocol": "category=10 and score=1 motor labels mapped to motorcycle; all frames, all sizes/occlusions. Ignore score=0/category=0,11 by prediction IoA>=0.5 unless valid motor GT IoU>=0.5. No application rider/uncertainty postprocessing. Project metric, not official VisDrone MOT leaderboard."}
    for name, payload in [("ground_truth.json",truth),("manifest.json",manifest),("ignored_regions.json",ignored)]:
        (output/name).write_text(json.dumps(payload,indent=2)+'\n')
    if args.prepare_only:
        print(json.dumps(manifest),flush=True)
        return
    weights = resolve_local_weights(args.model)
    if not weights.exists():
        raise FileNotFoundError(weights)
    model = (RTDETR if args.model == 'rtdetr-l' else YOLO)(str(weights))
    classes = [index for index,label in model.names.items() if label=='motorcycle']
    frames = []
    started = time.perf_counter()
    for index,result in enumerate(model.track(source=str(images),stream=True,classes=classes,
        device=0,quantize=16,imgsz=args.imgsz,conf=0.01,iou=0.5,agnostic_nms=True,
        tracker=str(ROOT/'tracker_config/bytetrack_traffic.yaml'),persist=True,verbose=False)):
        objects = []
        if index >= count:
            raise ValueError("Beklenenden fazla tahmin karesi.")
        if result.boxes is not None and result.boxes.id is not None:
            for box,identity in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.id.cpu().tolist()):
                valid = any(overlap(box,o['bbox_xyxy'],iou=True)>=0.5 for o in gt[index])
                if not valid and any(overlap(box,region)>=0.5 for region in ignored[index]):
                    continue
                objects.append({"track_id":str(int(identity)),"class_name":"motorcycle","bbox_xyxy":box})
        frames.append({"frame_index":index,"objects":objects})
    elapsed = time.perf_counter()-started
    if len(frames)!=count:
        raise ValueError("Tahmin/GT kare sayıları eşleşmedi.")
    prediction={"model":args.model+" + ByteTrack","frame_width":width,"frame_height":height,
                "imgsz":args.imgsz,"device":torch.cuda.get_device_name(0),"inference_seconds":elapsed,
                "inference_fps":count/elapsed,"frames":frames}
    metrics=evaluate_tracking(truth,prediction)
    suffix='' if args.imgsz==640 else f'_imgsz{args.imgsz}'
    for name,payload in [(f'predictions_{args.model}{suffix}.json',prediction),
                         (f'tracking_metrics_{args.model}{suffix}.json',metrics),
                         (f'run_metadata_{args.model}{suffix}.json',{k:v for k,v in prediction.items() if k!='frames'})]:
        (output/name).write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps({'sequence':args.sequence,'model':args.model,'imgsz':args.imgsz,
                     'IDF1':metrics['overall']['IDF1'],'HOTA':metrics['hota']['per_class']['motorcycle']['HOTA'],
                     'fps':prediction['inference_fps']}),flush=True)


if __name__=='__main__':
    main()
