"""Evaluate the internally selected adapted detector on the frozen MIO test set."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from ultralytics import YOLO

from evaluate_mio_tcd import (ROOT, IMAGE_ROOT, GROUND_TRUTH_CSV, CLASSES,
    COCO_TO_TARGET, read_ground_truth, make_holdout, evaluate_detector)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path,
                        default=ROOT/'runs/traffic_training/mio_yolo26s_adapted/weights/best.pt')
    args = parser.parse_args()
    if not args.weights.exists():
        raise FileNotFoundError('Eğitim tamamlanmadan aday değerlendirilmez: '+str(args.weights))
    evidence_root=ROOT/'data/evaluation/mio_tcd_finetune'
    completed=evidence_root/'training_result.json'
    if not completed.exists():
        raise RuntimeError('Tam eğitim bitiş kaydı yok; ara checkpoint test kümesinde seçilmez.')
    training_record=json.loads(completed.read_text())
    selected=Path(training_record['results_directory'])/'weights/best.pt'
    if args.weights.resolve()!=selected.resolve():
        raise ValueError('Yalnız tamamlanan eğitimin iç doğrulamayla seçilmiş best.pt dosyası değerlendirilebilir.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA erişilemiyor; CPU değerlendirmesi yapılmadı.')
    manifest=json.loads((evidence_root/'preparation_manifest.json').read_text())
    annotation_hash=hashlib.sha256(GROUND_TRUTH_CSV.read_bytes()).hexdigest()
    if annotation_hash!=manifest['annotation_sha256']:
        raise ValueError('Veri anotasyonu eğitim hazırlığından sonra değişmiş.')
    names,truth,ignored,_=read_ground_truth(GROUND_TRUTH_CSV,IMAGE_ROOT)
    test,_=make_holdout(names)
    if len(test)!=22000 or set(test)&set(manifest['train_images']+manifest['validation_images']):
        raise ValueError('Sabit test ayrımı veya eğitim/test ayrıklığı bozulmuş.')
    model=YOLO(str(args.weights))
    for coco_id,target_id in COCO_TO_TARGET.items():
        expected=CLASSES[target_id]
        if model.names.get(coco_id)!=expected:
            raise ValueError(f'COCO sınıf kimliği değişmiş: {coco_id}, {expected}')
    del model
    result=evaluate_detector('YOLO26s-MIO-adapted',args.weights,YOLO,test,truth,ignored,
                             device=0,batch_size=4,imgsz=640)
    baseline=json.loads((ROOT/'data/evaluation/mio_tcd_subset/model_comparison.json').read_text())
    report={
        'dataset':'Frozen MIO-TCD 22,000-image project test split',
        'holdout_images':len(test),'imgsz':640,'gpu':torch.cuda.get_device_name(0),
        'weights_sha256':hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        'checkpoint_selection':'best internal-validation checkpoint after fixed 8-epoch training; test not used for checkpoint selection',
        'training_manifest_sha256':hashlib.sha256((evidence_root/'preparation_manifest.json').read_bytes()).hexdigest(),
        'results':baseline['results']+[result],
        'limitations':'Image- and exact-content-disjoint from selected training data; camera grouping unavailable. Traffic-video tracking and risk need separate evaluation.',
    }
    (evidence_root/'adapted_model_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'model':result['model'],'map50':result['map50']}),flush=True)


if __name__=='__main__':
    main()
