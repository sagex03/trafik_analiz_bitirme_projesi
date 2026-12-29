"""Adapt local YOLO26s to MIO traffic images; CPU fallback is prohibited."""

import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/training/mio_traffic'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--epochs', type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA yok; eğitim CPU üzerinde başlatılmadı.')
    weights = ROOT/'yolo26s.pt'
    dataset = DATA/('smoke.yaml' if args.smoke else 'data.yaml')
    if not weights.exists() or not dataset.exists():
        raise FileNotFoundError('Yerel ağırlık veya hazırlanmış veri kümesi eksik.')
    name = 'mio_yolo26s_smoke' if args.smoke else 'mio_yolo26s_adapted'
    output = ROOT/'runs/traffic_training'/name
    if output.exists():
        raise RuntimeError(f'Önceki çalışma var; aynı eğitim otomatik yeniden başlatılmadı: {output}')
    model = YOLO(str(weights))
    result = model.train(
        data=str(dataset), device=0, imgsz=640, batch=2, workers=0,
        epochs=1 if args.smoke else args.epochs, patience=8, seed=20261224,
        deterministic=True, optimizer='AdamW', lr0=0.0003, lrf=0.1,
        warmup_epochs=1.0, weight_decay=0.0005, amp=True,
        mosaic=0.25, close_mosaic=0 if args.smoke else 2,
        scale=0.3, fliplr=0.5, cache=False, plots=False, val=True,
        project=str(ROOT/'runs/traffic_training'), name=name, exist_ok=False,
        save=True, save_period=1,
    )
    evidence = {'gpu':torch.cuda.get_device_name(0),'smoke':args.smoke,
                'results_directory':str(output),'epochs_requested':1 if args.smoke else args.epochs,
                'internal_validation_metrics':result.results_dict,
                'test_set_used':False,'status':'candidate requires independent full holdout evaluation'}
    path=ROOT/'data/evaluation/mio_tcd_finetune'/('smoke_result.json' if args.smoke else 'training_result.json')
    path.write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence),flush=True)


if __name__=='__main__':
    main()
