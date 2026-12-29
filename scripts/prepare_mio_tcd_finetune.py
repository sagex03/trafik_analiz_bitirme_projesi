"""Prepare image-disjoint balanced MIO training and internal validation splits.

The existing 22,000-image project test set remains untouched. Images with any
ignored/unknown source object are excluded to avoid treating these as negatives.
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import cv2
from ultralytics.utils import YAML
import ultralytics

from evaluate_mio_tcd import (IMAGE_ROOT, GROUND_TRUTH_CSV, CLASSES,
                             read_ground_truth, make_holdout)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/training/mio_traffic"
EVIDENCE = ROOT / "data/evaluation/mio_tcd_finetune"
SEED = 20261224
COCO_IDS = {0: 2, 1: 5, 2: 0, 3: 3, 4: 7}


def digest_image(name):
    return hashlib.sha256((IMAGE_ROOT/f"{name}.jpg").read_bytes()).hexdigest()


def main():
    names, truth, ignored, _ = read_ground_truth(GROUND_TRUTH_CSV, IMAGE_ROOT)
    test, pool = make_holdout(names)
    test_hashes = {digest_image(name) for name in test}
    print(f"Test dışlama özeti hazır: {len(test)} görüntü / {len(test_hashes)} farklı içerik", flush=True)
    safe = [name for name in pool if not ignored.get(name) and truth.get(name)]
    buckets = {key: [] for key in CLASSES}
    rng = random.Random(SEED)
    for name in safe:
        for key in {row['class_id'] for row in truth[name]}:
            buckets[key].append(name)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    selected = []
    seen_names, seen_hashes = set(), set(test_hashes)
    removed_duplicates = 0
    hashes = {}
    while len(selected) < 5000:
        changed = False
        for key in (3, 2, 1, 4, 0):
            bucket = buckets[key]
            while bucket:
                name = bucket.pop()
                if name in seen_names:
                    continue
                seen_names.add(name)
                digest = digest_image(name)
                if digest in seen_hashes:
                    removed_duplicates += 1
                    continue
                seen_hashes.add(digest)
                hashes[name] = digest
                selected.append(name)
                changed = True
                break
            if len(selected) == 5000:
                break
        if not changed:
            raise ValueError("5.000 benzersiz ve testten bağımsız görüntü bulunamadı.")
    rng.shuffle(selected)
    validation, train = sorted(selected[:1000]), sorted(selected[1000:])
    assert not set(train) & set(validation) and not set(selected) & set(test)
    assert not {hashes[n] for n in selected} & test_hashes
    images, labels = OUTPUT/'images', OUTPUT/'labels'
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    clipped = 0
    for name in selected:
        source = IMAGE_ROOT/f"{name}.jpg"
        target = images/source.name
        if not target.exists():
            target.symlink_to(source)
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError(f"Görüntü açılamadı: {source}")
        height, width = image.shape[:2]
        rows = []
        for obj in truth[name]:
            x1,y1,x2,y2 = obj['box']
            box = [max(0,x1),max(0,y1),min(width,x2),min(height,y2)]
            clipped += int(box != [x1,y1,x2,y2])
            x1,y1,x2,y2 = box
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Görüntü dışında kalan kutu: {name}")
            rows.append(f"{COCO_IDS[obj['class_id']]} {(x1+x2)/2/width:.8f} {(y1+y2)/2/height:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
        (labels/f"{name}.txt").write_text('\n'.join(rows)+'\n')
    for label, split in [('train', train), ('val', validation)]:
        (OUTPUT/f'{label}.txt').write_text(''.join(str(images/f'{n}.jpg')+'\n' for n in split))
    coco = YAML.load(Path(ultralytics.__file__).parent/'cfg/datasets/coco.yaml')
    config = {'path': str(OUTPUT), 'train': str(OUTPUT/'train.txt'),
              'val': str(OUTPUT/'val.txt'), 'names': coco['names']}
    YAML.save(OUTPUT/'data.yaml', config)
    # A separate smoke dataset validates memory/API behavior, never model quality.
    for label, split in [('smoke_train', train[:32]), ('smoke_val', validation[:32])]:
        (OUTPUT/f'{label}.txt').write_text(''.join(str(images/f'{n}.jpg')+'\n' for n in split))
    YAML.save(OUTPUT/'smoke.yaml', {**config,'train':str(OUTPUT/'smoke_train.txt'),'val':str(OUTPUT/'smoke_val.txt')})
    evidence = {
        'seed': SEED, 'annotation_sha256': hashlib.sha256(GROUND_TRUTH_CSV.read_bytes()).hexdigest(),
        'existing_test_images': len(test), 'test_image_content_hashes': sorted(test_hashes),
        'train_images': train, 'validation_images': validation, 'selected_image_sha256': hashes,
        'removed_duplicate_contents': removed_duplicates, 'clipped_training_boxes': clipped,
        'source_to_coco_ids': COCO_IDS,
        'class_boxes': {label: dict(Counter(CLASSES[o['class_id']] for n in split for o in truth[n]))
                        for label,split in [('train',train),('validation',validation)]},
        'limitations': 'Image- and exact-content-disjoint. Camera identity unavailable; near-duplicate scenes can still cross splits. Internal validation is for checkpoint selection; old 22k holdout only for final evaluation.'}
    for split,counts in evidence['class_boxes'].items():
        if set(counts) != set(CLASSES.values()):
            raise ValueError(f"{split}: bazı sınıflar eksik.")
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE/'preparation_manifest.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps({'train_images':len(train),'validation_images':len(validation),
                      'class_boxes':evidence['class_boxes'],'removed_duplicates':removed_duplicates}),flush=True)


if __name__=='__main__':
    main()
