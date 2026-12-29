"""Resolve local baseline/candidate weights without automatic downloads."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_KEYS = ("yolo26s", "rtdetr-l", "yolo26s-adapted")


def resolve_local_weights(model):
    if model not in MODEL_KEYS:
        raise ValueError(f"Bilinmeyen model: {model}")
    if model == "yolo26s-adapted":
        record = ROOT/"data/evaluation/mio_tcd_finetune/training_result.json"
        if not record.is_file():
            raise RuntimeError("Aday eğitiminin bitiş kaydı yok; ara checkpoint değerlendirilmez.")
        training = json.loads(record.read_text())
        if training.get("smoke") is not False or training.get("test_set_used") is not False:
            raise ValueError("Tam ve testten bağımsız eğitim kaydı gerekli.")
        path = Path(training["results_directory"])/"weights/best.pt"
    else:
        path = ROOT/f"{model}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Yerel model ağırlığı yok: {path}")
    return path
