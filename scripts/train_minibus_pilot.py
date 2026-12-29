"""Short YOLO26s diagnostic on the recording-separated Rear-View vehicle set."""
from pathlib import Path
import os

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/training/minibus/rear_view_pilot/data.yaml"
RUN = ROOT / "runs/traffic_training/minibus_rear_view_pilot"


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU erişilemiyor.")
    if RUN.exists():
        raise FileExistsError(f"Training output already exists: {RUN}")
    if not DATA.is_file():
        raise FileNotFoundError(DATA)
    os.environ["WANDB_MODE"] = "disabled"
    model = YOLO(str(ROOT / "yolo26s.pt"))
    model.train(data=str(DATA), device=0, imgsz=320, batch=4, workers=0,
                epochs=3, seed=20261228, deterministic=True, optimizer="AdamW",
                lr0=0.0005, freeze=10, amp=False, mosaic=0.0, plots=False,
                project=str(RUN.parent), name=RUN.name, save=True, val=True)


if __name__ == "__main__":
    main()
