"""Entraîne YOLO26n à reconnaître seringue / bandage (datasets/medical, voir tools/build_medical_dataset.py).

    python train_medical.py                 # -> models/medical.pt
    python train_medical.py --epochs 150
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).parent

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
args = ap.parse_args()

model = YOLO(ROOT / "models" / "yolo26n.pt")  # pré-entraîné COCO : indispensable avec ~300 images
model.train(data=str(ROOT / "datasets" / "medical" / "data.yaml"), epochs=args.epochs, imgsz=args.imgsz,
            batch=args.batch, device=0, workers=4, patience=30, project=str(ROOT / "runs"), name="medical",
            exist_ok=True, degrees=180, flipud=0.5,  # objets posés à plat : toutes les orientations
            plots=True, verbose=False)
best = ROOT / "runs" / "medical" / "weights" / "best.pt"
shutil.copy(best, ROOT / "models" / "medical.pt")
print("Modèle :", ROOT / "models" / "medical.pt")
