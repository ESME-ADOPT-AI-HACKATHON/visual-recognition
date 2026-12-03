"""Chemins du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"                     # état local (cases de la planche), ignoré par git
DEFAULT_MODEL = MODELS_DIR / "medical.pt"    # YOLO26n entraîné sur nos objets (training/train.py)
