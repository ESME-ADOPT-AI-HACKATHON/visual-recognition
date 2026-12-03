"""Détection seule (YOLO, sans angle ni suivi) et évaluation du modèle.

    python detect.py --source 0                         # webcam (rs = RealSense)
    python detect.py --source photo.jpg                 # une image (une touche = suivante)
    python detect.py --source dossier/                  # toutes les images d'un dossier
    python detect.py --source dossier/ --save sortie/   # sans fenêtre : images annotées écrites
    python detect.py --eval                             # scores sur la validation (mAP, précision, rappel)

Échap / q = quitter.
"""
import argparse
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from medvision.camera import is_stream, open_source
from medvision.config import DEFAULT_MODEL, ROOT

DATASET = ROOT / "datasets" / "medical" / "data.yaml"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="webcam (0), 'rs', image, dossier d'images ou vidéo")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--save", help="dossier où écrire les images annotées (pas de fenêtre)")
    ap.add_argument("--eval", action="store_true", help=f"évaluer sur {DATASET.relative_to(ROOT)} (validation)")
    args = ap.parse_args()

    model = YOLO(args.model)
    device = 0 if torch.cuda.is_available() else "cpu"

    if args.eval:
        m = model.val(data=str(DATASET), device=device, verbose=False)
        print(f"\n{'classe':16s} {'précision':>9s} {'rappel':>7s} {'mAP50':>6s} {'mAP50-95':>8s}")
        for i, c in enumerate(m.box.ap_class_index):
            p, r, ap50, ap = m.box.class_result(i)
            print(f"{model.names[int(c)]:16s} {p:9.2f} {r:7.2f} {ap50:6.2f} {ap:8.2f}")
        return

    stream = is_stream(args.source)
    if args.save:
        Path(args.save).mkdir(parents=True, exist_ok=True)

    for i, (name, img) in enumerate(open_source(args.source)):
        name = name or f"img{i}.jpg"
        r = model.predict(img, conf=args.conf, device=device, verbose=False)[0]
        found = [(r.names[int(c)], round(float(s), 2)) for c, s in zip(r.boxes.cls, r.boxes.conf)]
        vis = r.plot()
        if args.save:
            cv2.imwrite(str(Path(args.save) / name), vis)
            print(name, found or "rien")
            continue
        if not stream:
            print(name, found or "rien")
        s = min(1.0, 900 / max(vis.shape[:2]))  # photos de téléphone : à l'échelle de l'écran
        cv2.imshow("detection", cv2.resize(vis, None, fx=s, fy=s))
        if cv2.waitKey(1 if stream else 0) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
