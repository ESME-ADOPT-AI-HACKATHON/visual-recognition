"""Test du modèle seringue / bandage (models/medical.pt, voir train_medical.py).

    python yolo_test.py --source 0                         # webcam (rs = RealSense)
    python yolo_test.py --source photo.jpg                 # une image (touche pour passer)
    python yolo_test.py --source dossier/                  # toutes les images d'un dossier
    python yolo_test.py --source video.mp4
    python yolo_test.py --source dossier/ --save sortie/   # sans fenêtre : images annotées écrites
    python yolo_test.py --eval                             # scores sur la validation (mAP, précision, rappel)

Échap / q = quitter. Suivre un objet : voir track_medical.py.
"""
import argparse
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

import camera

ROOT = Path(__file__).parent
IMAGES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def stills(source):
    p = Path(source)
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGES) if p.is_dir() else [p]
    for f in files:
        img = cv2.imread(str(f))
        if img is not None:
            yield f.name, img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="webcam (0), 'rs', image, dossier d'images ou vidéo")
    ap.add_argument("--model", default=str(ROOT / "models" / "medical.pt"))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--save", help="dossier où écrire les images annotées (pas de fenêtre)")
    ap.add_argument("--eval", action="store_true", help="évaluer sur datasets/medical (validation)")
    args = ap.parse_args()

    model = YOLO(args.model)
    device = 0 if torch.cuda.is_available() else "cpu"

    if args.eval:
        m = model.val(data=str(ROOT / "datasets" / "medical" / "data.yaml"), device=device, verbose=False)
        print(f"\n{'classe':10s} {'précision':>9s} {'rappel':>7s} {'mAP50':>6s} {'mAP50-95':>8s}")
        for i, c in enumerate(m.box.ap_class_index):
            p, r, ap50, ap = m.box.class_result(i)
            print(f"{model.names[int(c)]:10s} {p:9.2f} {r:7.2f} {ap50:6.2f} {ap:8.2f}")
        return

    is_stream = args.source in ("rs",) or args.source.isdigit() or Path(args.source).suffix.lower() not in IMAGES + ("",)
    if is_stream and not Path(args.source).is_dir():
        frames = ((f"img{i}", img) for i, img in enumerate(camera.frames(args.source)))
    else:
        frames = stills(args.source)
    if args.save:
        Path(args.save).mkdir(parents=True, exist_ok=True)

    for name, img in frames:
        r = model.predict(img, conf=args.conf, device=device, verbose=False)[0]
        found = [(r.names[int(c)], round(float(s), 2)) for c, s in zip(r.boxes.cls, r.boxes.conf)]
        vis = r.plot()
        if args.save:
            cv2.imwrite(str(Path(args.save) / name), vis)
            print(name, found or "rien")
            continue
        if not is_stream:
            print(name, found or "rien")
        s = min(1.0, 900 / max(vis.shape[:2]))  # photos de téléphone : à l'échelle de l'écran
        cv2.imshow("syringe / bandage / scissors", cv2.resize(vis, None, fx=s, fy=s))
        if cv2.waitKey(1 if is_stream else 0) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
