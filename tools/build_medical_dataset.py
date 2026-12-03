"""Construit datasets/medical (YOLO, 7 classes : syringe, bandage, scissors, surgical_tape,
adhesive_refill, saline_solution, paracetamol) depuis l'export Drive.

Les images annotées du Drive ont leurs boîtes DESSINÉES dans les pixels : entraîner dessus
apprendrait à YOLO à reconnaître le cadre, pas l'objet. Donc :
  * seringues / ciseaux : on reprend la photo originale (archive_photo_seringues, Photos ciseaux),
    retrouvée par ressemblance ;
  * bandages  : pas d'originales -> le cadre bleu et son étiquette sont effacés (inpainting).
  * photos sans annotation (New_bandage, New_seringue, planche colorée) : boîtes trouvées par le modèle
    précédent, vérifiées à l'œil, rangées dans datasets/annotations_auto/<dossier>/ ; 1 image sur 5 en val.

    python tools/build_medical_dataset.py datasets/gdrive_raw/drive_20261203 "datasets/gdrive_raw/drive_20261203d/Archives photos"

Sparadrap (Photo surgical tape, 175 photos) : boîtes trouvées par YOLO-World (zero-shot, « box / tape dispenser /
plastic case »), vérifiées à l'œil, dans datasets/annotations_auto/. Les négatifs COCO (neg_coco_*) ne sont que
sur le PC de simu : les y recopier.
"""
import glob
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "datasets" / "medical"
NAMES = {0: "syringe", 1: "bandage", 2: "scissors", 3: "surgical_tape", 4: "adhesive_refill",
         5: "saline_solution", 6: "paracetamol"}
# noms des sources Drive (en français) -> noms anglais dans datasets/medical
EN = {"seringue": "syringe", "ciseaux": "scissors"}
WITH_ORIGINALS = {"dataset_seringues": "archive_photo_seringues", "dataset_ciseaux": "Photos ciseaux"}
MAX_SIDE = 1280
AUTO_LABELS = Path(__file__).resolve().parent.parent / "datasets" / "annotations_auto"


def thumb(img):
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def boxes(label, w, h):
    for line in open(label):
        c, x, y, bw, bh = map(float, line.split())
        yield int(c), int((x - bw / 2) * w), int((y - bh / 2) * h), int((x + bw / 2) * w), int((y + bh / 2) * h)


def erase_drawn_box(img, label):
    """Efface le cadre dessiné et l'étiquette pleine au-dessus : pixels de la couleur du cadre près
    des bords de la boîte, et rectangle de l'étiquette (texte blanc compris)."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for _, x1, y1, x2, y2 in boxes(label, w, h):
        band = np.zeros_like(mask)
        cv2.rectangle(band, (x1, y1), (x2, y2), 1, 14)
        # étiquette : au-dessus du bord haut, ou juste dessous quand la boîte touche le haut de l'image
        oy, ox = max(0, y1 - 45), max(0, x1 - 6)
        band[oy:y1 + 45, ox:min(w, x2 + 6)] = 1
        b, g, r = (img[..., i].astype(int) for i in range(3))
        drawn = (b > 200) & (r < 60) & (b - g > 80)  # bleu vif du dessin (pas l'imprimé du bandage, plus sombre)
        drawn = (drawn & (band > 0)).astype(np.uint8)
        # étiquette = zone pleine (le trait du cadre, fin, disparaît à l'ouverture) -> tout son
        # rectangle, texte blanc compris, élargi de ce que l'ouverture a rogné
        full = cv2.morphologyEx(drawn[oy:y1 + 45, ox:min(w, x2 + 6)], cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))  # bouche le texte
        full = cv2.morphologyEx(full, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(full)
        for x, y, bw, bh, _ in stats[1:]:
            mask[max(0, oy + y - 6):oy + y + bh + 6, max(0, ox + x - 6):ox + x + bw + 6] = 1
        mask |= drawn
    return cv2.inpaint(img, cv2.dilate(mask, np.ones((5, 5), np.uint8)), 7, cv2.INPAINT_TELEA)


def save(img, label, split, name):
    for fr, en in EN.items():
        name = name.replace(fr, en)
    name = name.replace(" ", "_").replace("(", "").replace(")", "")
    s = min(1.0, MAX_SIDE / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    shutil.copy(label, OUT / "labels" / split / f"{name}.txt")  # coordonnées normalisées : valables après resize


def main(src, photos_dir=None):
    src = Path(src)
    shutil.rmtree(OUT, ignore_errors=True)
    for k in ("images", "labels"):
        for split in ("train", "val"):
            (OUT / k / split).mkdir(parents=True)

    for dataset, photos in WITH_ORIGINALS.items():
        originals = {f: thumb(cv2.imread(f, cv2.IMREAD_REDUCED_COLOR_4))
                     for f in sorted(glob.glob(str(src / photos / "*.jpg")))}
        used = set()
        for f in sorted(glob.glob(str(src / dataset / "images" / "*" / "*.jpg"))):
            t = thumb(cv2.imread(f))
            dist, best = min((np.median(np.abs(t - o)), k) for k, o in originals.items() if k not in used)
            if dist > 0.5:
                raise SystemExit(f"Pas d'originale sûre pour {f} (écart {dist})")
            used.add(best)
            split, stem = Path(f).parent.name, Path(f).stem
            save(cv2.imread(best), Path(f.replace("/images/", "/labels/")).with_suffix(".txt"), split, stem)

    for f in sorted(glob.glob(str(src / "dataset_bandages" / "images" / "*" / "*.jpg"))):
        label = Path(f.replace("/images/", "/labels/")).with_suffix(".txt")
        save(erase_drawn_box(cv2.imread(f), label), label, Path(f).parent.name, Path(f).stem)

    if photos_dir:
        for d in sorted(AUTO_LABELS.iterdir()):
            for i, label in enumerate(sorted(d.glob("*.txt"))):
                save(cv2.imread(str(Path(photos_dir) / d.name / f"{label.stem}.jpg")), label,
                     "val" if i % 5 == 4 else "train", f"{d.name}_{label.stem}")

    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n"
                                   + "".join(f"  {k}: {v}\n" for k, v in NAMES.items()))
    for split in ("train", "val"):
        print(split, len(list((OUT / "images" / split).glob("*.jpg"))), "images")


if __name__ == "__main__":
    main(*sys.argv[1:3])
