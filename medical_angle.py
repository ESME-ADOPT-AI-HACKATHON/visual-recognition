"""Angle des objets médicaux (seringue, bandage, ciseaux) détectés par models/medical.pt.

Pour chaque objet détecté :
  * axe   : orientation de l'objet dans l'image, en degrés (anti-horaire, 0 = horizontal), sans
            référence. Ambigu à 180° près (une seringue à 30° ou à -150° donne le même axe).
            Calculé dans le carré YOLO : lignes droites des bords (Hough), sinon direction dominante
            des gradients. Utile au robot pour orienter la pince.
  * delta : rotation depuis la référence (angle 0). Référence = 1re détection sûre de l'objet ;
            z = la position actuelle devient 0. ORB (détails visuels, ±180°) si l'objet est assez
            texturé, sinon l'axe suivi en continu.
En rouge au-delà de --alert degrés de rotation.
  * case  : case de la planche colorée (1 = en bas à droite, 2 à sa gauche, etc. vers le haut), voir board.py.
            Cases repérées une fois (planche vide de préférence) et gardées dans data/board.json ;
            b = les repérer de nouveau (à faire si la caméra ou la planche a bougé).

Métadonnées de chaque objet : MedObject.meta, ex.
    {"objet": "seringue", "angle": 50.0, "rot": 3.2, "x": 52, "y": 105, "case": 3,
     "longueur_mm": 120, "largeur_mm": 25, "conf": 0.91}
(x, y = centre en pixels ; angle = axe en degrés ; case = None hors planche ou planche non repérée ;
taille approximative en mm, échelle tirée de la planche de 390 x 268 mm, None tant qu'elle n'est pas repérée). Une ligne est écrite dans
le terminal quand un objet change de case, sinon au plus une fois par --print-every secondes.

    python medical_angle.py --source 0                  # webcam (rs = RealSense, ou vidéo)
    python medical_angle.py --source dossier/           # photos : axe seulement (touche = suivante)
    python medical_angle.py --source 0 --alert 30

Têtes écartées comme dans track_medical.py (--no-face pour désactiver).
Touches : z = remettre à 0 les objets visibles, b = repérer les cases, q / Échap = quitter.
"""
import argparse
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import camera
from board import Board, object_size
from track_medical import Faces, on_head
from tracking import box_corners, make_reference, orb_rotation, square_mask, wrap180
from yolo_test import IMAGES, stills

ROOT = Path(__file__).parent
GREEN, RED, GREY, WHITE, ORANGE = (0, 220, 0), (0, 0, 255), (180, 180, 180), (255, 255, 255), (0, 170, 255)
WINDOW = 3     # médiane des N dernières mesures
MAX_MISS = 5   # images sans détection avant "perdu"


def fold90(a):
    return (a + 90.0) % 180.0 - 90.0


def orientation(img, box):
    """Axe de l'objet dans le carré `box`, en degrés dans [-90, 90), anti-horaire ; ou None."""
    x1, y1, x2, y2 = (int(v) for v in box)
    g = cv2.cvtColor(img[max(0, y1):y2, max(0, x1):x2], cv2.COLOR_BGR2GRAY)
    if min(g.shape) < 8:
        return None
    s = 200 / max(g.shape)
    g = cv2.GaussianBlur(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), (5, 5), 0)
    h, w = g.shape

    # 1) lignes droites longues (bords de la seringue, lames) : moyenne des orientations pondérée par la longueur
    med = float(np.median(g))
    edges = cv2.Canny(g, int(max(10, 0.33 * med)), int(min(255, 1.33 * med)))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20, minLineLength=int(0.25 * max(h, w)), maxLineGap=5)
    if lines is not None and len(lines):
        l = lines.reshape(-1, 4).astype(np.float32)
        dx, dy = l[:, 2] - l[:, 0], l[:, 1] - l[:, 3]  # y vers le haut
        ln = np.hypot(dx, dy)
        th = 2 * np.arctan2(dy, dx)  # angle doublé : une ligne n'a pas de sens
        c, sn = (ln * np.cos(th)).sum(), (ln * np.sin(th)).sum()
        if math.hypot(c, sn) / ln.sum() > 0.5:  # lignes d'accord entre elles
            return fold90(math.degrees(0.5 * math.atan2(sn, c)))

    # 2) petits objets (pas de ligne assez longue) : direction dominante des bords forts (tenseur de structure)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    k = mag > np.percentile(mag, 85)
    jxx, jyy, jxy = (gx * gx)[k].sum(), (gy * gy)[k].sum(), (gx * gy)[k].sum()
    grad = 0.5 * math.atan2(2 * jxy, jxx - jyy)  # direction du gradient ; l'axe lui est perpendiculaire
    return fold90(90.0 - math.degrees(grad))


class MedObject:
    """Un objet par classe : référence (angle 0), rotation depuis la référence."""

    def __init__(self, cls, name=None):
        self.cls, self.ref, self.ref_axis = cls, None, None
        self.box = self.axis = self.delta = None
        self.src, self.miss = "", 0
        self.name, self.cell, self.conf = name or str(cls), None, 0.0
        self.printed_cell, self.printed_at = None, 0.0
        self.size = None                    # (longueur, largeur) en mm, approximative
        self.ratios = deque(maxlen=30)      # largeur / longueur vues quand la mesure est fiable
        self.recent = deque(maxlen=WINDOW)

    @property
    def meta(self):
        """Métadonnées de l'objet (None s'il n'est pas vu)."""
        if self.box is None:
            return None
        x1, y1, x2, y2 = self.box
        r = lambda v: None if v is None else round(float(v), 1)
        return {"objet": self.name, "angle": r(self.axis), "rot": r(self.delta),
                "x": int((x1 + x2) / 2), "y": int((y1 + y2) / 2), "case": self.cell,
                "longueur_mm": None if self.size is None else round(self.size[0]),
                "largeur_mm": None if self.size is None else round(self.size[1]), "conf": round(self.conf, 2)}

    def measure(self, board, shape):
        """Taille approximative en mm (carré YOLO + axe, échelle donnée par la planche)."""
        if self.box is None or board.mm_per_px is None:
            self.size = None
            return
        x1, y1, x2, y2 = self.box
        w, h = board.to_mm(x2 - x1, shape), board.to_mm(y2 - y1, shape)
        ratio = float(np.median(self.ratios)) if self.ratios else 0.25
        L, l, sure = object_size(w, h, self.axis, ratio)
        if sure and L > 0:
            self.ratios.append(l / L)
        self.size = (L, l)

    def describe(self, board_ok=True, rot=True):
        m = self.meta
        angle = "--" if m["angle"] is None else f"{m['angle']:+.0f}"
        rot = "" if (not rot or m["rot"] is None) else f" (rot {m['rot']:+.1f})"
        case = "case ? (planche non repérée)" if not board_ok else (
            "hors planche" if m["case"] is None else f"case {m['case']}")
        size = "" if m["longueur_mm"] is None else f", taille ~{m['longueur_mm']}x{m['largeur_mm']} mm"
        return f"{m['objet']} angle {angle} deg{rot}, x: {m['x']}, y: {m['y']}, {case}{size}"

    def set_reference(self, frame, box, axis):
        # points ORB pris dans une bande le long de l'axe, pas dans les coins du carré (= fond, qui ne tourne pas)
        x1, y1, x2, y2 = (int(v) for v in box)
        w, h = x2 - x1, y2 - y1
        band = ((x1 + w / 2, y1 + h / 2), (math.hypot(w, h), 0.5 * min(w, h)), -axis)
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillPoly(mask, [cv2.boxPoints(band).astype(np.int32)], 1)
        box_mask = np.zeros_like(mask)
        box_mask[max(0, y1):y2, max(0, x1):x2] = 1
        mask &= box_mask
        self.ref = make_reference(frame, mask, box_corners([x1, y1, x2, y2]))
        self.ref_axis, self.delta = axis, 0.0
        self.recent.clear()

    def update(self, frame, gray, det):
        if det is None:
            self.miss += 1
            if self.miss > MAX_MISS:
                self.box = self.axis = None
                self.recent.clear()
            return
        box = [int(v) for v in det[0]]
        self.miss, self.box, self.conf = 0, box, float(det[1])
        self.axis = orientation(frame, box)
        if self.ref is None:
            if self.axis is not None:
                self.set_reference(frame, box, self.axis)
            return
        # rotation depuis la référence : ORB (±180°) sinon l'axe, déplié pour rester proche de la valeur précédente
        est, self.src = None, "?"
        orb = orb_rotation(self.ref, gray, square_mask(box, 2.6 * self.ref.radius, gray.shape))
        if orb is not None:
            est, self.src = orb[0], "ORB"
        elif self.axis is not None and self.ref_axis is not None:
            rel, prev = self.axis - self.ref_axis, self.delta or 0.0
            est, self.src = rel + 180.0 * round((prev - rel) / 180.0), "axe"
        if est is None:
            return
        if self.delta is None:
            self.delta = wrap180(est)
        self.recent.append(wrap180(est))
        self.delta = wrap180(self.delta + float(np.median([wrap180(e - self.delta) for e in self.recent])))


def draw_axis(img, box, axis, color):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    L = 0.5 * math.hypot(box[2] - box[0], box[3] - box[1])
    dx, dy = L * math.cos(math.radians(axis)), -L * math.sin(math.radians(axis))
    cv2.line(img, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), color, 2)


def put(img, text, org, color, scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="webcam (0), 'rs', vidéo, image ou dossier d'images")
    ap.add_argument("--model", default=str(ROOT / "models" / "medical.pt"))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--ref-conf", type=float, default=0.65, help="confiance exigée pour prendre la référence")
    ap.add_argument("--alert", type=float, default=15.0, help="rotation (degrés) au-delà de laquelle on passe en rouge")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--no-face", action="store_true", help="ne pas écarter les détections posées sur une tête")
    ap.add_argument("--print-every", type=float, default=1.0, help="secondes entre deux lignes de métadonnées d'un objet")
    args = ap.parse_args()

    model = YOLO(args.model)
    device = 0 if torch.cuda.is_available() else "cpu"
    faces = None if args.no_face else Faces()

    is_stream = args.source == "rs" or args.source.isdigit() or (
        not Path(args.source).is_dir() and Path(args.source).suffix.lower() not in IMAGES)
    frames = ((None, f) for f in camera.frames(args.source)) if is_stream else stills(args.source)
    objs = {c: MedObject(c, model.names[c]) for c in model.names}
    board = Board.load() if is_stream else Board()
    if board.ok:
        print("Cases de la planche chargées depuis data/board.json ; b = les repérer de nouveau.")
    elif is_stream:
        print("Cases de la planche pas encore repérées : repérage automatique dès que les 9 cases sont visibles.")
    tick, fps = cv2.getTickCount(), 0.0

    def calibrate(frame, quiet=False):
        if board.calibrate(frame):
            board.save()
            cv2.imwrite(str(ROOT / "data" / "board_cells.jpg"), board.draw(frame))
            print("Cases repérées et gardées dans data/board.json (contrôle : data/board_cells.jpg).")
        elif not quiet:
            print("Repérage raté : il faut voir les 9 cases (planche entière, vide de préférence). Anciennes cases gardées.")

    for name, frame in frames:
        if not is_stream:
            s = min(1.0, 900 / max(frame.shape[:2]))  # photos de téléphone : à l'échelle de l'écran
            frame = cv2.resize(frame, None, fx=s, fy=s)
            objs = {c: MedObject(c, model.names[c]) for c in model.names}  # photos indépendantes : pas de référence
            board = Board()
            board.calibrate(frame)  # chaque photo a sa planche ; pas de case si les 9 ne sont pas visibles
        elif not board.ok:
            calibrate(frame, quiet=True)
        r = model.predict(frame, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
        heads = faces.heads(frame) if faces else []
        best = {}  # classe -> (box, conf) la plus sûre, hors têtes
        for b, c, sc in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            c = int(c)
            if not on_head(b, heads) and sc > best.get(c, (None, 0))[1]:
                best[c] = (b, sc)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        vis = frame.copy()
        for c, o in objs.items():
            det = best.get(c)
            if det is not None and o.ref is None and det[1] < args.ref_conf:
                det = None  # pas assez sûr pour servir de référence
            o.update(frame, gray, det)
            if o.box is None:
                continue
            seen = o.miss == 0
            o.cell = board.cell_of(o.box, frame.shape) if board.ok else None
            o.measure(board if board.ok else Board(), frame.shape)
            now_s = time.monotonic()
            if seen and is_stream and (o.cell != o.printed_cell or now_s - o.printed_at >= args.print_every):
                print(o.describe(board.ok))
                o.printed_cell, o.printed_at = o.cell, now_s
            alert = o.delta is not None and abs(o.delta) > args.alert
            color = (RED if alert else GREEN) if seen else ORANGE
            x1, y1, x2, y2 = (int(v) for v in o.box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            if o.axis is not None:
                draw_axis(vis, o.box, o.axis, color)
            axis = "--" if o.axis is None else f"{o.axis:+.0f}"
            delta = "" if (not is_stream or o.delta is None) else f"  rot {o.delta:+.1f} ({o.src})"
            case = "" if o.cell is None else f"  case {o.cell}"
            put(vis, f"{model.names[c]} axe {axis}{delta}{case}", (x1, max(18, y1 - 8)), color)
            if not is_stream:
                print(name, o.describe(board.ok, rot=False), f"conf {o.conf:.2f}")

        for i, (c, o) in enumerate(objs.items()):
            state = ("pas vu" if o.ref is None else "perdu") if o.box is None else (
                "--" if o.delta is None else f"{o.delta:+.1f} deg")
            if is_stream:
                put(vis, f"{model.names[c]}: {state}", (10, 50 + 22 * i), GREY, 0.5)
        now = cv2.getTickCount()
        fps, tick = 0.9 * fps + 0.1 * cv2.getTickFrequency() / (now - tick), now
        if is_stream:
            put(vis, f"{fps:.0f} img/s   z = remettre a 0   b = cases", (10, 25), WHITE, 0.55)
        cv2.imshow("angle medical", vis)
        key = cv2.waitKey(1 if is_stream else 0) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("z"):
            for o in objs.values():
                if o.miss == 0 and o.box is not None and o.axis is not None:
                    o.set_reference(frame, o.box, o.axis)
            print("Angles remis à 0 pour les objets visibles.")
        if key == ord("b"):
            calibrate(frame)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
