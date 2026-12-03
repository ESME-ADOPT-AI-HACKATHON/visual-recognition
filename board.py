"""Les 9 cases de la planche colorée : repérage, numérotation 1..9, case d'un objet.

Cases = zones de pâte colorée (saturées) séparées par les bandes blanches. Numérotées à partir du
bas à droite de l'image : case 1 en bas à droite, 2 à sa gauche, etc., rangée par rangée vers le haut.
Un objet posé peut cacher une case entière : on repère donc les cases une fois (planche vide de
préférence), on les garde dans data/board.json, et on ne les recalcule qu'à la demande.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

FILE = Path(__file__).parent / "data" / "board.json"
N_CELLS = 9
MIN_SAT, MIN_VAL = 110, 60   # pâte colorée ; bandes blanches et bois en dessous
GAP = 0.06                   # écart max entre deux cases voisines (fraction de la taille de l'image)
BOARD_MM = (390.0, 268.0)    # planche entière (cadre en bois compris), environ
FRAME_MM = (17.0, 12.0)      # largeur du cadre de chaque côté (mesurée sur photo : zone colorée ≈ 91 % de la planche)
INNER_MM = (BOARD_MM[0] - 2 * FRAME_MM[0], BOARD_MM[1] - 2 * FRAME_MM[1])  # zone des cases ≈ 356 x 244 mm
ROW_TOL = 0.15               # même rangée si le bas des cases diffère de moins de 15 % de la hauteur de la planche


def detect_cells(img):
    """Polygones (Nx2, pixels) des zones colorées, dans l'ordre de lecture. Liste vide si rien."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > MIN_SAT) & (hsv[..., 2] > MIN_VAL)).astype(np.uint8)
    k = max(5, int(0.02 * max(img.shape[:2])) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))  # coupe les éclats de bois
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    area = img.shape[0] * img.shape[1]
    big = sorted((i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.005 * area),
                 key=lambda i: -st[i, cv2.CC_STAT_AREA])
    # planche = la plus grande zone + celles qui s'y rattachent de proche en proche (bandes blanches étroites) ;
    # les taches colorées du décor, plus loin, sont écartées
    gap = int(GAP * max(img.shape[:2])) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
    keep, rest = big[:1], big[1:]
    grown = True
    while grown and rest:
        near = cv2.dilate(np.isin(lab, keep).astype(np.uint8), kernel)
        add = [i for i in rest if near[lab == i].any()]
        keep += add
        rest = [i for i in rest if i not in add]
        grown = bool(add)
    polys = []
    for i in keep:
        cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys.append(cv2.convexHull(max(cnts, key=cv2.contourArea)).reshape(-1, 2))  # convexe : bouche les trous laissés par un objet
    return reading_order(polys)


def reading_order(polys):
    """Case 1 en bas à droite, 2 à sa gauche, etc. : rangées de bas en haut (bas des cases),
    puis de droite à gauche dans la rangée."""
    if not polys:
        return []
    rects = [cv2.boundingRect(p) for p in polys]
    top, bottom = min(r[1] for r in rects), max(r[1] + r[3] for r in rects)
    tol = ROW_TOL * (bottom - top)
    low = lambda i: rects[i][1] + rects[i][3]
    order = sorted(range(len(polys)), key=lambda i: -low(i))
    rows = []
    for i in order:
        if rows and low(rows[-1][0]) - low(i) <= tol:
            rows[-1].append(i)
        else:
            rows.append([i])
    return [polys[i] for row in rows for i in sorted(row, key=lambda i: -(rects[i][0] + rects[i][2]))]


class Board:
    def __init__(self, cells=None, shape=None):
        self.cells = cells or []   # polygones, index 0 = case 1
        self.shape = shape         # (h, w) de l'image de repérage
        self.mm_per_px = self._scale()

    def _scale(self):
        """mm par pixel : surface de la zone des cases (enveloppe) face à sa surface réelle. Caméra au-dessus,
        perspective ignorée : approximatif (quelques %)."""
        if not self.cells:
            return None
        hull = cv2.convexHull(np.vstack(self.cells).astype(np.int32))
        return math.sqrt(INNER_MM[0] * INNER_MM[1] / max(cv2.contourArea(hull), 1.0))

    @property
    def ok(self):
        return len(self.cells) == N_CELLS

    def calibrate(self, img):
        """Repère les cases sur `img`. True si exactement 9 trouvées (sinon on garde les anciennes)."""
        cells = detect_cells(img)
        if len(cells) != N_CELLS:
            return False
        self.cells, self.shape = cells, img.shape[:2]
        self.mm_per_px = self._scale()
        return True

    def cell_of(self, box, shape=None):
        """Numéro de case (1..9) de l'objet dans `box` (x1, y1, x2, y2), ou None s'il est hors planche."""
        if not self.cells:
            return None
        sx = sy = 1.0
        if shape is not None and self.shape is not None and tuple(shape[:2]) != tuple(self.shape):
            sy, sx = shape[0] / self.shape[0], shape[1] / self.shape[1]  # image d'une autre taille
        x1, y1, x2, y2 = box[0] / sx, box[1] / sy, box[2] / sx, box[3] / sy
        c = ((x1 + x2) / 2, (y1 + y2) / 2)
        for i, p in enumerate(self.cells):  # 1) le centre de l'objet est dans une case
            if cv2.pointPolygonTest(p.astype(np.float32), c, False) >= 0:
                return i + 1
        # 2) centre sur une bande blanche : la case qui recouvre le plus le carré de l'objet
        box_poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
        best, best_a = None, 0.0
        for i, p in enumerate(self.cells):
            a, _ = cv2.intersectConvexConvex(box_poly, p.astype(np.float32))
            if a > best_a:
                best, best_a = i + 1, a
        return best

    def to_mm(self, px, shape=None):
        """Longueur en pixels (dans une image de taille `shape`) -> mm ; None sans planche."""
        if self.mm_per_px is None or px is None:
            return None
        if shape is not None and self.shape is not None:
            px *= self.shape[1] / shape[1]  # ramené à la taille de l'image de repérage
        return px * self.mm_per_px

    def save(self, path=FILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"shape": list(self.shape), "cells": [p.tolist() for p in self.cells]}))
        tmp.replace(path)

    @classmethod
    def load(cls, path=FILE):
        if not path.exists():
            return cls()
        d = json.loads(path.read_text())
        return cls([np.array(p, np.int32) for p in d["cells"]], tuple(d["shape"]))

    def draw(self, img):
        """Image de contrôle : contours et numéros des cases (pas utilisée dans le retour vidéo)."""
        vis = img.copy()
        for i, p in enumerate(self.cells):
            cv2.polylines(vis, [p.astype(np.int32)], True, (255, 0, 255), 2)
            cx, cy = p.mean(axis=0).astype(int)
            cv2.putText(vis, str(i + 1), (cx - 10, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
            cv2.putText(vis, str(i + 1), (cx - 10, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        return vis


def object_size(w, h, axis, ratio=0.25):
    """(longueur, largeur) d'un objet allongé à partir de son carré YOLO (w, h) et de son axe (degrés).

    Le carré d'un objet L x l tourné de a vaut w = L|cos a| + l|sin a|, h = L|sin a| + l|cos a| : on résout.
    Près de 45° le système ne se résout pas (w ≈ h) : on prend alors le rapport largeur/longueur `ratio`
    (vu sur les images précédentes, sinon 0,25). Renvoie aussi True si la mesure est fiable (pour apprendre `ratio`).
    """
    if axis is None:
        return max(w, h), min(w, h), False
    c, s = abs(math.cos(math.radians(axis))), abs(math.sin(math.radians(axis)))
    d = c * c - s * s
    if abs(d) > 0.35:  # à moins de ~35° de l'horizontale ou de la verticale
        L, l = (w * c - h * s) / d, (h * c - w * s) / d
        if L > 0:
            l = min(max(l, 0.0), L)
            return L, l, abs(d) > 0.5
    L = (w + h) / ((c + s) * (1 + ratio))
    return L, ratio * L, False
