"""Un objet médical suivi d'image en image : position, axe, rotation depuis sa référence, case, taille."""
import math
from collections import deque

import cv2
import numpy as np

from .geometry import object_size, orientation, square_mask, wrap180
from .orb import make_reference, orb_rotation

WINDOW = 3     # la rotation suit la médiane des N dernières mesures : un pic isolé est ignoré
MAX_MISS = 5   # images sans détection avant de déclarer l'objet perdu


class MedObject:
    """Un objet par classe YOLO.

    axis  : orientation dans l'image (degrés, anti-horaire, 0 = horizontal), ambiguë à 180° près.
    delta : rotation depuis la référence (1re détection sûre, ou remise à 0) ; ORB si l'objet est
            texturé, sinon l'axe suivi en continu.
    """

    def __init__(self, cls, name=None):
        self.cls, self.name = cls, name or str(cls)
        self.ref, self.ref_axis = None, None
        self.box = self.axis = self.delta = None
        self.src, self.miss, self.conf = "", 0, 0.0   # src : d'où vient la rotation (ORB / axe)
        self.cell = None                              # case de la planche (1..9) ou None
        self.size = None                              # (longueur, largeur) en mm, approximative
        self.ratios = deque(maxlen=30)                # largeur / longueur vues quand la mesure est fiable
        self.recent = deque(maxlen=WINDOW)

    @property
    def seen(self):
        """Détecté sur l'image courante (sinon : position gardée quelques images, ou perdu)."""
        return self.box is not None and self.miss == 0

    @property
    def meta(self):
        """Métadonnées de l'objet (None s'il est perdu)."""
        if self.box is None:
            return None
        x1, y1, x2, y2 = self.box
        r = lambda v: None if v is None else round(float(v), 1)
        return {"objet": self.name, "angle": r(self.axis), "rot": r(self.delta),
                "x": int((x1 + x2) / 2), "y": int((y1 + y2) / 2), "case": self.cell,
                "longueur_mm": None if self.size is None else round(self.size[0]),
                "largeur_mm": None if self.size is None else round(self.size[1]),
                "conf": round(self.conf, 2), "vu": self.miss == 0}

    def describe(self, board_ok=True, rot=True):
        """Une ligne lisible, ex. « syringe angle -83 deg (rot +0.4), x: 398, y: 362, case 1, taille ~138x33 mm »."""
        m = self.meta
        angle = "--" if m["angle"] is None else f"{m['angle']:+.0f}"
        rot = "" if (not rot or m["rot"] is None) else f" (rot {m['rot']:+.1f})"
        case = "case ? (planche non repérée)" if not board_ok else (
            "hors planche" if m["case"] is None else f"case {m['case']}")
        size = "" if m["longueur_mm"] is None else f", taille ~{m['longueur_mm']}x{m['largeur_mm']} mm"
        return f"{m['objet']} angle {angle} deg{rot}, x: {m['x']}, y: {m['y']}, {case}{size}"

    def update(self, frame, gray, det):
        """det = (box, conf) de la détection YOLO de cette classe, ou None."""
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
        # rotation : ORB (±180°) sinon l'axe, déplié pour rester proche de la valeur précédente
        est, self.src = None, "?"
        orb = orb_rotation(self.ref, gray, square_mask(box, 2.6 * self.ref.radius, gray.shape))
        if orb is not None:
            est, self.src = orb, "ORB"
        elif self.axis is not None and self.ref_axis is not None:
            rel, prev = self.axis - self.ref_axis, self.delta or 0.0
            est, self.src = rel + 180.0 * round((prev - rel) / 180.0), "axe"
        if est is None:
            return
        if self.delta is None:
            self.delta = wrap180(est)
        self.recent.append(wrap180(est))
        self.delta = wrap180(self.delta + float(np.median([wrap180(e - self.delta) for e in self.recent])))

    def set_reference(self, frame, box, axis):
        """La position actuelle devient la référence (rotation 0)."""
        # points ORB pris dans une bande le long de l'axe, pas dans les coins du carré (= fond, qui ne tourne pas)
        x1, y1, x2, y2 = (int(v) for v in box)
        w, h = x2 - x1, y2 - y1
        band = ((x1 + w / 2, y1 + h / 2), (math.hypot(w, h), 0.5 * min(w, h)), -axis)
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillPoly(mask, [cv2.boxPoints(band).astype(np.int32)], 1)
        box_mask = np.zeros_like(mask)
        box_mask[max(0, y1):y2, max(0, x1):x2] = 1
        mask &= box_mask
        self.ref = make_reference(frame, mask)
        self.ref_axis, self.delta = axis, 0.0
        self.recent.clear()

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
