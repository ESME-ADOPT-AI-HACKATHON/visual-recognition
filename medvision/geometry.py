"""Angles et tailles : axe d'un objet dans son carré YOLO, longueur / largeur."""
import math

import cv2
import numpy as np


def wrap180(a):
    """Angle ramené dans [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def fold90(a):
    """Axe (sans sens) ramené dans [-90, 90)."""
    return (a + 90.0) % 180.0 - 90.0


def square_mask(box, side, shape):
    """Masque d'un carré de côté `side` centré sur `box` (x1, y1, x2, y2 entiers)."""
    cx, cy, s = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2, int(side / 2)
    m = np.zeros(shape[:2], np.uint8)
    m[max(0, cy - s):max(0, cy + s), max(0, cx - s):max(0, cx + s)] = 1
    return m


def orientation(img, box):
    """Axe de l'objet dans le carré `box`, en degrés dans [-90, 90), anti-horaire (0 = horizontal) ; ou None.

    1) lignes droites longues (bords de la seringue, lames) : Hough ;
    2) sinon (petits objets) : direction dominante des bords forts.
    """
    x1, y1, x2, y2 = (int(v) for v in box)
    g = cv2.cvtColor(img[max(0, y1):y2, max(0, x1):x2], cv2.COLOR_BGR2GRAY)
    if min(g.shape) < 8:
        return None
    s = 200 / max(g.shape)
    g = cv2.GaussianBlur(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), (5, 5), 0)
    h, w = g.shape

    # 1) moyenne des orientations des lignes, pondérée par leur longueur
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

    # 2) tenseur de structure sur les bords forts
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    k = mag > np.percentile(mag, 85)
    jxx, jyy, jxy = (gx * gx)[k].sum(), (gy * gy)[k].sum(), (gx * gy)[k].sum()
    grad = 0.5 * math.atan2(2 * jxy, jxx - jyy)  # direction du gradient ; l'axe lui est perpendiculaire
    return fold90(90.0 - math.degrees(grad))


def object_size(w, h, axis, ratio=0.25):
    """(longueur, largeur, fiable) d'un objet allongé à partir de son carré YOLO (w, h) et de son axe (degrés).

    Le carré d'un objet L x l tourné de a vaut w = L|cos a| + l|sin a|, h = L|sin a| + l|cos a| : on résout.
    Près de 45° le système ne se résout pas (w ≈ h) : on prend alors le rapport largeur/longueur `ratio`
    (vu sur les images précédentes, sinon 0,25). `fiable` = la mesure peut servir à apprendre `ratio`.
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
