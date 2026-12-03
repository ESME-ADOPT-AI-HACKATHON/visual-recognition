"""Rotation d'un objet depuis une image de référence, par points ORB (précis, sur ±180°).

Ne marche que pour un objet assez texturé ; sinon orb_rotation renvoie None.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

ORB = cv2.ORB_create(nfeatures=1500)
MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING)
MIN_MATCHES = 10


@dataclass
class Reference:
    pts: np.ndarray          # points ORB de l'objet dans l'image de référence
    des: np.ndarray | None   # leurs descripteurs
    radius: float            # l'objet tient dans ce cercle quel que soit son angle

    @property
    def textured(self):
        return self.des is not None and len(self.des) >= MIN_MATCHES


def make_reference(frame, mask):
    """Référence (angle 0) de l'objet couvert par `mask` (0/1, taille de l'image)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp, des = ORB.detectAndCompute(gray, cv2.dilate(mask, np.ones((7, 7), np.uint8)))
    pts = cv2.findNonZero(mask).reshape(-1, 2).astype(np.float32)
    radius = float(np.sqrt(((pts - pts.mean(axis=0)) ** 2).sum(axis=1).max()))
    return Reference(np.float32([k.pt for k in kp]).reshape(-1, 2), des, radius)


def orb_rotation(ref, gray, search):
    """Rotation (degrés, anti-horaire) depuis `ref`, cherchée dans le masque `search` ; None si pas sûr."""
    if not ref.textured:
        return None
    kp, des = ORB.detectAndCompute(gray, search)
    if des is None or len(kp) < MIN_MATCHES:
        return None
    good = [p[0] for p in MATCHER.knnMatch(ref.des, des, k=2)
            if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < MIN_MATCHES:
        return None
    src = ref.pts[[g.queryIdx for g in good]]
    dst = np.float32([kp[g.trainIdx].pt for g in good])
    M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or inliers.sum() < MIN_MATCHES or not 0.3 < math.hypot(M[0, 0], M[1, 0]) < 3.0:
        return None
    return -math.degrees(math.atan2(M[1, 0], M[0, 0]))
