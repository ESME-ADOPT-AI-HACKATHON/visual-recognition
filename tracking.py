import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

ORB = cv2.ORB_create(nfeatures=1500)
MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING)
MIN_MATCHES = 10
HIST_BINS, HIST_RANGES = [30, 32], [0, 180, 0, 256]  # teinte x saturation
MIN_SAT, MIN_VAL = 50, 40  # en dessous, la teinte d'un pixel est du bruit (blanc, gris, noir)
COLOR_MEMORY = 0.3         # part de l'image précédente dans la carte de couleur (0 = aucun lissage)
ANGLE_WINDOW = 3           # l'angle suit la médiane des N dernières mesures : un pic isolé est ignoré
MAX_MISSES = 5             # images sans l'objet avant de le déclarer perdu (évite le clignotement)
CAMSHIFT_STOP = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)


def kernel(n):
    return np.ones((n, n), np.uint8)


# ---------------------------------------------------------------- géométrie
def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def poly_box(pts):
    pts = np.asarray(pts).reshape(-1, 2)
    return [int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max())]


def mask_box(mask):
    return poly_box(cv2.findNonZero(mask))


def box_corners(b):
    x1, y1, x2, y2 = b
    return np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


def min_rect(pts):
    """Rectangle tourné le plus serré autour des points (4 coins entiers)."""
    return cv2.boxPoints(cv2.minAreaRect(np.asarray(pts, np.float32))).astype(np.int32)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union else 0.0


def center_dist2(a, b):
    return (a[0] + a[2] - b[0] - b[2]) ** 2 + (a[1] + a[3] - b[1] - b[3]) ** 2


def square_mask(box, side, shape):
    """Masque d'un carré de côté `side` centré sur `box`."""
    cx, cy, s = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2, int(side / 2)
    m = np.zeros(shape[:2], np.uint8)
    m[max(0, cy - s):max(0, cy + s), max(0, cx - s):max(0, cx + s)] = 1
    return m


def solid(binary):
    """Plus grande zone de `binary`, trous bouchés, ou None."""
    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    out = np.zeros(binary.shape, np.uint8)
    cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    return out


def axis_angle(mask):
    """Orientation de l'axe principal d'un masque, en degrés (anti-horaire), dans (-90, 90]."""
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] < 50:
        return None
    return -0.5 * math.degrees(math.atan2(2 * m["mu11"], m["mu20"] - m["mu02"]))


def mask_radius(mask):
    """Distance max centre -> pixel : l'objet tient dans ce cercle quel que soit son angle."""
    pts = cv2.findNonZero(mask).reshape(-1, 2).astype(np.float32)
    return float(np.sqrt(((pts - pts.mean(axis=0)) ** 2).sum(axis=1).max()))


# ---------------------------------------------------------------- silhouette par GrabCut
def grabcut_mask(frame, box, max_side=200):
    """Silhouette de l'objet contenu dans `box` (le fond est pris autour). ~100 ms : seulement à
    l'enregistrement. Masque pleine image, ou None."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    m = 20  # marge de fond autour du rectangle
    cx1, cy1, cx2, cy2 = max(0, x1 - m), max(0, y1 - m), min(w, x2 + m), min(h, y2 + m)
    crop = frame[cy1:cy2, cx1:cx2]
    s = min(1.0, max_side / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=s, fy=s)
    sh, sw = small.shape[:2]
    rx, ry = max(1, int((x1 - cx1) * s)), max(1, int((y1 - cy1) * s))
    rw, rh = min(sw - 2 - rx, int((x2 - x1) * s)), min(sh - 2 - ry, int((y2 - y1) * s))
    if rw < 5 or rh < 5:
        return None
    gc = np.zeros((sh, sw), np.uint8)
    try:
        cv2.grabCut(small, gc, (rx, ry, rw, rh), np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = solid((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD))
    if fg is None or fg.sum() < 0.05 * rw * rh:
        return None
    full = np.zeros((h, w), np.uint8)
    full[cy1:cy2, cx1:cx2] = cv2.resize(fg, (cx2 - cx1, cy2 - cy1), interpolation=cv2.INTER_NEAREST)
    return full


# ---------------------------------------------------------------- couleur
def colorful(hsv):
    """Pixels dont la teinte a un sens : assez saturés et assez clairs."""
    return (hsv[..., 1] >= MIN_SAT) & (hsv[..., 2] >= MIN_VAL)


def color_map(hsv, hist):
    """Probabilité "objet" de chaque pixel (0-255), lissée pour gommer les pixels isolés."""
    bp = cv2.calcBackProject([hsv], [0, 1], hist, HIST_RANGES, 1)
    bp[~colorful(hsv)] = 0
    return cv2.GaussianBlur(bp, (7, 7), 0).astype(np.float32)


def color_blob(prob, region):
    """Silhouette couleur : la plus grande zone plus probablement objet que fond, dans `region`."""
    blob = ((prob > 128) & (region > 0)).astype(np.uint8)
    blob = cv2.morphologyEx(blob, cv2.MORPH_OPEN, kernel(5))
    return solid(cv2.morphologyEx(blob, cv2.MORPH_CLOSE, kernel(9)))


def color_model(hsv, mask):
    """Couleurs de l'objet apprises face au fond qui l'entoure. -> dict(hist, color_area, color_axis)
    (taille et axe de la silhouette couleur, celle que le suivi retrouvera), ou None si la couleur ne
    distingue pas l'objet du fond (objet transparent, blanc, gris, ou de la couleur du fond)."""
    box = mask_box(mask)
    region = square_mask(box, 2 * max(box[2] - box[0], box[3] - box[1]), mask.shape)
    bg = (region & (cv2.dilate(mask, kernel(9)) == 0)).astype(np.uint8)
    col = colorful(hsv).astype(np.uint8)
    h_obj = cv2.calcHist([hsv], [0, 1], mask & col, HIST_BINS, HIST_RANGES)
    h_bg = cv2.calcHist([hsv], [0, 1], bg & col, HIST_BINS, HIST_RANGES)
    if h_obj.sum() < 0.15 * mask.sum():
        return None  # objet presque sans couleur
    h_obj /= h_obj.sum()
    h_bg /= h_bg.sum() + 1e-9
    hist = (255 * h_obj / (h_obj + h_bg + 1e-9)).astype(np.float32)
    blob = color_blob(color_map(hsv, hist), region)
    if blob is None or (blob & mask).sum() < 0.6 * blob.sum() or blob.sum() < 0.15 * mask.sum():
        return None  # la silhouette couleur déborde sur le fond ou ne couvre presque rien de l'objet
    return dict(hist=hist, color_area=int(blob.sum()), color_axis=axis_angle(blob))


# ---------------------------------------------------------------- référence (angle = 0)
@dataclass
class Reference:
    box: list               # rectangle droit à l'enregistrement (position de départ du suivi)
    corners: np.ndarray     # 4 coins du rectangle (tourné ensuite avec l'objet par ORB)
    pts: np.ndarray         # points ORB et leurs descripteurs
    des: np.ndarray | None
    axis: float | None      # axe de la silhouette complète
    radius: float           # l'objet tient dans ce cercle quel que soit son angle
    hist: np.ndarray | None = None  # modèle de couleur (None : couleur pas fiable pour cet objet)
    color_area: int = 0
    color_axis: float | None = None

    @property
    def textured(self):
        return self.des is not None and len(self.des) >= MIN_MATCHES


def make_reference(frame, mask, corners):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp, des = ORB.detectAndCompute(gray, cv2.dilate(mask, kernel(7)))
    corners = np.float32(corners).reshape(4, 2)
    color = color_model(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), mask) or {}
    return Reference(box=poly_box(corners), corners=corners, pts=np.float32([k.pt for k in kp]).reshape(-1, 2),
                     des=des, axis=axis_angle(mask), radius=mask_radius(mask), **color)


def orb_rotation(ref, gray, search):
    """(rotation en degrés, matrice ref -> image) ou None si pas assez de correspondances."""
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
    return -math.degrees(math.atan2(M[1, 0], M[0, 0])), M


# ---------------------------------------------------------------- détections YOLO
@dataclass
class Detection:
    cls: str
    conf: float
    box: list
    mask: np.ndarray      # silhouette (segmentation) ou rectangle plein
    rect: np.ndarray      # rectangle tourné autour de la silhouette
    segmented: bool


def detect(model, frame, conf, device, imgsz):
    r = model.predict(frame, conf=conf, device=device, imgsz=imgsz, verbose=False)[0]
    dets = []
    for i, (box, c, s) in enumerate(zip(r.boxes.xyxy.int().tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())):
        mask = np.zeros(frame.shape[:2], np.uint8)
        poly = r.masks.xy[i].astype(np.int32) if r.masks is not None and len(r.masks.xy[i]) >= 3 else None
        if poly is not None:
            cv2.fillPoly(mask, [poly], 1)
        else:
            mask[box[1]:box[3], box[0]:box[2]] = 1
        rect = min_rect(poly) if poly is not None else box_corners(box).astype(np.int32)
        dets.append(Detection(r.names[int(c)], s, box, mask, rect, poly is not None))
    return dets


def assign_detections(objs, dets):
    """Chaque détection va à un seul objet, le plus proche de sa dernière position : deux objets de
    même classe (ex. deux "bottle") ne se volent pas la même détection."""
    pairs = sorted((center_dist2(o.box or o.ref.box, d.box), i, j)
                   for i, o in enumerate(objs) if o.cls
                   for j, d in enumerate(dets) if d.cls == o.cls)
    out, used = [None] * len(objs), set()
    for _, i, j in pairs:
        if out[i] is None and j not in used:
            out[i] = dets[j]
            used.add(j)
    return out


# ---------------------------------------------------------------- objet suivi
@dataclass
class Tracked:
    name: str
    cls: str | None  # classe YOLO, si YOLO reconnaît l'objet
    ref: Reference
    file: str = ""
    angle: float | None = None
    src: str = ""                     # d'où vient l'angle : ORB, forme, ? (vu sans angle), perdu
    box: list | None = None           # dernière position connue (None = perdu)
    poly: np.ndarray | None = None    # rectangle affiché
    mask: np.ndarray | None = None    # silhouette affichée
    misses: int = 0
    recent: deque = field(default_factory=lambda: deque(maxlen=ANGLE_WINDOW))
    prob: np.ndarray | None = None    # carte de couleur lissée dans le temps

    @property
    def visible(self):
        return self.poly is not None

    def reset(self, angle=None):
        """Repart de la position de référence (passage en suivi, remise à 0)."""
        self.angle, self.src, self.box, self.poly, self.mask = angle, "", list(self.ref.box), None, None
        self.misses, self.prob = 0, None
        self.recent.clear()

    def rebase(self, frame):
        """La position actuelle devient la nouvelle référence (angle = 0)."""
        mask = self.mask
        if mask is None:
            mask = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillPoly(mask, [self.poly], 1)
        self.ref = make_reference(frame, mask, self.poly)
        poly, mask = self.poly, self.mask
        self.reset(angle=0.0)
        self.poly, self.mask = poly, mask  # reste affiché là où il est

    def update(self, gray, hsv, det, alpha):
        # 1) où est l'objet ? YOLO, sinon sa couleur depuis sa dernière position
        box, mask, ref_axis = None, None, None
        if det is not None:
            box, mask, ref_axis = det.box, det.mask if det.segmented else None, self.ref.axis
        elif self.ref.hist is not None:
            box, mask = self._color_locate(hsv)
            ref_axis = self.ref.color_axis

        # 2) angle par ORB, autour de cette position (dans toute l'image si l'objet est perdu)
        search = None if box is None else square_mask(box, 2.6 * self.ref.radius, gray.shape)
        est, src, poly = None, "", None
        orb = orb_rotation(self.ref, gray, search)
        if orb is not None:
            (est, M), src = orb, "ORB"
            poly = cv2.transform(self.ref.corners[None], M)[0].astype(np.int32)
            if det is None and (box is None or iou(box, poly_box(poly)) < 0.3):
                box, mask = poly_box(poly), None  # la couleur s'est trompée d'endroit : ORB fait foi

        # 3) secours : axe de la silhouette, comparé à la même sorte de silhouette à l'enregistrement
        if est is None and mask is not None and ref_axis is not None:
            axis = axis_angle(mask)
            if axis is not None:
                rel, prev = axis - ref_axis, self.angle or 0.0
                est, src = rel + 180.0 * round((prev - rel) / 180.0), "forme"

        if det is not None:
            poly = det.rect
        elif poly is None and mask is not None:
            poly = min_rect(cv2.findNonZero(mask))

        if poly is None:  # pas vu : on garde l'affichage quelques images avant de le déclarer perdu
            self.misses += 1
            self.src = "?"
            if self.misses > MAX_MISSES:
                self.src, self.box, self.poly, self.mask, self.prob = "perdu", None, None, None, None
                self.recent.clear()
            return
        self.misses = 0
        self.box, self.poly, self.mask = det.box if det is not None else poly_box(poly), poly, mask
        self.src = src or "?"
        if est is not None:
            self._add_angle(wrap180(est), alpha)

    def _color_locate(self, hsv):
        """CamShift sur la carte de couleur (depuis la dernière position), puis silhouette limitée à un cercle à peine plus grand que
        l'objet, rejetée si sa taille ne ressemble pas à la référence (fond de couleur proche)."""
        prob = color_map(hsv, self.ref.hist)
        if self.prob is not None:
            prob = cv2.addWeighted(self.prob, COLOR_MEMORY, prob, 1 - COLOR_MEMORY, 0)
        self.prob = prob
        h, w = hsv.shape[:2]
        last = self.box or [0, 0, w, h]  # perdu : on cherche dans toute l'image
        x1, y1 = min(max(0, last[0]), w - 2), min(max(0, last[1]), h - 2)
        x2, y2 = min(max(x1 + 2, last[2]), w), min(max(y1 + 2, last[3]), h)
        ((cx, cy), _, _), _ = cv2.CamShift(prob.astype(np.uint8), (x1, y1, x2 - x1, y2 - y1), CAMSHIFT_STOP)
        disk = np.zeros((h, w), np.uint8)
        cv2.circle(disk, (int(cx), int(cy)), int(1.3 * self.ref.radius), 1, cv2.FILLED)  # marge : objet rapproché
        blob = color_blob(prob, disk)
        if blob is None or not 0.4 * self.ref.color_area < blob.sum() < 2.0 * self.ref.color_area:
            return None, None
        return mask_box(blob), blob

    def _add_angle(self, est, alpha):
        if self.angle is None:
            self.angle = est
        self.recent.append(est)
        step = float(np.median([wrap180(e - self.angle) for e in self.recent]))
        self.angle = wrap180(self.angle + alpha * step)
