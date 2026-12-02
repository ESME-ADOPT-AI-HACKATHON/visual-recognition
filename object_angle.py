"""Enregistrer des objets à la caméra, puis suivre leur angle (rotation dans le plan de l'image).

Phase 1 — SETUP : montrer l'objet à la caméra
    * clic sur un objet détecté par YOLO       -> rectangle automatique (masque de segmentation)
    * glisser la souris autour de N'IMPORTE QUEL objet (même non détecté) -> rectangle à la main ;
      la silhouette de l'objet est extraite dans le rectangle par GrabCut (une seule fois)
    puis taper son nom dans la fenêtre (ex. "bouteille") + Entrée. Son angle actuel devient 0°.
Phase 2 — SUIVI (touche 't') : angle de chaque objet par rapport à sa référence.

Touches : t = setup <-> suivi | z = remettre à 0° les objets visibles | d = supprimer le dernier objet
          q / Échap = quitter (les références sont sauvées dans data/objects/, copie dans objects.json.bak)

Localisation de l'objet, dans l'ordre : YOLO (si sa classe est connue) -> couleur de l'objet (CamShift,
couleurs apprises à l'enregistrement face au fond) -> recherche ORB dans toute l'image.
Angle (+ = sens anti-horaire, degrés, [-180, 180]) :
    1) ORB : points caractéristiques comparés à la référence -> rotation exacte (±180°)
    2) secours (objet uni) : axe principal de la silhouette (masque YOLO-seg ou couleur),
       ambiguïté de 180° levée avec l'angle de l'image précédente.

Exemples :
    python object_angle.py --source 0           # webcam
    python object_angle.py --source rs          # RealSense
    python object_angle.py --source 0 --track   # directement en suivi avec les objets déjà enregistrés
    python object_angle.py --source 0 --imgsz 320   # YOLO 2x plus rapide (petits objets moins bien vus)
"""
import argparse
import json
import math
import os
import shutil
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
STORE = ROOT / "data" / "objects"

ORB = cv2.ORB_create(nfeatures=1500)
BF = cv2.BFMatcher(cv2.NORM_HAMMING)
MIN_MATCHES = 10
HIST_BINS, HIST_RANGES = [30, 32], [0, 180, 0, 256]  # teinte x saturation
MIN_SAT, MIN_VAL = 50, 40  # en dessous, la teinte d'un pixel n'est pas fiable


# ---------------------------------------------------------------- géométrie
def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def center_dist2(a, b):
    return (a[0] + a[2] - b[0] - b[2]) ** 2 + (a[1] + a[3] - b[1] - b[3]) ** 2


def poly_box(poly):
    poly = np.asarray(poly).reshape(-1, 2)
    return [int(poly[:, 0].min()), int(poly[:, 1].min()), int(poly[:, 0].max()), int(poly[:, 1].max())]


def box_corners(b):
    x1, y1, x2, y2 = b
    return np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


def square_around(box, side, shape):
    """Carré de côté `side` centré sur `box`, coupé aux bords de l'image."""
    h, w = shape[:2]
    cx, cy, s = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, side / 2
    return [max(0, int(cx - s)), max(0, int(cy - s)), min(w - 1, int(cx + s)), min(h - 1, int(cy + s))]


def largest_component(binary):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary)
    if n < 2:
        return None
    return (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)


def mask_axis_angle(mask):
    """Orientation de l'axe principal d'un masque binaire, en degrés (anti-horaire), dans (-90, 90]."""
    if mask is None:
        return None
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    if m["m00"] < 50:
        return None
    return -0.5 * math.degrees(math.atan2(2 * m["mu11"], m["mu20"] - m["mu02"]))


def mask_rect(mask):
    return cv2.boxPoints(cv2.minAreaRect(cv2.findNonZero(mask))).astype(np.int32)


# ---------------------------------------------------------------- silhouette / couleur
def grabcut_mask(frame, box, max_side=200):
    """Silhouette de l'objet contenu dans `box` (fond = autour du rectangle). Lent (~100 ms) :
    utilisé seulement à l'enregistrement. Masque pleine image ou None."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    if x2 - x1 < 10 or y2 - y1 < 10:
        return None
    m = 20  # marge de fond autour du rectangle
    cx1, cy1, cx2, cy2 = max(0, x1 - m), max(0, y1 - m), min(w, x2 + m), min(h, y2 + m)
    crop = frame[cy1:cy2, cx1:cx2]
    s = min(1.0, max_side / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=s, fy=s) if s < 1 else crop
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
    fg = largest_component(((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8))
    if fg is None or fg.sum() < 0.05 * rw * rh:
        return None
    full = np.zeros((h, w), np.uint8)
    full[cy1:cy2, cx1:cx2] = cv2.resize(fg, (cx2 - cx1, cy2 - cy1), interpolation=cv2.INTER_NEAREST)
    return full


def colorful(hsv):
    """Pixels dont la teinte a un sens : assez saturés et assez clairs. Sur le blanc, le gris, le noir
    (mur, cheveux, plastique transparent) la teinte est du bruit et donnerait des taches au hasard."""
    return ((hsv[..., 1] >= MIN_SAT) & (hsv[..., 2] >= MIN_VAL)).astype(np.uint8)


def color_mask(hsv, hist, region):
    """Silhouette couleur : plus grande zone de pixels colorés plus probablement objet que fond, dans `region`."""
    bp = cv2.calcBackProject([hsv], [0, 1], hist, HIST_RANGES, 1)
    roi = ((bp > 128) & (region > 0) & (colorful(hsv) > 0)).astype(np.uint8)
    roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return largest_component(roi)


def color_model(hsv, mask):
    """Modèle de couleur appris face au fond qui entoure l'objet : dict(hist, area, axis) où area/axis
    décrivent la silhouette couleur de référence (celle que le suivi retrouvera), ou None si la couleur
    ne distingue pas l'objet du fond (objet transparent, blanc, gris, ou de la couleur du fond)."""
    x1, y1, x2, y2 = poly_box(cv2.findNonZero(mask))
    side = 2 * max(x2 - x1, y2 - y1)
    sx1, sy1, sx2, sy2 = square_around([x1, y1, x2, y2], side, mask.shape)
    bg = np.zeros_like(mask)
    bg[sy1:sy2, sx1:sx2] = 1
    bg[cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0] = 0
    col = colorful(hsv)
    ho = cv2.calcHist([hsv], [0, 1], mask & col, HIST_BINS, HIST_RANGES)
    hb = cv2.calcHist([hsv], [0, 1], bg & col, HIST_BINS, HIST_RANGES)
    if ho.sum() < 0.15 * mask.sum():
        return None  # objet presque sans couleur
    ho /= ho.sum() + 1e-9
    hb /= hb.sum() + 1e-9
    hist = (255 * ho / (ho + hb + 1e-9)).astype(np.float32)
    region = np.zeros_like(mask)
    region[sy1:sy2, sx1:sx2] = 1
    cm = color_mask(hsv, hist, region)
    if cm is None or (cm & mask).sum() < 0.6 * cm.sum() or cm.sum() < 0.15 * mask.sum():
        return None  # la silhouette couleur déborde sur le fond ou ne couvre presque rien de l'objet
    return dict(hist=hist, area=int(cm.sum()), axis=mask_axis_angle(cm))


def mask_radius(mask):
    """Distance max centre -> pixel du masque : l'objet tient dans ce cercle quel que soit son angle."""
    pts = cv2.findNonZero(mask).reshape(-1, 2).astype(np.float32)
    return float(np.sqrt(((pts - pts.mean(axis=0)) ** 2).sum(axis=1).max()))


def color_locate(o, hsv):
    """Suit l'objet par sa couleur (CamShift) depuis sa dernière position. -> (box, masque) ou (None, None).
    La silhouette est limitée à un cercle à peine plus grand que l'objet enregistré, et rejetée si sa
    taille ne ressemble pas à celle de référence : un fond de couleur proche ne peut plus l'envahir."""
    ref = o["ref"]
    bp = cv2.calcBackProject([hsv], [0, 1], ref["hist"], HIST_RANGES, 1)
    bp[colorful(hsv) == 0] = 0
    x1, y1, x2, y2 = o["box"]
    win = (int(x1), int(y1), max(2, int(x2 - x1)), max(2, int(y2 - y1)))
    ((cx, cy), _, _), _ = cv2.CamShift(bp, win, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1))
    disk = np.zeros(hsv.shape[:2], np.uint8)
    cv2.circle(disk, (int(cx), int(cy)), int(1.3 * ref["radius"]), 1, -1)  # marge : objet rapproché
    mask = color_mask(hsv, ref["hist"], disk)
    if mask is None or not 0.4 * ref["carea"] < mask.sum() < 2.0 * ref["carea"]:
        return None, None
    return poly_box(cv2.findNonZero(mask)), mask


# ---------------------------------------------------------------- ORB
def orb_rotation(ref, gray, search_mask):
    """Rotation (deg, anti-horaire) + matrice ref->image courante, ou None si pas assez de correspondances."""
    if ref["des"] is None or len(ref["des"]) < MIN_MATCHES:
        return None
    kp, des = ORB.detectAndCompute(gray, search_mask)
    if des is None or len(kp) < MIN_MATCHES:
        return None
    good = [p[0] for p in BF.knnMatch(ref["des"], des, k=2)
            if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < MIN_MATCHES:
        return None
    src = ref["pts"][[g.queryIdx for g in good]]
    dst = np.float32([kp[g.trainIdx].pt for g in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or inl.sum() < MIN_MATCHES:
        return None
    if not 0.3 < math.hypot(M[0, 0], M[1, 0]) < 3.0:  # échelle aberrante
        return None
    return -math.degrees(math.atan2(M[1, 0], M[0, 0])), M


# ---------------------------------------------------------------- détections YOLO
def detect(model, frame, conf, device, imgsz):
    r = model.predict(frame, conf=conf, device=device, imgsz=imgsz, verbose=False)[0]
    h, w = frame.shape[:2]
    dets = []
    for i, (box, c, s) in enumerate(zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())):
        mask = np.zeros((h, w), np.uint8)
        poly = None
        if r.masks is not None and len(r.masks.xy[i]) >= 3:
            poly = r.masks.xy[i].astype(np.int32)
            cv2.fillPoly(mask, [poly], 1)
        else:
            x1, y1, x2, y2 = map(int, box)
            mask[y1:y2, x1:x2] = 1
        dets.append(dict(cls=r.names[int(c)], conf=s, box=[int(v) for v in box], mask=mask, poly=poly))
    return dets


def det_rect(det):
    pts = det["poly"] if det["poly"] is not None else cv2.findNonZero(det["mask"])
    return cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.int32)


def assign_detections(objs, dets):
    """Chaque détection YOLO va à un seul objet (le plus proche de sa dernière position) :
    deux objets de même classe (ex. deux "bottle") ne se volent plus la même détection."""
    pairs = sorted((center_dist2(o["box"], d["box"]), i, j)
                   for i, o in enumerate(objs) if o["cls"]
                   for j, d in enumerate(dets) if d["cls"] == o["cls"])
    out, used = [None] * len(objs), set()
    for _, i, j in pairs:
        if out[i] is None and j not in used:
            out[i] = dets[j]
            used.add(j)
    return out


# ---------------------------------------------------------------- objets enregistrés
def make_reference(frame, gray, mask, box, corners):
    """Capture l'état "angle = 0" : points ORB + rectangle + axe de la silhouette + modèle de couleur."""
    kp, des = ORB.detectAndCompute(gray, cv2.dilate(mask, np.ones((7, 7), np.uint8)))
    cm = color_model(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), mask) or dict(hist=None, area=0, axis=None)
    return dict(pts=np.float32([k.pt for k in kp]).reshape(-1, 2), des=des,
                box=[int(v) for v in box], corners=np.float32(corners), axis=mask_axis_angle(mask),
                hist=cm["hist"], carea=cm["area"], caxis=cm["axis"], area=int(mask.sum()),
                radius=mask_radius(mask))


def new_object(name, cls, ref):
    return dict(name=name, cls=cls, ref=ref, angle=None, src="", box=list(ref["box"]), seen=False,
                poly=None, mask=None, det=None)


def save_objects(objs):
    STORE.mkdir(parents=True, exist_ok=True)
    meta_file = STORE / "objects.json"
    if meta_file.exists():
        shutil.copy(meta_file, STORE / "objects.json.bak")
    meta = []
    for o in objs:
        r = o["ref"]
        o.setdefault("file", f"{uuid.uuid4().hex[:10]}.npz")
        np.savez(STORE / o["file"], pts=r["pts"],
                 des=r["des"] if r["des"] is not None else np.zeros((0, 32), np.uint8),
                 corners=r["corners"], hist=r["hist"] if r["hist"] is not None else np.zeros(0))
        meta.append(dict(name=o["name"], cls=o["cls"], box=r["box"], axis=r["axis"], area=r["area"],
                         radius=r["radius"], carea=r["carea"], caxis=r["caxis"], file=o["file"]))
    tmp = meta_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    tmp.replace(meta_file)  # écriture atomique : jamais de fichier à moitié écrit


def load_objects():
    f = STORE / "objects.json"
    if not f.exists():
        return []
    objs = []
    for m in json.loads(f.read_text()):
        z = np.load(STORE / m["file"])
        b = m["box"]
        hist = z["hist"] if "carea" in m and z["hist"].size else None  # sans carea : ancien modèle bruité
        ref = dict(pts=z["pts"], des=z["des"] if len(z["des"]) else None, box=b, corners=z["corners"],
                   axis=m["axis"], hist=hist, area=m.get("area", (b[2] - b[0]) * (b[3] - b[1]) // 2),
                   radius=m.get("radius", 0.5 * math.hypot(b[2] - b[0], b[3] - b[1])),
                   carea=m.get("carea", 0), caxis=m.get("caxis"))
        o = new_object(m["name"], m["cls"], ref)
        o["file"] = m["file"]
        if "carea" not in m:
            print(f"[!] '{m['name']}' enregistré avec une ancienne version : ré-enregistre-le pour le suivi par couleur")
        objs.append(o)
    return objs


def enter_tracking(objs):
    """Au passage en suivi : on suppose chaque objet à sa position de référence."""
    for o in objs:
        o.update(angle=None, box=list(o["ref"]["box"]), seen=True)


def update_object(o, frame, gray, hsv, det, alpha):
    """Localise l'objet et met à jour o['angle'] (lissé), o['poly'], o['mask']."""
    h, w = gray.shape
    rb = o["ref"]["box"]
    side = 1.1 * math.hypot(rb[2] - rb[0], rb[3] - rb[1])  # l'objet tient dans ce carré quel que soit l'angle

    # 1) localisation + silhouette : YOLO, sinon couleur
    box, mask = None, None
    if det is not None:
        box = det["box"]
        mask = det["mask"] if det["poly"] is not None else None
    elif o["seen"] and o["ref"]["hist"] is not None:
        box, mask = color_locate(o, hsv)

    # 2) angle par ORB, cherché autour de la position connue (ou partout si l'objet est perdu)
    search = None
    if box is not None:
        sx1, sy1, sx2, sy2 = square_around(box, 1.3 * side, gray.shape)
        search = np.zeros((h, w), np.uint8)
        search[sy1:sy2, sx1:sx2] = 255
    est, src, poly = None, "", None
    orb = orb_rotation(o["ref"], gray, search)
    if orb is not None:
        est, M = orb
        src = "ORB"
        poly = cv2.transform(o["ref"]["corners"][None], M)[0].astype(np.int32)
        if det is None and (box is None or iou(box, poly_box(poly)) < 0.3):
            box, mask = poly_box(poly), None  # la couleur s'est trompée d'endroit : ORB fait foi

    # 3) secours : axe de la silhouette, comparé à celui de la même sorte de silhouette à l'enregistrement
    ref_axis = o["ref"]["axis"] if det is not None else o["ref"]["caxis"]
    if est is None and mask is not None and ref_axis is not None:
        axis = mask_axis_angle(mask)
        if axis is not None:
            rel = axis - ref_axis
            prev = o["angle"] or 0.0
            est = rel + 180.0 * round((prev - rel) / 180.0)  # levée de l'ambiguïté du rectangle
            src = "forme"

    # 4) rectangle affiché
    if det is not None:
        poly = det_rect(det)
    elif poly is None and mask is not None:
        poly = mask_rect(mask)
    if poly is not None:
        o["box"] = det["box"] if det is not None else poly_box(poly)

    o.update(seen=poly is not None, poly=poly, det=det, mask=mask)
    if est is None:
        o["src"] = "?" if o["seen"] else "perdu"
        return
    est = wrap180(est)
    o["angle"] = est if o["angle"] is None else wrap180(o["angle"] + alpha * wrap180(est - o["angle"]))
    o["src"] = src


# ---------------------------------------------------------------- source vidéo
CAM_TIMEOUT = 8.0  # s sans image -> on abandonne avec un message au lieu d'une fenêtre noire

CAM_STUCK = """
Aucune image de la webcam depuis {t:.0f} s : la liaison USB/IP (Windows -> WSL) est sans doute coupée.
  1. Ferme ce programme ; dans WSL, vérifie qu'aucun autre ne tient la caméra :  fuser -v /dev/video*
  2. PowerShell admin (Windows) :  usbipd detach --busid <BUSID>   puis   usbipd attach --wsl --busid <BUSID>
  3. Si des processus restent bloqués (état D dans `ps`) :  wsl --shutdown  depuis Windows, puis relancer.
"""


def webcam_frames(index):
    """Lit la webcam dans un fil séparé et ne rend que l'image la plus récente : pas de retard qui
    s'accumule quand le traitement est plus lent que la caméra (sans toucher aux tampons du pilote,
    que usbip supporte mal)."""
    state = {"img": None, "n": 0, "done": False, "err": None}
    cond = threading.Condition()

    def reader():
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)  # ouverture ici aussi : elle peut bloquer sous usbip
        # MJPG obligatoire via usbip (WSL2), sinon images tronquées
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            with cond:
                state.update(done=True, err=f"Caméra {index} introuvable (sous WSL2 : usbipd attach, voir README).")
                cond.notify_all()
            return
        while True:
            ok, img = cap.read()
            with cond:
                if not ok:
                    state["done"] = True
                else:
                    state["img"], state["n"] = img, state["n"] + 1
                cond.notify_all()
            if not ok:
                return

    threading.Thread(target=reader, daemon=True).start()
    seen = 0
    while True:
        with cond:
            if not cond.wait_for(lambda: state["n"] > seen or state["done"], timeout=CAM_TIMEOUT):
                print(CAM_STUCK.format(t=CAM_TIMEOUT), flush=True)
                os._exit(1)  # le fil de lecture est bloqué dans le pilote : sortie immédiate
            if state["n"] == seen:  # caméra fermée
                if state["err"]:
                    raise SystemExit(state["err"])
                return
            img, seen = state["img"], state["n"]
        yield img


def frames(source):
    if source == "rs":
        from yolo_demo import realsense_frames
        for img, _depth in realsense_frames():
            yield img
        return
    if source.isdigit():
        yield from webcam_frames(int(source))
        return
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Fichier {source} illisible.")
    while True:
        ok, img = cap.read()
        if not ok:
            return
        yield img


# ---------------------------------------------------------------- affichage
def put(img, text, org, color, scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def tint(img, mask, color, a=0.4):
    m = mask > 0
    img[m] = ((1 - a) * img[m] + a * np.array(color)).astype(np.uint8)


def draw_axis(img, poly, angle_deg, color):
    c = poly.mean(axis=0)
    L = 0.4 * max(np.ptp(poly[:, 0]), np.ptp(poly[:, 1]))
    a = math.radians(angle_deg)
    tip = (int(c[0] - L * math.sin(a)), int(c[1] - L * math.cos(a)))  # 0° = vers le haut
    cv2.arrowedLine(img, (int(c[0]), int(c[1])), tip, color, 2, tipLength=0.2)


class Mouse:
    """Clic simple -> self.click ; glisser -> self.rect (x1, y1, x2, y2)."""

    def __init__(self):
        self.start = self.cur = self.click = self.rect = None

    def __call__(self, ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.start = self.cur = (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and self.start:
            self.cur = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and self.start:
            (x0, y0), self.start = self.start, None
            if abs(x - x0) < 10 and abs(y - y0) < 10:
                self.click = (x, y)
            else:
                self.rect = [min(x0, x), min(y0, y), max(x0, x), max(y0, y)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="index webcam, 'rs' (RealSense) ou fichier vidéo")
    p.add_argument("--model", default="yolo26n-seg")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--imgsz", type=int, default=640, help="taille d'entrée YOLO (320 = ~2x plus rapide)")
    p.add_argument("--alert", type=float, default=15.0, help="seuil d'alerte en degrés")
    p.add_argument("--smooth", type=float, default=0.4, help="lissage (1 = aucun)")
    p.add_argument("--track", action="store_true", help="démarrer directement en mode suivi")
    p.add_argument("--reset", action="store_true", help="ignorer les objets déjà enregistrés")
    a = p.parse_args()

    model = YOLO(MODELS / f"{a.model}.pt")
    device = 0 if torch.cuda.is_available() else "cpu"
    objs = [] if a.reset else load_objects()
    mode = "suivi" if a.track and objs else "setup"
    if mode == "suivi":
        enter_tracking(objs)
    print(f"{len(objs)} objet(s) chargé(s). Mode : {mode}")

    win = "objets"
    cv2.namedWindow(win)
    mouse = Mouse()
    cv2.setMouseCallback(win, mouse)
    naming = None  # objet en attente de nom : dict(text, cls, ref, mask)
    tick, fps = cv2.getTickCount(), 0.0

    for frame in frames(a.source):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        dets = detect(model, frame, a.conf, device, a.imgsz)
        vis = frame.copy()

        if mode == "setup":
            for d in dets:
                cv2.polylines(vis, [det_rect(d)], True, (255, 200, 0), 2)
                put(vis, f"{d['cls']} {d['conf']:.2f}", (d["box"][0], d["box"][1] - 6), (255, 200, 0))
            put(vis, "SETUP : clic = objet YOLO | glisser = rectangle a la main | t = suivi",
                (10, 25), (255, 255, 255))
            if naming is None and mouse.click is not None:
                x, y = mouse.click
                hit = [d for d in dets if d["mask"][y, x]]
                if hit:
                    d = min(hit, key=lambda d: d["mask"].sum())  # le plus petit objet sous le clic
                    naming = dict(text="", cls=d["cls"], mask=d["mask"],
                                  ref=make_reference(frame, gray, d["mask"], d["box"], det_rect(d)))
            if naming is None and mouse.rect is not None:
                box = mouse.rect
                mask = grabcut_mask(frame, box)
                if mask is None:  # GrabCut n'a rien isolé : on garde le rectangle entier
                    print("[!] silhouette non trouvée (fond trop proche de l'objet ?) : rectangle entier utilisé")
                    mask = np.zeros(gray.shape, np.uint8)
                    mask[box[1]:box[3], box[0]:box[2]] = 1
                # si YOLO voit un objet qui recouvre bien le rectangle, on lui rattache sa classe
                best = max(dets, key=lambda d: iou(d["box"], box), default=None)
                cls = best["cls"] if best is not None and iou(best["box"], box) > 0.5 else None
                naming = dict(text="", cls=cls, mask=mask,
                              ref=make_reference(frame, gray, mask, box, box_corners(box)))
            mouse.click = mouse.rect = None
            if mouse.start and mouse.cur:
                cv2.rectangle(vis, mouse.start, mouse.cur, (0, 255, 255), 2)
        else:
            put(vis, "SUIVI : z = remettre a 0 | t = setup", (10, 25), (255, 255, 255))
            for o, det in zip(objs, assign_detections(objs, dets)):
                update_object(o, frame, gray, hsv, det, a.smooth)
                if not o["seen"]:
                    continue
                alarm = o["angle"] is not None and abs(o["angle"]) > a.alert
                col = (0, 0, 255) if alarm else (0, 220, 0)
                if o["mask"] is not None:
                    tint(vis, o["mask"], col)
                cv2.polylines(vis, [o["poly"]], True, col, 2)
                ang = "--" if o["angle"] is None else f"{o['angle']:+.1f} deg"
                if o["angle"] is not None:
                    draw_axis(vis, o["poly"], o["angle"], col)
                put(vis, f"{o['name']} {ang} ({o['src']})", (o["box"][0], o["box"][1] - 6), col)

        for i, o in enumerate(objs):  # liste des objets enregistrés
            ang = "" if o["angle"] is None or mode == "setup" else f" {o['angle']:+.1f}"
            put(vis, f"{i + 1}. {o['name']}{ang}", (10, 50 + 22 * i), (200, 200, 200), 0.5)

        now = cv2.getTickCount()
        fps = 0.9 * fps + 0.1 * cv2.getTickFrequency() / (now - tick)
        tick = now
        put(vis, f"{fps:.0f} img/s", (vis.shape[1] - 90, 25), (200, 200, 200), 0.5)

        if naming is not None:
            tint(vis, naming["mask"], (0, 255, 255), 0.5)
            cv2.polylines(vis, [naming["ref"]["corners"].astype(np.int32)], True, (0, 255, 255), 3)
            put(vis, f"Nom : {naming['text']}_   (Entree = valider, Echap = annuler)",
                (10, vis.shape[0] - 15), (0, 255, 255))

        cv2.imshow(win, vis)
        k = cv2.waitKey(1) & 0xFF
        if naming is not None:  # saisie du nom dans la fenêtre
            if k in (13, 10):
                name = naming["text"].strip() or naming["cls"] or f"objet{len(objs) + 1}"
                ref = naming["ref"]
                if ref["des"] is None or len(ref["des"]) < MIN_MATCHES:
                    print(f"[!] '{name}' peu texturé : angle par la forme (silhouette) uniquement")
                if ref["hist"] is None:
                    print(f"[!] '{name}' : couleur pas assez distincte du fond (objet transparent/blanc/gris ?) "
                          "-> pas de suivi par couleur, seulement YOLO et ORB")
                objs.append(new_object(name, naming["cls"], ref))
                save_objects(objs)
                print(f"+ '{name}' enregistré (classe YOLO : {naming['cls']}, "
                      f"{len(ref['pts'])} points ORB), angle = 0°")
                naming = None
            elif k == 27:
                naming = None
            elif k == 8 and naming["text"]:
                naming["text"] = naming["text"][:-1]
            elif 32 <= k < 127:
                naming["text"] += chr(k)
            continue

        if k in (27, ord("q")):
            break
        elif k == ord("t") and objs:
            mode = "suivi" if mode == "setup" else "setup"
            if mode == "suivi":
                enter_tracking(objs)
        elif k == ord("z") and mode == "suivi":
            for o in objs:
                if o["seen"]:
                    mask = o["mask"]
                    if mask is None:
                        mask = np.zeros(gray.shape, np.uint8)
                        cv2.fillPoly(mask, [o["poly"]], 1)
                    o["ref"] = make_reference(frame, gray, mask, o["box"], o["poly"])
                    o["angle"] = 0.0
            save_objects(objs)
            print("Angles remis à 0 pour les objets visibles.")
        elif k == ord("d") and objs:
            print(f"- '{objs.pop()['name']}' supprimé")
            save_objects(objs)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
