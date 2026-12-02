"""Enregistrer des objets à la caméra, puis suivre leur angle (rotation dans le plan de l'image).

Phase 1 — SETUP : montrer l'objet à la caméra
    * clic gauche sur un objet détecté par YOLO -> rectangle automatique (masque de segmentation)
    * touche 'm'                                -> dessiner le rectangle à la main (Entrée pour valider)
    puis taper son nom dans la fenêtre (ex. "bouteille") + Entrée. Son angle actuel devient 0°.
Phase 2 — SUIVI (touche 't') : angle de chaque objet par rapport à sa référence.

Touches : t = setup <-> suivi | z = remettre à 0° les objets visibles | d = supprimer le dernier objet
          q / Échap = quitter (les références sont sauvées dans data/objects/)

Angle : + = sens anti-horaire, en degrés, dans [-180, 180].
    1) ORB : points caractéristiques de l'objet comparés à la référence -> rotation exacte (±180°)
    2) secours si l'objet est peu texturé : axe principal du masque YOLO-seg (rectangle orienté),
       ambiguïté de 180° levée avec l'angle de l'image précédente.

Exemples :
    python object_angle.py --source 0           # webcam
    python object_angle.py --source rs          # RealSense
    python object_angle.py --source 0 --track   # directement en suivi avec les objets déjà enregistrés
"""
import argparse
import json
import math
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


# ---------------------------------------------------------------- géométrie
def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def mask_axis_angle(mask):
    """Orientation de l'axe principal d'un masque binaire, en degrés (anti-horaire), dans (-90, 90]."""
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    if m["m00"] < 50:
        return None
    return -0.5 * math.degrees(math.atan2(2 * m["mu11"], m["mu20"] - m["mu02"]))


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
    scale = math.hypot(M[0, 0], M[1, 0])
    if not 0.3 < scale < 3.0:  # correspondance aberrante
        return None
    return -math.degrees(math.atan2(M[1, 0], M[0, 0])), M


# ---------------------------------------------------------------- détections YOLO
def detect(model, frame, conf, device):
    r = model.predict(frame, conf=conf, device=device, verbose=False)[0]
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


def rotated_rect(det):
    pts = det["poly"] if det["poly"] is not None else cv2.findNonZero(det["mask"])
    return cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.int32)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


# ---------------------------------------------------------------- objets enregistrés
def make_reference(gray, mask, box, corners, axis):
    """Capture l'état "angle = 0" : points ORB dans le masque + rectangle + axe du masque."""
    feat_mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    kp, des = ORB.detectAndCompute(gray, feat_mask)
    return dict(pts=np.float32([k.pt for k in kp]).reshape(-1, 2), des=des,
                box=list(box), corners=np.float32(corners), axis=axis)


def new_object(name, cls, ref):
    return dict(name=name, cls=cls, ref=ref, angle=None, src="", box=ref["box"], seen=False, poly=None)


def save_objects(objs):
    STORE.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, o in enumerate(objs):
        r = o["ref"]
        np.savez(STORE / f"{i}.npz", pts=r["pts"],
                 des=r["des"] if r["des"] is not None else np.zeros((0, 32), np.uint8),
                 corners=r["corners"])
        meta.append(dict(name=o["name"], cls=o["cls"], box=r["box"], axis=r["axis"], file=f"{i}.npz"))
    (STORE / "objects.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def load_objects():
    f = STORE / "objects.json"
    if not f.exists():
        return []
    objs = []
    for m in json.loads(f.read_text()):
        z = np.load(STORE / m["file"])
        des = z["des"] if len(z["des"]) else None
        ref = dict(pts=z["pts"], des=des, box=m["box"], corners=z["corners"], axis=m["axis"])
        objs.append(new_object(m["name"], m["cls"], ref))
    return objs


def update_object(o, gray, dets, alpha):
    """Localise l'objet et met à jour o['angle'] (lissé)."""
    h, w = gray.shape
    cands = [d for d in dets if d["cls"] == o["cls"]] if o["cls"] else []
    det = None
    if cands:  # même classe YOLO : la plus proche de la dernière position connue
        cx, cy = (o["box"][0] + o["box"][2]) / 2, (o["box"][1] + o["box"][3]) / 2
        det = min(cands, key=lambda d: (d["box"][0] + d["box"][2] - 2 * cx) ** 2
                  + (d["box"][1] + d["box"][3] - 2 * cy) ** 2)
        x1, y1, x2, y2 = det["box"]
        mx, my = int(0.2 * (x2 - x1)), int(0.2 * (y2 - y1))
        search = np.zeros((h, w), np.uint8)
        search[max(0, y1 - my):y2 + my, max(0, x1 - mx):x2 + mx] = 255
    else:
        search = None  # pas de classe YOLO : on cherche l'objet partout via ORB

    est, src, poly = None, "", None
    orb = orb_rotation(o["ref"], gray, search)
    if orb is not None:
        est, M = orb
        src = "ORB"
        poly = cv2.transform(o["ref"]["corners"][None], M)[0].astype(np.int32)
    elif det is not None and det["poly"] is not None and o["ref"]["axis"] is not None:
        axis = mask_axis_angle(det["mask"])
        if axis is not None:
            rel = axis - o["ref"]["axis"]
            prev = o["angle"] or 0.0
            est = rel + 180.0 * round((prev - rel) / 180.0)  # levée de l'ambiguïté du rectangle
            src = "axe"
    if det is not None:
        poly = rotated_rect(det)
        o["box"] = det["box"]
    elif poly is not None:
        xs, ys = poly[:, 0], poly[:, 1]
        o["box"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

    o["seen"] = poly is not None
    o["poly"], o["det"] = poly, det
    if est is None:
        o["src"] = "?" if o["seen"] else "perdu"
        return
    est = wrap180(est)
    o["angle"] = est if o["angle"] is None else wrap180(o["angle"] + alpha * wrap180(est - o["angle"]))
    o["src"] = src


# ---------------------------------------------------------------- source vidéo
def frames(source):
    if source == "rs":
        from yolo_demo import realsense_frames
        for img, _depth in realsense_frames():
            yield img
        return
    if source.isdigit():
        cap = cv2.VideoCapture(int(source), cv2.CAP_V4L2)
        # MJPG obligatoire via usbip (WSL2), sinon images tronquées
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Source {source} introuvable (sous WSL2 : usbipd attach, voir README).")
    while True:
        ok, img = cap.read()
        if not ok:
            return
        yield img


# ---------------------------------------------------------------- affichage
def put(img, text, org, color, scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def draw_axis(img, poly, angle_deg, color):
    c = poly.mean(axis=0)
    L = 0.4 * max(np.ptp(poly[:, 0]), np.ptp(poly[:, 1]))
    a = math.radians(angle_deg)
    tip = (int(c[0] + L * math.sin(-a)), int(c[1] - L * math.cos(-a)))  # 0° = vers le haut
    cv2.arrowedLine(img, (int(c[0]), int(c[1])), tip, color, 2, tipLength=0.2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="index webcam, 'rs' (RealSense) ou fichier vidéo")
    p.add_argument("--model", default="yolo26n-seg")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--alert", type=float, default=15.0, help="seuil d'alerte en degrés")
    p.add_argument("--smooth", type=float, default=0.4, help="lissage (1 = aucun)")
    p.add_argument("--track", action="store_true", help="démarrer directement en mode suivi")
    p.add_argument("--reset", action="store_true", help="ignorer les objets déjà enregistrés")
    a = p.parse_args()

    model = YOLO(MODELS / f"{a.model}.pt")
    device = 0 if torch.cuda.is_available() else "cpu"
    objs = [] if a.reset else load_objects()
    mode = "suivi" if a.track and objs else "setup"
    print(f"{len(objs)} objet(s) chargé(s). Mode : {mode}")

    win = "objets"
    cv2.namedWindow(win)
    click = {"pt": None}
    cv2.setMouseCallback(win, lambda ev, x, y, *_: click.update(pt=(x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    naming = None  # objet en attente de nom : dict(text, cls, ref)

    for frame in frames(a.source):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dets = detect(model, frame, a.conf, device)
        vis = frame.copy()

        if mode == "setup":
            for d in dets:
                cv2.polylines(vis, [rotated_rect(d)], True, (255, 200, 0), 2)
                put(vis, f"{d['cls']} {d['conf']:.2f}", (d["box"][0], d["box"][1] - 6), (255, 200, 0))
            put(vis, "SETUP : clic = enregistrer | m = rectangle a la main | t = suivi", (10, 25), (255, 255, 255))
            if click["pt"] is not None and naming is None:
                x, y = click["pt"]
                hit = [d for d in dets if d["mask"][y, x]]
                if hit:
                    d = min(hit, key=lambda d: d["mask"].sum())  # le plus petit objet sous le clic
                    ref = make_reference(gray, d["mask"], d["box"], rotated_rect(d),
                                         mask_axis_angle(d["mask"]) if d["poly"] is not None else None)
                    naming = dict(text="", cls=d["cls"], ref=ref)
            click["pt"] = None
        else:
            put(vis, "SUIVI : z = remettre a 0 | t = setup", (10, 25), (255, 255, 255))
            for o in objs:
                update_object(o, gray, dets, a.smooth)
                if not o["seen"]:
                    continue
                alarm = o["angle"] is not None and abs(o["angle"]) > a.alert
                col = (0, 0, 255) if alarm else (0, 220, 0)
                cv2.polylines(vis, [o["poly"]], True, col, 2)
                ang = "--" if o["angle"] is None else f"{o['angle']:+.1f} deg"
                if o["angle"] is not None:
                    draw_axis(vis, o["poly"], o["angle"], col)
                put(vis, f"{o['name']} {ang} ({o['src']})", (o["box"][0], o["box"][1] - 6), col)

        # liste des objets enregistrés
        for i, o in enumerate(objs):
            ang = "" if o["angle"] is None or mode == "setup" else f" {o['angle']:+.1f}"
            put(vis, f"{i + 1}. {o['name']}{ang}", (10, 50 + 22 * i), (200, 200, 200), 0.5)

        if naming is not None:
            cv2.polylines(vis, [naming["ref"]["corners"].astype(np.int32)], True, (0, 255, 255), 3)
            put(vis, f"Nom : {naming['text']}_   (Entree = valider, vide = '{naming['cls'] or '?'}')",
                (10, vis.shape[0] - 15), (0, 255, 255))

        cv2.imshow(win, vis)
        k = cv2.waitKey(1) & 0xFF
        if naming is not None:  # saisie du nom dans la fenêtre
            if k in (13, 10):
                name = naming["text"].strip() or naming["cls"] or f"objet{len(objs) + 1}"
                ref = naming["ref"]
                if ref["des"] is None or len(ref["des"]) < MIN_MATCHES:
                    print(f"[!] '{name}' peu texturé : angle par l'axe du masque uniquement" +
                          ("" if ref["axis"] is not None else " -> IMPOSSIBLE (pas de masque)"))
                objs.append(new_object(name, naming["cls"], ref))
                save_objects(objs)
                print(f"+ '{name}' enregistré (classe YOLO : {naming['cls']}, {len(ref['pts'])} points ORB), angle = 0°")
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
        elif k == ord("t"):
            mode = "suivi" if mode == "setup" else "setup"
            for o in objs:
                o["angle"] = None
        elif k == ord("m") and mode == "setup":
            x, y, w, h = cv2.selectROI(win, frame, showCrosshair=True)
            if w > 10 and h > 10:
                box = [x, y, x + w, y + h]
                mask = np.zeros(gray.shape, np.uint8)
                mask[y:y + h, x:x + w] = 1
                corners = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
                # si YOLO voit un objet qui recouvre bien le rectangle, on lui rattache sa classe
                best = max(dets, key=lambda d: iou(d["box"], box), default=None)
                cls, axis = None, None
                if best is not None and iou(best["box"], box) > 0.5:
                    cls = best["cls"]
                    axis = mask_axis_angle(best["mask"]) if best["poly"] is not None else None
                naming = dict(text="", cls=cls, ref=make_reference(gray, mask, box, corners, axis))
        elif k == ord("z") and mode == "suivi":
            for o in objs:
                if o["seen"]:
                    d = o.get("det")
                    if d is not None:
                        o["ref"] = make_reference(gray, d["mask"], d["box"], o["poly"],
                                                  mask_axis_angle(d["mask"]) if d["poly"] is not None else None)
                    else:
                        mask = np.zeros(gray.shape, np.uint8)
                        cv2.fillPoly(mask, [o["poly"]], 1)
                        o["ref"] = make_reference(gray, mask, o["box"], o["poly"], o["ref"]["axis"])
                    o["angle"] = 0.0
            save_objects(objs)
            print("Angles remis à 0 pour les objets visibles.")
        elif k == ord("d") and objs:
            print(f"- '{objs.pop()['name']}' supprimé")
            save_objects(objs)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
