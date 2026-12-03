"""Enregistrer des objets à la caméra, puis suivre leur angle (rotation dans le plan de l'image).

SETUP : montrer l'objet, puis
    * clic sur un objet détecté par YOLO -> sa silhouette (YOLO-seg)
    * glisser la souris autour de n'importe quel objet -> sa silhouette dans le rectangle (GrabCut)
    taper son nom + Entrée : son angle actuel devient 0°.
SUIVI (touche t) : angle de chaque objet par rapport à sa référence (voir tracking.py).

Touches : t = setup <-> suivi | z = remettre à 0° les objets visibles | d = supprimer le dernier objet
          q / Échap = quitter. Objets sauvés dans data/objects/ (voir store.py).

    python object_angle.py --source 0            # webcam (rs = RealSense, ou fichier vidéo)
    python object_angle.py --source 0 --track    # directement en suivi des objets déjà enregistrés
    python object_angle.py --source 0 --imgsz 320    # YOLO 2x plus rapide
"""
import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import camera
import store
from tracking import Reference, Tracked, assign_detections, box_corners, detect, grabcut_mask, iou, make_reference

MODELS = Path(__file__).parent / "models"
WHITE, GREY, CYAN, YELLOW = (255, 255, 255), (200, 200, 200), (255, 200, 0), (0, 255, 255)
GREEN, RED = (0, 220, 0), (0, 0, 255)


# ---------------------------------------------------------------- dessin
def put(img, text, org, color, scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def tint(img, mask, color, a=0.4):
    m = mask > 0
    img[m] = ((1 - a) * img[m] + a * np.array(color)).astype(np.uint8)


def draw_axis(img, poly, angle, color):
    """Flèche depuis le centre ; 0° = vers le haut."""
    c = poly.mean(axis=0)
    length = 0.4 * max(np.ptp(poly[:, 0]), np.ptp(poly[:, 1]))
    a = math.radians(angle)
    tip = (int(c[0] - length * math.sin(a)), int(c[1] - length * math.cos(a)))
    cv2.arrowedLine(img, (int(c[0]), int(c[1])), tip, color, 2, tipLength=0.2)


# ---------------------------------------------------------------- souris / saisie
class Mouse:
    """Clic simple -> click ; glisser -> rect (x1, y1, x2, y2). take() les rend et les efface."""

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

    def take(self):
        click, rect, self.click, self.rect = self.click, self.rect, None, None
        return click, rect


@dataclass
class Pending:
    """Objet sélectionné, en attente de son nom."""
    cls: str | None
    mask: np.ndarray
    ref: Reference
    text: str = ""


# ---------------------------------------------------------------- les deux modes
def setup_step(vis, frame, dets, mouse):
    """Affiche les détections ; un clic ou un rectangle -> Pending, sinon None."""
    for d in dets:
        cv2.polylines(vis, [d.rect], True, CYAN, 2)
        put(vis, f"{d.cls} {d.conf:.2f}", (d.box[0], d.box[1] - 6), CYAN)
    put(vis, "SETUP : clic = objet YOLO | glisser = rectangle a la main | t = suivi", (10, 25), WHITE)
    if mouse.start and mouse.cur:
        cv2.rectangle(vis, mouse.start, mouse.cur, YELLOW, 2)

    click, rect = mouse.take()
    if click is not None:
        hit = [d for d in dets if d.mask[click[1], click[0]]]
        if hit:
            d = min(hit, key=lambda d: d.mask.sum())  # le plus petit objet sous le clic
            return Pending(d.cls, d.mask, make_reference(frame, d.mask, d.rect))
    if rect is not None:
        h, w = frame.shape[:2]
        rect = [max(0, rect[0]), max(0, rect[1]), min(w - 1, rect[2]), min(h - 1, rect[3])]
        mask = grabcut_mask(frame, rect)
        if mask is None:
            print("[!] silhouette non trouvée (fond trop proche de l'objet ?) : rectangle entier utilisé")
            mask = np.zeros((h, w), np.uint8)
            mask[rect[1]:rect[3], rect[0]:rect[2]] = 1
        # si YOLO voit un objet qui recouvre bien le rectangle, on lui rattache sa classe
        best = max(dets, key=lambda d: iou(d.box, rect), default=None)
        cls = best.cls if best is not None and iou(best.box, rect) > 0.5 else None
        return Pending(cls, mask, make_reference(frame, mask, box_corners(rect)))
    return None


def track_step(vis, frame, objs, dets, args):
    put(vis, "SUIVI : z = remettre a 0 | t = setup", (10, 25), WHITE)
    gray, hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    for o, det in zip(objs, assign_detections(objs, dets)):
        o.update(gray, hsv, det, args.smooth)
        if not o.visible:
            continue
        color = RED if o.angle is not None and abs(o.angle) > args.alert else GREEN
        if o.mask is not None:
            tint(vis, o.mask, color)
        cv2.polylines(vis, [o.poly], True, color, 2)
        if o.angle is not None:
            draw_axis(vis, o.poly, o.angle, color)
        angle = "--" if o.angle is None else f"{o.angle:+.1f} deg"
        put(vis, f"{o.name} {angle} ({o.src})", (o.box[0], o.box[1] - 6), color)


def type_name(p, key, objs):
    """Saisie du nom dans la fenêtre. Rend None une fois validé ou annulé."""
    if key in (13, 10):
        name = p.text.strip() or p.cls or f"objet{len(objs) + 1}"
        if not p.ref.textured:
            print(f"[!] '{name}' peu texturé : angle par la forme (silhouette) uniquement")
        if p.ref.hist is None:
            print(f"[!] '{name}' : couleur pas assez distincte du fond (transparent, blanc, gris ?) "
                  "-> suivi par YOLO et ORB seulement")
        objs.append(Tracked(name, p.cls, p.ref))
        store.save(objs)
        print(f"+ '{name}' enregistré (classe YOLO : {p.cls}, {len(p.ref.pts)} points ORB), angle = 0°")
        return None
    if key == 27:
        return None
    if key == 8:
        p.text = p.text[:-1]
    elif 32 <= key < 127:
        p.text += chr(key)
    return p


# ---------------------------------------------------------------- boucle
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="index webcam, 'rs' (RealSense) ou fichier vidéo")
    ap.add_argument("--model", default="yolo26n-seg")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640, help="taille d'entrée YOLO (320 = ~2x plus rapide)")
    ap.add_argument("--alert", type=float, default=15.0, help="seuil d'alerte en degrés")
    ap.add_argument("--smooth", type=float, default=0.4, help="lissage de l'angle (1 = aucun)")
    ap.add_argument("--track", action="store_true", help="démarrer directement en mode suivi")
    ap.add_argument("--reset", action="store_true", help="ignorer les objets déjà enregistrés")
    args = ap.parse_args()

    model = YOLO(MODELS / f"{args.model}.pt")
    device = 0 if torch.cuda.is_available() else "cpu"
    objs = [] if args.reset else store.load()
    for o in objs:
        o.reset()
    tracking = args.track and bool(objs)
    print(f"{len(objs)} objet(s) chargé(s). Mode : {'suivi' if tracking else 'setup'}")

    win, mouse, pending = "objets", Mouse(), None
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, mouse)
    tick, fps = cv2.getTickCount(), 0.0

    for frame in camera.frames(args.source):
        dets = detect(model, frame, args.conf, device, args.imgsz)
        vis = frame.copy()
        if tracking:
            track_step(vis, frame, objs, dets, args)
        elif pending is None:
            pending = setup_step(vis, frame, dets, mouse)

        for i, o in enumerate(objs):
            angle = f" {o.angle:+.1f}" if tracking and o.angle is not None else ""
            put(vis, f"{i + 1}. {o.name}{angle}", (10, 50 + 22 * i), GREY, 0.5)
        now = cv2.getTickCount()
        fps, tick = 0.9 * fps + 0.1 * cv2.getTickFrequency() / (now - tick), now
        put(vis, f"{fps:.0f} img/s", (vis.shape[1] - 90, 25), GREY, 0.5)
        if pending is not None:
            tint(vis, pending.mask, YELLOW, 0.5)
            cv2.polylines(vis, [pending.ref.corners.astype(np.int32)], True, YELLOW, 3)
            put(vis, f"Nom : {pending.text}_   (Entree = valider, Echap = annuler)", (10, vis.shape[0] - 15), YELLOW)

        cv2.imshow(win, vis)
        key = cv2.waitKey(1) & 0xFF
        if pending is not None:
            pending = type_name(pending, key, objs)
        elif key in (27, ord("q")):
            break
        elif key == ord("t") and objs:
            tracking = not tracking
            for o in objs:
                o.reset()
        elif key == ord("z") and tracking:
            for o in objs:
                if o.visible:
                    o.rebase(frame)
            store.save(objs)
            print("Angles remis à 0 pour les objets visibles.")
        elif key == ord("d") and objs:
            print(f"- '{objs.pop().name}' supprimé")
            store.save(objs)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
