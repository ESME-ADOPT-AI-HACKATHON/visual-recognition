"""Accroche un carré sur chaque objet (seringue, bandage, ciseaux, en même temps) puis les SUIT,
même quand YOLO ne les voit plus.

    python track_medical.py --source 0                  # webcam (rs = RealSense, ou vidéo)
    python track_medical.py --source 0 --lock-conf 0.8  # accroche encore plus exigeante

Accrochage :
  - automatique : un même carré YOLO (même endroit d'une image à l'autre) vu sur au moins 70 % des
    images pendant --lock s, avec une confiance moyenne >= --lock-conf. Un seul objet suivi par classe.
    Une détection d'un instant (la tête prise pour un bandage) ne suffit donc pas.
  - clic sur un carré YOLO : accroche tout de suite,
  - glisser la souris autour de n'importe quel objet : accroche même si YOLO ne le connaît pas.
Suivi : tracker visuel ViT par objet (OpenCV, ~5 ms/image/objet), recalé sur YOLO quand YOLO voit
l'objet au même endroit. Chaque détection YOLO sert à un seul objet.
Perdu (tracker incertain et YOLO ne voit rien) : carré rouge ; il se raccroche à la prochaine
détection sûre de sa classe qui n'est pas déjà prise par un autre objet.
Têtes : un détecteur de visages (YuNet, OpenCV) écarte les détections YOLO posées sur une tête
(objet tenu devant le visage = écarté aussi ; --no-face pour désactiver).
Touches : r = tout lâcher, clic droit sur un carré = lâcher cet objet, q / Échap = quitter.
"""
import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

import camera

ROOT = Path(__file__).parent
VIT = ROOT / "models" / "vittrack.onnx"  # opencv_zoo object_tracking_vittrack_2023sep.onnx
VIT_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
           "object_tracking_vittrack/object_tracking_vittrack_2023sep.onnx")
YUNET = ROOT / "models" / "yunet.onnx"  # opencv_zoo face_detection_yunet_2023mar.onnx
YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
WIN = "suivi"
MATCH_IOU = 0.6     # recouvrement minimal détection YOLO <-> objet suivi pour recaler
REINIT_IOU = 0.7    # en dessous (ou tracker < REINIT_SCORE) : on recale le carré sur YOLO
REINIT_SCORE = 0.6
TRACK_OK = 0.4      # score du tracker seul suffisant pour dire "suivi"
COLORS = [(0, 220, 0), (255, 160, 0), (255, 0, 255), (0, 220, 220), (0, 140, 255)]


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, w) * max(0, h)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


class Faces:
    """Têtes (visage YuNet agrandi pour couvrir cheveux et menton), en coordonnées de l'image."""

    def __init__(self):
        if not YUNET.exists():
            raise SystemExit(f"Détecteur de visages absent : curl -L -o {YUNET} {YUNET_URL}  (ou --no-face)")
        self.det = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 240), 0.6)

    def heads(self, img):
        h, w = img.shape[:2]
        s = 320 / w
        small = cv2.resize(img, (320, int(h * s)))
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.det.detect(small)
        out = []
        for f in faces if faces is not None else []:
            x, y, fw, fh = (v / s for v in f[:4])
            out.append([x - 0.3 * fw, y - 0.5 * fh, x + 1.3 * fw, y + 1.2 * fh])
        return out


def on_head(box, heads):
    """La détection est surtout sur une tête (plus de la moitié de sa surface)."""
    area = (box[2] - box[0]) * (box[3] - box[1]) + 1e-9
    for hb in heads:
        w = min(box[2], hb[2]) - max(box[0], hb[0])
        h = min(box[3], hb[3]) - max(box[1], hb[1])
        if max(0, w) * max(0, h) > 0.5 * area:
            return True
    return False


def inside(pt, b):
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


class Target:
    """Un objet accroché : tracker ViT + recalage YOLO."""
    _next = 0

    def __init__(self, img, box, cls):
        if not VIT.exists():
            raise SystemExit(f"Poids du tracker absents : curl -L -o {VIT} {VIT_URL}")
        self.cls = cls
        self.color = COLORS[Target._next % len(COLORS)]
        Target._next += 1
        self.reinit(img, box)

    def reinit(self, img, box):
        p = cv2.TrackerVit_Params()
        p.net = str(VIT)
        self.tracker = cv2.TrackerVit_create(p)
        x1, y1, x2, y2 = map(int, box)
        self.tracker.init(img, (x1, y1, max(2, x2 - x1), max(2, y2 - y1)))
        self.box, self.score, self.lost = [x1, y1, x2, y2], 1.0, 0

    def track(self, img):
        ok, (x, y, w, h) = self.tracker.update(img)
        self.score = float(self.tracker.getTrackingScore())
        if ok:
            self.box = [x, y, x + w, y + h]
        return ok

    def confirm(self, img, det, tracker_ok):
        """det = détection YOLO attribuée à cet objet (ou None)."""
        if det is not None:
            if iou(det[0], self.box) < REINIT_IOU or self.score < REINIT_SCORE:
                self.reinit(img, det[0])
            self.lost = 0
        elif tracker_ok and self.score >= TRACK_OK:
            self.lost = 0
        else:
            self.lost += 1


class Candidate:
    """Détection pas encore accrochée : on vérifie qu'elle tient dans le temps au même endroit."""

    def __init__(self, now):
        self.t0, self.frames, self.hits, self.box, self.votes = now, 0, 0, None, {}

    def best(self):
        return max(self.votes, key=self.votes.get)


def assign(boxes, dets, min_iou):
    """Attribution gloutonne 1 détection = 1 carré, du meilleur recouvrement au moins bon."""
    pairs = sorted(((iou(b, d[0]), i, j) for i, b in enumerate(boxes) for j, d in enumerate(dets)), reverse=True)
    out, used_b, used_d = {}, set(), set()
    for o, i, j in pairs:
        if o < min_iou:
            break
        if i not in used_b and j not in used_d:
            out[i] = j
            used_b.add(i)
            used_d.add(j)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="webcam (0), 'rs' ou vidéo")
    ap.add_argument("--model", default=str(ROOT / "models" / "medical.pt"))
    ap.add_argument("--conf", type=float, default=0.4, help="confiance YOLO minimale (affichage, recalage)")
    ap.add_argument("--lock", type=float, default=1.0, help="secondes d'observation avant accroche auto (0 = jamais)")
    ap.add_argument("--lock-conf", type=float, default=0.65, help="confiance moyenne exigée pour accrocher / raccrocher")
    ap.add_argument("--lost", type=int, default=10, help="images sans confirmation avant 'perdu'")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--no-face", action="store_true", help="ne pas écarter les détections posées sur une tête")
    args = ap.parse_args()

    model = YOLO(args.model)
    device = 0 if torch.cuda.is_available() else "cpu"
    names = model.names
    faces = None if args.no_face else Faces()

    targets, cands = [], []
    mouse = {"down": None, "cur": None, "click": None, "drag": None, "rclick": None}

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            mouse["down"] = mouse["cur"] = (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and mouse["down"]:
            mouse["cur"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and mouse["down"]:
            (x0, y0) = mouse["down"]
            if abs(x - x0) > 10 and abs(y - y0) > 10:
                mouse["drag"] = [min(x0, x), min(y0, y), max(x0, x), max(y0, y)]
            else:
                mouse["click"] = (x, y)
            mouse["down"] = None
        elif ev == cv2.EVENT_RBUTTONUP:
            mouse["rclick"] = (x, y)

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    t_prev, fps = time.monotonic(), 0.0

    for img in camera.frames(args.source):
        now = time.monotonic()
        r = model.predict(img, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
        dets = [(b.tolist(), int(c), float(s)) for b, c, s in
                zip(r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu())]
        heads = faces.heads(img) if faces else []
        rejected = [d for d in dets if on_head(d[0], heads)]
        dets = [d for d in dets if not on_head(d[0], heads)]

        # --- 1. suivi des objets accrochés ---
        oks = [t.track(img) for t in targets]
        match = assign([t.box for t in targets], dets, MATCH_IOU)
        for i, t in enumerate(targets):
            t.confirm(img, dets[match[i]] if i in match else None, oks[i])
        taken = set(match.values())
        # perdus : raccroche à une détection sûre de sa classe, libre et loin des autres objets
        for t in targets:
            if t.lost >= args.lost and t.cls is not None:
                free = [j for j, d in enumerate(dets) if j not in taken and d[1] == t.cls and d[2] >= args.lock_conf
                        and all(iou(d[0], o.box) < 0.3 for o in targets if o is not t)]
                if free:
                    j = max(free, key=lambda j: dets[j][2])
                    t.reinit(img, dets[j][0])
                    taken.add(j)
        # deux trackers partis sur le même objet : on garde le plus sûr
        keep = []
        for t in sorted(targets, key=lambda t: (t.lost, -t.score)):
            if all(iou(t.box, k.box) < 0.5 for k in keep):
                keep.append(t)
        targets = [t for t in targets if t in keep]

        # --- 2. accrochage manuel ---
        if mouse["drag"]:
            targets.append(Target(img, mouse["drag"], None))
            mouse["drag"] = None
        if mouse["click"]:
            hit = [j for j, d in enumerate(dets) if inside(mouse["click"], d[0]) and j not in taken]
            if hit:
                j = max(hit, key=lambda j: dets[j][2])
                targets = [t for t in targets if t.cls != dets[j][1]]  # remplace l'objet de cette classe
                targets.append(Target(img, dets[j][0], dets[j][1]))
                taken.add(j)
            mouse["click"] = None
        if mouse["rclick"]:
            targets = [t for t in targets if not inside(mouse["rclick"], t.box)]
            mouse["rclick"] = None

        # --- 3. accrochage auto : candidats qui tiennent dans le temps ---
        if args.lock > 0:
            rest = [j for j, d in enumerate(dets) if j not in taken
                    and all(iou(d[0], t.box) < 0.3 for t in targets)]
            m = assign([c.box for c in cands], [dets[j] for j in rest], 0.3)
            for i, c in enumerate(cands):
                c.frames += 1
                if i in m:
                    box, cls, s = dets[rest[m[i]]]
                    c.box, c.hits = box, c.hits + 1
                    c.votes[cls] = c.votes.get(cls, 0) + s
            for k, j in enumerate(rest):
                if k not in m.values():
                    c = Candidate(now)
                    c.box, c.frames, c.hits, c.votes = dets[j][0], 1, 1, {dets[j][1]: dets[j][2]}
                    cands.append(c)
            have = {t.cls for t in targets}
            alive = []
            for c in cands:
                if c.hits < 0.7 * c.frames and c.frames > 3:
                    continue  # trop intermittent : oublié
                cls = c.best()
                if now - c.t0 >= args.lock and c.hits >= 0.7 * c.frames:
                    if cls not in have and c.votes[cls] / c.hits >= args.lock_conf:
                        targets.append(Target(img, c.box, cls))
                        have.add(cls)
                        continue
                    if now - c.t0 > 3 * args.lock:
                        continue  # jamais assez sûr, ou classe déjà suivie : on repart de zéro
                alive.append(c)
            cands = alive

        # --- affichage ---
        vis = img.copy()
        for b, c, s in dets:  # détections YOLO brutes, en fin
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (180, 180, 180), 1)
            cv2.putText(vis, f"{names[c]} {s:.2f}", (x1, y2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        for b, c, s in rejected:  # écartées : sur une tête
            x1, y1, x2, y2 = map(int, b)
            cv2.line(vis, (x1, y1), (x2, y2), (0, 0, 160), 1)
            cv2.line(vis, (x1, y2), (x2, y1), (0, 0, 160), 1)
        for hb in heads:
            x1, y1, x2, y2 = map(int, hb)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (120, 0, 120), 1)
            cv2.putText(vis, "tete", (x1, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 0, 120), 1)
        for c in cands:  # en attente d'accroche
            x1, y1, x2, y2 = map(int, c.box)
            k = min(1.0, (now - c.t0) / args.lock)
            cv2.line(vis, (x1, y1 - 3), (x1 + int(k * (x2 - x1)), y1 - 3), (0, 200, 255), 3)
        for t in targets:
            x1, y1, x2, y2 = map(int, t.box)
            lost = t.lost >= args.lost
            col = (0, 0, 255) if lost else t.color
            label = names[t.cls] if t.cls is not None else "objet"
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 3)
            cv2.putText(vis, f"{label} {'PERDU' if lost else ''}", (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
        if mouse["down"]:
            cv2.rectangle(vis, mouse["down"], mouse["cur"], (0, 255, 255), 2)
        fps = 0.9 * fps + 0.1 / max(1e-3, now - t_prev)
        t_prev = now
        cv2.putText(vis, f"{fps:.0f} img/s  {len(targets)} suivi(s)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)
        cv2.imshow(WIN, vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("r"):
            targets, cands = [], []
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
