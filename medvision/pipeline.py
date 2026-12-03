"""Image -> métadonnées des objets médicaux. Aucun affichage ici : voir display.py et run.py.

    from medvision import Pipeline
    pipe = Pipeline()
    for meta in pipe.process(frame):   # une image BGR (numpy)
        print(meta)  # {"objet": "syringe", "angle": -83.0, "rot": 0.4, "x": 398, "y": 362, "case": 1,
                     #  "longueur_mm": 138, "largeur_mm": 33, "conf": 0.91, "vu": True}
"""
import cv2
import torch
from ultralytics import YOLO

from .board import Board
from .config import DATA_DIR, DEFAULT_MODEL
from .faces import Faces, on_head
from .objects import MedObject


class Pipeline:
    """Détection YOLO -> têtes écartées -> par classe : axe, rotation, case de la planche, taille.

    model          : poids YOLO (seringue, bandage, ciseaux...).
    conf           : confiance YOLO minimale.
    ref_conf       : confiance exigée pour prendre la référence (rotation 0) d'un objet.
    imgsz          : taille d'entrée YOLO (320 = ~2x plus rapide).
    faces          : écarter les détections posées sur une tête.
    board          : cases de la planche ; par défaut celles gardées dans data/board.json.
    auto_calibrate : repérer les cases dès que les 9 sont visibles, tant qu'elles ne le sont pas.
    """

    def __init__(self, model=DEFAULT_MODEL, conf=0.5, ref_conf=0.65, imgsz=640, faces=True,
                 board=None, auto_calibrate=True):
        self.model = YOLO(str(model))
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.conf, self.ref_conf, self.imgsz = conf, ref_conf, imgsz
        self.faces = Faces() if faces else None
        self.board = Board.load() if board is None else board
        self.auto_calibrate = auto_calibrate
        self.objects = {}
        self.reset()

    @property
    def names(self):
        """Classe YOLO -> nom (ex. {0: "syringe", 1: "bandage", ...})."""
        return self.model.names

    def reset(self, board=None):
        """Oublie les objets suivis (et leurs références). `board` : nouvelles cases de planche."""
        self.objects = {c: MedObject(c, n) for c, n in self.names.items()}
        if board is not None:
            self.board = board

    def detect(self, frame):
        """Meilleure détection de chaque classe, hors têtes : {classe: (box, conf)}."""
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        heads = self.faces.heads(frame) if self.faces else []
        best = {}
        for b, c, sc in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            c = int(c)
            if not on_head(b, heads) and sc > best.get(c, (None, 0))[1]:
                best[c] = (b, sc)
        return best

    def process(self, frame):
        """Traite une image ; métadonnées des objets en cours de suivi (voir MedObject.meta)."""
        if self.auto_calibrate and not self.board.ok:
            self.calibrate_board(frame)
        best = self.detect(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        empty = Board()
        for c, o in self.objects.items():
            det = best.get(c)
            if det is not None and o.ref is None and det[1] < self.ref_conf:
                det = None  # pas assez sûr pour servir de référence
            o.update(frame, gray, det)
            if o.box is None:
                continue
            o.cell = self.board.cell_of(o.box, frame.shape) if self.board.ok else None
            o.measure(self.board if self.board.ok else empty, frame.shape)
        return [o.meta for o in self.objects.values() if o.box is not None]

    def reset_rotation(self, frame):
        """Rotation remise à 0 pour les objets visibles sur `frame`."""
        for o in self.objects.values():
            if o.seen and o.axis is not None:
                o.set_reference(frame, o.box, o.axis)

    def calibrate_board(self, frame, save=True):
        """Repère les 9 cases sur `frame`. True si réussi ; sinon les anciennes cases sont gardées.
        save : les garder dans data/board.json (+ image de contrôle data/board_cells.jpg)."""
        if not self.board.calibrate(frame):
            return False
        if save:
            self.board.save()
            cv2.imwrite(str(DATA_DIR / "board_cells.jpg"), self.board.draw(frame))
        return True
