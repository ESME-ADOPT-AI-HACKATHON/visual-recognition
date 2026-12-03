"""Sources d'images : webcam (index), RealSense ("rs"), fichier vidéo, image ou dossier d'images.

    for name, img in open_source("0"):   # name = None pour un flux, nom du fichier pour une photo
        ...
"""
import os
import threading
from pathlib import Path

import cv2
import numpy as np

IMAGES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
TIMEOUT = 8.0  # s sans image -> on abandonne avec un message au lieu d'une fenêtre noire

STUCK = """
Aucune image de la webcam depuis {t:.0f} s : la liaison USB/IP (Windows -> WSL) est sans doute coupée.
  1. Ferme ce programme ; dans WSL, vérifie qu'aucun autre ne tient la caméra :  fuser -v /dev/video*
  2. PowerShell admin (Windows) :  usbipd detach --busid <BUSID>   puis   usbipd attach --wsl --busid <BUSID>
  3. Si des processus restent bloqués (état D dans `ps`) :  wsl --shutdown  depuis Windows, puis relancer.
"""


def is_stream(source):
    """Flux (webcam, RealSense, vidéo) plutôt que photos indépendantes (image ou dossier)."""
    p = Path(source)
    return source == "rs" or source.isdigit() or (not p.is_dir() and p.suffix.lower() not in IMAGES)


def open_source(source):
    """(nom, image BGR) pour chaque image de la source. nom = None pour un flux."""
    if is_stream(source):
        return ((None, img) for img in frames(source))
    return stills(source)


def frames(source):
    """Images d'un flux : webcam ("0", "1"...), RealSense ("rs") ou fichier vidéo."""
    if source == "rs":
        for img, _depth in realsense_frames():
            yield img
    elif source.isdigit():
        yield from _webcam(int(source))
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise SystemExit(f"Fichier {source} illisible.")
        while True:
            ok, img = cap.read()
            if not ok:
                return
            yield img


def stills(source):
    """(nom du fichier, image) pour une image ou toutes les images d'un dossier."""
    p = Path(source)
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGES) if p.is_dir() else [p]
    for f in files:
        img = cv2.imread(str(f))
        if img is not None:
            yield f.name, img


def realsense_frames():
    """(couleur BGR, profondeur en mètres alignée sur la couleur) depuis une caméra RealSense."""
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipe.start(cfg)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)
    try:
        while True:
            f = align.process(pipe.wait_for_frames())
            c, d = f.get_color_frame(), f.get_depth_frame()
            if c and d:
                yield np.asanyarray(c.get_data()), np.asanyarray(d.get_data()) * scale
    finally:
        pipe.stop()


def capture_indices():
    """Numéros /dev/videoN qui donnent des images : chaque webcam crée aussi une entrée de
    métadonnées (index 1 dans sysfs) qu'OpenCV ne peut pas ouvrir."""
    out = []
    for d in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:])):
        if (d / "index").read_text().strip() == "0":
            out.append(int(d.name[5:]))
    return out


def _webcam(index):
    """Lit la webcam dans un fil séparé et ne rend que l'image la plus récente : pas de retard qui
    s'accumule quand le traitement est plus lent que la caméra (sans toucher aux tampons du pilote,
    que usbip supporte mal)."""
    state = {"img": None, "n": 0, "done": False, "err": None}
    cond = threading.Condition()

    def reader():
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)  # ouverture ici : elle peut bloquer sous usbip
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # obligatoire via usbip (WSL2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            ok = capture_indices()
            state["err"] = (f"Caméra {index} introuvable. Caméras utilisables : --source "
                            f"{' ou '.join(map(str, ok))}" if ok else
                            f"Caméra {index} introuvable (sous WSL2 : usbipd attach, voir README).")
        while cap.isOpened():
            ok, img = cap.read()
            if not ok:
                break
            with cond:
                state["img"], state["n"] = img, state["n"] + 1
                cond.notify_all()
        with cond:
            state["done"] = True
            cond.notify_all()

    threading.Thread(target=reader, daemon=True).start()
    seen = 0
    while True:
        with cond:
            if not cond.wait_for(lambda: state["n"] > seen or state["done"], timeout=TIMEOUT):
                print(STUCK.format(t=TIMEOUT), flush=True)
                os._exit(1)  # le fil de lecture est bloqué dans le pilote : sortie immédiate
            if state["n"] == seen:  # caméra fermée
                if state["err"]:
                    raise SystemExit(state["err"])
                return
            img, seen = state["img"], state["n"]
        yield img
