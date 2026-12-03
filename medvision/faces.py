"""Têtes dans l'image (YuNet, OpenCV) : les détections YOLO posées sur une tête sont écartées
(une tête est souvent prise pour un bandage)."""
import urllib.request

import cv2

from .config import MODELS_DIR

YUNET = MODELS_DIR / "yunet.onnx"
YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")


class Faces:
    def __init__(self):
        if not YUNET.exists():
            print(f"Téléchargement du détecteur de visages -> {YUNET}")
            YUNET.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(YUNET_URL, YUNET)
        self.det = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 240), 0.6)

    def heads(self, img):
        """Carrés (x1, y1, x2, y2) des têtes : visage agrandi pour couvrir cheveux et menton."""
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
