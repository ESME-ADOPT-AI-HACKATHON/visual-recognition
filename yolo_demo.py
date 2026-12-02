"""Démo YOLO26 : image, vidéo, webcam (0) ou RealSense ("rs").

Exemples :
    python yolo_demo.py --source image.jpg
    python yolo_demo.py --source 0                 # webcam
    python yolo_demo.py --source rs --seg          # RealSense + segmentation + profondeur
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

MODELS = Path(__file__).parent / "models"


def realsense_frames():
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0")
    p.add_argument("--model", default="yolo26n")
    p.add_argument("--seg", action="store_true", help="modèle de segmentation (-seg)")
    p.add_argument("--conf", type=float, default=0.4)
    a = p.parse_args()

    name = a.model + ("-seg" if a.seg and not a.model.endswith("-seg") else "")
    model = YOLO(MODELS / f"{name}.pt")
    device = 0 if torch.cuda.is_available() else "cpu"

    if a.source not in ("rs",) and not a.source.isdigit():
        for r in model.predict(a.source, conf=a.conf, device=device, stream=True):
            print([(r.names[int(c)], round(float(s), 2)) for c, s in zip(r.boxes.cls, r.boxes.conf)])
            cv2.imshow("yolo26", r.plot())
            if cv2.waitKey(0 if r.path.lower().endswith((".jpg", ".png")) else 1) == 27:
                break
        return

    frames = realsense_frames() if a.source == "rs" else None
    cap = None if frames else cv2.VideoCapture(int(a.source), cv2.CAP_V4L2)
    if cap is not None:
        # MJPG obligatoire via usbip (WSL2) : en YUYV les images arrivent tronquées (écran vert)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if cap is not None and not cap.isOpened():
        raise SystemExit(
            f"Caméra {a.source} introuvable (aucun /dev/video{a.source}).\n"
            "Sous WSL2 : attacher la webcam avec usbipd côté Windows (voir README), "
            "puis `sudo modprobe uvcvideo`."
        )
    while True:
        if frames:
            img, depth = next(frames)
        else:
            ok, img = cap.read()
            depth = None
            if not ok:
                break
        r = model.predict(img, conf=a.conf, device=device, verbose=False)[0]
        vis = r.plot()
        if depth is not None:
            for i, box in enumerate(r.boxes.xyxy.int().tolist()):
                x1, y1, x2, y2 = box
                if r.masks is not None:
                    m = cv2.resize(r.masks.data[i].cpu().numpy(), img.shape[1::-1]) > 0.5
                    zs = depth[m]
                else:
                    zs = depth[y1:y2, x1:x2].ravel()
                zs = zs[zs > 0]
                if zs.size:
                    cv2.putText(vis, f"{np.median(zs):.2f} m", (x1, y2 + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("yolo26", vis)
        if cv2.waitKey(1) == 27:  # Échap pour quitter
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
