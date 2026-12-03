"""Programme principal : objets médicaux à la caméra, avec retour vidéo et métadonnées dans le terminal.

    python run.py --source 0            # webcam (rs = RealSense, ou fichier vidéo)
    python run.py --source dossier/     # photos : axe, case et taille seulement (une touche = suivante)
    python run.py --source 0 --alert 30

Pour chaque objet : une ligne quand il change de case, sinon au plus une fois par --print-every secondes,
ex. « syringe angle -83 deg (rot +0.4), x: 398, y: 362, case 1, taille ~138x33 mm ».
Touches : z = remettre à 0 la rotation des objets visibles, b = repérer les cases de la planche,
          q / Échap = quitter.
"""
import argparse
import time

import cv2

from medvision import Board, Pipeline
from medvision.camera import is_stream, open_source
from medvision.config import DEFAULT_MODEL
from medvision.display import draw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="webcam (0), 'rs', vidéo, image ou dossier d'images")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--ref-conf", type=float, default=0.65, help="confiance exigée pour prendre la référence")
    ap.add_argument("--alert", type=float, default=15.0, help="rotation (degrés) au-delà de laquelle on passe en rouge")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--no-face", action="store_true", help="ne pas écarter les détections posées sur une tête")
    ap.add_argument("--print-every", type=float, default=1.0, help="secondes entre deux lignes d'un même objet")
    args = ap.parse_args()

    stream = is_stream(args.source)
    pipe = Pipeline(args.model, conf=args.conf, ref_conf=args.ref_conf, imgsz=args.imgsz,
                    faces=not args.no_face, board=None if stream else Board(), auto_calibrate=stream)
    if stream:
        print("Cases de la planche chargées depuis data/board.json ; b = les repérer de nouveau." if pipe.board.ok else
              "Cases de la planche pas encore repérées : repérage automatique dès que les 9 cases sont visibles.")
    printed = {}  # classe -> (case affichée, heure) : on n'écrit pas la même ligne à chaque image
    tick, fps = cv2.getTickCount(), 0.0

    for name, frame in open_source(args.source):
        if stream:
            was_ok = pipe.board.ok
            pipe.process(frame)
            if pipe.board.ok and not was_ok:
                print("Cases repérées et gardées dans data/board.json (contrôle : data/board_cells.jpg).")
        else:  # photos indépendantes : pas de référence, chaque photo a sa planche
            s = min(1.0, 900 / max(frame.shape[:2]))  # photos de téléphone : à l'échelle de l'écran
            frame = cv2.resize(frame, None, fx=s, fy=s)
            pipe.reset(Board())
            pipe.calibrate_board(frame, save=False)
            pipe.process(frame)

        now = time.monotonic()
        for c, o in pipe.objects.items():
            if o.box is None:
                continue
            if not stream:
                print(name, o.describe(pipe.board.ok, rot=False), f"conf {o.conf:.2f}")
            elif o.seen:
                cell, at = printed.get(c, (None, 0.0))
                if o.cell != cell or now - at >= args.print_every:
                    print(o.describe(pipe.board.ok))
                    printed[c] = (o.cell, now)

        t = cv2.getTickCount()
        fps, tick = 0.9 * fps + 0.1 * cv2.getTickFrequency() / (t - tick), t
        cv2.imshow("angle medical", draw(frame, list(pipe.objects.values()), args.alert, stream, fps))
        key = cv2.waitKey(1 if stream else 0) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("z"):
            pipe.reset_rotation(frame)
            print("Angles remis à 0 pour les objets visibles.")
        if key == ord("b"):
            print("Cases repérées et gardées dans data/board.json (contrôle : data/board_cells.jpg)."
                  if pipe.calibrate_board(frame) else
                  "Repérage raté : il faut voir les 9 cases (planche entière, vide de préférence). Anciennes cases gardées.")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
