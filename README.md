# visual-recognition

Reconnaissance des objets médicaux posés sur la planche colorée : **quel objet, où, dans quelle case,
orienté comment, de quelle taille**.

Objets reconnus (`models/medical.pt`, YOLO26n entraîné) : `syringe`, `bandage`, `scissors`,
`surgical_tape`, `adhesive_refill`, `saline_solution`, `paracetamol`.

## Organisation

```
medvision/              bibliothèque (aucune fenêtre : à importer dans une pipeline)
  pipeline.py           Pipeline : image -> métadonnées            <- point d'entrée
  objects.py            MedObject : suivi d'un objet (axe, rotation, taille)
  geometry.py           axe d'un objet dans son carré YOLO, longueur / largeur
  orb.py                rotation depuis une référence (points ORB)
  board.py              les 9 cases de la planche, échelle en mm
  faces.py              têtes à écarter (souvent prises pour un bandage)
  camera.py             sources : webcam, RealSense, vidéo, photos
  display.py            dessin du retour vidéo
  config.py             chemins
run.py                  programme principal (caméra + fenêtre + terminal)
detect.py               détection seule, évaluation du modèle
training/               construction du jeu de données et entraînement
models/medical.pt       modèle entraîné (seul fichier de models/ versionné)
```

Non versionnés : `data/` (cases de la planche repérées), `datasets/`, `runs/`, `weights/`, autres poids de `models/`.

## Installation

```bash
uv venv .venv --python 3.10          # python3-venv absent du système : on passe par uv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

Le détecteur de visages (`models/yunet.onnx`) est téléchargé au premier lancement.

## Utilisation dans une pipeline

```python
from medvision import Pipeline

pipe = Pipeline()                    # models/medical.pt, cases de la planche lues dans data/board.json
for meta in pipe.process(frame):     # frame : image BGR (numpy), une par appel, dans l'ordre du flux
    ...
```

`process` renvoie une liste de dictionnaires, un par objet suivi :

```python
{"objet": "syringe", "angle": -83.0, "rot": 0.4, "x": 398, "y": 362, "case": 1,
 "longueur_mm": 138, "largeur_mm": 33, "conf": 0.91, "vu": True}
```

| clé | signification |
|---|---|
| `objet` | classe YOLO |
| `angle` | axe de l'objet dans l'image, degrés, anti-horaire, 0 = horizontal. Ambigu à 180° près. |
| `rot` | rotation depuis la référence (1re détection sûre de l'objet). `pipe.reset_rotation(frame)` la remet à 0. |
| `x`, `y` | centre de l'objet, en pixels |
| `case` | case de la planche, 1 à 9 (1 = en bas à droite, 2 à sa gauche, etc., rangée par rangée vers le haut) ; `None` hors planche ou planche pas repérée |
| `longueur_mm`, `largeur_mm` | taille approximative (surestimée d'environ 10-15 %) ; `None` tant que la planche n'est pas repérée |
| `conf` | confiance YOLO |
| `vu` | `False` : pas détecté sur cette image, dernière position gardée (au plus 5 images) |

Un objet par classe. Les détections posées sur une tête sont écartées (`Pipeline(faces=False)` pour ne pas le faire).

**Cases de la planche** : repérées automatiquement dès que les 9 sont visibles, puis gardées dans
`data/board.json` (contrôle : `data/board_cells.jpg`). À refaire si la caméra ou la planche bouge :
`pipe.calibrate_board(frame)`, planche entière et vide de préférence. Dimensions de la planche
(390 x 268 mm) en haut de `medvision/board.py`. Caméra supposée au-dessus de la planche.

## Programme principal

```bash
python run.py --source 0           # webcam (rs = RealSense, ou fichier vidéo)
python run.py --source dossier/    # photos : angle, case et taille (une touche = photo suivante)
```

Une ligne par objet dans le terminal, quand il change de case ou au plus une fois par seconde :

```
syringe angle -83 deg (rot +0.4), x: 398, y: 362, case 1, taille ~138x33 mm
```

Touches : `z` = remettre la rotation à 0, `b` = repérer de nouveau les cases, `q` / Échap = quitter.
Options : `python run.py --help`.

## Détection seule, évaluation

```bash
python detect.py --source 0                         # carrés YOLO, sans angle ni suivi
python detect.py --source dossier/ --save sortie/   # images annotées écrites, sans fenêtre
python detect.py --eval                             # précision / rappel / mAP sur la validation
```

## Entraînement

```bash
python training/build_dataset.py <export Drive> "<dossier Archives photos>"   # -> datasets/medical
python training/train.py                                                      # -> models/medical.pt
```

Détails sur les sources et les annotations en tête de `training/build_dataset.py`.

## Webcam / RealSense sous WSL2

WSL2 ne voit pas les périphériques USB par défaut. Dans **PowerShell admin (Windows)** :

```powershell
winget install usbipd            # une seule fois
usbipd list                      # repérer le BUSID de la caméra (ex. 2-3)
usbipd bind --busid 2-3          # une seule fois
usbipd attach --wsl --busid 2-3  # à refaire après chaque débranchement / reboot
```

Puis dans WSL : `sudo modprobe uvcvideo && ls /dev/video*`.
Si `/dev/video*` existe mais n'est pas accessible : `sudo usermod -aG video $USER` puis relancer WSL.
