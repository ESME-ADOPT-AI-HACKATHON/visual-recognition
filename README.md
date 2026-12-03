# visual-recognition
visual recognition (HSV saturation, torch, etc ....)
aaaah
## Programme principal : `medical_angle.py`

```bash
python medical_angle.py --source 0        # webcam (rs = RealSense, vidéo, ou dossier de photos)
```

Pour chaque objet médical détecté (seringue, bandage, ciseaux), métadonnées dans `MedObject.meta`
et une ligne dans le terminal :

```
syringe angle -83 deg (rot +0.4), x: 398, y: 362, case 1, taille ~138x33 mm
```

- **angle** : axe de l'objet dans l'image (degrés, anti-horaire, 0 = horizontal, ambigu à 180°) ; **rot** : rotation depuis la référence (`z` = remise à 0).
- **x, y** : centre de l'objet en pixels.
- **case** : case de la planche colorée, 1 à 9 : case 1 en bas à droite, 2 à sa gauche, etc., rangée par rangée vers le haut (`board.py`). Les cases sont repérées automatiquement dès que les 9 sont visibles, puis gardées dans `data/board.json` (image de contrôle `data/board_cells.jpg`). **`b`** = les repérer de nouveau, planche entière et vide de préférence, à refaire si la caméra ou la planche bouge. `case ?` = planche pas encore repérée.
- **taille** (`longueur_mm`, `largeur_mm`) : approximative. Échelle tirée de la planche (390 x 268 mm, cadre de ~17/12 mm compris, réglable en haut de `board.py`), longueur/largeur déduites du carré YOLO et de l'angle. Le carré YOLO a un peu de marge : la taille est un peu surestimée (~10-15 %). Caméra supposée au-dessus de la planche.

## Setup YOLO26

```bash
# venv créé avec uv (python3-venv absent du système)
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

Poids dans `models/` (téléchargés automatiquement au premier lancement, ignorés par git).

```bash
python yolo_demo.py --source image.jpg        # image / vidéo
python yolo_demo.py --source 0                # webcam
python yolo_demo.py --source rs --seg         # RealSense : masque + distance (m)
```

### Webcam / RealSense sous WSL2

WSL2 ne voit pas les périphériques USB par défaut. Dans **PowerShell admin (Windows)** :

```powershell
winget install usbipd            # une seule fois
usbipd list                      # repérer le BUSID de la caméra (ex. 2-3)
usbipd bind --busid 2-3          # une seule fois
usbipd attach --wsl --busid 2-3  # à refaire après chaque débranchement / reboot
```

Puis dans WSL : `sudo modprobe uvcvideo && ls /dev/video*`.
Si `/dev/video*` existe mais n'est pas accessible : `sudo usermod -aG video $USER` puis relancer WSL.

## Angle des objets (`object_angle.py`)

1. **Setup** : montrer l'objet à la caméra, puis
   - **cliquer** sur un objet détecté par YOLO (rectangle auto via YOLO-seg), ou
   - **glisser la souris** autour de **n'importe quel objet**, même non détecté : la silhouette est extraite dans le rectangle (GrabCut, affichée en jaune).

   Taper son nom (ex. `bouteille`) + Entrée → son angle actuel = **0°**.
2. **Suivi** (touche **`t`**) : affiche l'angle de chaque objet (en degrés, + = anti-horaire), en rouge au-delà de `--alert` (15° par défaut). `z` remet à 0, `d` supprime le dernier objet, `q` quitte.

```bash
python object_angle.py --source 0            # webcam
python object_angle.py --source 0 --track    # reprendre les objets enregistrés (data/objects/)
```

Code : `object_angle.py` (fenêtre, souris, touches) · `tracking.py` (vision : référence, couleur, ORB, angle, anti-bruit) · `store.py` (sauvegarde) · `camera.py` (webcam / RealSense / vidéo).

- **Où est l'objet ?** YOLO s'il connaît la classe, sinon sa **couleur** (CamShift, couleurs apprises face au fond à l'enregistrement), recalé par ORB. Perdu, il est recherché dans toute l'image.
- **Bruit :** les pixels blancs/gris/noirs (teinte non fiable) sont ignorés ; un objet dont la couleur ne se distingue pas du fond (bouteille transparente...) n'est pas suivi par couleur. L'angle suit la médiane des 3 dernières mesures ; un objet disparu reste affiché 5 images (`?`) avant d'être `perdu`.
- **Quel angle ?** ORB (détails visuels comparés à la référence : précis, ±180°) ; pour un objet uni, axe de la silhouette (masque YOLO-seg ou couleur).
- Seule la rotation **dans le plan de l'image** est mesurée.
- En passant en suivi, un objet uni non reconnu par YOLO doit être **à l'endroit où il a été enregistré** (le tracker part de là).
- L'objet doit **contraster en couleur avec le fond**.
- Lent ? `--imgsz 320` (YOLO ~2x plus rapide). Le nombre d'images/s est affiché en haut à droite.
- Sauvegarde : `data/objects/objects.json` (copie de secours `objects.json.bak` avant chaque écriture).

## Objets médicaux (`models/medical.pt` : seringue, bandage, ciseaux)

```bash
python yolo_test.py --source 0        # détection seule
python track_medical.py --source 0    # accroche + suivi de plusieurs objets (tracker ViT), têtes écartées
python medical_angle.py --source 0    # angle : axe (orientation absolue) + rotation depuis la référence (z = 0)
```
Poids en plus dans `models/` : `vittrack.onnx` (tracker) et `yunet.onnx` (visages), d'opencv_zoo.
