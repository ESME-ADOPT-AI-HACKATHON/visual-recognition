# visual-recognition
visual recognition (HSV saturation, torch, etc ....)
aaaah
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

1. **Setup** : montrer l'objet à la caméra, **cliquer dessus** (rectangle auto via YOLO-seg) ou touche **`m`** pour dessiner le rectangle à la main, puis taper son nom (ex. `bouteille`) + Entrée → son angle actuel = **0°**.
2. **Suivi** (touche **`t`**) : affiche l'angle de chaque objet (en degrés, + = anti-horaire), en rouge au-delà de `--alert` (15° par défaut). `z` remet à 0, `d` supprime le dernier objet, `q` quitte.

```bash
python object_angle.py --source 0            # webcam
python object_angle.py --source 0 --track    # reprendre les objets enregistrés (data/objects/)
```

YOLO sert à **trouver** l'objet ; l'angle vient de la comparaison des points ORB avec la référence (précis, ±180°), avec en secours l'axe du masque de segmentation (objets peu texturés, moins précis). Seule la rotation **dans le plan de l'image** est mesurée.
