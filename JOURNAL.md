# JOURNAL — Projet G1 préhension intelligente

## 2026-12-02 — Lancement
**Donné par l'utilisateur :**
- Objectif : robot humanoïde **Unitree G1** capable de **préhension intelligente et prédictive**.
- Repo de départ : `visual-recognition` (README seul : "HSV saturation, torch, etc.").
- Panorama des modèles de vision open-source fourni :
  - RF-DETR (détection/segmentation/keypoints temps réel) — Apache 2.0
  - SAM 3 (masques promptables) — licence Meta custom
  - Grounding DINO (boîtes zero-shot) — Apache 2.0
  - GLM-OCR (texte), Depth Anything 3 (profondeur), CLIP (embeddings)
  - YOLO26 (AGPL-3.0), DINOv3 (licence Meta), Florence-2, Qwen3.5
- Question : quel algo est le plus adapté ?

**Réponse / décision proposée :**
- Aucun modèle seul ne fait de la préhension → pipeline : *quoi saisir* (perception) → *où en 3D* (profondeur) → *comment saisir* (pose de grasp) → *anticiper* (suivi/prédiction).
- Cœur recommandé : **SAM 3** (prompt texte + tracking vidéo = base du "prédictif"), avec **RF-DETR** comme détecteur temps réel embarqué / fallback licence Apache.
- Profondeur : caméra RGB-D du G1 en priorité ; Depth Anything 3 en complément.
- À valider : licences, matériel exact (version EDU ? GPU déporté ?), mains (Dex3 / pince).

## 2026-12-02 — Contrainte de temps
**Donné :** hackathon de **3 jours**.
**Décision :** réduire au minimum qui marche → RF-DETR (pré-entraîné COCO) + profondeur RealSense + filtre de Kalman pour le prédictif + saisie par règle simple (pas de réseau de grasp). SAM 3 / Depth Anything 3 / grasp-net = bonus seulement si le reste marche.
Plan : J1 perception 3D, J2 prédiction + bras en simu, J3 sur le vrai robot + démo.

## 2026-12-02 — Suivi d'angle d'objets
**Demandé :** enregistrer des objets montrés à la caméra en les nommant (ex. "bouteille"), angle de référence = 0, puis détecter un changement d'angle grâce à YOLO + un rectangle (auto ou à la main).
**Fait :** `object_angle.py`. YOLO26-seg localise ; angle par ORB + `estimateAffinePartial2D` vs la référence ; secours = axe principal du masque (ambiguïté 180° levée avec la valeur précédente). Les boîtes YOLO étant alignées sur les axes, elles ne donnent pas d'angle.
**Test synthétique (bus.jpg tourné) :** ORB exact de -170° à +150° ; axe seul ±5–9° d'erreur et YOLO perd l'objet au-delà d'environ 30–45°. Pas encore testé à la webcam.

## 2026-12-02 — Objets non détectés par YOLO
**Demandé :** pouvoir encadrer un objet que YOLO ne détecte pas, et ne pas dépendre que de la forme.
**Fait :** rectangle à la souris (glisser) ; silhouette par GrabCut ; localisation par tracker MIL quand YOLO ne voit pas l'objet, recalé par ORB ou par la silhouette en cas de dérive.
**Test synthétique (objet uni, non détecté, tourné de -87° à +120° en se déplaçant) :** erreur moyenne 0,2°, max 0,5°, ~90 ms par image sur CPU. Pas encore testé à la webcam.

## 2026-12-02 — "ça lag à mort et efface les data"
**Mesuré :** GrabCut ~105 ms par objet et par image + tracker MIL ~25 ms → plus de 300 ms par image avec 3 objets ; le tampon de la caméra accumulait du retard.
**Corrigé :** GrabCut seulement à l'enregistrement (il sert à apprendre un modèle de couleur objet/fond) ; suivi par CamShift ; MIL supprimé ; tampon caméra = 1 image. Objet uni : environ 5 ms par objet (erreur max 0,4° en test synthétique). YOLO ~38 ms sur CPU (`--imgsz 320` ≈ 17 ms).
**Données :** canette et bouteille, toutes deux classées "bottle", prenaient la même détection, et `z` pouvait écraser une référence avec l'autre → attribution 1 détection = 1 objet. Sauvegarde atomique + `objects.json.bak`. "uma" (ancienne version, sans modèle de couleur) est à ré-enregistrer.
**Ouvert :** sens exact de "efface les data" à confirmer avec l'utilisateur.

## 2026-12-02 — Fenêtre noire
**Constaté :** 2 `object_angle.py` + mon test figés en état D sur /dev/video0 ; dmesg : `vhci_hcd ... urb->status -104` → liaison USB/IP coupée, pilote bloqué. Cause probable (non prouvée) : `CAP_PROP_BUFFERSIZE=1` ajouté juste avant.
**Corrigé :** BUFFERSIZE retiré ; lecture de la webcam dans un fil séparé qui ne garde que la dernière image (pas de retard qui s'accumule) ; délai de 8 s sans image → message avec la marche à suivre et sortie, au lieu d'une fenêtre noire.
**À faire par l'utilisateur :** `wsl --shutdown` (les processus en état D ne se tuent pas) puis `usbipd attach`.

## 2026-12-02 — "petites formes" et nettoyage
**Constaté (captures) :** suivi couleur de la bouteille qui envahit sweat/visage, puis taches éparses sur le mur et les cheveux.
**Cause :** zone de recherche plus grande que l'image ; teinte = bruit sur les pixels peu saturés ou sombres ; bouteille transparente = modèle de couleur appris sur le mur ; angle de la tache comparé à l'axe de la bouteille entière.
**Fait :** cercle limité à la taille de l'objet + contrôle de taille ; pixels sans teinte fiable ignorés ; modèle de couleur refusé à l'enregistrement s'il ne distingue pas l'objet ; axe de référence mesuré sur la silhouette couleur. Code découpé en `object_angle.py` / `tracking.py` / `store.py` / `camera.py`. Anti-bruit : carte de couleur lissée (espace + temps), silhouette d'un seul tenant sans trous, médiane des 3 dernières mesures d'angle, objet gardé 5 images avant « perdu », recherche dans toute l'image quand il est perdu.
**Test synthétique (objet uni tournant ±60° en bougeant, bruit capteur, taches colorées, faux objet collé 1 image sur 8, sweat rouge) :** erreur max 17,2° -> 7,7°, tremblement 2,24° -> 0,27° par image, erreur moyenne 3,1° -> 3,9° (léger retard dû au filtrage). Pas encore testé à la webcam.
**Données :** les modèles de couleur enregistrés avant ce changement sont ignorés -> ré-enregistrer les objets.

## 2026-12-02 — Entraînement sur la machine distante
**Demandé :** lancer `train_medical.py` en SSH sur 100.119.144.40 (RTX 4090) avec le minimum installé.
**Fait :** copié `train_medical.py`, `models/yolo26n.pt` et `datasets/medical` dans `~/visual-recognition` ; `path` de `data.yaml` adapté là-bas ; venv `.venv` (ultralytics 8.4.225, torch 2.14.1+cu130). Pas de clé SSH installée sur la machine (refusé), accès par mot de passe.
**Résultat :** 100 époques en ~1,6 min ; meilleur mAP50-95 val 0,86 (époque 77), mAP50 = 1,0 sur 60 images. Récupéré dans `models/medical.pt` et `runs/medical_remote/`.

## 2026-12-03 — Ajout des ciseaux
**Donné :** nouvel export Drive (`datasets/gdrive_raw/drive_20261203`) : seringues et bandages identiques, plus `dataset_ciseaux` (124 images, classe 2) et `Photos ciseaux` (originales).
**Constaté :** les images ciseaux annotées ont le cadre orange DESSINÉ dans les pixels, comme les seringues.
**Fait :** `build_medical_dataset.py` passe à 3 classes et retrouve aussi les originales des ciseaux par ressemblance (124/124 trouvées, boîtes vérifiées à l'œil). Dataset : 336 train / 85 val.
**Résultat (4090, 100 époques, ~2 min) :** mAP50 = 1,0, meilleur mAP50-95 val 0,852 (époque 90). Modèle 3 classes dans `models/medical.pt` ; l'ancien (2 classes) gardé dans `models/medical_2classes.pt`.

## 2026-12-03 — "le nouveau modèle n'est pas sur mon PC" / ciseaux non vus en main
**Vérifié (SSH) :** `models/medical.pt` du 4090 = celui du PC local (même md5, 3 classes seringue/bandage/ciseaux, 08:52). Aucun autre modèle YOLO sur la machine (le dossier `thomas_src` ne contient que du MuJoCo). Seul écart : `runs/medical_2classes` là-bas a été écrasé par un entraînement de 150 époques (22:34), non récupéré.
**Cause probable de « pas de ciseaux en main » :** les 124 photos de ciseaux sont toutes posées à plat sur la planche, vues d'en haut ; aucune en main à la webcam. Pas encore confirmé à la webcam par l'utilisateur.
