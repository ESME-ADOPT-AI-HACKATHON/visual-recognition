"""Reconnaissance des objets médicaux posés sur la planche : quel objet, où, dans quelle case,
orienté comment, de quelle taille.

    camera.py    sources d'images (webcam, RealSense, vidéo, photos)
    pipeline.py  Pipeline : image -> métadonnées (point d'entrée pour une intégration)
    objects.py   MedObject : suivi d'un objet (axe, rotation, taille)
    geometry.py  axe d'un objet dans son carré YOLO, longueur / largeur
    orb.py       rotation depuis une référence par points ORB
    board.py     les 9 cases de la planche et l'échelle en mm
    faces.py     têtes à écarter des détections
    display.py   dessin du retour vidéo
"""
from .board import Board
from .objects import MedObject
from .pipeline import Pipeline

__all__ = ["Board", "MedObject", "Pipeline"]
