"""Sauvegarde des objets enregistrés : data/objects/objects.json + un .npz par objet."""
import json
import math
import shutil
import uuid
from pathlib import Path

import numpy as np

from tracking import Reference, Tracked

STORE = Path(__file__).parent / "data" / "objects"
INDEX = STORE / "objects.json"


def save(objs):
    STORE.mkdir(parents=True, exist_ok=True)
    if INDEX.exists():
        shutil.copy(INDEX, STORE / "objects.json.bak")
    meta = []
    for o in objs:
        r = o.ref
        o.file = o.file or f"{uuid.uuid4().hex[:10]}.npz"
        np.savez(STORE / o.file, pts=r.pts, corners=r.corners,
                 des=r.des if r.des is not None else np.zeros((0, 32), np.uint8),
                 hist=r.hist if r.hist is not None else np.zeros(0))
        meta.append(dict(name=o.name, cls=o.cls, file=o.file, box=r.box, axis=r.axis, radius=r.radius,
                         color_area=r.color_area, color_axis=r.color_axis))
    tmp = INDEX.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    tmp.replace(INDEX)  # écriture atomique : jamais de fichier à moitié écrit


def load():
    if not INDEX.exists():
        return []
    objs = []
    for m in json.loads(INDEX.read_text()):
        z = np.load(STORE / m["file"])
        b = m["box"]
        current = "color_area" in m  # sinon : ancienne version, modèle de couleur bruité -> ignoré
        if not current:
            print(f"[!] '{m['name']}' enregistré avec une ancienne version : ré-enregistre-le pour le suivi par couleur")
        ref = Reference(box=b, corners=z["corners"], pts=z["pts"], des=z["des"] if len(z["des"]) else None,
                        axis=m["axis"], radius=m.get("radius") or 0.5 * math.hypot(b[2] - b[0], b[3] - b[1]),
                        hist=z["hist"] if current and z["hist"].size else None,
                        color_area=m.get("color_area", 0), color_axis=m.get("color_axis"))
        objs.append(Tracked(m["name"], m["cls"], ref, file=m["file"]))
    return objs
