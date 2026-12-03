"""Retour vidéo : carrés, axes et textes dessinés sur l'image."""
import math

import cv2

GREEN, RED, GREY, WHITE, ORANGE = (0, 220, 0), (0, 0, 255), (180, 180, 180), (255, 255, 255), (0, 170, 255)


def put(img, text, org, color, scale=0.6):
    """Texte lisible sur tout fond (contour noir)."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def draw_axis(img, box, axis, color):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    L = 0.5 * math.hypot(box[2] - box[0], box[3] - box[1])
    dx, dy = L * math.cos(math.radians(axis)), -L * math.sin(math.radians(axis))
    cv2.line(img, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), color, 2)


def draw(frame, objects, alert=15.0, stream=True, fps=None):
    """Copie de `frame` annotée. Vert = vu, rouge = tourné de plus de `alert` degrés, orange = pas vu
    sur cette image (position gardée quelques images)."""
    vis = frame.copy()
    for o in objects:
        if o.box is None:
            continue
        alert_on = o.delta is not None and abs(o.delta) > alert
        color = (RED if alert_on else GREEN) if o.seen else ORANGE
        x1, y1, x2, y2 = (int(v) for v in o.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        if o.axis is not None:
            draw_axis(vis, o.box, o.axis, color)
        axis = "--" if o.axis is None else f"{o.axis:+.0f}"
        rot = "" if (not stream or o.delta is None) else f"  rot {o.delta:+.1f} ({o.src})"
        case = "" if o.cell is None else f"  case {o.cell}"
        put(vis, f"{o.name} axe {axis}{rot}{case}", (x1, max(18, y1 - 8)), color)
    if stream:
        for i, o in enumerate(objects):
            state = ("pas vu" if o.ref is None else "perdu") if o.box is None else (
                "--" if o.delta is None else f"{o.delta:+.1f} deg")
            put(vis, f"{o.name}: {state}", (10, 50 + 22 * i), GREY, 0.5)
        if fps is not None:
            put(vis, f"{fps:.0f} img/s   z = remettre a 0   b = cases", (10, 25), WHITE, 0.55)
    return vis
