"""Graba el clip guiado de prueba para los tests del detector.

Pensado para no tener que leer: texto grande en el centro, borde de color por
tramo, pitido en cada cambio y cuenta regresiva hacia el proximo tramo (asi se
actua justo al cambiar, no despues). Antes de grabar hay unos segundos de
preparacion que no se graban. La vista se espeja solo en pantalla.

Guarda el guion en labels.json, con tiempos relativos al primer frame grabado.

Uso:  uv run preliminaries/record_fixture.py [--out tests/data/face_clip] [--camera 0]
"""
import argparse
import json
import math
from pathlib import Path

import gaze_tracker  # noqa: F401  # primero: desactiva las HW transforms de MSMF antes de importar cv2
import cv2

from gaze_tracker.sources.base import VIDEO_FILE
from gaze_tracker.sources.camera import CameraConfig, CameraSource
from gaze_tracker.sources.recording import RecordingSource

try:
    import winsound

    def beep() -> None:
        winsound.MessageBeep()   # asincronico: no frena la captura
except ImportError:              # fuera de Windows: campana de la terminal
    def beep() -> None:
        print("\a", end="", flush=True)

GREEN, YELLOW, RED, WHITE = (0, 200, 0), (0, 220, 255), (0, 0, 230), (255, 255, 255)

# (nombre, desde s, hasta s, instruccion, texto en pantalla, color del borde)
SCRIPT = [
    ("mirando", 0.0, 3.0, "Mira a la camara, quieto", "QUIETO", GREEN),
    ("parpadeo", 3.0, 5.0, "Parpadea despacio 2 veces", "PARPADEA x2", YELLOW),
    ("mirando_2", 5.0, 7.0, "Mira a la camara", "MIRA", GREEN),
    ("sin_cara", 7.0, 10.0, "Sali del encuadre", "AFUERA", RED),
    ("vuelta", 10.0, 13.0, "Volve y mira a la camara", "VOLVE", GREEN),
]
DURATION_S = SCRIPT[-1][2]
PREP_S = 3.0        # preparacion, sin grabar
ANTICIPATE_S = 2.0  # cuanto antes del cambio se avisa el proximo tramo
BORDER_PX = 24

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--out", type=Path, default=Path("tests/data/face_clip"))
parser.add_argument("--camera", type=int, default=0)
args = parser.parse_args()

if (args.out / VIDEO_FILE).exists():
    raise SystemExit(f"ya hay una grabacion en {args.out}: borrala o usa otro --out")

segments = [{"name": n, "start": a, "end": b, "instruction": txt} for n, a, b, txt, _, _ in SCRIPT]


def centered(img, text, y, scale, color, thickness):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
    org = ((img.shape[1] - tw) // 2, y + th // 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thickness + 8, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness, cv2.LINE_AA)


def view_of(frame, color):
    """Vista espejada con guia central y borde de color."""
    view = cv2.flip(frame.image, 1)  # espejado solo en pantalla, no en lo grabado
    h, w = view.shape[:2]
    cv2.line(view, (w // 2, 0), (w // 2, h), (200, 200, 200), 1)  # sentarse con la cara centrada
    cv2.rectangle(view, (0, 0), (w - 1, h - 1), color, BORDER_PX * 2)
    return view


def show(view) -> bool:
    """Muestra la vista; devuelve False si el usuario cancela (q / Esc)."""
    cv2.imshow("record_fixture", view)
    return cv2.waitKey(1) & 0xFF not in (ord("q"), 27)


cam = CameraSource(CameraConfig(index=args.camera))
t0, completed, cancelled = None, False, False
try:
    # --- Preparacion: no se graba -----------------------------------------
    first = SCRIPT[0]
    t_prep = None
    while (frame := cam.read()) is not None:
        t_prep = frame.t if t_prep is None else t_prep
        left = PREP_S - (frame.t - t_prep)
        if left <= 0:
            break
        view = view_of(frame, WHITE)
        h = view.shape[0]
        centered(view, "PREPARATE", h // 2 - 120, 1.6, WHITE, 3)
        centered(view, f"{math.ceil(left)}", h // 2, 4.0, WHITE, 8)
        centered(view, f"primero: {first[4]}", h // 2 + 130, 1.4, first[5], 3)
        if not show(view):
            cancelled = True
            break

    # --- Grabacion ----------------------------------------------------------
    if not cancelled:
        rec = RecordingSource(cam, args.out, meta={"script": segments})
        cam = None  # ahora la cierra rec
        with rec:
            current = None
            while (frame := rec.read()) is not None:
                t0 = frame.t if t0 is None else t0
                elapsed = frame.t - t0
                if elapsed >= DURATION_S:
                    completed = True
                    break
                i = next(k for k, s in enumerate(SCRIPT) if s[1] <= elapsed < s[2])
                name, _, end, _, label, color = SCRIPT[i]
                if i != current:
                    beep()
                    current = i

                view = view_of(frame, color)
                h = view.shape[0]
                centered(view, label, h // 6, 2.6, color, 6)  # arriba: no tapar la cara
                left = end - elapsed
                if left <= ANTICIPATE_S and i + 1 < len(SCRIPT):
                    nxt = SCRIPT[i + 1]
                    centered(view, f"PROXIMO: {nxt[4]}  {math.ceil(left)}", h - 110, 1.5, nxt[5], 3)
                cv2.putText(view, f"grabando {elapsed:4.1f} / {DURATION_S:.0f} s   (q / Esc: cancelar)",
                            (BORDER_PX + 10, h - BORDER_PX - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
                if not show(view):
                    break
finally:
    if cam is not None:
        cam.close()
    cv2.destroyAllWindows()

if t0 is None:
    print("cancelado antes de grabar: no se guardo nada")
else:
    labels = {"t0": t0, "completed": completed, "segments": segments}
    (args.out / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{'grabacion completa' if completed else 'grabacion INCOMPLETA'} en {args.out}")
