"""Grabacion guiada para el experimento de comparacion de estimadores.

Pantalla completa con el Presenter real; la camara se graba con RecordingSource.
Guion (tiempos medidos con el t de los frames, relativos al primer frame):

  preparacion      3 s   mensaje + cuenta regresiva
  fijacion_quieta  6 s   punto en el centro, cabeza quieta
  recorrido   N x 3 s   los puntos de la grilla (--grid, 3x3 por defecto: 27 s; 4x4: 48 s), sin mezclar
  fijacion_cabeza  8 s   punto en el centro moviendo la cabeza despacio

Uso:  uv run preliminaries/record_gaze_clips.py [--note "lampara frontal"] [--camera 0]
      q / esc: cancela y borra la carpeta incompleta.
"""
import argparse
import json
import math
import re
import shutil
import unicodedata
from datetime import datetime
from pathlib import Path

from gaze_tracker.calibration.layout import LayoutConfig, calibration_points
from gaze_tracker.calibration.session import DisplayCommand, Phase
from gaze_tracker.sources.camera import CameraConfig, CameraSource
from gaze_tracker.sources.recording import RecordingSource
from gaze_tracker.ui.presenter import Presenter
from gaze_tracker.ui.views import CalibrationView, MessageView

PREP_S, QUIET_S, POINT_S, HEAD_S = 3.0, 6.0, 3.0, 8.0
EXIT_KEYS = ("q", "esc")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--note", default="", help='texto libre: "lampara frontal", "noche", etc.')
parser.add_argument("--camera", type=int, default=0)
parser.add_argument("--backend", default="auto")
parser.add_argument("--resolution", default="1280x720", metavar="WIDTHxHEIGHT",
                    help="p. ej. 640x480 (camaras USB sin MJPG solo dan 30 fps a baja resolucion)")
parser.add_argument("--root", type=Path, default=Path("recordings"))
parser.add_argument("--grid", default="3x3", metavar="ROWSxCOLS",
                    help="grilla del recorrido; con 4x4 o mas, compare_estimators calcula la validacion interior")
args = parser.parse_args()
ROWS, COLS = (int(n) for n in args.grid.lower().split("x"))


def slug(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()


def schedule(w: int, h: int) -> list[dict]:
    """Tramos con tiempos relativos al primer frame. En recorrido, un registro por punto."""
    center = (w / 2, h / 2)
    t = 0.0
    segs = [{"name": "preparacion", "t_start": t, "t_end": t + PREP_S}]
    t += PREP_S
    segs.append({"name": "fijacion_quieta", "t_start": t, "t_end": t + QUIET_S, "target": center})
    t += QUIET_S
    points = []
    for i, target in enumerate(calibration_points(w, h, LayoutConfig(rows=ROWS, cols=COLS, shuffle=False))):
        points.append({"index": i, "target": target, "t_start": t, "t_end": t + POINT_S})
        t += POINT_S
    segs.append({"name": "recorrido", "t_start": points[0]["t_start"], "t_end": t, "points": points})
    segs.append({"name": "fijacion_cabeza", "t_start": t, "t_end": t + HEAD_S, "target": center})
    return segs


def view_at(segs: list[dict], elapsed: float):
    """Vista para el instante `elapsed`, o None si termino el guion."""
    for seg in segs:
        if not seg["t_start"] <= elapsed < seg["t_end"]:
            continue
        if seg["name"] == "preparacion":
            left = math.ceil(seg["t_end"] - elapsed)
            return MessageView(f"Preparate: cabeza quieta, mirá el punto   {left}")
        if seg["name"] == "recorrido":
            p = next(p for p in seg["points"] if p["t_start"] <= elapsed < p["t_end"])
            return CalibrationView(DisplayCommand(p["target"], Phase.COLLECTING, 0.0))
        message = "Mové la cabeza despacio sin dejar de mirar el punto" if seg["name"] == "fijacion_cabeza" else None
        return CalibrationView(DisplayCommand(seg["target"], Phase.COLLECTING, 0.0), message)
    return None


name = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{slug(args.note)}" if slug(args.note) else "")
out = args.root / name
completed = False

with Presenter() as ui:  # primero: declara DPI awareness antes de cualquier ventana
    w, h = ui.screen_size
    segs = schedule(w, h)
    cam = CameraSource(CameraConfig(index=args.camera, backend=args.backend,
                                 width=int(args.resolution.lower().split('x')[0]),
                                 height=int(args.resolution.lower().split('x')[1])))
    with RecordingSource(cam, out, meta={"screen_size": [w, h], "nota": args.note, "grid": [ROWS, COLS]}) as rec:
        t0 = None
        while (frame := rec.read()) is not None:
            t0 = frame.t if t0 is None else t0
            view = view_at(segs, frame.t - t0)
            if view is None:
                completed = True
                break
            ui.show(view)
            if ui.poll_key() in EXIT_KEYS:
                break

if completed:
    (out / "labels.json").write_text(json.dumps(segs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"grabacion completa: {out}")
else:
    shutil.rmtree(out, ignore_errors=True)
    print("cancelada: se borro la carpeta incompleta")
