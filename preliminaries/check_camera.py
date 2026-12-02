"""Verificacion manual de CameraSource: config real, fps medidos e imagen.

Uso:  uv run preliminaries/check_camera.py [--camera 0] [--backend auto|dshow|msmf|v4l2]
"""
import argparse

import gaze_tracker  # noqa: F401  # primero: desactiva las HW transforms de MSMF antes de importar cv2
import cv2
import numpy as np

from gaze_tracker.sources.camera import CameraConfig, CameraSource

MEASURE_S = 5.0
WARMUP_S = 1.0  # se descarta: la camara suele tardar en estabilizarse

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--camera", type=int, default=0)
parser.add_argument("--backend", default="auto")
parser.add_argument("--resolution", default="1280x720", metavar="WIDTHxHEIGHT", help="p. ej. 1920x1080")
args = parser.parse_args()


def report(ts: list[float]) -> None:
    ts = np.array(ts)
    rel = ts - ts[0]
    print(f"fps medidos en {MEASURE_S:.0f} s: {(len(ts) - 1) / rel[-1]:.1f}")

    keep = rel[1:] >= WARMUP_S                # intervalos que terminan despues del primer segundo
    dts = 1000 * np.diff(ts)[keep]
    ends = rel[1:][keep]
    p50, p95, p99 = np.percentile(dts, [50, 95, 99])
    i = int(np.argmax(dts))
    print(f"intervalos (sin el primer {WARMUP_S:.0f} s, n={len(dts)}): "
          f"p50 {p50:.1f} ms, p95 {p95:.1f} ms, p99 {p99:.1f} ms")
    print(f"maximo {dts[i]:.1f} ms, entre t={ends[i] - dts[i] / 1000:.2f} s y t={ends[i]:.2f} s")


width, height = (int(n) for n in args.resolution.lower().split("x"))
with CameraSource(CameraConfig(index=args.camera, backend=args.backend, width=width, height=height)) as cam:
    print("config real:", cam.actual)
    ts = []
    reported = False
    while (frame := cam.read()) is not None:
        ts.append(frame.t)
        if not reported and ts[-1] - ts[0] >= MEASURE_S:
            report(ts)
            reported = True

        view = cv2.flip(frame.image, 1)  # espejado solo en pantalla
        cv2.putText(view, "q / Esc: salir", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("check_camera", view)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    else:
        print("se perdio la camara")

cv2.destroyAllWindows()
