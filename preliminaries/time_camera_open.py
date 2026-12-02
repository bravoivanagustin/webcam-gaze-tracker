"""Mide cuanto tarda en abrir una camara con MSMF, con y sin las transformaciones por hardware.

OpenCV en Windows con MSMF activa por defecto "hardware transforms", que suelen hacer
que abrir la camara tarde varios segundos. Se desactivan con la variable de entorno
OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0, que tiene que estar definida ANTES de
importar cv2: por eso cada caso corre en un proceso aparte.

Uso:  uv run preliminaries/time_camera_open.py [--camera 1] [--resolution 1280x720]
"""
import argparse
import os
import subprocess
import sys

CHILD = r"""
import os, sys, time
t0 = time.perf_counter()
import cv2
t_import = time.perf_counter()
if len(sys.argv) > 3:   # caso "definida despues de importar cv2"
    os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = sys.argv[3]
w, h = (int(n) for n in sys.argv[2].split("x"))
cap = cv2.VideoCapture(int(sys.argv[1]), cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
cap.set(cv2.CAP_PROP_FPS, 30)
t_open = time.perf_counter()
ok, _ = cap.read()
t_first = time.perf_counter()
ts = []
while len(ts) < 60:
    ok, _ = cap.read()
    if ok:
        ts.append(time.perf_counter())
cap.release()
fps = (len(ts) - 1) / (ts[-1] - ts[0])
real = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
print(f"import cv2 {t_import - t0:5.1f} s | abrir+config {t_open - t_import:5.1f} s | "
      f"primer frame {t_first - t_open:5.1f} s | fps {fps:5.1f} | ok={ok}")
"""

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--camera", type=int, default=1)
parser.add_argument("--resolution", default="1280x720")
args = parser.parse_args()

CASES = (
    ("HW transforms activadas (defecto de OpenCV)", None, False),
    ("HW transforms desactivadas antes de importar cv2", "0", False),
    ("HW transforms desactivadas DESPUES de importar cv2", "0", True),
)
for label, value, after_import in CASES:
    env = dict(os.environ)
    env.pop("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", None)
    argv = [sys.executable, "-c", CHILD, str(args.camera), args.resolution]
    if value is not None and after_import:
        argv.append(value)
    elif value is not None:
        env["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = value
    print(f"{label}:")
    out = subprocess.run(argv, env=env, capture_output=True, text=True)
    print("  " + (out.stdout.strip() or out.stderr.strip().splitlines()[-1]))
