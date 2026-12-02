"""Prueba combinaciones de backend, formato y resolucion de una camara y mide los fps reales.

Sirve para encontrar como pedirle a una camara USB que entregue 30 fps: muchas solo
dan 30 fps a 720p si entregan MJPG (comprimido); sin comprimir (YUY2) el USB no da
abasto y bajan a ~7 fps. No abre ventanas ni guarda imagenes.

Uso:  uv run preliminaries/probe_camera_modes.py [--camera 1] [--seconds 2]
"""
import argparse
import time

import gaze_tracker  # noqa: F401  # primero: desactiva las HW transforms de MSMF antes de importar cv2
import cv2

BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "auto": cv2.CAP_ANY}
FOURCCS = ["MJPG", "YUY2", "NV12"]
RESOLUTIONS = [(1920, 1080), (1280, 720), (960, 540), (640, 480)]

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--camera", type=int, default=1)
parser.add_argument("--seconds", type=float, default=2.0)
args = parser.parse_args()


def fourcc_str(code: float) -> str:
    code = int(code)
    s = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4))
    return s if all(32 <= ord(c) < 127 for c in s) else "?"


def probe(backend: int, fourcc: str, w: int, h: int) -> tuple[str, float] | None:
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        return None
    # Algunas camaras con DirectShow solo aceptan el formato si se pide antes que la resolucion.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    real = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} " \
           f"{fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))}"
    ts, t_end = [], time.monotonic() + 0.5 + args.seconds
    while time.monotonic() < t_end:
        ok, _ = cap.read()
        if ok:
            ts.append(time.monotonic())
    cap.release()
    ts = [t for t in ts if t >= ts[0] + 0.5] if ts else []   # descarta el arranque
    fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 0.0
    return real, fps


print(f"camara {args.camera}: {len(BACKENDS) * len(FOURCCS) * len(RESOLUTIONS)} combinaciones, "
      f"~{args.seconds + 1:.0f} s cada una\n")
print(f"{'backend':7s} {'pedido':18s} {'real':22s} {'fps':>6s}")
best = []
for bname, backend in BACKENDS.items():
    for fourcc in FOURCCS:
        for w, h in RESOLUTIONS:
            res = probe(backend, fourcc, w, h)
            asked = f"{w}x{h} {fourcc}"
            if res is None:
                print(f"{bname:7s} {asked:18s} {'(no abre)':22s}")
                continue
            real, fps = res
            print(f"{bname:7s} {asked:18s} {real:22s} {fps:6.1f}")
            best.append((fps >= 25, int(real.split('x')[0]) if real[0].isdigit() else 0, fps, bname, asked, real))

ok = sorted((b for b in best if b[0]), key=lambda b: (-b[1], -b[2]))
print("\nCombinaciones con >= 25 fps, de mayor a menor resolucion:")
for _, _, fps, bname, asked, real in ok[:8]:
    print(f"  --backend {bname}  (pedido {asked})  -> {real} a {fps:.1f} fps")
if not ok:
    print("  ninguna: probar con mas luz (la autoexposicion baja los fps) o en otro puerto USB")
