"""Verificacion manual del detector sobre la camara en vivo.

Muestra los landmarks de los ojos, el resultado (FaceObs o motivo del Invalid)
y el tiempo de deteccion por frame. Al salir imprime el rendimiento del loop
completo (sin el arranque): fps reales, frames perdidos y tiempo por vuelta.

Uso:  uv run preliminaries/check_detector.py [--camera 0] [--backend auto]
"""
import argparse
import time

import gaze_tracker  # noqa: F401  # primero: desactiva las HW transforms de MSMF antes de importar cv2
import cv2
import numpy as np

from gaze_tracker.core.types import FaceObs
from gaze_tracker.detection.face_landmarker import EYE_LANDMARKS, MediaPipeDetector
from gaze_tracker.sources.camera import CameraConfig, CameraSource

WARMUP_S = 2.0  # arranque de MediaPipe: no se cuenta en las estadisticas

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--camera", type=int, default=0)
parser.add_argument("--backend", default="auto")
parser.add_argument("--resolution", default="1280x720", metavar="WIDTHxHEIGHT",
                    help="p. ej. 640x480 (camaras USB sin MJPG solo dan 30 fps a baja resolucion)")
args = parser.parse_args()


def put(img, text, y, color):
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def report(ts, det_ms, work_ms, period_s):
    ts, det_ms, work_ms = map(np.array, (ts, det_ms, work_ms))
    keep = ts - ts[0] >= WARMUP_S
    if keep.sum() < 10:
        print(f"muy pocos frames despues de los primeros {WARMUP_S:.0f} s: correlo un rato mas")
        return
    ts, det_ms, work_ms = ts[keep], det_ms[keep], work_ms[keep]
    dts = np.diff(ts)
    # Un intervalo de ~k periodos significa k-1 frames de la camara que nadie leyo.
    lost = int(np.sum(np.maximum(np.round(dts / period_s) - 1, 0)))
    dur = ts[-1] - ts[0]
    print(f"\n== Rendimiento sin los primeros {WARMUP_S:.0f} s ({dur:.1f} s, {len(ts)} frames) ==")
    print(f"fps procesados: {(len(ts) - 1) / dur:.1f}  (camara: {1 / period_s:.0f})")
    print(f"frames perdidos: {lost} ({lost / (len(ts) + lost):.0%})")
    print(f"deteccion:       p50 {np.percentile(det_ms, 50):5.1f} ms, p95 {np.percentile(det_ms, 95):5.1f} ms")
    print(f"vuelta completa: p50 {np.percentile(work_ms, 50):5.1f} ms, p95 {np.percentile(work_ms, 95):5.1f} ms"
          f"  (presupuesto: {1000 * period_s:.1f} ms entre frames)")


ts, det_ms, work_ms = [], [], []
with CameraSource(CameraConfig(index=args.camera, backend=args.backend,
                                 width=int(args.resolution.lower().split('x')[0]),
                                 height=int(args.resolution.lower().split('x')[1]))) as cam, MediaPipeDetector() as det:
    period_s = 1 / (cam.actual["fps"] or cam.cfg.fps)
    while (frame := cam.read()) is not None:
        start = time.perf_counter()  # la vuelta se mide desde que read() devuelve el frame
        out = det(frame)
        det_ms.append(1000 * (time.perf_counter() - start))

        view = frame.image.copy()
        if isinstance(out, FaceObs):
            for i in EYE_LANDMARKS:
                x, y = out.landmarks[i]
                cv2.circle(view, (int(x), int(y)), 3, (0, 0, 255) if i in (468, 473) else (0, 255, 0), -1)
        view = cv2.flip(view, 1)  # espejado solo en pantalla, despues de dibujar

        if isinstance(out, FaceObs):
            blink = max(out.blendshapes.get("eyeBlinkLeft", 0), out.blendshapes.get("eyeBlinkRight", 0))
            put(view, f"FaceObs  (parpadeo {blink:.2f})", 30, (0, 255, 0))
        else:
            put(view, f"Invalid: {out.reason}", 30, (0, 0, 255))
        recent = det_ms[-30:]
        put(view, f"deteccion {det_ms[-1]:5.1f} ms  (media 30 frames {np.mean(recent):5.1f} ms)", 60, (255, 255, 255))
        put(view, "q / Esc: salir", view.shape[0] - 15, (200, 200, 200))
        cv2.imshow("check_detector", view)
        key = cv2.waitKey(1) & 0xFF

        ts.append(frame.t)
        work_ms.append(1000 * (time.perf_counter() - start))
        if key in (ord("q"), 27):
            break

cv2.destroyAllWindows()
if ts:
    report(ts, det_ms, work_ms, period_s)
