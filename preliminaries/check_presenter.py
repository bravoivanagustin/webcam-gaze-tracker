"""Verificacion manual del presentador.

1. Calibracion falsa: los 9 puntos de calibration_points avanzando con una
   CalibrationSession alimentada con un feature constante y el reloj real.
2. Modo mirada: el punto de mirada es la posicion del mouse. Si el DPI esta bien
   configurado, el circulo queda exactamente debajo del cursor.
3. Al salir, tiempos por vuelta del modo mirada: show (render + imshow),
   poll_key (waitKey) y render solo (medido aparte, fuera del loop).

Uso:  uv run preliminaries/check_presenter.py      (q / esc: salir)
"""
import ctypes
import sys
import time

import numpy as np

from gaze_tracker.calibration.layout import calibration_points
from gaze_tracker.calibration.session import CalibrationSession
from gaze_tracker.estimation.iris_eye_frame import IrisEyeFrameEstimator
from gaze_tracker.ui.presenter import Presenter
from gaze_tracker.ui.render import render
from gaze_tracker.ui.views import CalibrationView, GazeView, MessageView

if sys.platform != "win32":
    raise SystemExit("el modo mirada usa GetCursorPos: solo Windows")

FEAT = np.array([0.01, -0.02, -0.01, 0.0])  # feature constante: todos los puntos se aceptan
EXIT_KEYS = ("q", "esc")


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def cursor() -> tuple[float, float]:
    p = POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(p))
    return float(p.x), float(p.y)


with Presenter() as ui:
    w, h = ui.screen_size
    print(f"screen_size: {w}x{h}")

    # --- 1. Calibracion falsa ------------------------------------------------
    points = calibration_points(w, h)
    session = CalibrationSession(points, IrisEyeFrameEstimator().noise_ref)
    quit_ = False
    seen: list = []
    while not session.done:
        cmd = session.step(FEAT, time.monotonic())
        if cmd.target is not None and cmd.target not in seen:
            seen.append(cmd.target)
        ui.show(CalibrationView(cmd, message=f"Calibración falsa: punto {len(seen)} de {len(points)}"))
        if ui.poll_key() in EXIT_KEYS:
            quit_ = True
            break

    # --- 2. Mirada = mouse -----------------------------------------------------
    if not quit_:
        t_end = time.monotonic() + 1.5
        while time.monotonic() < t_end:
            ui.show(MessageView("Ahora el círculo sigue al mouse"))
            if ui.poll_key() in EXIT_KEYS:
                quit_ = True
                break
    show_ms, poll_ms, loop_ts = [], [], []
    while not quit_:
        x, y = cursor()
        view = GazeView((x, y), message=f"mouse ({x:.0f}, {y:.0f}) - el círculo debe quedar debajo. q / esc: salir")
        t0 = time.perf_counter()
        ui.show(view)
        t1 = time.perf_counter()
        key = ui.poll_key()
        t2 = time.perf_counter()
        show_ms.append(1000 * (t1 - t0))
        poll_ms.append(1000 * (t2 - t1))
        loop_ts.append(t2)
        if key in EXIT_KEYS:
            break

# --- 3. Tiempos ----------------------------------------------------------------
if len(loop_ts) > 30:
    # Render solo, aparte: sin ventana de por medio.
    view = GazeView((w / 2, h / 2), message="medicion")
    render_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        render(view, (w, h))
        render_ms.append(1000 * (time.perf_counter() - t0))

    def stats(xs):
        return f"p50 {np.percentile(xs, 50):5.1f} ms, p95 {np.percentile(xs, 95):5.1f} ms"

    period = np.diff(loop_ts) * 1000
    print(f"\n== Modo mirada: {len(loop_ts)} vueltas, {1000 / np.median(period):.0f} vueltas/s ==")
    print(f"render solo:            {stats(render_ms)}")
    print(f"show (render + imshow): {stats(show_ms)}")
    print(f"poll_key (waitKey):     {stats(poll_ms)}")
    print(f"vuelta completa:        {stats(period)}")
    print("La composicion de Windows y el refresco del monitor (~1 cuadro, 17 ms a 60 Hz) se suman aparte.")
