"""Chequeo manual de la captura de pantalla (control/screen.py): captura una zona alrededor
del cursor, mide cuanto tarda y la guarda como imagen para mirarla.

Uso:  uv run preliminaries/check_screen_grab.py salida.png
"""

import sys
import time

import gaze_tracker  # noqa: F401  # primero: desactiva las HW transforms de MSMF antes de importar cv2

import ctypes

import cv2

from gaze_tracker.control.inputs import win_cursor_pos
from gaze_tracker.control.screen import WindowsScreen
from gaze_tracker.control.zoom import zoom_rect

ctypes.windll.shcore.SetProcessDpiAwareness(2)
user32 = ctypes.windll.user32
screen = (user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))
rect = zoom_rect(win_cursor_pos(), screen, 3.0)
grabber = WindowsScreen()
times = []
for _ in range(10):
    t0 = time.perf_counter()
    img = grabber.grab(rect)
    times.append((time.perf_counter() - t0) * 1000)
print(f"pantalla {screen}, zona {rect}, imagen {img.shape}, captura p50 {sorted(times)[5]:.1f} ms")
cv2.imwrite(sys.argv[1], img)
print("guardada en", sys.argv[1])
