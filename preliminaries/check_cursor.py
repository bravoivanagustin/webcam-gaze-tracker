"""Chequeo manual del actuador del mouse: pixeles, DPI y clic.

1. Declara el proceso DPI-aware (como el presentador) y lee el tamaño de pantalla.
2. Lleva el cursor a cinco puntos conocidos (centro y cerca de cada esquina, con el
   margen de control/glide.py) y compara con la posicion que reporta Windows. Con
   escalado != 100% y sin DPI awareness, las posiciones no coincidirian.
3. Con --click: un clic en el centro de la pantalla (abri algo inofensivo ahi antes).

Uso:  uv run preliminaries/check_cursor.py [--click]
"""
import argparse
import ctypes
import time

import gaze_tracker  # noqa: F401  (antes que cv2)
from gaze_tracker.control.commands import CursorCommand
from gaze_tracker.control.glide import GlideConfig
from gaze_tracker.control.inputs import _win_cursor_pos
from gaze_tracker.control.windows_mouse import WindowsMouse

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--click", action="store_true", help="hacer un clic en el centro al final")
args = parser.parse_args()

ctypes.windll.shcore.SetProcessDpiAwareness(2)
w, h = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
m = GlideConfig().edge_margin_px
print(f"pantalla {w}x{h} (DPI-aware), margen {m} px")

mouse = WindowsMouse()
ok = True
for p in ((w // 2, h // 2), (m, m), (w - 1 - m, m), (w - 1 - m, h - 1 - m), (m, h - 1 - m)):
    mouse.apply(CursorCommand(p))
    time.sleep(0.6)
    got = _win_cursor_pos()
    ok &= got == p
    print(f"  pedido {p}  ->  Windows {got}  {'ok' if got == p else 'DISTINTO'}")
print("posiciones: OK" if ok else "posiciones: hay diferencias (revisar DPI/escalado)")

if args.click:
    mouse.apply(CursorCommand((w // 2, h // 2), "down"))
    mouse.apply(CursorCommand(button="up"))
    print("clic enviado en el centro")
mouse.release()
