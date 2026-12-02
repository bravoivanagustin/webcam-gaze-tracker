"""Captura de una zona de la pantalla con GDI por ctypes (clic con zoom).

Es un actuador como `windows_mouse.py`: sin tests automaticos (necesita pantalla). Chequeo
manual: preliminaries/check_screen_grab.py. El proceso es DPI-aware (lo declara el
presentador), asi que las coordenadas son pixeles fisicos, las mismas del cursor.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

import numpy as np

from gaze_tracker.control.zoom import Rect

SRCCOPY = 0x00CC0020
CAPTUREBLT = 0x40000000  # incluye ventanas en capas (menus, tooltips)
DIB_RGB_COLORS = 0


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class WindowsScreen:
    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("la captura de pantalla solo esta implementada para Windows")
        self._user32, self._gdi32 = _bind()

    def grab(self, rect: Rect) -> np.ndarray:
        """Imagen BGR (alto, ancho, 3) de la zona `rect` = (x, y, ancho, alto)."""
        x, y, w, h = rect
        user32, gdi32 = self._user32, self._gdi32
        screen_dc = user32.GetDC(None)
        mem_dc = gdi32.CreateCompatibleDC(screen_dc)
        bitmap = gdi32.CreateCompatibleBitmap(screen_dc, w, h)
        old = gdi32.SelectObject(mem_dc, bitmap)
        try:
            if not gdi32.BitBlt(mem_dc, 0, 0, w, h, screen_dc, x, y, SRCCOPY | CAPTUREBLT):
                raise OSError(f"BitBlt fallo (error {ctypes.GetLastError()})")
            header = _BITMAPINFOHEADER(
                biSize=ctypes.sizeof(_BITMAPINFOHEADER),
                biWidth=w,
                biHeight=-h,  # negativo: filas de arriba hacia abajo
                biPlanes=1,
                biBitCount=32,
                biCompression=0,  # BI_RGB
            )
            buf = ctypes.create_string_buffer(w * h * 4)
            lines = gdi32.GetDIBits(mem_dc, bitmap, 0, h, buf, ctypes.byref(header), DIB_RGB_COLORS)
            if lines != h:
                raise OSError(f"GetDIBits copio {lines} de {h} filas")
            # BGRA -> BGR (copia: el buffer de ctypes se libera)
            return np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[:, :, :3].copy()
        finally:
            gdi32.SelectObject(mem_dc, old)
            gdi32.DeleteObject(bitmap)
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(None, screen_dc)


def _bind():
    """Tipos de las funciones de Windows: en 64 bits los handles no entran en un int."""
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    H = wintypes.HANDLE
    user32.GetDC.argtypes, user32.GetDC.restype = [wintypes.HWND], wintypes.HDC
    user32.ReleaseDC.argtypes, user32.ReleaseDC.restype = (
        [wintypes.HWND, wintypes.HDC],
        ctypes.c_int,
    )
    gdi32.CreateCompatibleDC.argtypes, gdi32.CreateCompatibleDC.restype = (
        [wintypes.HDC],
        wintypes.HDC,
    )
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes, gdi32.SelectObject.restype = [wintypes.HDC, H], H
    gdi32.BitBlt.argtypes = (
        [wintypes.HDC] + [ctypes.c_int] * 4 + [wintypes.HDC] + [ctypes.c_int] * 2 + [wintypes.DWORD]
    )
    gdi32.BitBlt.restype = wintypes.BOOL
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    gdi32.DeleteObject.argtypes, gdi32.DeleteObject.restype = [H], wintypes.BOOL
    gdi32.DeleteDC.argtypes, gdi32.DeleteDC.restype = [wintypes.HDC], wintypes.BOOL
    return user32, gdi32
