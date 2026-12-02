"""Actuador: ejecuta los CursorCommand sobre el mouse real de Windows.

Capa fina sobre user32 (`SetCursorPos` y `SendInput`), sin logica: no se testea
automaticamente (mueve el mouse de verdad); ver preliminaries/check_cursor.py.
El proceso tiene que ser DPI-aware (lo declara el presentador): asi las coordenadas
son los mismos pixeles fisicos que usa el mapper.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

from gaze_tracker.control.commands import CursorCommand

INPUT_MOUSE = 0
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT(ctypes.Structure):
    # La union de INPUT tiene tambien teclado y hardware, pero MOUSEINPUT es la mas grande:
    # con solo ella el tamaño coincide con sizeof(INPUT), que SendInput verifica.
    _fields_ = [("type", wintypes.DWORD), ("mi", _MOUSEINPUT)]


class WindowsMouse:
    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("el control del mouse solo esta implementado para Windows")
        self._user32 = ctypes.windll.user32
        self._down = False

    def apply(self, cmd: CursorCommand) -> None:
        if cmd.position is not None:
            self._user32.SetCursorPos(int(cmd.position[0]), int(cmd.position[1]))
        if cmd.button == "down" and not self._down:
            self._send(MOUSEEVENTF_LEFTDOWN)
            self._down = True
        elif cmd.button == "up" and self._down:
            self._send(MOUSEEVENTF_LEFTUP)
            self._down = False

    def release(self) -> None:
        """Suelta el boton si quedo apretado (el loop lo llama siempre al terminar)."""
        self.apply(CursorCommand(button="up"))

    def _send(self, flags: int) -> None:
        inp = _INPUT(type=INPUT_MOUSE, mi=_MOUSEINPUT(dwFlags=flags))
        if self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)) != 1:
            raise OSError(f"SendInput fallo (codigo {ctypes.GetLastError()})")
