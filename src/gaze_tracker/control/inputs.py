"""Teclas globales y esquina de seguridad, leidas una vez por vuelta del loop.

Mientras se controla el cursor, la ventana esta oculta y no recibe teclas
(`Presenter.poll_key` solo ve las de su ventana). Esto consulta el estado del teclado
de todo el sistema (`GetAsyncKeyState`) sin hilos ni hooks: el loop lo llama una vez por
frame, como al presentador. Las teclas no se consumen: la aplicacion con el foco tambien
las recibe, por eso son teclas que no hacen nada solas (Ctrl derecho, F9).

Devuelve eventos con nombre, uno por llamada; si en una vuelta hay mas de uno, los demas
salen en las siguientes (un `clic_up` perdido dejaria el boton apretado):
- `clic_down` / `clic_up`: se aprieta / se suelta la tecla de clic;
- `pausa`: se aprieta la tecla de pausa, o el cursor real entra en una esquina (solo se
  llega moviendo el mouse a mano: la mirada no se acerca a los bordes, control/glide.py).
  Con mirada + mouse la esquina se desactiva (`corner_px=None`);
- `corregir`: se aprieta la tecla de correccion de un punto.
"""

from __future__ import annotations

import ctypes
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

CLICK_DOWN = "clic_down"
CLICK_UP = "clic_up"
PAUSE = "pausa"
CORRECT = "corregir"

VK_RCONTROL = 0xA3
VK_F8 = 0x77
VK_F9 = 0x78


@dataclass(frozen=True)
class InputConfig:
    click_vk: int = VK_RCONTROL  # codigo de tecla virtual de Windows
    pause_vk: int = VK_F9
    correct_vk: int = VK_F8
    # A esta distancia de dos bordes a la vez: esquina. None la desactiva (mirada + mouse:
    # con el mouse en la mano se va a las esquinas a proposito).
    corner_px: int | None = 2


class GlobalInput:
    def __init__(
        self,
        cfg: InputConfig,
        screen_size: tuple[int, int],
        key_down: Callable[[int], bool] | None = None,
        cursor_pos: Callable[[], tuple[int, int]] | None = None,
    ):
        if (key_down is None or cursor_pos is None) and sys.platform != "win32":
            raise RuntimeError("las teclas globales solo estan implementadas para Windows")
        self.cfg = cfg
        self.screen_size = screen_size
        self._key_down = key_down or _win_key_down
        self._cursor_pos = cursor_pos or win_cursor_pos
        self._click = self._pause = self._corner = self._correct = (
            False  # estado de la vuelta anterior
        )
        self._events: deque[str] = deque()

    def poll(self) -> str | None:
        click, pause, corner = (
            self._key_down(self.cfg.click_vk),
            self._key_down(self.cfg.pause_vk),
            self._in_corner(),
        )
        correct = self._key_down(self.cfg.correct_vk)
        if click != self._click:
            self._events.append(CLICK_DOWN if click else CLICK_UP)
        if (pause and not self._pause) or (corner and not self._corner):
            self._events.append(PAUSE)
        if correct and not self._correct:
            self._events.append(CORRECT)
        self._click, self._pause, self._corner, self._correct = click, pause, corner, correct
        return self._events.popleft() if self._events else None

    def _in_corner(self) -> bool:
        if self.cfg.corner_px is None:
            return False
        x, y = self._cursor_pos()
        w, h = self.screen_size
        c = self.cfg.corner_px
        return (x <= c or x >= w - 1 - c) and (y <= c or y >= h - 1 - c)


def _win_key_down(vk: int) -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def win_cursor_pos() -> tuple[int, int]:
    """Posicion real del cursor (pixeles fisicos: el proceso es DPI-aware)."""
    p = _POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y
