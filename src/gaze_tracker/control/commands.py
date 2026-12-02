"""Comandos de cursor: lo que el orquestador le pide hacer al mouse real.

Igual que las vistas con el presentador: la logica decide que hacer y el actuador
(control/windows_mouse.py) lo ejecuta. Asi los modos se testean sin mover el mouse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Button = Literal["down", "up"]


@dataclass(frozen=True)
class CursorCommand:
    position: tuple[int, int] | None = None  # None: no mover el cursor
    button: Button | None = None  # boton izquierdo: apretar, soltar o nada
