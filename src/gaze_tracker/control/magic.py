"""Mirada + mouse: el cursor lo maneja la mano y la mirada lo acerca.

Variante conservadora de MAGIC pointing (Zhai et al., 1999): el cursor no se mueve solo.
Cuando el usuario empieza a mover el mouse despues de tenerlo quieto (`still_s`) y la
mirada esta lejos del cursor (`warp_radius_px`), el cursor salta a la mirada; el resto del
movimiento es de la mano. Mientras el mouse sigue en movimiento no vuelve a saltar, asi no
interrumpe el ajuste fino. El error de la mirada (~60-100 px) lo absorbe la mano.

Misma interfaz que `CursorGlide` (`step(punto | None, t)`): devuelve la posicion a la que
saltar, o None para no tocar el cursor. La posicion real del cursor llega por una funcion
inyectada (Windows en produccion, falsa en los tests).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class MagicConfig:
    warp_radius_px: float = 200.0  # mirada a mas de esto del cursor: salta
    still_s: float = 0.3  # quieto al menos esto antes de moverse: comienzo de un movimiento

    def __post_init__(self):
        if self.warp_radius_px <= 0 or self.still_s < 0:
            raise ValueError("warp_radius_px debe ser > 0 y still_s >= 0")


class MagicPointer:
    def __init__(
        self,
        cfg: MagicConfig,
        screen_size: tuple[int, int],
        cursor_pos: Callable[[], tuple[int, int]],
    ):
        self.cfg = cfg
        self.screen_size = screen_size
        self._cursor_pos = cursor_pos
        self._last: tuple[int, int] | None = None  # posicion esperada (vista o del ultimo salto)
        self._still_since: float | None = None  # desde cuando el mouse esta quieto

    def step(self, point: tuple[float, float] | None, t: float) -> tuple[int, int] | None:
        pos = tuple(self._cursor_pos())
        moved = self._last is not None and pos != self._last
        self._last = pos
        if not moved:
            if self._still_since is None:
                self._still_since = t
            return None

        onset = self._still_since is not None and t - self._still_since >= self.cfg.still_s
        self._still_since = None
        if not onset or point is None:
            return None
        if math.hypot(point[0] - pos[0], point[1] - pos[1]) <= self.cfg.warp_radius_px:
            return None
        w, h = self.screen_size
        target = (
            min(max(round(point[0]), 0), w - 1),
            min(max(round(point[1]), 0), h - 1),
        )
        # El salto lo hace el loop despues de esta vuelta: la proxima posicion esperada es
        # el destino, asi el salto propio no cuenta como movimiento de la mano.
        self._last = target
        return target
