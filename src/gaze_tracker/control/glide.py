"""Movimiento del cursor real a partir del punto filtrado.

El filtro de fijacion cambia de lugar de golpe cuando confirma un salto. Para que el
cursor no parezca teletransportarse, un salto (mas de `jump_px`) se recorre en linea
recta durante `duration_s`; los movimientos chicos se siguen directo. El clic se decide
igual sobre el punto estable: esto es solo como se mueve el cursor.

Ademas recorta el punto a la pantalla con un margen: la mirada nunca lleva el cursor a
una esquina, que queda reservada como pausa de seguridad (control/inputs.py).
Avanza con el `t` de captura de cada estimacion: sin reloj propio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Point = tuple[float, float]


@dataclass(frozen=True)
class GlideConfig:
    jump_px: float = 50.0  # mas que esto entre la posicion y el punto nuevo: deslizar
    duration_s: float = 0.08  # cuanto dura el deslizamiento
    edge_margin_px: int = 5  # distancia minima a los bordes (mayor que InputConfig.corner_px)

    def __post_init__(self):
        if self.jump_px <= 0 or self.duration_s <= 0 or self.edge_margin_px < 0:
            raise ValueError("jump_px y duration_s deben ser > 0, edge_margin_px >= 0")


class CursorGlide:
    def __init__(self, cfg: GlideConfig, screen_size: tuple[int, int]):
        self.cfg = cfg
        self.screen_size = screen_size
        self._pos: Point | None = None  # ultima posicion entregada
        self._start: Point | None = None  # deslizamiento en curso: desde donde
        self._goal: Point | None = None  # y hacia donde
        self._t0: float | None = None  # t en el que empezo (el de la llamada anterior)
        self._t_last: float | None = None

    def step(self, point: Point | None, t: float) -> tuple[int, int] | None:
        """Posicion del cursor en este frame (pixeles enteros), o None si nunca hubo punto."""
        if self._t_last is not None and t <= self._t_last:
            raise ValueError(f"t debe crecer: {t} despues de {self._t_last}")
        t_prev, self._t_last = self._t_last, t

        if point is not None:
            target = self._clamp(point)
            if self._pos is None:
                self._pos = target
            elif self._goal is not None and _dist(target, self._goal) <= self.cfg.jump_px:
                self._goal = target  # el filtro se acomoda durante el deslizamiento: mismo salto
            elif _dist(target, self._pos) > self.cfg.jump_px:
                # Arranca en la llamada anterior: el primer frame ya avanza un paso.
                self._start, self._goal, self._t0 = self._pos, target, t_prev
            else:
                self._goal = None
                self._pos = target

        if self._goal is not None:
            frac = (t - self._t0) / self.cfg.duration_s
            if frac >= 1.0:
                self._pos, self._goal = self._goal, None
            else:
                self._pos = (
                    self._start[0] + frac * (self._goal[0] - self._start[0]),
                    self._start[1] + frac * (self._goal[1] - self._start[1]),
                )
        return None if self._pos is None else (round(self._pos[0]), round(self._pos[1]))

    def _clamp(self, p: Point) -> Point:
        m = self.cfg.edge_margin_px
        w, h = self.screen_size
        return (min(max(float(p[0]), m), w - 1 - m), min(max(float(p[1]), m), h - 1 - m))


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
