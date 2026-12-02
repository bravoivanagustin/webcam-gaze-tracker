"""Filtro de fijaciones sobre el punto de mirada en pantalla.

Promedia los puntos desde el ultimo salto, hasta `window_s` hacia atras: en una fijacion
la salida es la media de la ventana y casi no tiembla. Un salto es `confirm` puntos
seguidos a mas de `radius_px` de la salida: ahi el promedio se reinicia con esos puntos.
Mientras no se confirma, la salida queda quieta, asi un frame aislado lejos (ruido) no
mueve el punto. El precio: los saltos mas chicos que `radius_px` no se siguen como salto,
sino que se van mezclando en la ventana (tardan hasta `window_s`).

Pensado para el clic por permanencia: medido con un dwell simulado en
preliminaries/spike_dwell_filters.py: clic mas rapido y mas seguro que con el One Euro,
a cambio de algo mas de error en el punto. Ante una ausencia (`None`) mantiene la ultima posicion; si dura mas de
`reset_after_s`, devuelve `None` y olvida el estado. Avanza con el `t` de captura.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

Point = tuple[float, float]


@dataclass(frozen=True)
class FixationConfig:
    # Elegidos post hoc en spike_dwell_filters.py: el mejor tiempo al clic en las guiadas
    # viejas y en las de hoy (2026-10-13), con 90-100% de exito y temblor 15-25 px.
    radius_px: float = 200.0  # distancia a la salida a partir de la cual un punto cuenta como salto
    confirm: int = 3  # puntos seguidos lejos para confirmar el salto
    window_s: float = 1.0  # cuanto hacia atras se promedia dentro de una fijacion
    reset_after_s: float = 0.5  # ausencia mas larga que esto: se olvida el estado

    def __post_init__(self):
        if self.radius_px <= 0 or self.window_s <= 0 or self.reset_after_s <= 0:
            raise ValueError("radius_px, window_s y reset_after_s deben ser > 0")
        if self.confirm < 1:
            raise ValueError("confirm debe ser >= 1")


class FixationFilter:
    def __init__(self, cfg: FixationConfig = FixationConfig()):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._buf: deque[tuple[float, Point]] = deque()  # puntos de la fijacion actual
        self._far: list[tuple[float, Point]] = []  # candidatos a salto, seguidos
        self._out: Point | None = None  # ultima salida
        self._t_point: float | None = None  # t del ultimo punto valido
        self._t_last: float | None = None  # t de la ultima llamada (para exigir que crezca)

    def step(self, point: Point | None, t: float) -> Point | None:
        if self._t_last is not None and t <= self._t_last:
            raise ValueError(f"t debe crecer: {t} despues de {self._t_last}")
        self._t_last = t

        if self._t_point is not None and t - self._t_point > self.cfg.reset_after_s:
            self._buf.clear()
            self._far, self._out, self._t_point = [], None, None

        if point is None:
            return self._out  # mantiene (o None si nunca hubo, o si se reinicio)

        self._t_point = t
        p = (float(point[0]), float(point[1]))
        if (
            self._out is not None
            and math.hypot(p[0] - self._out[0], p[1] - self._out[1]) > self.cfg.radius_px
        ):
            self._far.append((t, p))
            if len(self._far) < self.cfg.confirm:
                return self._out
            self._buf = deque(self._far)  # salto confirmado: arranca una fijacion nueva
            self._far = []
        else:
            self._far = []
            self._buf.append((t, p))
        while t - self._buf[0][0] > self.cfg.window_s:
            self._buf.popleft()
        n = len(self._buf)
        self._out = (sum(q[0] for _, q in self._buf) / n, sum(q[1] for _, q in self._buf) / n)
        return self._out
