"""Filtro One Euro sobre el punto de mirada en pantalla (Casiez, Roussel y Vogel, CHI 2012).

Un pasabajos cuya frecuencia de corte crece con la velocidad: con la mirada quieta
corta bajo (suaviza mucho el temblor) y en un movimiento rapido corta alto (sigue
casi sin retraso). La velocidad se estima con su propio pasabajos (`d_cutoff_hz`).
Se usa la rapidez del punto 2D (no un filtro por eje), asi los dos ejes se suavizan
igual en cada momento.

Ante una ausencia (`None`) mantiene la ultima posicion; si la ausencia dura mas de
`reset_after_s`, devuelve `None` y el proximo punto arranca de cero. Avanza con el
`t` de captura de cada estimacion: sin reloj propio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Point = tuple[float, float]


@dataclass(frozen=True)
class FilterConfig:
    # Ajustados con preliminaries/tune_filter.py sobre 4 guiadas 4x4 con ETH-XGaze INT8:
    # temblor en fijacion 100 -> 52 px con ~50 ms de retraso extra al cambiar de punto.
    # Los valores tipicos de la literatura (beta ~0.007) casi no filtran este ruido: un
    # temblor de ~100 px a 30 fps "parece" una velocidad de miles de px/s y abre el corte.
    min_cutoff_hz: float = 0.5  # corte con la mirada quieta: mas bajo, menos temblor y mas retraso
    beta: float = 0.0005  # cuanto sube el corte por cada px/s de velocidad
    d_cutoff_hz: float = 1.0  # pasabajos de la velocidad
    reset_after_s: float = 0.5  # ausencia mas larga que esto: se olvida el estado

    def __post_init__(self):
        if self.min_cutoff_hz <= 0 or self.d_cutoff_hz <= 0:
            raise ValueError("las frecuencias de corte deben ser > 0")
        if self.beta < 0 or self.reset_after_s <= 0:
            raise ValueError("beta debe ser >= 0 y reset_after_s > 0")


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, cfg: FilterConfig = FilterConfig()):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._point: Point | None = None  # ultimo punto filtrado
        self._speed = 0.0  # rapidez filtrada (px/s)
        self._t_point: float | None = None  # t del ultimo punto valido
        self._t_last: float | None = None  # t de la ultima llamada (para exigir que crezca)

    def step(self, point: Point | None, t: float) -> Point | None:
        if self._t_last is not None and t <= self._t_last:
            raise ValueError(f"t debe crecer: {t} despues de {self._t_last}")
        self._t_last = t

        if self._t_point is not None and t - self._t_point > self.cfg.reset_after_s:
            self._point, self._speed, self._t_point = None, 0.0, None

        if point is None:
            return self._point  # mantiene (o None si nunca hubo, o si se reinicio)

        x = (float(point[0]), float(point[1]))
        if self._point is None:
            self._point, self._t_point = x, t
            return x

        dt = t - self._t_point
        raw_speed = math.hypot(x[0] - self._point[0], x[1] - self._point[1]) / dt
        a_d = _alpha(self.cfg.d_cutoff_hz, dt)
        self._speed = a_d * raw_speed + (1 - a_d) * self._speed
        a = _alpha(self.cfg.min_cutoff_hz + self.cfg.beta * self._speed, dt)
        self._point = (a * x[0] + (1 - a) * self._point[0], a * x[1] + (1 - a) * self._point[1])
        self._t_point = t
        return self._point
