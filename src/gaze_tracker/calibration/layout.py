"""Layout de calibracion: donde van los puntos en la pantalla y en que orden.

Funcion pura: no dibuja, no mide tiempo, no conoce la sesion ni el mapper.
Coordenadas en pixeles, origen arriba a la izquierda, y hacia abajo.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

Point = tuple[float, float]  # compatible con Target de session.py


@dataclass(frozen=True)
class LayoutConfig:
    rows: int = 3
    cols: int = 3
    margin_frac: float = 0.05  # margen a cada borde, como fraccion de esa dimension
    shuffle: bool = True
    seed: int = 0


def calibration_points(
    screen_w: int, screen_h: int, cfg: LayoutConfig = LayoutConfig()
) -> list[Point]:
    """Grilla rows x cols; la primera y ultima fila/columna caen sobre los margenes."""
    _validar(screen_w, screen_h, cfg)
    xs, ys = _ejes(screen_w, screen_h, cfg)
    puntos = [(x, y) for y in ys for x in xs]  # por filas
    return _ordenar(puntos, cfg)


def validation_points(
    screen_w: int, screen_h: int, cfg: LayoutConfig = LayoutConfig()
) -> list[Point]:
    """Un punto en el centro de cada celda de la grilla de calibracion.

    Nunca coinciden con puntos de calibracion: miden la interpolacion del mapper.
    """
    _validar(screen_w, screen_h, cfg)
    xs, ys = _ejes(screen_w, screen_h, cfg)
    cx = [(a + b) / 2 for a, b in zip(xs, xs[1:])]
    cy = [(a + b) / 2 for a, b in zip(ys, ys[1:])]
    puntos = [(x, y) for y in cy for x in cx]  # por filas
    return _ordenar(puntos, cfg)


# --------------------------------------------------------------------------


def _validar(screen_w: int, screen_h: int, cfg: LayoutConfig) -> None:
    if screen_w <= 0 or screen_h <= 0:
        raise ValueError(
            f"el tamaño de pantalla debe ser positivo (recibido {screen_w}x{screen_h})"
        )
    if cfg.rows < 2 or cfg.cols < 2:
        raise ValueError(
            f"la grilla necesita al menos 2 filas y 2 columnas (recibido {cfg.rows}x{cfg.cols})"
        )
    if not 0 <= cfg.margin_frac < 0.5:
        raise ValueError(f"margin_frac debe estar en [0, 0.5) (recibido {cfg.margin_frac})")


def _ejes(screen_w: int, screen_h: int, cfg: LayoutConfig) -> tuple[list[float], list[float]]:
    """Posiciones de columnas y filas. El margen se aplica por eje."""
    return (
        _equiespaciados(cfg.margin_frac * screen_w, (1 - cfg.margin_frac) * screen_w, cfg.cols),
        _equiespaciados(cfg.margin_frac * screen_h, (1 - cfg.margin_frac) * screen_h, cfg.rows),
    )


def _equiespaciados(a: float, b: float, n: int) -> list[float]:
    # a + i*paso (no acumulado) para que los extremos caigan exactos
    return [float(a + i * (b - a) / (n - 1)) for i in range(n)]


def _ordenar(puntos: list[Point], cfg: LayoutConfig) -> list[Point]:
    if not cfg.shuffle:
        return puntos
    # Generador local: nunca tocar el estado global de random
    mezclados = list(puntos)
    random.Random(cfg.seed).shuffle(mezclados)
    return mezclados
