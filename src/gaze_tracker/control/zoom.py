"""Clic con zoom: geometria de la zona ampliada. Funciones puras.

La zona es un rectangulo de la pantalla alrededor de la mirada, con la misma proporcion
que la pantalla y 1/`factor` de su tamaño, recortado para que no se salga. Se muestra
ampliado a pantalla completa: un error de mirada de E px en la vista ampliada vale
E / factor px en la pantalla real.
"""

from __future__ import annotations

from dataclasses import dataclass

Rect = tuple[int, int, int, int]  # x, y, ancho, alto (pixeles de pantalla)


@dataclass(frozen=True)
class ZoomConfig:
    factor: float = 3.0  # aumento de la vista ampliada

    def __post_init__(self):
        if self.factor <= 1:
            raise ValueError(f"factor debe ser > 1 (recibido {self.factor})")


def zoom_rect(center: tuple[float, float], screen: tuple[int, int], factor: float) -> Rect:
    """Zona de 1/factor de la pantalla centrada en `center`, recortada a la pantalla."""
    w, h = screen
    zw, zh = round(w / factor), round(h / factor)
    x = min(max(round(center[0] - zw / 2), 0), w - zw)
    y = min(max(round(center[1] - zh / 2), 0), h - zh)
    return x, y, zw, zh


def zoom_to_screen(
    point: tuple[float, float], rect: Rect, screen: tuple[int, int]
) -> tuple[float, float]:
    """Punto de la vista ampliada (que ocupa toda la pantalla) -> punto real de la pantalla."""
    x, y, zw, zh = rect
    w, h = screen
    return x + point[0] * zw / w, y + point[1] * zh / h
