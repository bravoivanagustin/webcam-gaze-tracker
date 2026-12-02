"""Vistas: lo que el orquestador le pide mostrar al presentador."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gaze_tracker.calibration.session import DisplayCommand


@dataclass(frozen=True)
class CalibrationView:
    cmd: DisplayCommand
    message: str | None = None


@dataclass(frozen=True)
class GazeView:
    point: tuple[float, float] | None  # None: no hay mirada valida en este frame
    message: str | None = None


@dataclass(frozen=True)
class MessageView:
    text: str


@dataclass(frozen=True)
class HiddenView:
    """Ventana oculta: mientras se controla el cursor real no hay nada que dibujar."""


@dataclass(frozen=True, eq=False)
class ZoomView:
    """Clic con zoom: una zona capturada de la pantalla, ampliada a pantalla
    completa, con el punto de mirada encima (en coordenadas de la vista ampliada)."""

    image: np.ndarray  # BGR de la zona, sin ampliar
    point: tuple[float, float] | None
    message: str | None = None


View = CalibrationView | GazeView | MessageView | HiddenView | ZoomView
