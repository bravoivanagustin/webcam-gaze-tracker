"""Metricas para comparar estimadores. Funciones puras sobre arrays, sin I/O."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from gaze_tracker.mapping.base import Mapper


def fixation_noise(F: np.ndarray) -> np.ndarray:
    """Ruido de fijacion: MAD por dimension (escalado para equivaler a la std con ruido normal).

    F: (n, d) features mirando un punto fijo.
    """
    F = np.asarray(F, dtype=float)
    return 1.4826 * np.median(np.abs(F - np.median(F, axis=0)), axis=0)


def sensitivity(medians_2d: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    """Pendientes de feature x vs target x y de feature y vs target y (unidades del feature por pixel)."""
    M = np.asarray(medians_2d, dtype=float)
    T = np.asarray(targets, dtype=float)
    sx = np.polyfit(T[:, 0], M[:, 0], 1)[0]
    sy = np.polyfit(T[:, 1], M[:, 1], 1)[0]
    return float(sx), float(sy)


def jitter_px(noise_2d, sx: float, sy: float) -> tuple[float, float]:
    """Temblor en pixeles: ruido del feature dividido por la sensibilidad, por eje."""
    nx, ny = np.asarray(noise_2d, dtype=float)
    return float(nx / abs(sx)), float(ny / abs(sy))


def loo_px(
    medians_4d: np.ndarray, targets: np.ndarray, mapper_factory: Callable[[], Mapper]
) -> np.ndarray:
    """Error leave-one-out por eje en pixeles (valor absoluto), con el mapper real. Devuelve (n, 2)."""
    X = np.asarray(medians_4d, dtype=float)
    Y = np.asarray(targets, dtype=float)
    errors = np.empty((len(X), 2))
    for i in range(len(X)):
        keep = np.arange(len(X)) != i
        mapper = mapper_factory().fit(X[keep], Y[keep])
        errors[i] = np.abs(mapper.predict(X[i : i + 1])[0] - Y[i])
    return errors


def interior_validation_px(
    medians_4d: np.ndarray, targets: np.ndarray, mapper_factory: Callable[[], Mapper]
) -> np.ndarray | None:
    """Error real en el interior: ajusta solo con el borde de la grilla y predice los
    puntos interiores, que el mapper no vio. Devuelve el error por punto interior (px),
    o None si la grilla tiene menos de 4 filas o columnas (en 3x3, sacar el borde deja
    un solo punto: no alcanza para validar)."""
    X = np.asarray(medians_4d, dtype=float)
    Y = np.asarray(targets, dtype=float)
    xs, ys = np.unique(Y[:, 0]), np.unique(Y[:, 1])
    if len(xs) < 4 or len(ys) < 4:
        return None
    inner = ~np.isin(Y[:, 0], xs[[0, -1]]) & ~np.isin(Y[:, 1], ys[[0, -1]])
    mapper = mapper_factory().fit(X[~inner], Y[~inner])
    return np.linalg.norm(mapper.predict(X[inner]) - Y[inner], axis=1)
