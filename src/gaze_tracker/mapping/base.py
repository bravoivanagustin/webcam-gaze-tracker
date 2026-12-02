"""Contrato que cumple cualquier mapper (feature -> punto de pantalla)."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Mapper(Protocol):
    def fit(self, X: np.ndarray, Y: np.ndarray) -> Mapper:
        """X: (n, d) features crudos. Y: (n, 2) targets en pixeles. Devuelve self."""
        ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (m, d) -> (m, 2) en pixeles."""
        ...

    @property
    def n_params(self) -> int:
        """Coeficientes por eje de pantalla (para saber cuantos puntos hacen falta)."""
        ...
