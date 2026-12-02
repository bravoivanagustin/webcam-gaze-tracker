"""Mapper corregido por un desplazamiento en pantalla.

Envuelve al mapper ajustado en la calibracion y le suma un desplazamiento fijo en
pixeles: corrige el corrimiento de la mirada durante el uso (cambio de postura, brillo)
sin tocar el ajuste. El desplazamiento se mide con una correccion de un punto.
"""

from __future__ import annotations

import numpy as np

from gaze_tracker.mapping.base import Mapper


class OffsetMapper:
    def __init__(self, base: Mapper, offset: tuple[float, float]):
        self.base = base
        self.offset = (float(offset[0]), float(offset[1]))

    def fit(self, X: np.ndarray, Y: np.ndarray) -> OffsetMapper:
        raise NotImplementedError("el desplazamiento se mide aparte: se ajusta el mapper base")

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.base.predict(X) + np.asarray(self.offset)

    @property
    def n_params(self) -> int:
        return self.base.n_params
