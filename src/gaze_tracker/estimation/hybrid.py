"""Estimador combinado: el eje x de un estimador y el eje y de otro.

Motivo: la CNN (ETH-XGaze) acierta mucho mejor en vertical que el estimador
geometrico, pero tiembla ~3 veces mas en x. Tomar x del geometrico e y de la CNN baja
el temblor en origen, sin agregar retraso: medido offline, 100 -> 76 px sin filtro y
52 -> 41 px con el One Euro.

Salida en orden [x1, y1, x2, y2]: x1 y x2 de `x_from`, y1 e y2 de `y_from`. Las
unidades de los ejes pueden ser distintas (el mapper estandariza cada dimension).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gaze_tracker.core.types import Estimation, FaceObs, GazeFeat, Invalid
from gaze_tracker.estimation.base import Estimator


@dataclass(frozen=True)
class HybridEstimator:
    x_from: Estimator
    y_from: Estimator
    estimator_id: str
    noise_ref: tuple[float, ...] | None = None

    @property
    def pipelined(self) -> bool:
        """Encadenado si alguna de las partes lo pide (la CNN)."""
        return bool(
            getattr(self.x_from, "pipelined", False) or getattr(self.y_from, "pipelined", False)
        )

    def __call__(self, obs: FaceObs) -> Estimation:
        ex = self.x_from(obs)
        if isinstance(ex, Invalid):
            return ex
        ey = self.y_from(obs)
        if isinstance(ey, Invalid):
            return ey
        vec = np.array([ex.vec[0], ey.vec[1], ex.vec[2], ey.vec[3]])
        return GazeFeat(t=obs.t, vec=vec, estimator_id=self.estimator_id)
