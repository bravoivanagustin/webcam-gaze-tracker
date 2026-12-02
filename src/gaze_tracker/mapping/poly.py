"""Mapper polinomico: promedio de ojos -> escalado -> polinomio -> Ridge.

Es regresion lineal con expansion de features. Promediar los ojos deja 2 entradas en vez
de 4: el polinomio de grado 2 pasa de 15 a 6 coeficientes por eje, y una calibracion de
pocos puntos alcanza para ajustarlo.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

EYE_ORDER = "[x1, y1, x2, y2]"


def mean_eyes(X: np.ndarray) -> np.ndarray:
    """(n, 4) en orden [x1, y1, x2, y2] -> (n, 2) con el promedio de ambos ojos."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != 4:
        raise ValueError(f"mean_eyes espera (n, 4) en orden {EYE_ORDER}, recibio {X.shape}")
    return (X[:, :2] + X[:, 2:]) / 2


@dataclass(frozen=True)
class PolyMapperConfig:
    degree: int = 2
    alpha: float = 1e-3  # regularizacion Ridge
    mean_eyes: bool = True  # promediar ojos como primer paso
    n_inputs: int = 4  # dimension del feature crudo que entrega el estimador


class PolyMapper:
    def __init__(self, cfg: PolyMapperConfig = PolyMapperConfig()):
        if cfg.mean_eyes and cfg.n_inputs != 4:
            raise ValueError(f"mean_eyes requiere n_inputs=4 en orden {EYE_ORDER}")
        self.cfg = cfg
        self._pipe: Pipeline | None = None

    @property
    def n_params(self) -> int:
        # Terminos de un polinomio de grado g en d variables, incluida la constante: C(d+g, g)
        d = 2 if self.cfg.mean_eyes else self.cfg.n_inputs
        return comb(d + self.cfg.degree, self.cfg.degree)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> PolyMapper:
        X = self._check_X(X)
        Y = np.asarray(Y, dtype=float)
        if Y.shape != (len(X), 2):
            raise ValueError(f"Y debe ser ({len(X)}, 2), recibio {Y.shape}")

        steps = []
        if self.cfg.mean_eyes:
            steps.append(("mean_eyes", FunctionTransformer(mean_eyes)))
        steps += [
            ("scale", StandardScaler()),
            # include_bias=False: la constante la pone Ridge (y asi no se penaliza)
            ("poly", PolynomialFeatures(self.cfg.degree, include_bias=False)),
            ("ridge", Ridge(alpha=self.cfg.alpha)),
        ]
        self._pipe = Pipeline(steps).fit(X, Y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._pipe is None:
            raise RuntimeError("El mapper no esta ajustado: llamar a fit() primero")
        return self._pipe.predict(self._check_X(X))

    def _check_X(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.cfg.n_inputs:
            raise ValueError(f"X debe ser (n, {self.cfg.n_inputs}), recibio {X.shape}")
        return X
