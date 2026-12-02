"""Contrato que cumple cualquier estimador (FaceObs -> GazeFeat | Invalid)."""

from __future__ import annotations

from typing import Protocol

from gaze_tracker.core.types import Estimation, FaceObs


class Estimator(Protocol):
    estimator_id: str
    noise_ref: tuple[float, ...]
    """Ruido tipico de fijacion (MAD) por dimension del feature, en sus unidades."""

    def __call__(self, obs: FaceObs) -> Estimation:
        """Funcion pura: misma observacion, mismo resultado. No modifica obs."""
        ...
