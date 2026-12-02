"""Contrato que cumple cualquier detector (Frame -> FaceObs | Invalid)."""

from __future__ import annotations

from typing import Protocol, Self

from gaze_tracker.core.types import Detection, Frame


class Detector(Protocol):
    def __call__(self, frame: Frame) -> Detection:
        """Primer nivel de validez: FaceObs crudo y completo, o Invalid con motivo."""
        ...

    def reset(self) -> None:
        """Olvida el estado de tracking (p. ej. al reiniciar una fuente)."""
        ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc) -> None: ...
