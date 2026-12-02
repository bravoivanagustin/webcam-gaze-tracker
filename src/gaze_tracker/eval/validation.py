"""Error real de un mapper en puntos de validacion (que no uso para ajustarse).

Funcion pura: recibe los datos de una sesion sobre los puntos de validacion y el
mapper ya ajustado. La usa el modo VALIDANDO del orquestador.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gaze_tracker.calibration.fit import aggregate_points
from gaze_tracker.calibration.session import CalibrationData
from gaze_tracker.mapping.base import Mapper


@dataclass
class ValidationReport:
    errors_px: dict[int, tuple[float, float, float]] = field(
        default_factory=dict
    )  # indice -> (|dx|, |dy|, distancia)
    excluded: dict[int, str] = field(default_factory=dict)  # puntos fallidos en la sesion

    def _col(self, k: int) -> list[float]:
        return [e[k] for e in self.errors_px.values()]

    @property
    def median_px(self) -> float:
        return float(np.median(self._col(2))) if self.errors_px else float("nan")

    @property
    def median_x_px(self) -> float:
        return float(np.median(self._col(0))) if self.errors_px else float("nan")

    @property
    def median_y_px(self) -> float:
        return float(np.median(self._col(1))) if self.errors_px else float("nan")

    @property
    def max_px(self) -> float:
        return float(np.max(self._col(2))) if self.errors_px else float("nan")


def validation_report(data: CalibrationData, mapper: Mapper) -> ValidationReport:
    """Mediana por punto (como en el ajuste), prediccion del mapper y error por eje."""
    idx, X, Y, excluded = aggregate_points(data)
    report = ValidationReport(excluded=dict(excluded))
    if not idx:
        return report
    D = np.abs(mapper.predict(X) - Y)
    for i, (dx, dy) in zip(idx, D):
        report.errors_px[i] = (float(dx), float(dy), float(np.hypot(dx, dy)))
    return report
