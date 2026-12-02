"""Ajuste de la calibracion: datos de la sesion -> mapper ajustado + reporte.

Tercer nivel de validez: coherencia entre puntos (leave-one-out).
No guarda nada en disco ni mira el reloj.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from gaze_tracker.calibration.session import CalibrationData
from gaze_tracker.mapping.base import Mapper

SESSION_FAILED = "fallo en la sesion"


@dataclass(frozen=True)
class FitConfig:
    outlier_ratio: float = 3.0  # error LOO > ratio x mediana de errores...
    outlier_min_px: float = 150.0  # ...y ademas > este minimo absoluto
    max_outliers: int = 1
    max_loo_median_px: float = 80.0  # calidad: mediana del LOO del mapper real
    max_loo_px: float = 200.0  # calidad: ningun punto del LOO del mapper real por encima
    # False (modo diagnostico): una calibracion imprecisa no se rechaza; se informa en
    # FitReport.quality_failure y se ajusta igual. Cantidad y cobertura se exigen siempre.
    enforce_quality: bool = True


@dataclass
class FitReport:
    used: list[int] = field(default_factory=list)  # indices de puntos usados
    excluded: dict[int, str] = field(default_factory=dict)  # indice -> motivo
    loo_errors_px: dict[int, float] = field(
        default_factory=dict
    )  # LOO del mapper final (precision)
    check_errors_px: dict[int, float] = field(default_factory=dict)  # LOO del modelo de deteccion
    quality_failure: str | None = (
        None  # "calibracion imprecisa ..." si no paso los limites; None si paso
    )

    @property
    def loo_mean_px(self) -> float:
        return (
            float(np.mean(list(self.loo_errors_px.values())))
            if self.loo_errors_px
            else float("nan")
        )

    @property
    def loo_median_px(self) -> float:
        return (
            float(np.median(list(self.loo_errors_px.values())))
            if self.loo_errors_px
            else float("nan")
        )

    @property
    def loo_max_px(self) -> float:
        return (
            float(np.max(list(self.loo_errors_px.values()))) if self.loo_errors_px else float("nan")
        )


@dataclass
class FitResult:
    mapper: Mapper
    report: FitReport


class CalibrationFitError(Exception):
    """La calibracion no alcanza para ajustar un mapper confiable: hay que recalibrar."""

    def __init__(self, message: str, report: FitReport):
        super().__init__(message)
        self.report = report


# --------------------------------------------------------------------------
# API publica
# --------------------------------------------------------------------------


def aggregate_points(
    data: CalibrationData,
) -> tuple[list[int], np.ndarray, np.ndarray, dict[int, str]]:
    """Un par (feature, target) por punto aceptado: mediana de las muestras crudas.

    Devuelve (indices, X (n, d), Y (n, 2), excluidos). Tambien la usa la evaluacion.
    """
    idx, X, Y, excluded = [], [], [], {}
    for rec in data.points:
        att = rec.accepted_attempt
        if att is None:
            excluded[rec.index] = SESSION_FAILED
            continue
        samples = np.stack([f for _, f in att.samples])
        idx.append(rec.index)
        X.append(np.median(samples, axis=0))
        Y.append(rec.target)
    if not X:  # ningun punto aceptado: el chequeo de cantidad lo reporta como "pocos puntos"
        return idx, np.empty((0, 0)), np.empty((0, 2)), excluded
    return idx, np.array(X, dtype=float), np.array(Y, dtype=float), excluded


def fit_calibration(
    data: CalibrationData,
    mapper_factory: Callable[[], Mapper],
    *,
    outlier_factory: Callable[[], Mapper],
    cfg: FitConfig = FitConfig(),
) -> FitResult:
    """Ajusta el mapper con los puntos coherentes de la sesion.

    mapper_factory: crea el mapper real (el que se devuelve ajustado).
    outlier_factory: crea un modelo rigido (p. ej. lineal) solo para detectar
        puntos incoherentes. El mapper real tiene pocos grados de libertad de
        sobra y se dobla hacia un punto malo, contaminando el LOO de todos los
        demas (swamping/masking); un modelo rigido no puede hacerlo.
    """
    idx, X, Y, excluded = aggregate_points(data)
    all_targets = [rec.target for rec in data.points]
    min_points = mapper_factory().n_params + 1
    n_removed = 0

    while True:
        report = FitReport(used=list(idx), excluded=dict(excluded))
        _check_enough(len(idx), min_points, report)
        _check_coverage(all_targets, Y, report)

        errors = _loo_errors(X, Y, outlier_factory)
        report.check_errors_px = {i: float(e) for i, e in zip(idx, errors)}

        worst = int(np.argmax(errors))
        is_outlier = (
            errors[worst] > cfg.outlier_ratio * np.median(errors)
            and errors[worst] > cfg.outlier_min_px
        )
        if not is_outlier or n_removed >= cfg.max_outliers:
            break

        # Descartar el punto incoherente y repetir cantidad, cobertura y LOO.
        excluded[idx[worst]] = f"incoherente: error LOO de {errors[worst]:.0f} px"
        keep = np.arange(len(idx)) != worst
        idx = [i for i, k in zip(idx, keep) if k]
        X, Y = X[keep], Y[keep]
        n_removed += 1

    # Calidad: se juzga con el mapper real, no con el modelo de deteccion:
    # el lineal no representa el crosstalk del ojo y rechazaria calibraciones buenas.
    final_errors = _loo_errors(X, Y, mapper_factory)
    report.loo_errors_px = {i: float(e) for i, e in zip(idx, final_errors)}
    median, worst = float(np.median(final_errors)), int(np.argmax(final_errors))
    if median > cfg.max_loo_median_px or final_errors[worst] > cfg.max_loo_px:
        report.quality_failure = (
            f"calibracion imprecisa: error estimado mediana {median:.0f} px, "
            f"maximo {final_errors[worst]:.0f} px en el punto {idx[worst]} "
            f"(limites {cfg.max_loo_median_px:.0f} / {cfg.max_loo_px:.0f} px)"
        )
        if cfg.enforce_quality:
            raise CalibrationFitError(report.quality_failure, report)

    mapper = mapper_factory().fit(X, Y)
    return FitResult(mapper=mapper, report=report)


# --------------------------------------------------------------------------
# Internos
# --------------------------------------------------------------------------


def _check_enough(n: int, min_points: int, report: FitReport) -> None:
    if n < min_points:
        raise CalibrationFitError(
            f"pocos puntos: {n} aceptados, hacen falta al menos {min_points}", report
        )


def _check_coverage(
    all_targets: list[tuple[float, float]], Y_used: np.ndarray, report: FitReport
) -> None:
    """Cada fila y cada columna de la grilla necesita al menos un punto usado.

    Filas y columnas se deducen de las coordenadas de todos los targets de la sesion.
    """

    def key(v: float) -> float:
        return round(float(v), 3)

    used_x = {key(x) for x, _ in Y_used}
    used_y = {key(y) for _, y in Y_used}
    missing_cols = sorted({key(x) for x, _ in all_targets} - used_x)
    missing_rows = sorted({key(y) for _, y in all_targets} - used_y)
    if missing_cols or missing_rows:
        raise CalibrationFitError(
            f"cobertura insuficiente: columnas sin puntos en x={missing_cols}, "
            f"filas sin puntos en y={missing_rows}",
            report,
        )


def _loo_errors(X: np.ndarray, Y: np.ndarray, mapper_factory: Callable[[], Mapper]) -> np.ndarray:
    """Para cada punto: ajustar sin el, predecirlo, distancia en pixeles."""
    errors = np.empty(len(X))
    for i in range(len(X)):
        keep = np.arange(len(X)) != i
        mapper = mapper_factory().fit(X[keep], Y[keep])
        errors[i] = np.linalg.norm(mapper.predict(X[i : i + 1])[0] - Y[i])
    return errors
