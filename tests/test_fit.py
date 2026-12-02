"""Tests del ajuste de calibracion.

Los datos son sinteticos: una relacion pantalla -> feature conocida (levemente
no lineal, con crosstalk entre ojos) mas el ruido medido en el spike.
"""

import numpy as np
import pytest

from gaze_tracker.calibration.fit import (
    SESSION_FAILED,
    CalibrationFitError,
    aggregate_points,
    fit_calibration,
)
from gaze_tracker.calibration.session import Attempt, CalibrationData, PointRecord, SessionConfig
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig

W, H = 1920, 1080
NOISE = np.array([0.003, 0.0015, 0.003, 0.0015])  # ruido por muestra (x1, y1, x2, y2)


# --------------------------------------------------------------------------
# Generador de datos sinteticos
# --------------------------------------------------------------------------


def grid(rows=3, cols=3, margin=0.05):
    xs = np.linspace(margin * W, (1 - margin) * W, cols)
    ys = np.linspace(margin * H, (1 - margin) * H, rows)
    return [(float(x), float(y)) for y in ys for x in xs]


def true_feature(x, y):
    """Feature por ojo (x1, y1, x2, y2) al mirar el pixel (x, y)."""
    u, v = x / W - 0.5, y / H - 0.5
    fx = 0.1 * u + 0.02 * u * abs(u)  # levemente no lineal hacia los bordes
    fy = 0.05 * v + 0.01 * v**2 + 0.005 * u * v
    cross = 0.3 * fx  # crosstalk x -> y, opuesto en cada ojo
    return np.array([fx + 0.02, fy + cross - 0.01, fx - 0.02, fy - cross + 0.01])


def ojo2_escalera(x, y):
    """Como la calibracion real del 06/10: eje vertical chico, ojo 1 limpio y ojo 2
    con crosstalk fuerte, asimetrico y no lineal (escalera por columna + ganancia
    vertical que cambia con x). El lineal no lo representa; el grado 2 si."""
    u, v = x / W - 0.5, y / H - 0.5
    fx, fy = 0.1 * u, 0.025 * v
    y2 = fy * (1 - 0.6 * u) + (-0.03 * u + 0.045 * u * u)
    return np.array([fx + 0.02, fy - 0.05, fx - 0.02, y2 - 0.05])


def make_data(targets, failed=(), looked_at=None, outliers=None, seed=0, n=30, feature_fn=None):
    """CalibrationData sintetico.

    failed: indices que fallaron en la sesion.
    looked_at: {indice: (x, y)} donde el usuario miro realmente (fijacion equivocada).
    outliers: {indice: fraccion} de muestras con valores extremos en ese intento.
    """
    rng = np.random.default_rng(seed)
    looked_at = looked_at or {}
    outliers = outliers or {}
    points = []
    for i, target in enumerate(targets):
        base = (feature_fn or true_feature)(*looked_at.get(i, target))
        samples = [(k / 30, base + rng.normal(0, NOISE)) for k in range(n)]
        for k in range(int(outliers.get(i, 0) * n)):
            samples[k] = (samples[k][0], base + 0.2)  # extremos
        accepted = i not in failed
        att = Attempt(
            t_start=0.0,
            samples=samples,
            accepted=accepted,
            reason="ok" if accepted else "pocas muestras validas",
        )
        points.append(PointRecord(index=i, target=target, attempts=[att]))
    return CalibrationData(points=points, config=SessionConfig())


def linear():
    return PolyMapper(PolyMapperConfig(degree=1))


def fit(data, **kw):
    return fit_calibration(data, PolyMapper, outlier_factory=linear, **kw)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


def test_calibracion_limpia_ajusta_bien():
    result = fit(make_data(grid()))
    r = result.report

    assert r.excluded == {}
    assert r.used == list(range(9))
    assert r.loo_mean_px < 40

    # El mapper final predice bien un punto que no estaba en la calibracion.
    pred = result.mapper.predict(true_feature(700, 400)[None, :])[0]
    assert np.linalg.norm(pred - [700, 400]) < 30


def test_puntos_fallidos_quedan_excluidos_con_motivo():
    r = fit(make_data(grid(), failed={4})).report

    assert r.excluded == {4: SESSION_FAILED}
    assert 4 not in r.used


def test_pocos_puntos_falla():
    # Diagonal fallida: cada fila y columna conserva puntos, pero quedan 6 < 7.
    with pytest.raises(CalibrationFitError, match="pocos puntos"):
        fit(make_data(grid(), failed={0, 4, 8}))


def test_ningun_punto_aceptado_falla_como_pocos_puntos():
    # Caso extremo encontrado al integrar con el orquestador: no debe explotar
    # con un error crudo, sino con el CalibrationFitError que el orquestador maneja.
    with pytest.raises(CalibrationFitError, match="pocos puntos"):
        fit(make_data(grid(), failed=set(range(9))))


def test_columna_sin_puntos_falla_por_cobertura():
    # Grilla 4x4: falla toda la ultima columna; quedan 12 puntos (alcanzan) pero sin cobertura.
    targets = grid(4, 4)
    with pytest.raises(CalibrationFitError, match="cobertura"):
        fit(make_data(targets, failed={3, 7, 11, 15}))


def test_fijacion_equivocada_se_excluye():
    targets = grid()
    x, y = targets[1]  # punto de arriba al medio
    r = fit(make_data(targets, looked_at={1: (x + 400, y + 150)})).report

    assert list(r.excluded) == [1]
    assert r.excluded[1].startswith("incoherente")


def test_esquina_limpia_no_es_outlier():
    # La trampa de la extrapolacion: al sacar una esquina el LOO extrapola y su
    # error es naturalmente mayor. No tiene que marcarse como incoherente.
    for seed in range(10):
        r = fit(make_data(grid(), seed=seed)).report
        assert r.excluded == {}, f"seed {seed}: {r.excluded}"


def test_dos_puntos_malos_falla():
    # Con dos fijaciones equivocadas la deteccion se contamina y no puede aislar
    # ninguna; el control de calidad del mapper real tiene que rechazarla.
    targets = grid()
    looked_at = {
        1: (targets[1][0] + 400, targets[1][1] + 150),
        7: (targets[7][0] - 400, targets[7][1] - 150),
    }
    with pytest.raises(CalibrationFitError, match="imprecisa"):
        fit(make_data(targets, looked_at=looked_at))


def test_crosstalk_fuerte_pero_regular_se_acepta():
    # Regresion: una calibracion buena para el mapper real no se
    # rechaza aunque el modelo rigido de deteccion no pueda representarla.
    for seed in range(5):
        r = fit(make_data(grid(), seed=seed, feature_fn=ojo2_escalera)).report
        assert max(r.check_errors_px.values()) > 200, "el caso tiene que superar el viejo techo"
        assert r.excluded == {}
        assert r.loo_median_px < 80


def test_fijacion_levemente_corrida_no_se_excluye():
    # Un error chico (60 px) esta dentro de lo normal: no es incoherencia.
    targets = grid()
    x, y = targets[4]
    r = fit(make_data(targets, looked_at={4: (x + 60, y)})).report

    assert r.excluded == {}


def test_agregacion_por_mediana_ignora_extremos():
    targets = grid()
    _, X_limpio, _, _ = aggregate_points(make_data(targets))
    _, X_sucio, _, _ = aggregate_points(make_data(targets, outliers={i: 0.2 for i in range(9)}))

    # 20% de muestras extremas (+0.2) casi no mueven la mediana (ruido ~0.003).
    assert np.abs(X_sucio - X_limpio).max() < 0.005


# --------------------------------------------------------------------------
# enforce_quality=False (modo diagnostico)
# --------------------------------------------------------------------------


def _dos_puntos_malos():
    targets = grid()
    looked_at = {
        1: (targets[1][0] + 400, targets[1][1] + 150),
        7: (targets[7][0] - 400, targets[7][1] - 150),
    }
    return make_data(targets, looked_at=looked_at)


def test_enforce_quality_false_devuelve_resultado_con_motivo():
    from gaze_tracker.calibration.fit import FitConfig

    result = fit(_dos_puntos_malos(), cfg=FitConfig(enforce_quality=False))

    assert result.report.quality_failure.startswith("calibracion imprecisa")
    pred = result.mapper.predict(true_feature(700, 400)[None, :])[0]  # el mapper esta ajustado
    assert np.all(np.isfinite(pred))


def test_enforce_quality_false_igual_falla_por_cantidad_y_cobertura():
    from gaze_tracker.calibration.fit import FitConfig

    cfg = FitConfig(enforce_quality=False)
    with pytest.raises(CalibrationFitError, match="pocos puntos"):
        fit(make_data(grid(), failed={0, 4, 8}), cfg=cfg)
    with pytest.raises(CalibrationFitError, match="cobertura"):
        fit(make_data(grid(4, 4), failed={3, 7, 11, 15}), cfg=cfg)


def test_calibracion_buena_no_tiene_quality_failure():
    assert fit(make_data(grid())).report.quality_failure is None
