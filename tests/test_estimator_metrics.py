"""Tests de las metricas de comparacion de estimadores."""

import numpy as np
import pytest

from gaze_tracker.eval.estimator_metrics import fixation_noise, jitter_px, loo_px, sensitivity
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig


def test_fixation_noise_es_el_mad_escalado():
    F = np.array([[1.0, 10.0], [2.0, 10.0], [3.0, 13.0], [4.0, 10.0], [100.0, 10.0]])
    # x: mediana 3, |desvios| = 2,1,0,1,97 -> mediana 1; y: mediana 10, |desvios| 0,0,3,0,0 -> 0.
    np.testing.assert_allclose(fixation_noise(F), [1.4826, 0.0])


def test_jitter_px_con_valores_conocidos():
    # Ruido 0.003 con 0.0001 por pixel = 30 px; signo de la pendiente irrelevante.
    jx, jy = jitter_px((0.003, 0.0015), 1e-4, -5e-5)
    assert (jx, jy) == pytest.approx((30.0, 30.0))


def test_sensitivity_recupera_la_pendiente():
    rng = np.random.default_rng(0)
    T = np.array([(x, y) for x in (100, 960, 1820) for y in (60, 540, 1020)], dtype=float)
    M = np.column_stack([5e-5 * T[:, 0] - 0.05, -2.5e-5 * T[:, 1] + 0.01])
    M += rng.normal(0, 1e-7, M.shape)
    sx, sy = sensitivity(M, T)
    assert sx == pytest.approx(5e-5, rel=1e-2)
    assert sy == pytest.approx(-2.5e-5, rel=1e-2)


def test_loo_cero_con_datos_exactamente_polinomicos():
    # Targets que son un polinomio de grado 2 exacto del feature promediado: el LOO es ~0.
    rng = np.random.default_rng(1)
    U = rng.uniform(-1, 1, size=(12, 2))
    X = np.column_stack([U[:, 0], U[:, 1], U[:, 0], U[:, 1]])  # ojos iguales: el promedio es U
    u, v = U[:, 0], U[:, 1]
    Y = np.column_stack(
        [960 + 800 * u + 50 * u**2 + 30 * u * v, 540 + 450 * v - 40 * v**2 + 20 * u * v]
    )
    err = loo_px(X, Y, lambda: PolyMapper(PolyMapperConfig(alpha=1e-10)))
    assert err.shape == (12, 2)
    assert err.max() < 1e-3


def test_validacion_interior_solo_con_grilla_de_4_o_mas():
    from gaze_tracker.calibration.layout import LayoutConfig, calibration_points
    from gaze_tracker.eval.estimator_metrics import interior_validation_px
    from gaze_tracker.sim.user import true_feature

    for rows, cols, n_inner in ((3, 3, None), (4, 4, 4), (5, 4, 6)):
        T = np.array(
            calibration_points(1920, 1080, LayoutConfig(rows=rows, cols=cols, shuffle=False))
        )
        X = np.array([true_feature(x, y) for x, y in T])
        err = interior_validation_px(X, T, PolyMapper)
        if n_inner is None:
            assert err is None
        else:
            # Sin ruido, el mapper interpola bien los puntos que no vio.
            assert len(err) == n_inner and err.max() < 30
