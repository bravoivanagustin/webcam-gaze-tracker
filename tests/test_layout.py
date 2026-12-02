"""Tests del layout de calibracion: geometria de la grilla, orden y validacion de argumentos."""

import random

import numpy as np
import pytest

from gaze_tracker.calibration.layout import LayoutConfig, calibration_points, validation_points

W, H = 1920, 1080
ORDENADO = LayoutConfig(shuffle=False)


def distintos(valores):
    return sorted(set(valores))


def assert_equiespaciados(valores, n):
    assert len(valores) == n
    pasos = np.diff(valores)
    assert pasos == pytest.approx([pasos[0]] * (n - 1))


# --------------------------------------------------------------------------
# Calibracion
# --------------------------------------------------------------------------


def test_cantidad_de_puntos_calibracion():
    cfg = LayoutConfig(rows=3, cols=4)
    assert len(calibration_points(W, H, cfg)) == 12


def test_esquinas_en_los_margenes():
    m = ORDENADO.margin_frac
    pts = calibration_points(W, H, ORDENADO)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]

    assert min(xs) == pytest.approx(m * W)
    assert max(xs) == pytest.approx((1 - m) * W)
    assert min(ys) == pytest.approx(m * H)
    assert max(ys) == pytest.approx((1 - m) * H)


def test_espaciado_uniforme():
    cfg = LayoutConfig(rows=3, cols=5, shuffle=False)
    pts = calibration_points(W, H, cfg)

    assert_equiespaciados(distintos(p[0] for p in pts), 5)
    assert_equiespaciados(distintos(p[1] for p in pts), 3)


def test_orden_por_filas_sin_shuffle():
    pts = calibration_points(W, H, ORDENADO)
    assert pts == sorted(pts, key=lambda p: (p[1], p[0]))


def test_shuffle_reproducible():
    cfg = LayoutConfig(seed=42)
    assert calibration_points(W, H, cfg) == calibration_points(W, H, cfg)
    assert validation_points(W, H, cfg) == validation_points(W, H, cfg)


def test_shuffle_es_permutacion():
    mezclados = calibration_points(W, H, LayoutConfig(seed=7))
    ordenados = calibration_points(W, H, ORDENADO)
    assert sorted(mezclados) == sorted(ordenados)


def test_seeds_distintas_dan_ordenes_distintos():
    a = calibration_points(W, H, LayoutConfig(seed=0))
    b = calibration_points(W, H, LayoutConfig(seed=1))
    assert a != b


# --------------------------------------------------------------------------
# Validacion
# --------------------------------------------------------------------------


def test_cantidad_de_puntos_validacion():
    cfg = LayoutConfig(rows=3, cols=4)
    assert len(validation_points(W, H, cfg)) == 6


def test_validacion_en_centros_de_celda():
    cfg = LayoutConfig(rows=3, cols=4, shuffle=False)
    calib = calibration_points(W, H, cfg)
    grilla = [calib[r * cfg.cols : (r + 1) * cfg.cols] for r in range(cfg.rows)]

    centros = []
    for r in range(cfg.rows - 1):
        for c in range(cfg.cols - 1):
            esquinas = [grilla[r][c], grilla[r][c + 1], grilla[r + 1][c], grilla[r + 1][c + 1]]
            centros.append(tuple(np.mean(esquinas, axis=0)))

    valid = validation_points(W, H, LayoutConfig(rows=3, cols=4, seed=3))
    assert sorted(valid) == [pytest.approx(c) for c in sorted(centros)]


def test_validacion_no_coincide_con_calibracion():
    calib = calibration_points(W, H)
    for v in validation_points(W, H):
        assert all(np.hypot(v[0] - c[0], v[1] - c[1]) > 1.0 for c in calib)


# --------------------------------------------------------------------------
# Aspecto y argumentos
# --------------------------------------------------------------------------


@pytest.mark.parametrize("w, h", [(1000, 1000), (1080, 1920)])
def test_pantalla_no_16_9(w, h):
    m = ORDENADO.margin_frac
    pts = calibration_points(w, h, ORDENADO)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]

    assert (min(xs), max(xs)) == pytest.approx((m * w, (1 - m) * w))
    assert (min(ys), max(ys)) == pytest.approx((m * h, (1 - m) * h))


@pytest.mark.parametrize("fn", [calibration_points, validation_points])
@pytest.mark.parametrize(
    "w, h, cfg",
    [
        (0, H, LayoutConfig()),
        (W, -1, LayoutConfig()),
        (W, H, LayoutConfig(rows=1)),
        (W, H, LayoutConfig(cols=1)),
        (W, H, LayoutConfig(margin_frac=-0.1)),
        (W, H, LayoutConfig(margin_frac=0.5)),
    ],
)
def test_argumentos_invalidos(fn, w, h, cfg):
    with pytest.raises(ValueError):
        fn(w, h, cfg)


def test_no_modifica_estado_global():
    random.seed(123)
    np.random.seed(123)
    esperado = (random.random(), np.random.random())

    random.seed(123)
    np.random.seed(123)
    calibration_points(W, H, LayoutConfig(seed=5))
    validation_points(W, H, LayoutConfig(seed=5))

    assert (random.random(), np.random.random()) == esperado
