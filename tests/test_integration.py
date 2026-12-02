"""Tests de integracion: layout -> sesion (usuario simulado) -> fit -> mapper -> validacion.

Sin camara ni pantalla. Comprueban que la salida de cada modulo sirve como
entrada del siguiente y que el sistema completo alcanza una precision razonable.
"""

import numpy as np
import pytest

from gaze_tracker.calibration.fit import CalibrationFitError, fit_calibration
from gaze_tracker.calibration.layout import LayoutConfig, calibration_points, validation_points
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig
from gaze_tracker.sim.flow import run_session, validate
from gaze_tracker.sim.user import SimulatedUser, SimUserConfig

W, H = 1920, 1080
LAYOUT = LayoutConfig(seed=0)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def linear():
    return PolyMapper(PolyMapperConfig(degree=1))


def calibrar(user, points=None):
    points = points or calibration_points(W, H, LAYOUT)
    data = run_session(points, user)
    return points, fit_calibration(data, PolyMapper, outlier_factory=linear)


def validar(user, mapper):
    errors = validate(mapper, run_session(validation_points(W, H, LAYOUT), user))
    assert errors, "ningun punto de validacion fue aceptado"
    return errors


def buscar(points, fila, col):
    """Indice del punto en (fila, col) de la grilla, sin importar el orden mezclado."""
    xs = sorted({p[0] for p in points})
    ys = sorted({p[1] for p in points})
    return points.index((xs[col], ys[fila]))


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


def test_usuario_limpio_calibra_y_valida():
    user = SimulatedUser()
    _, result = calibrar(user)

    assert result.report.excluded == {}
    errors = validar(user, result.mapper)
    assert np.mean(list(errors.values())) < 40, errors


def test_fijacion_equivocada_se_excluye_y_valida_bien():
    user = SimulatedUser()
    points = calibration_points(W, H, LAYOUT)
    i = buscar(points, fila=0, col=1)  # arriba al medio
    x, y = points[i]
    user.set_wrong_fixation((x, y), (x + 400, y))

    _, result = calibrar(user, points)

    assert list(result.report.excluded) == [i]
    assert result.report.excluded[i].startswith("incoherente")
    errors = validar(user, result.mapper)
    assert np.mean(list(errors.values())) < 40, errors


def test_parpadeos_frecuentes_completan_la_calibracion():
    user = SimulatedUser(SimUserConfig(blink_prob=0.3))
    calibrar(user)  # no lanza: la sesion termina y el ajuste no falla


def test_dos_fijaciones_equivocadas_fallan():
    user = SimulatedUser()
    points = calibration_points(W, H, LAYOUT)
    arriba = points[buscar(points, fila=0, col=1)]
    abajo = points[buscar(points, fila=2, col=1)]
    user.set_wrong_fixation(arriba, (arriba[0] + 400, arriba[1] + 150))
    user.set_wrong_fixation(abajo, (abajo[0] - 400, abajo[1] - 150))

    with pytest.raises(CalibrationFitError):
        calibrar(user, points)


def test_usuario_simulado_reproducible():
    def muestras(user):
        out = []
        for k, target in enumerate([(200, 150), (960, 540), (1700, 900)]):
            user.look_at(target, k * 1.0)
            out += [user.sample(k * 1.0 + j / 30) for j in range(30)]
        return out

    cfg = SimUserConfig(blink_prob=0.2, seed=7)
    a, b = muestras(SimulatedUser(cfg)), muestras(SimulatedUser(cfg))

    assert [s is None for s in a] == [s is None for s in b]
    assert any(s is None for s in a)
    for sa, sb in zip(a, b):
        if sa is not None:
            np.testing.assert_array_equal(sa, sb)
