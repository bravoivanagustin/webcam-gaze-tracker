"""Tests del reporte de validacion (error real en puntos que el mapper no vio)."""

import numpy as np
import pytest

from gaze_tracker.calibration.session import Attempt, CalibrationData, PointRecord, SessionConfig
from gaze_tracker.eval.validation import validation_report
from gaze_tracker.sim.user import true_feature

TARGETS = [(528.0, 297.0), (1392.0, 297.0), (528.0, 783.0), (1392.0, 783.0)]
X_OF = {t: true_feature(*t) for t in TARGETS}


def data(failed=()):
    points = []
    for i, target in enumerate(TARGETS):
        ok = i not in failed
        samples = [(k / 30, X_OF[target]) for k in range(20)] if ok else []
        att = Attempt(
            t_start=0.0,
            samples=samples,
            accepted=ok,
            n_invalid=0 if ok else 30,
            reason="ok" if ok else "pocas muestras validas",
        )
        points.append(PointRecord(index=i, target=target, attempts=[att]))
    return CalibrationData(points=points, config=SessionConfig())


class LookupMapper:
    """Mapper 'perfecto' (devuelve el target de cada feature) mas un desplazamiento opcional."""

    def __init__(self, offset=(0.0, 0.0)):
        self.offset = np.asarray(offset)

    def predict(self, X):
        out = []
        for x in X:
            target = next(t for t, f in X_OF.items() if np.allclose(f, x))
            out.append(np.asarray(target) + self.offset)
        return np.array(out)


def test_mapper_perfecto_da_error_cero():
    r = validation_report(data(), LookupMapper())
    assert r.median_px == 0 and r.max_px == 0
    assert set(r.errors_px) == {0, 1, 2, 3}


def test_error_con_desplazamiento_conocido():
    r = validation_report(data(), LookupMapper(offset=(30.0, -40.0)))
    for dx, dy, dist in r.errors_px.values():
        assert (dx, dy, dist) == pytest.approx((30.0, 40.0, 50.0))
    assert (r.median_x_px, r.median_y_px, r.median_px) == pytest.approx((30.0, 40.0, 50.0))


def test_puntos_fallidos_quedan_excluidos():
    r = validation_report(data(failed={1, 3}), LookupMapper())
    assert set(r.errors_px) == {0, 2}
    assert set(r.excluded) == {1, 3}


def test_sin_puntos_validos_el_reporte_queda_vacio():
    r = validation_report(data(failed={0, 1, 2, 3}), LookupMapper())
    assert r.errors_px == {} and np.isnan(r.median_px)
