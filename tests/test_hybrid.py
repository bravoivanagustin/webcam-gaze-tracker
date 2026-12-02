"""Tests del estimador combinado: x de un estimador, y de otro."""

import numpy as np

from gaze_tracker.core.types import FaceObs, GazeFeat, Invalid
from gaze_tracker.estimation.hybrid import HybridEstimator


class Fixed:
    """Estimador falso con salida fija (o Invalid)."""

    def __init__(self, vec=None, reason=None, pipelined=None):
        self.vec, self.reason = vec, reason
        self.estimator_id = "fijo"
        self.calls = 0
        if pipelined is not None:
            self.pipelined = pipelined

    def __call__(self, obs):
        self.calls += 1
        if self.reason:
            return Invalid(obs.t, self.reason)
        return GazeFeat(
            t=obs.t, vec=np.array(self.vec, dtype=float), estimator_id=self.estimator_id
        )


OBS = FaceObs(t=2.5, landmarks=np.zeros((478, 2)))


def test_toma_x_de_uno_e_y_del_otro():
    est = HybridEstimator(Fixed([1, 2, 3, 4]), Fixed([10, 20, 30, 40]), estimator_id="hib")

    out = est(OBS)

    assert isinstance(out, GazeFeat)
    np.testing.assert_array_equal(out.vec, [1, 20, 3, 40])
    assert out.t == 2.5 and out.estimator_id == "hib"


def test_si_una_parte_es_invalida_el_resultado_tambien():
    bad_x = HybridEstimator(
        Fixed(reason="geometria degenerada"), Fixed([0, 0, 0, 0]), estimator_id="h"
    )
    bad_y = HybridEstimator(Fixed([0, 0, 0, 0]), Fixed(reason="sin imagen"), estimator_id="h")

    assert bad_x(OBS) == Invalid(2.5, "geometria degenerada")
    assert bad_y(OBS) == Invalid(2.5, "sin imagen")


def test_x_invalido_no_corre_la_parte_cara():
    y = Fixed([0, 0, 0, 0])
    HybridEstimator(Fixed(reason="geometria degenerada"), y, estimator_id="h")(OBS)

    assert y.calls == 0


def test_encadenado_si_alguna_parte_lo_pide():
    geo, cnn = Fixed([0] * 4), Fixed([0] * 4, pipelined=True)

    assert HybridEstimator(geo, cnn, estimator_id="h").pipelined is True
    assert HybridEstimator(cnn, geo, estimator_id="h").pipelined is True
    assert HybridEstimator(geo, Fixed([0] * 4), estimator_id="h").pipelined is False
