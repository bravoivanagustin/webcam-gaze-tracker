"""Tests del usuario simulado."""

import numpy as np

from gaze_tracker.core.types import GazeFeat, Invalid
from gaze_tracker.estimation.iris_eye_frame import IrisEyeFrameEstimator
from gaze_tracker.sim.user import SimulatedUser, SimUserConfig


def test_sample_face_por_el_estimador_equivale_a_sample():
    cfg = SimUserConfig(blink_prob=0.2, seed=3)
    crudo, caras = SimulatedUser(cfg), SimulatedUser(cfg)
    est = IrisEyeFrameEstimator()

    n_blinks = 0
    for k, target in enumerate([(200, 150), (960, 540), (1700, 900)]):
        crudo.look_at(target, k * 1.0)
        caras.look_at(target, k * 1.0)
        for j in range(30):  # incluye reaccion y sacada
            t = k * 1.0 + j / 30
            feat = crudo.sample(t)
            out = caras.sample_face(t)
            if feat is None:
                n_blinks += 1
                assert isinstance(out, Invalid) and out.t == t
                continue
            out = est(out)
            assert isinstance(out, GazeFeat) and out.t == t
            np.testing.assert_allclose(out.vec, feat, rtol=0, atol=1e-12)

    assert n_blinks > 0, "el test tiene que cubrir tambien el camino de parpadeo"
