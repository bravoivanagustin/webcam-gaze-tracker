"""Tests del reprocesamiento de calibraciones con otro estimador.

La "grabacion" se arma interceptando las caras sinteticas que el usuario simulado
le entrega a run_session: son exactamente los frames que vio la sesion.
"""

import numpy as np

from gaze_tracker.calibration.layout import LayoutConfig, calibration_points
from gaze_tracker.core.types import Invalid
from gaze_tracker.estimation.iris_eye_frame import IrisEyeFrameEstimator
from gaze_tracker.estimation.iris_eye_frame_v2 import IrisEyeFrameV2
from gaze_tracker.eval.reprocess import NO_SAMPLES, reestimate
from gaze_tracker.sim.flow import run_session
from gaze_tracker.sim.user import (
    FACE_EYE_CENTERS_PX,
    FACE_EYE_WIDTH_PX,
    SimulatedUser,
    SimUserConfig,
)

W, H = 1920, 1080
V1 = IrisEyeFrameEstimator()


class Recorder:
    """Envuelve al usuario simulado y guarda (t, deteccion) de cada frame."""

    def __init__(self, user):
        self.user = user
        self.detections = []

    def look_at(self, target, t):
        self.user.look_at(target, t)

    def sample_face(self, t):
        obs = self.user.sample_face(t)
        self.detections.append((t, obs))
        return obs


def calibrate(blink_prob=0.3, seed=1):
    rec = Recorder(SimulatedUser(SimUserConfig(blink_prob=blink_prob, seed=seed)))
    data = run_session(calibration_points(W, H, LayoutConfig(seed=seed)), rec, estimator=V1)
    return data, rec.detections


def samples(data):
    return [
        (p.index, k, t, v)
        for p in data.points
        for k, a in enumerate(p.attempts)
        for t, v in a.samples
    ]


def test_mismo_estimador_reproduce_las_muestras():
    data, detections = calibrate()
    again = reestimate(data, detections, V1)

    a, b = samples(data), samples(again)
    assert len(a) == len(b) > 0
    for (pa, ka, ta, va), (pb, kb, tb, vb) in zip(a, b):
        assert (pa, ka, ta) == (pb, kb, tb)
        np.testing.assert_array_equal(va, vb)
    for p, q in zip(data.points, again.points):
        for x, y in zip(p.attempts, q.attempts):
            assert (x.t_start, x.accepted, x.reason, x.n_invalid) == (
                y.t_start,
                y.accepted,
                y.reason,
                y.n_invalid,
            )


def test_otro_estimador_cambia_solo_el_feature():
    # En la cara sintetica los ojos miden 60 px y sus centros estan a 200 px:
    # el feature interocular es exactamente el v1 escalado por 60/200.
    data, detections = calibrate()
    inter = reestimate(data, detections, IrisEyeFrameV2(norm="interocular"))
    scale = FACE_EYE_WIDTH_PX / (FACE_EYE_CENTERS_PX[1][0] - FACE_EYE_CENTERS_PX[0][0])

    a, b = samples(data), samples(inter)
    assert [x[:3] for x in a] == [x[:3] for x in b]
    np.testing.assert_allclose(
        np.array([x[3] for x in b]), scale * np.array([x[3] for x in a]), atol=1e-15
    )


def test_intento_aceptado_sin_muestras_pasa_a_rechazado():
    data, detections = calibrate(blink_prob=0.0)
    todo_invalido = [(t, Invalid(t, "parpadeo")) for t, _ in detections]
    again = reestimate(data, todo_invalido, V1)
    assert all(
        not a.accepted and a.reason == NO_SAMPLES
        for p in again.points
        for a in p.attempts
        if not a.samples
    )
    assert all(p.accepted_attempt is None for p in again.points)
