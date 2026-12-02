"""Tests del estimador iris-en-el-ojo.

Las caras son sinteticas: solo se ubican los 6 landmarks que usa el estimador.
"""

import numpy as np
import pytest

from gaze_tracker.core.types import FaceObs, GazeFeat, Invalid
from gaze_tracker.estimation.iris_eye_frame import EYE_1, EYE_2, IrisEyeFrameEstimator

est = IrisEyeFrameEstimator()


def face(shift1=(0.0, 0.0), shift2=(0.0, 0.0), t=1.0, width=60.0):
    """Cara frontal: ojos horizontales de `width` px; iris desplazado shift*width del centro."""
    pts = np.zeros((478, 2))
    for (a, b, iris), cx, shift in ((EYE_1, 500.0, shift1), (EYE_2, 700.0, shift2)):
        pts[a] = (cx - width / 2, 400.0)
        pts[b] = (cx + width / 2, 400.0)
        pts[iris] = (cx + shift[0] * width, 400.0 + shift[1] * width)
    return FaceObs(t=t, landmarks=pts)


def transformed(obs, scale=1.0, angle_deg=0.0, offset=(0.0, 0.0)):
    """Misma cara escalada, rotada (roll) y trasladada."""
    th = np.radians(angle_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts = (obs.landmarks @ R.T) * scale + np.asarray(offset)
    return FaceObs(t=obs.t, landmarks=pts)


def test_iris_centrado_da_cero():
    out = est(face())
    assert isinstance(out, GazeFeat)
    assert np.allclose(out.vec, 0.0)


def test_desplazamiento_sobre_el_eje_del_ojo():
    out = est(face(shift1=(0.1, 0.0), shift2=(0.1, 0.0)))
    assert np.allclose(out.vec, [0.1, 0.0, 0.1, 0.0])


def test_iris_abajo_da_y_positivo():
    # En coordenadas de imagen, y crece hacia abajo.
    out = est(face(shift1=(0.0, 0.05), shift2=(0.0, 0.05)))
    assert out.vec[1] > 0 and out.vec[3] > 0


def test_orden_de_salida():
    out = est(face(shift1=(0.1, 0.02), shift2=(-0.03, 0.04)))
    assert np.allclose(out.vec, [0.1, 0.02, -0.03, 0.04])


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_invariante_a_la_distancia(scale):
    obs = face(shift1=(0.07, 0.02), shift2=(0.05, -0.01))
    assert np.allclose(est(transformed(obs, scale=scale)).vec, est(obs).vec)


def test_invariante_a_la_posicion_en_la_imagen():
    obs = face(shift1=(0.07, 0.02), shift2=(0.05, -0.01))
    assert np.allclose(est(transformed(obs, offset=(-300, 150))).vec, est(obs).vec)


@pytest.mark.parametrize("angle", [-20.0, 15.0])
def test_invariante_a_la_inclinacion_lateral(angle):
    obs = face(shift1=(0.07, 0.02), shift2=(0.05, -0.01))
    assert np.allclose(est(transformed(obs, angle_deg=angle)).vec, est(obs).vec)


def test_copia_timestamp_e_identificador():
    out = est(face(t=12.34))
    assert out.t == 12.34
    assert out.estimator_id == "iris_eye_frame/v1"


def test_geometria_degenerada_es_invalida():
    obs = face(width=2.0)  # ojos de 2 px: cara muy de perfil o detector roto
    out = est(obs)
    assert isinstance(out, Invalid)
    assert out.t == obs.t
    assert "degenerada" in out.reason


def test_no_modifica_la_observacion():
    obs = face(shift1=(0.1, 0.0))
    before = obs.landmarks.copy()
    est(obs)
    assert np.array_equal(obs.landmarks, before)


def test_landmarks_con_forma_incorrecta_falla():
    with pytest.raises(ValueError):
        est(FaceObs(t=0.0, landmarks=np.zeros((68, 2))))


def test_noise_ref_coincide_con_la_dimension():
    out = est(face(shift1=(0.05, 0.01), shift2=(0.04, 0.02)))
    assert len(est.noise_ref) == len(out.vec)
    assert all(n > 0 for n in est.noise_ref)
