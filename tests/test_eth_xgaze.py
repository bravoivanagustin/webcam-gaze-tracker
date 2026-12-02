"""Tests del estimador por apariencia ETH-XGaze. Sin modelo ni camara:
la red se reemplaza por una falsa y la geometria se prueba con caras sinteticas."""

import cv2
import numpy as np
import pytest

from gaze_tracker.core.types import FaceObs, GazeFeat, Invalid
from gaze_tracker.estimation.eth_xgaze import (
    FACE_CENTER,
    NO_IMAGE,
    PATCH_SIZE,
    EthXGazeEstimator,
    angles_to_vector,
    camera_matrix,
    head_pose,
    intersect_camera_plane,
    normalizing_rotation,
    preprocess,
)
from gaze_tracker.estimation.face_model_3d import LANDMARKS_3D

W, H = 1280, 720


def rotation(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    rvec = np.radians([pitch_deg, yaw_deg, roll_deg])
    return cv2.Rodrigues(rvec)[0]


def project(rot, tvec, K):
    pts = (LANDMARKS_3D @ rot.T + tvec) @ K.T
    return pts[:, :2] / pts[:, 2:]


def synthetic_face(rot=None, tvec=(0.0, 0.0, 0.5), t=1.0, image=True):
    """FaceObs con los 478 landmarks: la malla proyectada (+ 10 de iris en cualquier lugar)."""
    rot = np.eye(3) if rot is None else rot
    K = camera_matrix(W, H)
    mesh = project(rot, np.asarray(tvec, dtype=float), K)
    pts = np.vstack([mesh, np.repeat(mesh[[33]], 10, axis=0)])
    img = np.full((H, W, 3), 128, np.uint8) if image else None
    return FaceObs(t=t, landmarks=pts, image=img)


class FakeModel:
    """Red falsa: devuelve angulos fijos y anota lo que recibio."""

    def __init__(self, pitch=0.0, yaw=0.0):
        self.out = np.array([pitch, yaw], dtype=np.float32)
        self.inputs = []

    def __call__(self, x):
        self.inputs.append(x)
        return self.out


# --------------------------------------------------------------------------
# Geometria
# --------------------------------------------------------------------------


@pytest.mark.parametrize("angles", [(0, 0, 0), (15, -8, 4), (-20, 10, -6)])
def test_head_pose_recupera_una_pose_conocida(angles):
    rot = rotation(*angles)
    tvec = np.array([0.03, -0.02, 0.55])
    K = camera_matrix(W, H)

    got_rot, center = head_pose(project(rot, tvec, K), K)

    np.testing.assert_allclose(got_rot, rot, atol=1e-4)
    expected_center = (LANDMARKS_3D @ rot.T + tvec)[list(FACE_CENTER)].mean(axis=0)
    np.testing.assert_allclose(center, expected_center, atol=1e-4)


def test_rotacion_de_normalizacion_es_ortonormal_y_mira_al_centro():
    center = np.array([0.05, -0.03, 0.5])
    R = normalizing_rotation(center, rotation(10, 5, 8))

    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(R[2], center / np.linalg.norm(center))
    np.testing.assert_allclose(R @ center, [0, 0, np.linalg.norm(center)], atol=1e-12)


def test_angulos_cero_miran_hacia_la_camara():
    np.testing.assert_allclose(angles_to_vector(0.0, 0.0), [0, 0, -1], atol=1e-12)
    v = angles_to_vector(0.3, -0.4)
    assert np.linalg.norm(v) == pytest.approx(1.0)


def test_corte_con_el_plano_de_la_camara():
    origin = np.array([0.0, 0.0, 0.5])
    assert intersect_camera_plane(origin, np.array([0.0, 0.0, -1.0])) == pytest.approx((0.0, 0.0))
    d = np.array([0.1, -0.2, -1.0])
    assert intersect_camera_plane(origin, d / np.linalg.norm(d)) == pytest.approx((0.05, -0.1))
    # Mirando hacia atras (o paralelo al plano) no hay corte.
    assert intersect_camera_plane(origin, np.array([0.0, 0.0, 1.0])) is None
    assert intersect_camera_plane(origin, np.array([1.0, 0.0, 0.0])) is None


def test_preprocess_da_la_entrada_de_la_red():
    patch = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), np.uint8)
    patch[..., 2] = 255  # rojo puro en BGR

    x = preprocess(patch)

    assert x.shape == (1, 3, PATCH_SIZE, PATCH_SIZE) and x.dtype == np.float32
    assert x.flags["C_CONTIGUOUS"]
    # Canal 0 = R (RGB) normalizado como ImageNet.
    assert x[0, 0, 0, 0] == pytest.approx((1 - 0.485) / 0.229, rel=1e-5)
    assert x[0, 1, 0, 0] == pytest.approx((0 - 0.456) / 0.224, rel=1e-5)


# --------------------------------------------------------------------------
# Estimador
# --------------------------------------------------------------------------


def test_sin_imagen_es_invalid():
    est = EthXGazeEstimator(FakeModel())
    out = est(synthetic_face(image=False, t=3.0))

    assert out == Invalid(3.0, NO_IMAGE)


def test_mirar_a_la_camara_corta_el_plano_en_el_origen():
    # La red dice "mirando de frente" en el sistema normalizado, cuyo z apunta a la cara:
    # el rayo vuelve desde la cara hacia la camara y corta el plano en (0, 0).
    model = FakeModel(0.0, 0.0)
    est = EthXGazeEstimator(model, estimator_id="eth/test")

    out = est(synthetic_face(rot=rotation(10, -5, 3), tvec=(0.04, 0.02, 0.5), t=7.0))

    assert isinstance(out, GazeFeat)
    assert out.t == 7.0 and out.estimator_id == "eth/test"
    np.testing.assert_allclose(out.vec, 0.0, atol=1e-9)
    [x] = model.inputs
    assert x.shape == (1, 3, PATCH_SIZE, PATCH_SIZE) and x.dtype == np.float32


def test_feature_repite_el_punto_en_los_dos_ojos_y_sigue_a_la_red():
    left = EthXGazeEstimator(FakeModel(0.0, 0.2))(synthetic_face())
    right = EthXGazeEstimator(FakeModel(0.0, -0.2))(synthetic_face())
    down = EthXGazeEstimator(FakeModel(-0.2, 0.0))(synthetic_face())

    for out in (left, right, down):
        np.testing.assert_array_equal(out.vec[:2], out.vec[2:])
    # yaw > 0 en la convencion de ETH-XGaze: x negativo en camara (a la izquierda de la imagen).
    assert left.vec[0] < 0 < right.vec[0]
    assert left.vec[0] == pytest.approx(-right.vec[0])
    # pitch < 0: y positivo (hacia abajo en coordenadas de camara).
    assert down.vec[1] > 0


def test_cara_muy_chica_es_invalid():
    out = EthXGazeEstimator(FakeModel())(synthetic_face(tvec=(0.0, 0.0, 20.0)))

    assert isinstance(out, Invalid) and "degenerada" in out.reason


def test_es_funcion_pura_y_no_modifica_la_imagen():
    obs = synthetic_face()
    before = obs.image.copy()
    est = EthXGazeEstimator(FakeModel(0.1, -0.1))

    a, b = est(obs), est(obs)

    np.testing.assert_array_equal(a.vec, b.vec)
    np.testing.assert_array_equal(obs.image, before)


def test_pide_correr_encadenado():
    assert EthXGazeEstimator(FakeModel()).pipelined is True


def test_landmarks_con_forma_incorrecta_fallan():
    obs = FaceObs(t=0.0, landmarks=np.zeros((10, 2)), image=np.zeros((H, W, 3), np.uint8))
    with pytest.raises(ValueError):
        EthXGazeEstimator(FakeModel())(obs)
