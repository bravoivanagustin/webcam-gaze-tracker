"""Tests del registro de estimadores."""

import numpy as np
import pytest

from gaze_tracker.app.config import AppConfig, parse_args
from gaze_tracker.core.types import FaceObs, GazeFeat
from gaze_tracker.estimation.iris_eye_frame import EYE_1, EYE_2
from gaze_tracker.estimation.registry import DEFAULT_ESTIMATOR, available, build_estimator


def test_v1_disponible_y_con_noise_ref():
    assert "iris_eye_frame/v1" in available()
    est = build_estimator("iris_eye_frame/v1")
    assert est.estimator_id == "iris_eye_frame/v1"
    assert est.noise_ref is not None


def test_id_desconocido_lista_los_disponibles():
    with pytest.raises(KeyError) as e:
        build_estimator("iris_eye_frame/v9")
    msg = str(e.value)
    assert "iris_eye_frame/v9" in msg
    assert all(eid in msg for eid in available())


def _face():
    pts = np.zeros((478, 2))
    for (a, b, iris), cx in ((EYE_1, 500.0), (EYE_2, 700.0)):
        pts[a], pts[b], pts[iris] = (cx - 30, 400), (cx + 30, 400), (cx + 2, 401)
    pts[468:478] = pts[[468] * 5 + [473] * 5]  # iris de 5 puntos colapsado en el centro
    return FaceObs(t=0.0, landmarks=pts)


# Los que usan la CNN necesitan el modelo en models/ y la imagen del frame.
NEEDS_IMAGE = ("eth_xgaze/", "hybrid/")
GEOMETRIC = [e for e in available() if not e.startswith(NEEDS_IMAGE)]
WITH_CNN = [e for e in available() if e.startswith(NEEDS_IMAGE)]


@pytest.mark.parametrize("estimator_id", GEOMETRIC)
def test_todo_estimador_registrado_tiene_noise_ref_de_su_dimension(estimator_id):
    est = build_estimator(estimator_id)
    out = est(_face())
    assert est.noise_ref is not None
    assert len(est.noise_ref) == len(out.vec)
    assert all(np.isfinite(n) and n > 0 for n in est.noise_ref)
    assert out.estimator_id == estimator_id


def _face_with_image():
    """Cara frontal a 0.5 m: la malla 3D proyectada (+ iris) y una imagen gris de 1280x720."""
    from gaze_tracker.estimation.eth_xgaze import camera_matrix
    from gaze_tracker.estimation.face_model_3d import LANDMARKS_3D

    K = camera_matrix(1280, 720)
    p = (LANDMARKS_3D + [0.0, 0.0, 0.5]) @ K.T
    mesh = p[:, :2] / p[:, 2:]
    # Iris en el centro de cada ojo, para que el geometrico (parte x del hibrido) tambien funcione.
    iris = [(mesh[33] + mesh[133]) / 2] * 5 + [(mesh[362] + mesh[263]) / 2] * 5
    return FaceObs(
        t=0.0, landmarks=np.vstack([mesh, iris]), image=np.full((720, 1280, 3), 128, np.uint8)
    )


@pytest.mark.parametrize("estimator_id", WITH_CNN)
def test_estimador_con_cnn_tiene_noise_ref_de_su_dimension(estimator_id):
    try:
        est = build_estimator(estimator_id)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    out = est(_face_with_image())
    assert isinstance(out, GazeFeat), out
    assert len(est.noise_ref) == len(out.vec) == 4
    assert all(np.isfinite(n) and n > 0 for n in est.noise_ref)
    assert np.all(np.isfinite(out.vec))
    assert out.estimator_id == estimator_id
    assert est.pipelined is True


def test_todo_estimador_registrado_esta_cubierto():
    assert sorted(GEOMETRIC + WITH_CNN) == available()


def test_defecto_es_eth_xgaze_y_esta_registrado():
    # ETH-XGaze es el defecto (antes lo fue el interocular; la variante con parpado se revirtio)
    assert DEFAULT_ESTIMATOR == "eth_xgaze/int8?feat=plano"
    assert DEFAULT_ESTIMATOR in available()
    assert AppConfig().estimator == DEFAULT_ESTIMATOR
    assert parse_args([]).estimator == DEFAULT_ESTIMATOR


def test_el_interocular_sigue_disponible_con_su_noise_ref():
    # Fue el defecto hasta que lo reemplazo ETH-XGaze.
    eid = "iris_eye_frame/v2?iris=center&ref=corners&norm=interocular"
    assert eid in available()
    assert build_estimator(eid).noise_ref == (0.0013, 0.00073, 0.0019, 0.00058)
    assert parse_args(["--estimator", eid]).estimator == eid


def test_la_variante_con_parpado_sigue_disponible():
    # Fue defecto y se revirtio (el parpado se corre entre calibracion y uso): registrada para comparar.
    eid = "iris_eye_frame/v2?iris=center&ref=corners&norm=interocular&vertical=mix&w=0.5"
    assert eid in available()
    assert build_estimator(eid).noise_ref == (0.0016, 0.00083, 0.0019, 0.00085)
    assert parse_args(["--estimator", eid]).estimator == eid


def test_v1_sigue_disponible_por_flag():
    assert parse_args(["--estimator", "iris_eye_frame/v1"]).estimator == "iris_eye_frame/v1"
