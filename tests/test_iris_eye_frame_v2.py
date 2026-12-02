"""Tests de las variantes parametrizadas del estimador iris-en-el-ojo.

Las caras son sinteticas y ubican todos los landmarks que usan las variantes:
esquinas, contorno de cada ojo y los 5 puntos de cada iris.
"""

import numpy as np
import pytest

from gaze_tracker.core.types import FaceObs, GazeFeat, Invalid
from gaze_tracker.estimation.iris_eye_frame import IrisEyeFrameEstimator
from gaze_tracker.estimation.iris_eye_frame_v2 import (
    CONTOUR_1,
    CONTOUR_2,
    EYES,
    IrisEyeFrameV2,
    all_variants,
)

V1 = IrisEyeFrameEstimator()


def face(
    shift1=(0.0, 0.0),
    shift2=(0.0, 0.0),
    width=60.0,
    iris_skew=0.0,
    lid=0.0,
    t=1.0,
    upper_lid=(-10.0, -10.0),
):
    """Cara frontal, ojos horizontales centrados en x=500 y x=700 (y=400).

    shift: iris desplazado shift*width del centro del ojo.
    iris_skew: corre un punto del borde del iris (mean5 deja de coincidir con center).
    lid: baja los puntos superiores del contorno (contour deja de coincidir con corners).
    upper_lid: altura del parpado superior (159 / 386) respecto del centro de cada ojo, en px
        (negativo = arriba). Se aplica despues del contorno, al que tambien pertenece.
    """
    pts = np.zeros((478, 2))
    for (a, b, iris, contour, lid_idx), cx, shift, up in zip(
        EYES, (500.0, 700.0), (shift1, shift2), upper_lid
    ):
        c = np.array([cx, 400.0])
        pts[a] = c - (width / 2, 0)
        pts[b] = c + (width / 2, 0)
        # Contorno: el resto de los puntos en una elipse simetrica alrededor del centro.
        others = [i for i in contour if i not in (a, b)]
        angles = np.linspace(0, 2 * np.pi, len(others), endpoint=False) + np.pi / len(others)
        for i, ang in zip(others, angles):
            p = c + (width / 2 * np.cos(ang), width / 6 * np.sin(ang))
            if p[1] < c[1]:  # parpado superior (y hacia abajo en la imagen)
                p = p + (0, lid)
            pts[i] = p
        # Iris: centro + 4 puntos simetricos en un circulo.
        ci = c + np.asarray(shift) * width
        pts[iris[0]] = ci
        r = width / 5
        for k, i in enumerate(iris[1:]):
            ang = k * np.pi / 2
            pts[i] = ci + (r * np.cos(ang), r * np.sin(ang))
        pts[iris[1]] += (iris_skew, iris_skew)
        pts[lid_idx] = c + (0.0, up + lid)
    return FaceObs(t=t, landmarks=pts)


def transformed(obs, scale=1.0, angle_deg=0.0, offset=(0.0, 0.0)):
    th = np.radians(angle_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return FaceObs(t=obs.t, landmarks=(obs.landmarks @ R.T) * scale + np.asarray(offset))


FACES = [
    face(),
    face(shift1=(0.07, 0.02), shift2=(0.05, -0.01)),
    face(shift1=(-0.1, 0.04), shift2=(-0.08, 0.03), width=45.0),
    transformed(
        face(shift1=(0.03, -0.02), shift2=(0.02, -0.01)),
        scale=1.7,
        angle_deg=12.0,
        offset=(80, -30),
    ),
]


def test_default_equivale_a_v1():
    v2 = IrisEyeFrameV2()
    for obs in FACES:
        np.testing.assert_array_equal(v2(obs).vec, V1(obs).vec)


@pytest.mark.parametrize("est", all_variants(), ids=lambda e: e.estimator_id.split("?")[1])
@pytest.mark.parametrize(
    "transform",
    [
        dict(scale=0.5),
        dict(scale=2.0),
        dict(offset=(-300.0, 150.0)),
        dict(angle_deg=-20.0),
        dict(angle_deg=15.0),
    ],
    ids=["escala_0.5", "escala_2", "traslacion", "rotacion_-20", "rotacion_15"],
)
def test_invariancias(est, transform):
    # Iris asimetrico y parpado corrido: que cada factor realmente cambie algo.
    obs = face(shift1=(0.07, 0.02), shift2=(0.05, -0.01), iris_skew=3.0, lid=2.0)
    np.testing.assert_allclose(est(transformed(obs, **transform)).vec, est(obs).vec, atol=1e-12)


def test_mean5_con_iris_simetrico_coincide_con_center():
    obs = face(shift1=(0.07, 0.02), shift2=(0.05, -0.01))
    for ref in ("corners", "contour"):
        for norm in ("eye_width", "interocular"):
            a = IrisEyeFrameV2(iris="center", ref=ref, norm=norm)(obs).vec
            b = IrisEyeFrameV2(iris="mean5", ref=ref, norm=norm)(obs).vec
            np.testing.assert_allclose(a, b, atol=1e-12)
    # Con el iris asimetrico, mean5 ya no coincide: el factor tiene efecto.
    skewed = face(shift1=(0.07, 0.02), iris_skew=3.0)
    assert not np.allclose(IrisEyeFrameV2(iris="mean5")(skewed).vec, IrisEyeFrameV2()(skewed).vec)


def test_contorno_asignado_al_ojo_correcto():
    assert {33, 133} <= set(CONTOUR_1)
    assert {362, 263} <= set(CONTOUR_2)
    assert not set(CONTOUR_1) & set(CONTOUR_2)
    assert EYES[0][3] is CONTOUR_1 and EYES[1][3] is CONTOUR_2


def test_interocular_normaliza_por_distancia_entre_ojos():
    # Centros de los ojos a 200 px; iris corrido (6, 3) px en ambos ojos.
    obs = face(shift1=(0.1, 0.05), shift2=(0.1, 0.05), width=60.0)
    out = IrisEyeFrameV2(norm="interocular")(obs).vec
    np.testing.assert_allclose(out, [6 / 200, 3 / 200, 6 / 200, 3 / 200], atol=1e-12)
    # Mismo caso con eye_width: 6/60 y 3/60.
    np.testing.assert_allclose(IrisEyeFrameV2()(obs).vec, [0.1, 0.05, 0.1, 0.05], atol=1e-12)


def test_ids_unicos_y_con_parametros():
    variants = all_variants()
    ids = [v.estimator_id for v in variants]
    assert len(variants) == 40 and len(set(ids)) == 40  # 8 de geometria x 5 de señal vertical
    for v in variants:
        assert v.estimator_id.startswith("iris_eye_frame/v2?")
        assert f"iris={v.iris}" in v.estimator_id
        assert f"ref={v.ref}" in v.estimator_id
        assert f"norm={v.norm}" in v.estimator_id
        if v.vertical == "iris":
            assert "vertical" not in v.estimator_id  # ids del v2 original, sin cambios
        else:
            assert f"vertical={v.vertical}" in v.estimator_id
        if v.vertical == "mix":
            assert f"w={v.lid_weight:g}" in v.estimator_id


@pytest.mark.parametrize("est", all_variants(), ids=lambda e: e.estimator_id.split("?")[1])
def test_geometria_degenerada_es_invalida(est):
    obs = face(width=2.0)
    out = est(obs)
    assert isinstance(out, Invalid)
    assert out.t == obs.t and "degenerada" in out.reason


def test_noise_ref_none_por_defecto():
    assert IrisEyeFrameV2().noise_ref is None
    assert all(v.noise_ref is None for v in all_variants())


def test_parametro_invalido_falla():
    with pytest.raises(ValueError, match="iris"):
        IrisEyeFrameV2(iris="otro")


def test_salida_y_timestamp():
    out = IrisEyeFrameV2(iris="mean5", ref="contour", norm="interocular")(face(t=7.5))
    assert isinstance(out, GazeFeat)
    assert out.t == 7.5 and out.vec.shape == (4,)


# --------------------------------------------------------------------------
# Señal vertical: parpado superior
# --------------------------------------------------------------------------


def test_ids_existentes_no_cambian():
    # El defecto registrado y las calibraciones guardadas dependen de estos ids.
    assert (
        IrisEyeFrameV2(norm="interocular").estimator_id
        == "iris_eye_frame/v2?iris=center&ref=corners&norm=interocular"
    )
    assert all_variants()[0] == IrisEyeFrameV2()


def test_vertical_lid_usa_el_parpado_superior():
    # Ojos de 60 px; iris corrido (3, 6) px; parpado superior 9 px arriba del centro.
    obs = face(shift1=(0.05, 0.1), shift2=(0.05, 0.1), upper_lid=(-9.0, -9.0))
    np.testing.assert_allclose(
        IrisEyeFrameV2(vertical="lid")(obs).vec, [0.05, -0.15, 0.05, -0.15], atol=1e-12
    )
    # El x no depende de la señal vertical.
    np.testing.assert_allclose(
        IrisEyeFrameV2(vertical="lid")(obs).vec[[0, 2]], IrisEyeFrameV2()(obs).vec[[0, 2]]
    )


@pytest.mark.parametrize("w", [0.5, 1.0, 2.0])
def test_vertical_mix_con_valores_conocidos(w):
    obs = face(shift1=(0.05, 0.1), shift2=(0.05, 0.1), upper_lid=(-9.0, -9.0))
    y = (0.1 + w * -0.15) / (1 + w)
    np.testing.assert_allclose(
        IrisEyeFrameV2(vertical="mix", lid_weight=w)(obs).vec, [0.05, y, 0.05, y], atol=1e-12
    )


def test_mix_tiende_a_iris_con_peso_chico():
    obs = face(shift1=(0.05, 0.1), shift2=(0.04, 0.07), upper_lid=(-9.0, -8.0))
    np.testing.assert_allclose(
        IrisEyeFrameV2(vertical="mix", lid_weight=1e-9)(obs).vec,
        IrisEyeFrameV2()(obs).vec,
        atol=1e-9,
    )


def test_parpado_respeta_la_normalizacion_interocular():
    obs = face(shift1=(0.05, 0.1), shift2=(0.05, 0.1), upper_lid=(-9.0, -9.0))
    np.testing.assert_allclose(
        IrisEyeFrameV2(norm="interocular", vertical="lid")(obs).vec,
        [3 / 200, -9 / 200, 3 / 200, -9 / 200],
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(vertical="otro"), "vertical"),
        (dict(vertical="mix", lid_weight=0.0), "lid_weight"),
        (dict(vertical="mix", lid_weight=-1.0), "lid_weight"),
    ],
)
def test_parametros_verticales_invalidos(kw, match):
    with pytest.raises(ValueError, match=match):
        IrisEyeFrameV2(**kw)
