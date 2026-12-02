"""Tests de la sesion de calibracion.

Cada test arma un escenario (un usuario falso que devuelve features en el
tiempo), corre la sesion hasta que termina y verifica el resultado.
"""

import numpy as np
import pytest

from gaze_tracker.calibration.session import CalibrationSession, SessionConfig

FPS = 30
NOISE_REF_2D = (0.003, 0.0015)  # features de prueba 2D: mismas escalas x, y que el estimador v1
CFG = SessionConfig()  # valores por defecto: settle 0.4 s, collect 1.0 s


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def run(session, feature_fn, max_s=60.0):
    """Avanza la sesion frame a frame hasta que termine.

    feature_fn(t) devuelve el feature en el instante t, o None si el frame es invalido.
    max_s evita que un bug deje el test colgado en un loop infinito.
    """
    t = 0.0
    while not session.done and t < max_s:
        session.step(feature_fn(t), t)
        t += 1 / FPS
    assert session.done, "la sesion no termino dentro del tiempo maximo"
    return session.result()


def steady(t):
    """Usuario ideal: mira perfectamente quieto."""
    return np.array([0.01, -0.02])


# --------------------------------------------------------------------------
# Funcionamiento normal
# --------------------------------------------------------------------------


def test_mirada_estable_se_acepta():
    data = run(CalibrationSession([(100, 100)], NOISE_REF_2D), steady)

    rec = data.points[0]
    assert rec.status == "accepted"
    assert len(rec.attempts) == 1


def test_recorre_todos_los_puntos_y_termina():
    targets = [(100, 100), (500, 500), (900, 900)]
    data = run(CalibrationSession(targets, NOISE_REF_2D), steady)

    assert [p.status for p in data.points] == ["accepted"] * 3
    assert [p.target for p in data.points] == [(100.0, 100.0), (500.0, 500.0), (900.0, 900.0)]


def test_result_antes_de_terminar_falla():
    s = CalibrationSession([(100, 100)], NOISE_REF_2D)
    s.step(steady(0.0), 0.0)

    with pytest.raises(RuntimeError):
        s.result()


def test_lista_vacia_termina_inmediatamente():
    s = CalibrationSession([], NOISE_REF_2D)

    assert s.done
    assert s.result().points == []


# --------------------------------------------------------------------------
# Tiempos
# --------------------------------------------------------------------------


def test_muestras_de_asentamiento_se_descartan():
    # Durante el asentamiento el usuario todavia esta haciendo la sacada:
    # valores muy distintos. Si se guardaran, el punto se rechazaria.
    def feature_fn(t):
        return np.array([0.5, 0.5]) if t < CFG.settle_s else np.array([0.01, -0.02])

    data = run(CalibrationSession([(100, 100)], NOISE_REF_2D), feature_fn)

    att = data.points[0].accepted_attempt
    assert att is not None
    assert all(t >= att.t_start + CFG.settle_s for t, _ in att.samples)


# --------------------------------------------------------------------------
# Rechazos
# --------------------------------------------------------------------------


def test_pocas_muestras_validas_se_rechaza():
    # Un frame si, un frame no: 50% de validos, por debajo del 60% exigido.
    def feature_fn(t):
        return None if round(t * FPS) % 2 else np.array([0.01, -0.02])

    cfg = SessionConfig(max_attempts=1)
    data = run(CalibrationSession([(100, 100)], NOISE_REF_2D, cfg), feature_fn)

    att = data.points[0].attempts[0]
    assert not att.accepted
    assert att.reason.startswith("pocas muestras")


def test_ruido_alto_se_rechaza():
    rng = np.random.default_rng(0)

    def feature_fn(t):
        return np.array([0.01, -0.02]) + rng.normal(0, 0.02, size=2)  # ~7x el ruido real

    cfg = SessionConfig(max_attempts=1)
    data = run(CalibrationSession([(100, 100)], NOISE_REF_2D, cfg), feature_fn)

    att = data.points[0].attempts[0]
    assert not att.accepted
    assert att.reason.startswith("ruido alto")


def test_meseta_se_rechaza():
    # Mira a otro lado 0.3 s en medio de la recoleccion (que va de 0.4 a 1.4 s).
    def feature_fn(t):
        base = np.array([0.01, -0.02])
        return base + np.array([0.06, 0.0]) if 0.7 < t < 1.0 else base

    cfg = SessionConfig(max_attempts=1)
    data = run(CalibrationSession([(100, 100)], NOISE_REF_2D, cfg), feature_fn)

    att = data.points[0].attempts[0]
    assert not att.accepted
    assert att.reason.startswith("mirada inestable")


def test_meseta_solo_en_y_se_rechaza():
    # 0.008 en y son ~5x el ruido vertical: supera max_dev_noise (4x) en y.
    # Con umbrales absolutos iguales en x e y (0.012) pasaba sin detectarse.
    def feature_fn(t):
        base = np.array([0.01, -0.02])
        return base + np.array([0.0, 0.008]) if 0.7 < t < 1.0 else base

    cfg = SessionConfig(max_attempts=1)
    data = run(CalibrationSession([(100, 100)], NOISE_REF_2D, cfg), feature_fn)

    assert not data.points[0].attempts[0].accepted


# --------------------------------------------------------------------------
# Reintentos
# --------------------------------------------------------------------------


def test_rechazado_vuelve_al_final_de_la_cola():
    # El primer intento del punto 0 (de 0 a 1.4 s) tiene una meseta; el resto es estable.
    def feature_fn(t):
        base = np.array([0.01, -0.02])
        return base + np.array([0.06, 0.0]) if 0.7 < t < 1.0 else base

    data = run(CalibrationSession([(100, 100), (900, 900)], NOISE_REF_2D), feature_fn)
    p0, p1 = data.points

    assert [a.accepted for a in p0.attempts] == [False, True]
    assert p1.status == "accepted"
    # Orden temporal: p0 (rechazado) -> p1 -> p0 (reintento)
    assert p0.attempts[0].t_start < p1.attempts[0].t_start < p0.attempts[1].t_start


def test_punto_que_siempre_falla_queda_fallido():
    # Todos los frames invalidos: ningun intento puede aceptarse.
    data = run(CalibrationSession([(100, 100)], NOISE_REF_2D), lambda t: None)

    rec = data.points[0]
    assert rec.status == "failed"
    assert len(rec.attempts) == CFG.max_attempts


# --------------------------------------------------------------------------
# noise_ref: umbrales relativos al ruido del estimador
# --------------------------------------------------------------------------


def test_noise_ref_es_obligatorio():
    with pytest.raises(TypeError):
        CalibrationSession([(100, 100)])


@pytest.mark.parametrize(
    "noise_ref, motivo",
    [
        (
            None,
            "no tiene noise_ref medido: medilo antes de calibrar",
        ),  # variante de estimador sin medir
        ((), "vector no vacio"),
        (0.003, "vector no vacio"),  # escalar: forma ()
        (((0.003, 0.0015), (0.003, 0.0015)), "vector no vacio"),  # 2D
        ((0.003, 0.0), "finitos > 0"),
        ((0.003, -0.0015), "finitos > 0"),
        ((0.003, float("nan")), "finitos > 0"),
        ((0.003, float("inf")), "finitos > 0"),
    ],
)
def test_noise_ref_invalido_falla(noise_ref, motivo):
    with pytest.raises(ValueError, match=motivo):
        CalibrationSession([(100, 100)], noise_ref)


def test_dimension_distinta_al_noise_ref_falla():
    s = CalibrationSession([(100, 100)], NOISE_REF_2D)
    with pytest.raises(ValueError, match="dimension 3.*noise_ref 2"):
        s.step(np.array([0.01, -0.02, 0.0]), 0.0)


def _escenarios():
    """Funciones (seed) -> feature_fn, sin escala: estable, ruido alto y meseta."""
    base = np.array([0.01, -0.02])

    def estable(seed):
        rng = np.random.default_rng(seed)
        return lambda t: base + rng.normal(0, NOISE_REF_2D)

    def ruido_alto(seed):
        rng = np.random.default_rng(seed)
        return lambda t: base + rng.normal(0, 0.02, size=2)

    def meseta(seed):
        return lambda t: base + np.array([0.06, 0.0]) if 0.7 < t < 1.0 else base

    return {"estable": estable, "ruido alto": ruido_alto, "meseta": meseta}


@pytest.mark.parametrize("nombre", ["estable", "ruido alto", "meseta"])
def test_decisiones_invariantes_a_la_escala(nombre):
    # El mismo comportamiento con un estimador cuyo feature es 3 veces mas grande
    # (y su noise_ref tambien): las decisiones no pueden cambiar.
    make = _escenarios()[nombre]
    cfg = SessionConfig(max_attempts=1)

    def decisiones(scale):
        fn = make(seed=0)
        data = run(
            CalibrationSession([(100, 100)], tuple(scale * n for n in NOISE_REF_2D), cfg),
            lambda t: scale * fn(t),
        )
        return [(a.accepted, a.reason.split(" (")[0]) for p in data.points for a in p.attempts]

    original, escalado = decisiones(1.0), decisiones(3.0)
    assert original == escalado
    assert original[0][0] == (nombre == "estable"), original
