"""Tests del filtro One Euro (filtering/one_euro.py)."""

import numpy as np
import pytest

from gaze_tracker.filtering.one_euro import FilterConfig, OneEuroFilter

DT = 1 / 30


def feed(f, points, t0=0.0):
    return [f.step(p, t0 + k * DT) for k, p in enumerate(points)]


def test_el_primer_punto_sale_tal_cual():
    assert OneEuroFilter().step((100.0, 200.0), 1.0) == (100.0, 200.0)


def test_una_senal_constante_queda_constante():
    out = feed(OneEuroFilter(), [(300.0, 400.0)] * 30)

    assert out[-1] == pytest.approx((300.0, 400.0))


def test_reduce_el_temblor_en_una_fijacion():
    rng = np.random.default_rng(0)
    raw = [tuple(p) for p in np.array([800.0, 500.0]) + rng.normal(0, 40, (300, 2))]

    out = np.array(feed(OneEuroFilter(), raw))

    assert out[30:].std(axis=0).max() < 0.5 * np.array(raw)[30:].std(axis=0).min()


def frames_to_reach(cfg, jump=500.0, frac=0.9):
    """Frames hasta cubrir `frac` de un salto (una sacada)."""
    f = OneEuroFilter(cfg)
    feed(f, [(0.0, 0.0)] * 30)
    for k in range(1, 300):
        x, _ = f.step((jump, 0.0), (29 + k) * DT)
        if x >= frac * jump:
            return k
    return 300


def test_beta_hace_que_siga_mas_rapido_los_saltos():
    lento = frames_to_reach(FilterConfig(beta=0.0))
    rapido = frames_to_reach(FilterConfig(beta=0.05))

    assert rapido < lento


def test_ausencia_corta_mantiene_el_ultimo_punto():
    f = OneEuroFilter(FilterConfig(reset_after_s=0.5))
    last = feed(f, [(100.0, 100.0)] * 10)[-1]

    assert f.step(None, 10 * DT) == last
    assert f.step(None, 10 * DT + 0.3) == last


def test_ausencia_larga_reinicia():
    f = OneEuroFilter(FilterConfig(reset_after_s=0.5))
    feed(f, [(100.0, 100.0)] * 10)
    t_last = 9 * DT

    assert f.step(None, t_last + 0.6) is None
    # El proximo punto arranca de cero: sale tal cual, sin arrastrar el anterior.
    assert f.step((900.0, 50.0), t_last + 0.7) == (900.0, 50.0)


def test_punto_despues_de_una_pausa_larga_tambien_reinicia():
    f = OneEuroFilter(FilterConfig(reset_after_s=0.5))
    feed(f, [(100.0, 100.0)] * 10)

    assert f.step((900.0, 50.0), 5.0) == (900.0, 50.0)


def test_sin_puntos_todavia_devuelve_none():
    assert OneEuroFilter().step(None, 0.0) is None


def test_t_no_creciente_falla():
    f = OneEuroFilter()
    f.step((0.0, 0.0), 1.0)
    with pytest.raises(ValueError):
        f.step((1.0, 1.0), 1.0)
    with pytest.raises(ValueError):
        f.step(None, 0.5)


@pytest.mark.parametrize(
    "kw", [{"min_cutoff_hz": 0}, {"d_cutoff_hz": -1}, {"beta": -0.1}, {"reset_after_s": 0}]
)
def test_config_invalida_falla(kw):
    with pytest.raises(ValueError):
        FilterConfig(**kw)
