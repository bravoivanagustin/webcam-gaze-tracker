"""Tests del filtro de fijaciones (filtering/fixation.py) y de su eleccion en la app."""

import numpy as np
import pytest

from gaze_tracker.app.config import parse_args
from gaze_tracker.app.main import filter_factory
from gaze_tracker.filtering.fixation import FixationConfig, FixationFilter
from gaze_tracker.filtering.one_euro import OneEuroFilter

DT = 1 / 30


def feed(f, points, t0=0.0):
    return [f.step(p, t0 + k * DT) for k, p in enumerate(points)]


def test_el_primer_punto_sale_tal_cual():
    assert FixationFilter().step((100.0, 200.0), 1.0) == (100.0, 200.0)


def test_en_una_fijacion_la_salida_es_el_promedio_de_la_ventana():
    f = FixationFilter(FixationConfig(window_s=1.0))
    out = feed(f, [(100.0, 100.0), (110.0, 120.0), (90.0, 80.0)])

    assert out[-1] == pytest.approx((100.0, 100.0))


def test_reduce_el_temblor_en_una_fijacion():
    rng = np.random.default_rng(0)
    raw = [tuple(p) for p in np.array([800.0, 500.0]) + rng.normal(0, 40, (300, 2))]

    out = np.array(feed(FixationFilter(), raw))

    assert out[30:].std(axis=0).max() < 0.3 * np.array(raw)[30:].std(axis=0).min()


def test_un_punto_aislado_lejos_no_mueve_la_salida():
    f = FixationFilter(FixationConfig(radius_px=200.0, confirm=3))
    out = feed(f, [(100.0, 100.0)] * 10 + [(900.0, 100.0)] + [(100.0, 100.0)] * 5)

    assert all(o == pytest.approx((100.0, 100.0)) for o in out)


def test_un_salto_se_sigue_despues_de_confirm_puntos():
    f = FixationFilter(FixationConfig(radius_px=200.0, confirm=3))
    out = feed(f, [(100.0, 100.0)] * 10 + [(900.0, 500.0)] * 4)

    assert out[10] == out[11] == pytest.approx((100.0, 100.0))  # todavia sin confirmar
    assert out[12] == pytest.approx((900.0, 500.0))  # tercero: salto, sin mezclar lo anterior
    assert out[13] == pytest.approx((900.0, 500.0))


def test_un_salto_chico_se_mezcla_de_a_poco_en_la_ventana():
    f = FixationFilter(FixationConfig(radius_px=200.0, window_s=1.0))
    out = feed(f, [(100.0, 100.0)] * 30 + [(200.0, 100.0)] * 40)

    assert 100.0 < out[35][0] < 200.0  # a mitad de camino
    assert out[-1] == pytest.approx((200.0, 100.0))  # tras la ventana, solo quedan los nuevos


def test_ausencia_corta_mantiene_y_larga_olvida():
    f = FixationFilter(FixationConfig(reset_after_s=0.5))
    f.step((300.0, 300.0), 0.0)

    assert f.step(None, 0.3) == (300.0, 300.0)
    assert f.step(None, 0.6) is None
    assert f.step((700.0, 100.0), 0.7) == (700.0, 100.0)  # arranca de cero, sin mezclar


def test_sin_ningun_punto_devuelve_none():
    assert FixationFilter().step(None, 0.0) is None


def test_t_debe_crecer():
    f = FixationFilter()
    f.step((1.0, 1.0), 1.0)
    with pytest.raises(ValueError):
        f.step((1.0, 1.0), 1.0)


@pytest.mark.parametrize(
    "kw", [{"radius_px": 0}, {"window_s": 0}, {"reset_after_s": 0}, {"confirm": 0}]
)
def test_config_invalida(kw):
    with pytest.raises(ValueError):
        FixationConfig(**kw)


def test_la_app_usa_one_euro_por_defecto():
    assert isinstance(filter_factory(parse_args([]))(), OneEuroFilter)


def test_la_app_elige_el_filtro_de_fijacion_con_sus_parametros():
    cfg = parse_args(
        ["--filter", "fijacion", "--fixation-radius", "150", "--fixation-window", "0.6"]
    )
    f = filter_factory(cfg)()

    assert isinstance(f, FixationFilter)
    assert (f.cfg.radius_px, f.cfg.window_s) == (150.0, 0.6)


def test_sin_filtro_no_hay_fabrica():
    assert filter_factory(parse_args(["--no-filter", "--filter", "fijacion"])) is None


def test_parametro_de_fijacion_invalido_es_error_de_uso():
    with pytest.raises(SystemExit):
        parse_args(["--filter", "fijacion", "--fixation-window", "0"])
