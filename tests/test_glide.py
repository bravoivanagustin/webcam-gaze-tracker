"""Tests del movimiento del cursor real (control/glide.py)."""

import pytest

from gaze_tracker.control.glide import CursorGlide, GlideConfig

DT = 1 / 30
SCREEN = (1920, 1080)


def glide(**kw):
    return CursorGlide(GlideConfig(**kw), SCREEN)


def test_el_primer_punto_va_directo_y_en_pixeles_enteros():
    assert glide().step((100.4, 200.6), 0.0) == (100, 201)


def test_un_movimiento_chico_se_sigue_directo():
    g = glide(jump_px=50.0)
    g.step((500.0, 500.0), 0.0)

    assert g.step((530.0, 520.0), DT) == (530, 520)


def test_un_salto_se_desliza_y_termina_en_el_objetivo():
    g = glide(jump_px=50.0, duration_s=0.08)
    g.step((500.0, 500.0), 0.0)
    out = [g.step((900.0, 500.0), k * DT) for k in range(1, 6)]

    xs = [p[0] for p in out]
    assert 500 < xs[0] < xs[1] < 900  # avanza de a pasos, ya desde el primer frame
    assert out[2:] == [(900, 500)] * 3  # ~80 ms: llega al tercer frame y se queda


def test_si_el_objetivo_se_acomoda_durante_el_salto_termina_en_el_nuevo():
    g = glide(jump_px=50.0, duration_s=0.08)
    g.step((500.0, 500.0), 0.0)
    g.step((900.0, 500.0), DT)

    out = [g.step((910.0, 505.0), k * DT) for k in range(2, 5)]
    assert out[-1] == (910, 505)


def test_sin_punto_el_cursor_queda_quieto():
    g = glide()
    assert g.step(None, 0.0) is None
    g.step((300.0, 300.0), DT)

    assert g.step(None, 2 * DT) == (300, 300)


def test_sin_punto_un_deslizamiento_en_curso_termina():
    g = glide(jump_px=50.0, duration_s=0.08)
    g.step((500.0, 500.0), 0.0)
    g.step((900.0, 500.0), DT)

    assert g.step(None, 0.5) == (900, 500)


def test_nunca_llega_a_los_bordes():
    g = glide(edge_margin_px=5)

    assert g.step((-300.0, 5000.0), 0.0) == (5, 1080 - 1 - 5)
    assert g.step((1919.0, 0.0), 1.0) == (1920 - 1 - 5, 5)


def test_t_debe_crecer():
    g = glide()
    g.step((1.0, 1.0), 1.0)
    with pytest.raises(ValueError):
        g.step((1.0, 1.0), 1.0)


@pytest.mark.parametrize("kw", [{"jump_px": 0}, {"duration_s": 0}, {"edge_margin_px": -1}])
def test_config_invalida(kw):
    with pytest.raises(ValueError):
        GlideConfig(**kw)
