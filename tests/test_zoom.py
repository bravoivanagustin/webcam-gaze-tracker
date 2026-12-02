"""Tests de la geometria del clic con zoom (control/zoom.py)."""

import pytest

from gaze_tracker.control.zoom import ZoomConfig, zoom_rect, zoom_to_screen

SCREEN = (1920, 1080)


def test_la_zona_es_un_tercio_de_la_pantalla_centrada_en_la_mirada():
    assert zoom_rect((960, 540), SCREEN, 3.0) == (640, 360, 640, 360)


def test_la_zona_tiene_la_proporcion_de_la_pantalla():
    _, _, w, h = zoom_rect((960, 540), SCREEN, 2.5)
    assert w / h == pytest.approx(1920 / 1080, rel=0.01)


@pytest.mark.parametrize(
    "center, expected",
    [((10, 10), (0, 0)), ((1910, 1070), (1280, 720)), ((-300, 2000), (0, 720))],
)
def test_cerca_del_borde_la_zona_se_corre_para_no_salirse(center, expected):
    x, y, w, h = zoom_rect(center, SCREEN, 3.0)
    assert (x, y) == expected
    assert x >= 0 and x + w <= SCREEN[0] and y >= 0 and y + h <= SCREEN[1]


def test_el_centro_de_la_vista_ampliada_es_el_centro_de_la_zona():
    rect = zoom_rect((500, 300), SCREEN, 3.0)
    assert zoom_to_screen((960, 540), rect, SCREEN) == pytest.approx((500, 300), abs=1)


def test_un_error_en_la_vista_ampliada_vale_un_tercio_en_la_pantalla():
    rect = zoom_rect((960, 540), SCREEN, 3.0)
    a = zoom_to_screen((960, 540), rect, SCREEN)
    b = zoom_to_screen((960 + 90, 540 - 60), rect, SCREEN)
    assert (b[0] - a[0], b[1] - a[1]) == pytest.approx((30, -20))


def test_las_esquinas_de_la_vista_son_las_de_la_zona():
    rect = zoom_rect((1700, 900), SCREEN, 3.0)
    x, y, w, h = rect
    assert zoom_to_screen((0, 0), rect, SCREEN) == (x, y)
    assert zoom_to_screen(SCREEN, rect, SCREEN) == pytest.approx((x + w, y + h))


def test_factor_invalido():
    with pytest.raises(ValueError):
        ZoomConfig(factor=1.0)
