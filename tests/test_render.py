"""Tests del render del presentador: sin pantalla, sobre la imagen devuelta."""

import numpy as np
import pytest

from gaze_tracker.calibration.session import DisplayCommand, Phase
from gaze_tracker.ui.render import RenderConfig, render
from gaze_tracker.ui.views import CalibrationView, GazeView, MessageView, ZoomView

W, H = 1280, 720
SCREEN = (W, H)
CFG = RenderConfig()
BG = CFG.background


def calib(target=(400.0, 300.0), phase=Phase.SETTLING, progress=0.0, message=None):
    return CalibrationView(DisplayCommand(target, phase, progress), message)


def drawn(img):
    """Mascara de pixeles distintos del fondo."""
    return np.any(img != BG, axis=2)


@pytest.mark.parametrize(
    "view",
    [
        calib(),
        calib(phase=Phase.COLLECTING, message="Mira el punto"),
        GazeView((100.0, 100.0), message="hola"),
        MessageView("Calibracion lista"),
    ],
)
def test_imagen_del_tamano_de_pantalla(view):
    img = render(view, SCREEN)
    assert img.shape == (H, W, 3)
    assert img.dtype == np.uint8


def test_settling_achica_el_circulo():
    counts = [drawn(render(calib(progress=p), SCREEN)).sum() for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(a > b for a, b in zip(counts, counts[1:])), counts


@pytest.mark.parametrize("target", [(400.0, 300.0), (1000.4, 77.6)])
@pytest.mark.parametrize(
    "phase, progress", [(Phase.SETTLING, 0.0), (Phase.SETTLING, 0.6), (Phase.COLLECTING, 0.5)]
)
def test_circulo_centrado_en_el_target(target, phase, progress):
    img = render(calib(target, phase, progress), SCREEN)
    ys, xs = np.nonzero(img[..., 0] < BG - 20)  # pixeles oscuros
    assert np.hypot(xs.mean() - target[0], ys.mean() - target[1]) <= 1.0


def test_collecting_tamano_fijo():
    a = drawn(render(calib(phase=Phase.COLLECTING, progress=0.2), SCREEN)).sum()
    b = drawn(render(calib(phase=Phase.COLLECTING, progress=0.8), SCREEN)).sum()
    assert a == b > 0


@pytest.mark.parametrize(
    "view",
    [
        calib(phase=Phase.DONE, progress=1.0),
        calib(target=None),
    ],
)
def test_done_solo_fondo(view):
    assert np.all(render(view, SCREEN) == BG)


@pytest.mark.parametrize(
    "point, corner",
    [
        ((-500.0, 99999.0), (0, H)),  # abajo a la izquierda
        ((99999.0, -500.0), (W, 0)),  # arriba a la derecha
    ],
)
def test_gaze_fuera_de_pantalla_se_recorta(point, corner):
    mask = drawn(render(GazeView(point), SCREEN))
    ys, xs = np.nonzero(mask)
    assert len(xs) > 0
    # El circulo entero esta adentro y pegado a la esquina correspondiente.
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    reach = 2 * (CFG.gaze_r + 5)
    assert abs(cx - corner[0]) <= reach and abs(cy - corner[1]) <= reach
    # El circulo no esta cortado: su ancho y su alto son el diametro completo.
    assert xs.max() - xs.min() >= 2 * CFG.gaze_r
    assert ys.max() - ys.min() >= 2 * CFG.gaze_r


def test_gaze_none_solo_fondo():
    assert np.all(render(GazeView(None), SCREEN) == BG)


@pytest.mark.parametrize(
    "view",
    [
        calib(target=None, message="Mira el punto"),
        GazeView(None, message="Sin mirada valida"),
    ],
)
def test_mensaje_dibuja_abajo(view):
    mask = drawn(render(view, SCREEN))
    band = int(H * 0.85)
    assert mask[band:].any()
    assert not mask[:band].any()


def test_render_es_puro():
    view = calib(progress=0.3, message="¿Listo? Mirá el punto")
    before = repr(view)
    a, b = render(view, SCREEN), render(view, SCREEN)
    assert np.array_equal(a, b)
    assert repr(view) == before


def test_tildes_no_rompen_el_texto():
    # Las fuentes de OpenCV son ASCII: se dibuja igual que el texto sin tildes.
    con = render(MessageView("Calibración lista"), SCREEN)
    sin = render(MessageView("Calibracion lista"), SCREEN)
    assert np.array_equal(con, sin)


# --------------------------------------------------------------------------
# Clic con zoom
# --------------------------------------------------------------------------


def zone():
    """Zona de 1/3 de la pantalla: mitad izquierda azul, mitad derecha verde."""
    img = np.zeros((H // 3, W // 3, 3), dtype=np.uint8)
    img[:, : W // 6] = (255, 0, 0)
    img[:, W // 6 :] = (0, 255, 0)
    return img


def test_la_zona_se_amplia_a_toda_la_pantalla():
    img = render(ZoomView(zone(), None), SCREEN)
    assert img.shape == (H, W, 3)
    assert tuple(img[H // 2, W // 4]) == (255, 0, 0)
    assert tuple(img[H // 2, 3 * W // 4]) == (0, 255, 0)


def test_la_mirada_y_el_mensaje_se_dibujan_sobre_la_zona():
    plain = render(ZoomView(zone(), None), SCREEN)
    with_gaze = render(ZoomView(zone(), (300.0, 200.0), "Ctrl: clic"), SCREEN)
    changed = (plain != with_gaze).any(axis=2)
    assert changed[200 - 20, 300]  # borde del circulo de mirada
    assert changed[int(H * 0.85) :].any()  # mensaje abajo
