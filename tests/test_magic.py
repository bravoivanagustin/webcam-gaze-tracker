"""Tests de mirada + mouse (control/magic.py): el cursor salta a la mirada al empezar a mover
el mouse, sin mouse ni pantalla reales."""

import pytest

from gaze_tracker.control.magic import MagicConfig, MagicPointer

SCREEN = (1920, 1080)
DT = 1 / 30
FAR = (1500.0, 800.0)  # mirada lejos del cursor
NEAR = (450.0, 350.0)  # mirada cerca del cursor (400, 300)


class FakeMouse:
    """El cursor real: lo mueve la mano (move) o el loop al ejecutar un salto (warp)."""

    def __init__(self, pos=(400, 300)):
        self.pos = pos

    def __call__(self):
        return self.pos


def make(mouse, **kw):
    return MagicPointer(MagicConfig(**kw), SCREEN, cursor_pos=mouse)


def run_still(pointer, t, point, seconds):
    """Mouse quieto unos segundos; devuelve el t final y los saltos pedidos."""
    warps = []
    for _ in range(round(seconds / DT)):
        t += DT
        warps.append(pointer.step(point, t))
    return t, warps


def test_con_el_mouse_quieto_no_salta_aunque_la_mirada_este_lejos():
    mouse = FakeMouse()
    t, warps = run_still(make(mouse), 0.0, FAR, 2.0)
    assert warps == [None] * len(warps)


def test_al_empezar_a_mover_con_la_mirada_lejos_salta_a_la_mirada():
    mouse = FakeMouse()
    p = make(mouse)
    t, _ = run_still(p, 0.0, FAR, 0.5)
    mouse.pos = (403, 301)  # la mano empieza a mover
    assert p.step(FAR, t + DT) == (1500, 800)


def test_con_la_mirada_cerca_no_salta():
    mouse = FakeMouse()
    p = make(mouse)
    t, _ = run_still(p, 0.0, NEAR, 0.5)
    mouse.pos = (403, 301)
    assert p.step(NEAR, t + DT) is None


def test_mientras_sigue_moviendo_no_vuelve_a_saltar():
    mouse = FakeMouse()
    p = make(mouse)
    t, _ = run_still(p, 0.0, FAR, 0.5)
    mouse.pos = (403, 301)
    t += DT
    target = p.step(FAR, t)
    mouse.pos = target  # el loop ejecuta el salto
    for i in range(1, 20):  # la mano sigue ajustando; la mirada se fue a otro lado
        mouse.pos = (target[0] + 2 * i, target[1])
        t += DT
        assert p.step((200.0, 200.0), t) is None


def test_despues_de_quedarse_quieto_puede_volver_a_saltar():
    mouse = FakeMouse()
    p = make(mouse)
    t, _ = run_still(p, 0.0, FAR, 0.5)
    mouse.pos = (403, 301)
    t += DT
    mouse.pos = p.step(FAR, t)
    t, _ = run_still(p, t, (200.0, 200.0), 0.5)
    mouse.pos = (mouse.pos[0] + 3, mouse.pos[1])
    assert p.step((200.0, 200.0), t + DT) == (200, 200)


def test_el_salto_propio_no_cuenta_como_movimiento_de_la_mano():
    mouse = FakeMouse()
    p = make(mouse)
    t, _ = run_still(p, 0.0, FAR, 0.5)
    mouse.pos = (403, 301)
    t += DT
    mouse.pos = p.step(FAR, t)  # el loop mueve el cursor al destino
    # La mano no se mueve mas: tras still_s, un movimiento nuevo vuelve a ser un comienzo.
    t, warps = run_still(p, t, (200.0, 200.0), 0.5)
    assert warps == [None] * len(warps)
    mouse.pos = (mouse.pos[0] - 3, mouse.pos[1])
    assert p.step((200.0, 200.0), t + DT) == (200, 200)


def test_un_movimiento_sin_pausa_previa_no_es_un_comienzo():
    mouse = FakeMouse()
    p = make(mouse, still_s=0.3)
    t, _ = run_still(p, 0.0, FAR, 0.1)  # quieto menos que still_s
    mouse.pos = (403, 301)
    assert p.step(FAR, t + DT) is None


def test_sin_mirada_no_salta():
    mouse = FakeMouse()
    p = make(mouse)
    t, _ = run_still(p, 0.0, None, 0.5)
    mouse.pos = (403, 301)
    assert p.step(None, t + DT) is None


def test_el_salto_queda_dentro_de_la_pantalla():
    mouse = FakeMouse()
    p = make(mouse)
    t, _ = run_still(p, 0.0, (2500.0, -80.0), 0.5)
    mouse.pos = (403, 301)
    assert p.step((2500.0, -80.0), t + DT) == (1919, 0)


def test_config_invalida():
    with pytest.raises(ValueError):
        MagicConfig(warp_radius_px=0)
    with pytest.raises(ValueError):
        MagicConfig(still_s=-1)
