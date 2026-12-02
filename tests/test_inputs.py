"""Tests de las teclas globales y la esquina de seguridad (control/inputs.py), sin teclado."""

from gaze_tracker.control.glide import GlideConfig
from gaze_tracker.control.inputs import CLICK_DOWN, CLICK_UP, PAUSE, GlobalInput, InputConfig

CLICK, PAUSE_VK = 1, 2
SCREEN = (1920, 1080)


class FakeSystem:
    def __init__(self):
        self.down = set()
        self.cursor = (960, 540)

    def key_down(self, vk):
        return vk in self.down


def make(sys_):
    return GlobalInput(
        InputConfig(click_vk=CLICK, pause_vk=PAUSE_VK, corner_px=2),
        SCREEN,
        key_down=sys_.key_down,
        cursor_pos=lambda: sys_.cursor,
    )


def test_sin_nada_no_hay_eventos():
    s = FakeSystem()
    inp = make(s)
    assert [inp.poll() for _ in range(3)] == [None] * 3


def test_apretar_y_soltar_el_clic_da_un_evento_cada_uno_sin_repetir():
    s = FakeSystem()
    inp = make(s)
    s.down.add(CLICK)
    held = [inp.poll() for _ in range(3)]
    s.down.discard(CLICK)

    assert held == [CLICK_DOWN, None, None]
    assert [inp.poll(), inp.poll()] == [CLICK_UP, None]


def test_la_pausa_dispara_al_apretar_no_al_mantener_ni_al_soltar():
    s = FakeSystem()
    inp = make(s)
    s.down.add(PAUSE_VK)
    out = [inp.poll() for _ in range(3)]
    s.down.discard(PAUSE_VK)
    out.append(inp.poll())

    assert out == [PAUSE, None, None, None]


def test_dos_eventos_en_la_misma_vuelta_salen_en_vueltas_seguidas():
    s = FakeSystem()
    inp = make(s)
    s.down |= {CLICK, PAUSE_VK}

    assert [inp.poll(), inp.poll(), inp.poll()] == [CLICK_DOWN, PAUSE, None]


def test_la_esquina_pausa_una_vez_al_entrar():
    s = FakeSystem()
    inp = make(s)
    inp.poll()
    s.cursor = (1919, 0)

    assert [inp.poll(), inp.poll()] == [PAUSE, None]
    s.cursor = (960, 540)
    inp.poll()
    s.cursor = (1, 1078)
    assert inp.poll() == PAUSE


def test_un_borde_solo_no_es_esquina():
    s = FakeSystem()
    inp = make(s)
    s.cursor = (0, 540)
    assert inp.poll() is None


def test_el_margen_del_cursor_queda_fuera_de_la_esquina():
    # La mirada nunca debe disparar la pausa: el recorte del cursor queda lejos de la esquina.
    assert GlideConfig().edge_margin_px > InputConfig().corner_px


def test_la_tecla_de_correccion_da_un_evento_al_apretar():
    s = FakeSystem()
    inp = GlobalInput(
        InputConfig(click_vk=CLICK, pause_vk=PAUSE_VK, correct_vk=3),
        SCREEN,
        key_down=s.key_down,
        cursor_pos=lambda: s.cursor,
    )
    s.down.add(3)

    assert [inp.poll(), inp.poll()] == ["corregir", None]


def test_sin_esquina_el_cursor_en_una_esquina_no_pausa():
    """Mirada + mouse: con el mouse en la mano se va a las esquinas."""
    s = FakeSystem()
    inp = GlobalInput(
        InputConfig(click_vk=CLICK, pause_vk=PAUSE_VK, corner_px=None),
        SCREEN,
        key_down=s.key_down,
        cursor_pos=lambda: s.cursor,
    )
    s.cursor = (0, 0)
    assert [inp.poll() for _ in range(3)] == [None] * 3
    s.down.add(PAUSE_VK)
    assert inp.poll() == PAUSE  # F9 sigue pausando
