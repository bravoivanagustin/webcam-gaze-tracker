"""Ventana a pantalla completa: muestra lo que dibuja render() y lee el teclado.

No dibuja por su cuenta ni interpreta teclas: eso lo decide el orquestador.
Con `HiddenView` (control del cursor real) oculta la ventana; cualquier otra vista la
vuelve a mostrar a pantalla completa.
No se testea automaticamente (necesita pantalla): ver preliminaries/check_presenter.py.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from typing import Self

import cv2

from gaze_tracker.ui.render import RenderConfig, render
from gaze_tracker.ui.views import HiddenView, View

KEY_NAMES = {27: "esc", 32: "space", 13: "enter", 8: "backspace", 9: "tab"}


@dataclass(frozen=True)
class PresenterConfig:
    window_name: str = "gaze-tracker"
    screen_size: tuple[int, int] | None = None  # None: detectar (monitor principal)
    render: RenderConfig = RenderConfig()


class Presenter:
    def __init__(self, cfg: PresenterConfig = PresenterConfig()):
        self.cfg = cfg
        # Antes de crear cualquier ventana: con escalado != 100% los pixeles no coinciden.
        _declare_dpi_aware()
        self._screen = cfg.screen_size or _detect_screen_size()
        cv2.namedWindow(cfg.window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(cfg.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        self._open = True
        self._hidden = False

    @property
    def screen_size(self) -> tuple[int, int]:
        return self._screen

    def show(self, view: View) -> None:
        if isinstance(view, HiddenView):
            if not self._hidden:
                self._set_visible(False)
            return
        if self._hidden:
            self._set_visible(True)
        cv2.imshow(self.cfg.window_name, render(view, self._screen, self.cfg.render))

    def _set_visible(self, visible: bool) -> None:
        self._hidden = not visible
        if sys.platform != "win32":
            return
        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, self.cfg.window_name)
        if not hwnd:
            return
        user32.ShowWindow(hwnd, 5 if visible else 0)  # SW_SHOW / SW_HIDE
        if visible:
            # Windows puede negarle el foco (prevencion de robo de foco): entonces hay que
            # hacer clic en la ventana para que lleguen las teclas de la ventana (q, c).
            user32.SetForegroundWindow(hwnd)

    def poll_key(self) -> str | None:
        """Tecla presionada en este frame, o None. Procesa los eventos de la ventana:
        el orquestador la llama una vez por frame."""
        code = cv2.waitKey(1)
        if code == -1:
            return None
        code &= 0xFF
        if code in KEY_NAMES:
            return KEY_NAMES[code]
        return chr(code) if 32 < code < 127 else None

    def close(self) -> None:
        if self._open:
            cv2.destroyWindow(self.cfg.window_name)
            self._open = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _declare_dpi_aware() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor
    except AttributeError, OSError:
        ctypes.windll.user32.SetProcessDPIAware()  # Windows viejos


def _detect_screen_size() -> tuple[int, int]:
    if sys.platform != "win32":
        raise RuntimeError(
            "no se detecta el tamaño de pantalla en este sistema: pasalo en PresenterConfig.screen_size"
        )
    user32 = ctypes.windll.user32
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
