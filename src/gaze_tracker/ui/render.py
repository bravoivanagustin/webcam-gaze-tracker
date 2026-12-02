"""Render: vista -> imagen BGR del tamaño de la pantalla. Funciones puras, sin ventanas.

Coordenadas de pantalla, nunca espejadas. Fondo gris medio constante: el tamaño
de la pupila cambia con el brillo de la pantalla, y un fondo intermedio igual en
calibracion y en uso lo mantiene estable.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np

from gaze_tracker.calibration.session import Phase
from gaze_tracker.ui.views import CalibrationView, GazeView, MessageView, View, ZoomView

TARGET_COLOR = (30, 30, 30)  # circulo de calibracion: oscuro
CENTER_COLOR = (235, 235, 235)  # punto central: claro
CENTER_R = 2
GAZE_COLOR = (40, 40, 220)  # circulo de mirada: rojo
GAZE_THICKNESS = 3
FONT = cv2.FONT_HERSHEY_DUPLEX
MESSAGE_BAND = 0.15  # los mensajes de las vistas con punto van en el 15% inferior


@dataclass(frozen=True)
class RenderConfig:
    background: int = 128  # gris medio
    target_r_max: int = 40  # radio del circulo al aparecer el punto
    target_r_min: int = 8  # radio al final del asentamiento y durante la recoleccion
    gaze_r: int = 20


def render(view: View, screen: tuple[int, int], cfg: RenderConfig = RenderConfig()) -> np.ndarray:
    """Imagen BGR de (alto, ancho, 3) para `screen` = (ancho, alto)."""
    w, h = screen
    img = np.full((h, w, 3), cfg.background, dtype=np.uint8)

    if isinstance(view, CalibrationView):
        _draw_target(img, view, cfg)
        if view.message:
            _draw_text(img, view.message, center_y=_bottom_y(h))
    elif isinstance(view, GazeView):
        if view.point is not None:
            _draw_gaze(img, view.point, cfg)
        if view.message:
            _draw_text(img, view.message, center_y=_bottom_y(h))
    elif isinstance(view, MessageView):
        _draw_text(img, view.text, center_y=h // 2)
    elif isinstance(view, ZoomView):
        # La zona tiene la proporcion de la pantalla: se amplia sin deformar.
        img = cv2.resize(view.image, (w, h), interpolation=cv2.INTER_LINEAR)
        if view.point is not None:
            _draw_gaze(img, view.point, cfg)
        if view.message:
            _draw_text(img, view.message, center_y=_bottom_y(h))
    else:
        raise TypeError(f"vista desconocida: {type(view).__name__}")
    return img


# --------------------------------------------------------------------------


def _draw_target(img: np.ndarray, view: CalibrationView, cfg: RenderConfig) -> None:
    cmd = view.cmd
    if cmd.phase is Phase.DONE or cmd.target is None:
        return
    if cmd.phase is Phase.SETTLING:
        # El circulo que se achica lleva la mirada al centro.
        r = cfg.target_r_max + (cfg.target_r_min - cfg.target_r_max) * cmd.progress
    else:
        r = cfg.target_r_min
    center = _px(cmd.target)
    cv2.circle(img, center, int(round(r)), TARGET_COLOR, -1, cv2.LINE_AA)
    cv2.circle(img, center, CENTER_R, CENTER_COLOR, -1, cv2.LINE_AA)


def _draw_gaze(img: np.ndarray, point: tuple[float, float], cfg: RenderConfig) -> None:
    # Si la prediccion cae afuera, el circulo entero queda pegado al borde.
    h, w = img.shape[:2]
    m = cfg.gaze_r + GAZE_THICKNESS
    x = min(max(point[0], m), w - 1 - m)
    y = min(max(point[1], m), h - 1 - m)
    cv2.circle(img, _px((x, y)), cfg.gaze_r, GAZE_COLOR, GAZE_THICKNESS, cv2.LINE_AA)


def _draw_text(img: np.ndarray, text: str, center_y: int) -> None:
    """Texto centrado horizontalmente, negro con borde blanco."""
    text = _ascii(text)
    h, w = img.shape[:2]
    scale = h / 900
    thick = max(1, round(2 * scale))
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
    org = ((w - tw) // 2, center_y + th // 2)
    cv2.putText(img, text, org, FONT, scale, (255, 255, 255), thick + 4, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)


def _bottom_y(h: int) -> int:
    return int(h * (1 - MESSAGE_BAND / 2))


def _ascii(text: str) -> str:
    # Las fuentes de OpenCV son solo ASCII: "Calibración" -> "Calibracion", "¿Listo?" -> "Listo?".
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _px(p: tuple[float, float]) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))
