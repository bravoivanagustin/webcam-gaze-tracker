"""Fuente de frames desde una camara (OpenCV)."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import cv2

from gaze_tracker.core.types import Frame
from gaze_tracker.sources.base import ClosingContext

BACKENDS = {
    "auto": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
}
FOURCC_UNKNOWN = "no informado por el backend"
FPS_CHECK_S = 2.0  # ventana inicial para medir los fps reales
MIN_FPS_RATIO = 0.7  # por debajo de esta fraccion de los fps pedidos, advertir


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    fourcc: str = "MJPG"
    backend: str = "auto"  # "auto" | "dshow" | "msmf" | "v4l2"
    max_read_failures: int = 10  # fallas seguidas antes de declarar la camara perdida


class CameraSource(ClosingContext):
    def __init__(self, cfg: CameraConfig = CameraConfig()):
        if cfg.backend not in BACKENDS:
            raise ValueError(f"backend desconocido {cfg.backend!r}; opciones: {sorted(BACKENDS)}")
        self.cfg = cfg
        self._cap = cv2.VideoCapture(cfg.index, BACKENDS[cfg.backend])
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(
                f"no se pudo abrir la camara {cfg.index} con backend {cfg.backend!r}"
            )

        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cfg.fourcc))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        self._cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Sin exposicion manual por ahora: convendria fijarla cuando la camara lo permita.

        self.actual = self._read_actual()
        self._warn_if_different()
        self._index = 0
        self._lost = False
        self._t_first: float | None = None
        self.measured_fps: float | None = None  # fps reales en los primeros FPS_CHECK_S segundos

    def read(self) -> Frame | None:
        if self._lost:
            return None
        for _ in range(self.cfg.max_read_failures):
            ok, img = self._cap.read()
            t = time.monotonic()  # timestamp de captura: inmediatamente despues de read()
            if ok and img is not None:
                frame = Frame(t=t, image=img, index=self._index)
                self._index += 1
                self._check_fps(t)
                return frame
        self._lost = True
        warnings.warn(
            f"camara {self.cfg.index} perdida: {self.cfg.max_read_failures} lecturas fallidas seguidas",
            stacklevel=2,
        )
        return None

    def close(self) -> None:
        self._cap.release()

    # ----------------------------------------------------------------------

    def _read_actual(self) -> dict:
        code = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4))
        if not all(32 <= ord(c) < 127 for c in fourcc):  # algunos backends devuelven 0 o basura
            fourcc = FOURCC_UNKNOWN
        return {
            "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(self._cap.get(cv2.CAP_PROP_FPS)),
            "fourcc": fourcc,
            "backend": self.cfg.backend,
        }

    def _check_fps(self, t: float) -> None:
        """Una sola vez: fps medidos en la ventana inicial contra los pedidos."""
        if self.measured_fps is not None:
            return
        if self._t_first is None:
            self._t_first = t
            return
        elapsed = t - self._t_first
        if elapsed < FPS_CHECK_S:
            return
        self.measured_fps = (self._index - 1) / elapsed
        if self.measured_fps < MIN_FPS_RATIO * self.cfg.fps:
            warnings.warn(
                f"fps medidos en los primeros {FPS_CHECK_S:.0f} s: {self.measured_fps:.1f}, "
                f"por debajo del {MIN_FPS_RATIO:.0%} de los pedidos ({self.cfg.fps}). "
                "Puede ser la camara (backend, poca luz/autoexposicion) o que el loop que llama "
                "a read() tarde mas que el periodo entre frames: desde la fuente no se distinguen. "
                "Comparar con preliminaries/check_camera.py, que no procesa los frames.",
                stacklevel=3,
            )

    def _warn_if_different(self) -> None:
        cfg, act = self.cfg, self.actual
        diffs = []
        if (act["width"], act["height"]) != (cfg.width, cfg.height):
            diffs.append(f"resolucion {cfg.width}x{cfg.height} -> {act['width']}x{act['height']}")
        if round(act["fps"]) != cfg.fps:
            diffs.append(f"fps {cfg.fps} -> {act['fps']:.2f}")
        if act["fourcc"] not in (cfg.fourcc, FOURCC_UNKNOWN):
            diffs.append(f"fourcc {cfg.fourcc} -> {act['fourcc']!r}")
        if diffs:
            warnings.warn(
                "la camara no acepto la config pedida (pedido -> real): " + "; ".join(diffs),
                stacklevel=3,
            )
