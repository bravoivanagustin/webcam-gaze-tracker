"""Fuente de frames desde una grabacion (video + timestamps.csv + meta.json).

Cada Frame lleva el t y el index originales, no los del reloj actual.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2

from gaze_tracker.core.types import Frame
from gaze_tracker.sources.base import META_FILE, TIMESTAMPS_FILE, VIDEO_FILE, ClosingContext


class ReplaySource(ClosingContext):
    def __init__(self, path: Path, realtime: bool = False):
        path = Path(path)
        for name in (VIDEO_FILE, TIMESTAMPS_FILE, META_FILE):
            if not (path / name).is_file():
                raise FileNotFoundError(f"grabacion incompleta: falta {path / name}")

        self.realtime = realtime
        self.meta: dict = json.loads((path / META_FILE).read_text(encoding="utf-8"))
        with open(path / TIMESTAMPS_FILE, newline="", encoding="utf-8") as f:
            self._rows = [(int(r["index"]), float(r["t"])) for r in csv.DictReader(f)]

        self._cap = cv2.VideoCapture(str(path / VIDEO_FILE))
        if not self._cap.isOpened():
            raise RuntimeError(f"no se pudo abrir el video {path / VIDEO_FILE}")
        n_video = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n_video != len(self._rows):
            self._cap.release()
            raise ValueError(
                f"grabacion inconsistente en {path}: el video tiene {n_video} frames "
                f"y {TIMESTAMPS_FILE} tiene {len(self._rows)} filas"
            )

        self._pos = 0
        self._clock0: tuple[float, float] | None = None  # (reloj real, t) del primer frame

    def read(self) -> Frame | None:
        if self._pos >= len(self._rows):
            return None
        ok, img = self._cap.read()
        if not ok:
            return None
        index, t = self._rows[self._pos]
        self._pos += 1
        if self.realtime:
            self._wait_until(t)
        return Frame(t=t, image=img, index=index)

    def close(self) -> None:
        self._cap.release()

    def _wait_until(self, t: float) -> None:
        # Emula la espera de la camara: unica excepcion a "no dormir" (las fuentes son la
        # frontera con el tiempo real).
        if self._clock0 is None:
            self._clock0 = (time.monotonic(), t)
            return
        wall0, t0 = self._clock0
        delay = wall0 + (t - t0) - time.monotonic()
        if delay > 0:
            time.sleep(delay)
