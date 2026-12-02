"""Envoltorio que graba lo que entrega otra fuente, sin modificarlo.

El CSV se escribe frame a frame, para no perder todo si el programa se corta.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2

from gaze_tracker.core.types import Frame
from gaze_tracker.sources.base import (
    META_FILE,
    TIMESTAMPS_FILE,
    VIDEO_FILE,
    ClosingContext,
    FrameSource,
)
from gaze_tracker.sources.camera import CameraSource

JPEG_QUALITY = 95  # la compresion agresiva mueve los landmarks


class RecordingSource(ClosingContext):
    def __init__(self, inner: FrameSource, path: Path, meta: dict | None = None):
        path = Path(path)
        if (path / VIDEO_FILE).exists():
            raise FileExistsError(f"ya hay una grabacion en {path}; elegi otra carpeta")
        path.mkdir(parents=True, exist_ok=True)

        self._inner = inner
        self._path = path
        camera = inner.actual if isinstance(inner, CameraSource) else None
        self._fps = camera["fps"] if camera and camera["fps"] > 0 else 30.0

        info = {"created": datetime.now().isoformat(timespec="seconds"), "meta": meta or {}}
        if camera is not None:
            info["camera"] = camera
        (path / META_FILE).write_text(
            json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Queda abierto mientras se graba; lo cierra close().
        self._csv = open(path / TIMESTAMPS_FILE, "w", newline="", encoding="utf-8")  # noqa: SIM115
        self._csv.write("index,t\n")
        self._csv.flush()
        self._writer: cv2.VideoWriter | None = (
            None  # se abre con el primer frame (recien ahi se sabe el tamaño)
        )
        self._closed = False

    def read(self) -> Frame | None:
        frame = self._inner.read()
        if frame is None:
            return None
        if self._writer is None:
            self._writer = self._open_writer(frame)
        self._writer.write(frame.image)
        self._csv.write(f"{frame.index},{frame.t:.9f}\n")
        self._csv.flush()
        return frame

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._writer is not None:
            self._writer.release()
        self._csv.close()
        self._inner.close()

    def _open_writer(self, frame: Frame) -> cv2.VideoWriter:
        h, w = frame.image.shape[:2]
        writer = cv2.VideoWriter(
            str(self._path / VIDEO_FILE), cv2.VideoWriter_fourcc(*"MJPG"), self._fps, (w, h)
        )
        if not writer.isOpened():
            raise RuntimeError(f"no se pudo crear el video en {self._path / VIDEO_FILE}")
        writer.set(cv2.VIDEOWRITER_PROP_QUALITY, JPEG_QUALITY)
        return writer
