"""Contrato que cumple cualquier fuente de frames (camara, grabacion, ...).

Modelo pull: el orquestador llama a read() una vez por vuelta del loop.
Las fuentes son la frontera con el tiempo real: pueden bloquear en read().
"""

from __future__ import annotations

from typing import Protocol, Self

from gaze_tracker.core.types import Frame

# Formato de grabacion: una carpeta con estos tres archivos.
VIDEO_FILE = "video.avi"
TIMESTAMPS_FILE = "timestamps.csv"
META_FILE = "meta.json"


class FrameSource(Protocol):
    def read(self) -> Frame | None:
        """Proximo frame, o None si termino la grabacion o se perdio la camara."""
        ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc) -> None: ...


class ClosingContext:
    """Mixin: usar la fuente como context manager llama a close() al salir."""

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
