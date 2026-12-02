"""Dobles de prueba compartidos entre tests."""

from gaze_tracker.core.types import Frame
from gaze_tracker.sources.base import ClosingContext


class FakeSource(ClosingContext):
    """Fuente en memoria: entrega una lista de Frame y despues None."""

    def __init__(self, frames: list[Frame]):
        self._frames = list(frames)
        self._pos = 0
        self.closed = False

    def read(self) -> Frame | None:
        if self._pos >= len(self._frames):
            return None
        frame = self._frames[self._pos]
        self._pos += 1
        return frame

    def close(self) -> None:
        self.closed = True
