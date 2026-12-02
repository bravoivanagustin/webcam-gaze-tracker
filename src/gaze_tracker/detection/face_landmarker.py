"""Detector con MediaPipe FaceLandmarker (Tasks API, modo VIDEO).

Entrega la observacion cruda y completa (478 landmarks en pixeles, blendshapes,
pose de cabeza) o un Invalid con motivo. No elige landmarks ni espeja la imagen.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from gaze_tracker.core.types import Detection, FaceObs, Frame, Invalid
from gaze_tracker.estimation.iris_eye_frame import EYE_1, EYE_2

NO_FACE = "sin cara"
BLINK = "parpadeo"
OUT_OF_FRAME = "ojos fuera de la imagen"
NON_MONOTONIC = "timestamp no creciente"

EYE_LANDMARKS = list(
    EYE_1 + EYE_2
)  # esquinas e iris: si salen de la imagen, MediaPipe los extrapolo


@dataclass(frozen=True)
class DetectorConfig:
    model_path: Path = Path("models/face_landmarker.task")
    blink_threshold: float = 0.5  # max(eyeBlinkLeft, eyeBlinkRight) por encima -> parpadeo
    num_faces: int = 1


class MediaPipeDetector:
    def __init__(self, cfg: DetectorConfig = DetectorConfig()):
        if not Path(cfg.model_path).is_file():
            raise FileNotFoundError(
                f"no existe el modelo {cfg.model_path}. Descargalo con: uv run scripts/download_model.py"
            )
        self.cfg = cfg
        self._landmarker: vision.FaceLandmarker | None = None
        self._last_ms: int | None = None
        self.reset()

    def __call__(self, frame: Frame) -> Detection:
        if self._landmarker is None:
            raise RuntimeError("el detector esta cerrado")

        # 1. MediaPipe exige timestamps estrictamente crecientes (y falla si no).
        ms = int(round(frame.t * 1000))
        if self._last_ms is not None and ms <= self._last_ms:
            return Invalid(frame.t, NON_MONOTONIC)
        self._last_ms = ms

        rgb = np.ascontiguousarray(frame.image[..., ::-1])  # BGR -> RGB, sin espejar
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms
        )

        # 2. Sin cara.
        if not result.face_landmarks:
            return Invalid(frame.t, NO_FACE)

        # 3. Ojos fuera de la imagen.
        h, w = frame.image.shape[:2]
        landmarks = np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]], dtype=float)
        eyes = landmarks[EYE_LANDMARKS]
        if np.any(eyes < 0) or np.any(eyes[:, 0] >= w) or np.any(eyes[:, 1] >= h):
            return Invalid(frame.t, OUT_OF_FRAME)

        # 4. Parpadeo.
        blendshapes = (
            {c.category_name: float(c.score) for c in result.face_blendshapes[0]}
            if result.face_blendshapes
            else {}
        )
        blink = max(blendshapes.get("eyeBlinkLeft", 0.0), blendshapes.get("eyeBlinkRight", 0.0))
        if blink > self.cfg.blink_threshold:
            return Invalid(frame.t, BLINK)

        head_pose = (
            np.array(result.facial_transformation_matrixes[0], dtype=float)
            if result.facial_transformation_matrixes
            else None
        )
        return FaceObs(
            t=frame.t,
            landmarks=landmarks,
            blendshapes=blendshapes,
            head_pose=head_pose,
            image=frame.image,
        )

    def reset(self) -> None:
        """Recrea el landmarker: olvida el tracking y el ultimo timestamp."""
        self.close()
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.cfg.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self.cfg.num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = None

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
