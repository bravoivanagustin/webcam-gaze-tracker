"""Estimador abstracto: iris en el sistema de coordenadas propio de cada ojo.

Para cada ojo: eje x de esquina a esquina, eje y perpendicular, origen en el
centro del ojo, todo normalizado por el ancho del ojo. Asi el feature no cambia
con la distancia a la camara, la posicion de la cara en la imagen ni la
inclinacion lateral de la cabeza (roll).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gaze_tracker.core.types import Estimation, FaceObs, GazeFeat, Invalid

# Indices del mesh de MediaPipe: (esquina_a, esquina_b, centro_iris).
# En ambos ojos a -> b va de izquierda a derecha en la imagen sin espejar.
EYE_1 = (33, 133, 468)
EYE_2 = (362, 263, 473)
N_LANDMARKS = 478


@dataclass(frozen=True)
class IrisEyeFrameEstimator:
    min_eye_width_px: float = 5.0  # por debajo, la geometria no es confiable
    estimator_id: str = "iris_eye_frame/v1"
    # Ruido de fijacion (MAD) por dimension [x1, y1, x2, y2], medido con el spike de
    # fijacion. La sesion expresa sus umbrales como multiplos de esto, asi no
    # dependen de la escala del feature.
    noise_ref: tuple[float, ...] = (0.003, 0.0015, 0.003, 0.0015)

    def __call__(self, obs: FaceObs) -> Estimation:
        pts = np.asarray(obs.landmarks, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < N_LANDMARKS or pts.shape[1] != 2:
            raise ValueError(f"landmarks debe ser ({N_LANDMARKS}, 2), recibio {pts.shape}")

        parts = []
        for name, (a, b, iris) in (("ojo 1", EYE_1), ("ojo 2", EYE_2)):
            width = np.linalg.norm(pts[b] - pts[a])
            if width < self.min_eye_width_px:
                return Invalid(obs.t, f"geometria degenerada en {name} (ancho {width:.1f} px)")
            parts.append(_eye_feature(pts[a], pts[b], pts[iris], width))

        return GazeFeat(t=obs.t, vec=np.concatenate(parts), estimator_id=self.estimator_id)


def _eye_feature(pa: np.ndarray, pb: np.ndarray, pi: np.ndarray, width: float) -> np.ndarray:
    u = (pb - pa) / width  # eje esquina a esquina
    v = np.array([-u[1], u[0]])  # perpendicular (con y de imagen hacia abajo)
    rel = pi - (pa + pb) / 2  # iris relativo al centro del ojo
    return np.array([rel @ u, rel @ v]) / width
