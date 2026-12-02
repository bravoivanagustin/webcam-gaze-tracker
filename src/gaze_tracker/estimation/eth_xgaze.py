"""Estimador por apariencia: ETH-XGaze (ResNet-18) sobre la cara normalizada.

Por frame:
1. Pose de la cabeza por PnP con el modelo 3D de la malla de MediaPipe.
2. Normalizacion de Zhang et al. (2018): una camara virtual mira el centro de la
   cara desde 0.6 m, sin inclinacion lateral; la cara queda en 224x224.
3. La red da (pitch, yaw) en ese sistema normalizado.
4. Se vuelve a coordenadas de camara y se corta el rayo de mirada con el plano de la
   camara (z = 0): un punto (X, Y) en metros. Moverse de costado lo cambia menos que
   los angulos solos.

El feature es [X, Y, X, Y]: el mismo punto en las dos posiciones de "ojo", para
respetar el formato [x1, y1, x2, y2] y el promedio de ojos del mapper.

Necesita FaceObs.image (sin espejar). Intrinsecos aproximados: focal = ancho de la
imagen, centro en el medio, sin distorsion (el spike mostro que la calibracion
absorbe el sesgo). La geometria sigue la implementacion de ptgaze (MIT,
hysts/pytorch_mpiigaze_demo).

Es costosa (~20 ms): `pipelined = True` le pide al loop que la corra encadenada,
un frame atras, en un hilo de trabajo (app/stages.py).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from gaze_tracker.core.types import Estimation, FaceObs, GazeFeat, Invalid
from gaze_tracker.estimation.face_model_3d import (
    EYE_1_CORNERS,
    EYE_2_CORNERS,
    LANDMARKS_3D,
    NOSE_SIDES,
)

N_MESH = 468  # la malla 3D no incluye los 10 puntos del iris
FACE_CENTER = EYE_1_CORNERS + EYE_2_CORNERS + NOSE_SIDES
PATCH_SIZE = 224
NORMALIZED_FOCAL = 960.0  # camara normalizada de ETH-XGaze
NORMALIZED_DISTANCE = 0.6  # metros
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

NO_IMAGE = "sin imagen (el estimador CNN necesita FaceObs.image)"
NO_POSE = "no se pudo estimar la pose de la cabeza"
NOT_TOWARDS_CAMERA = "la mirada no apunta al plano de la camara"

GazeModel = Callable[[np.ndarray], np.ndarray]
"""Entrada (1, 3, 224, 224) float32 normalizada (ImageNet, RGB); salida (pitch, yaw) en radianes."""


@dataclass(frozen=True)
class EthXGazeEstimator:
    model: GazeModel
    noise_ref: tuple[float, ...] | None = None
    focal_px: float | None = None  # None: ancho de la imagen
    min_eye_span_px: float = 20.0  # esquinas externas de los ojos; por debajo, la cara es muy chica
    estimator_id: str = "eth_xgaze/int8?feat=plano"
    pipelined: bool = True  # ~15 ms por frame: el loop la corre encadenada

    def __call__(self, obs: FaceObs) -> Estimation:
        if obs.image is None:
            return Invalid(obs.t, NO_IMAGE)
        pts = np.asarray(obs.landmarks, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < N_MESH or pts.shape[1] != 2:
            raise ValueError(f"landmarks debe ser (>= {N_MESH}, 2), recibio {pts.shape}")
        pts = pts[:N_MESH]
        span = np.linalg.norm(pts[EYE_2_CORNERS[1]] - pts[EYE_1_CORNERS[0]])
        if span < self.min_eye_span_px:
            return Invalid(obs.t, f"geometria degenerada (ojos a {span:.1f} px)")

        h, w = obs.image.shape[:2]
        K = camera_matrix(w, h, self.focal_px)
        pose = head_pose(pts, K)
        if pose is None:
            return Invalid(obs.t, NO_POSE)
        rot, center = pose
        norm_rot = normalizing_rotation(center, rot)
        patch = normalize_face(obs.image, K, norm_rot, float(np.linalg.norm(center)))
        pitch, yaw = np.asarray(self.model(preprocess(patch)), dtype=np.float64).reshape(-1)[:2]
        gaze = angles_to_vector(pitch, yaw) @ norm_rot  # de vuelta a coordenadas de camara
        hit = intersect_camera_plane(center, gaze)
        if hit is None:
            return Invalid(obs.t, NOT_TOWARDS_CAMERA)
        x, y = hit
        return GazeFeat(t=obs.t, vec=np.array([x, y, x, y]), estimator_id=self.estimator_id)


class OnnxGazeModel:
    """La red ETH-XGaze en onnxruntime (models/eth_xgaze_int8.onnx, scripts/build_gaze_model.py)."""

    def __init__(self, path: Path):
        import onnxruntime as ort  # import diferido: solo si se elige este estimador

        if not Path(path).exists():
            raise FileNotFoundError(
                f"no existe {path}; generarlo con `uv run --group spike scripts/build_gaze_model.py`"
            )
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Sin espera activa: los hilos de onnxruntime no le roban CPU al detector entre frames.
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self._session.run(None, {self._input: x})[0][0]


# --------------------------------------------------------------------------
# Geometria (funciones puras)
# --------------------------------------------------------------------------


def camera_matrix(width: int, height: int, focal_px: float | None = None) -> np.ndarray:
    f = float(width) if focal_px is None else float(focal_px)
    return np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])


def head_pose(landmarks_2d: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Rotacion (3x3) de la cabeza y centro de la cara (3,) en coordenadas de camara, metros."""
    # Valores iniciales de una cabeza sin rotar frente a la camara: con pocos puntos
    # solvePnP puede ser inestable sin ellos.
    ok, rvec, tvec = cv2.solvePnP(
        LANDMARKS_3D,
        np.ascontiguousarray(landmarks_2d, dtype=np.float64),
        K,
        np.zeros(5),
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    rot, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
    model = LANDMARKS_3D @ rot.T + np.asarray(tvec, dtype=np.float64).reshape(3)
    center = model[list(FACE_CENTER)].mean(axis=0)
    if not np.all(np.isfinite(center)) or center[2] <= 0:
        return None
    return rot, center


def normalizing_rotation(center: np.ndarray, head_rot: np.ndarray) -> np.ndarray:
    """Filas = ejes de la camara normalizada: z hacia el centro de la cara, x alineado con la cabeza."""
    z = center / np.linalg.norm(center)
    y = np.cross(z, head_rot[:, 0])
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    x /= np.linalg.norm(x)
    return np.vstack([x, y, z])


def normalize_face(
    image: np.ndarray, K: np.ndarray, norm_rot: np.ndarray, distance: float
) -> np.ndarray:
    """Recorte normalizado (224x224, BGR) de la cara."""
    Kn = np.array(
        [
            [NORMALIZED_FOCAL, 0.0, PATCH_SIZE / 2],
            [0.0, NORMALIZED_FOCAL, PATCH_SIZE / 2],
            [0.0, 0.0, 1.0],
        ]
    )
    scale = np.diag([1.0, 1.0, NORMALIZED_DISTANCE / distance])
    warp = Kn @ scale @ norm_rot @ np.linalg.inv(K)
    return cv2.warpPerspective(image, warp, (PATCH_SIZE, PATCH_SIZE))


def preprocess(patch_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 (224, 224, 3) -> (1, 3, 224, 224) float32 RGB normalizado como ImageNet."""
    rgb = patch_bgr[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None])


def angles_to_vector(pitch: float, yaw: float) -> np.ndarray:
    """Convencion de ETH-XGaze/ptgaze: (0, 0) mira hacia la camara (-z)."""
    return -np.array([np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)])


def intersect_camera_plane(origin: np.ndarray, direction: np.ndarray) -> tuple[float, float] | None:
    """Corte del rayo origin + s * direction (s > 0) con el plano z = 0, en (X, Y)."""
    if direction[2] >= -1e-6 or origin[2] <= 0:  # no avanza hacia la camara
        return None
    s = -origin[2] / direction[2]
    p = origin + s * direction
    return float(p[0]), float(p[1])
