"""Tipos de datos compartidos entre fuente, detector, estimador y orquestador."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Frame:
    """Lo que entrega la fuente de frames."""

    t: float  # timestamp de captura (time.monotonic(), segundos)
    image: np.ndarray  # BGR, tal como lo da OpenCV. Sin espejar.
    index: int  # numero de frame consecutivo (detecta frames perdidos)


@dataclass(frozen=True)
class FaceObs:
    """Observacion valida de una cara: lo que entrega el detector."""

    t: float
    landmarks: np.ndarray  # (478, 2) en pixeles
    blendshapes: dict[str, float] = field(default_factory=dict)
    head_pose: np.ndarray | None = None  # matriz 4x4 de MediaPipe
    # Imagen BGR sin espejar del frame, por referencia (sin copia). La necesitan los
    # estimadores por apariencia (p. ej. ETH-XGaze); los geometricos la ignoran. Nadie
    # modifica la imagen de un Frame en el lugar.
    image: np.ndarray | None = None


@dataclass(frozen=True)
class Invalid:
    """Frame que no sirve, con el motivo. Puede venir del detector o del estimador."""

    t: float
    reason: str


@dataclass(frozen=True)
class GazeFeat:
    """Feature de mirada: lo que entrega el estimador."""

    t: float
    vec: np.ndarray  # (4,) en orden [x1, y1, x2, y2]
    estimator_id: str


Detection = FaceObs | Invalid
Estimation = GazeFeat | Invalid
