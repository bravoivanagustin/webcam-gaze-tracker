"""Registro de estimadores usables para calibrar.

Solo contiene estimadores con noise_ref medido (la sesion lo necesita para sus
umbrales). Agregar una variante despues del experimento de
comparacion es agregar una linea con su noise_ref medido.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from gaze_tracker.estimation.base import Estimator
from gaze_tracker.estimation.eth_xgaze import EthXGazeEstimator, OnnxGazeModel
from gaze_tracker.estimation.iris_eye_frame import IrisEyeFrameEstimator
from gaze_tracker.estimation.iris_eye_frame_v2 import IrisEyeFrameV2

# Variante elegida por tener el mejor LOO vertical en las dos grabaciones.
# noise_ref = promedio por dimension de la MAD en fijacion_quieta de ambas grabaciones.
INTEROCULAR = IrisEyeFrameV2(
    iris="center",
    ref="corners",
    norm="interocular",
    noise_ref=(0.0013, 0.00073, 0.0019, 0.00058),
)

# Variante iris + parpado superior (w = 0.5). Fue el defecto y se
# revirtio: el parpado se corre entre la calibracion y el uso (depende de cuanto se
# abren los ojos). Sigue registrada para comparar. noise_ref = promedio por dimension
# de la MAD en fijacion_quieta de las dos grabaciones guiadas 4x4.
INTEROCULAR_LID = IrisEyeFrameV2(
    iris="center",
    ref="corners",
    norm="interocular",
    vertical="mix",
    lid_weight=0.5,
    noise_ref=(0.0016, 0.00083, 0.0019, 0.00085),
)

# CNN de cara entera. Se construye solo si se elige: carga el modelo.
# noise_ref = promedio por dimension de la MAD en fijacion_quieta de las 4 guiadas 4x4
# (metros sobre el plano de la camara; [X, Y, X, Y]).
ETH_XGAZE_ID = "eth_xgaze/int8?feat=plano"
ETH_XGAZE_MODEL = Path("models/eth_xgaze_int8.onnx")
ETH_XGAZE_NOISE_REF = (0.023, 0.029, 0.023, 0.029)


def _eth_xgaze() -> Estimator:
    return EthXGazeEstimator(
        OnnxGazeModel(ETH_XGAZE_MODEL), noise_ref=ETH_XGAZE_NOISE_REF, estimator_id=ETH_XGAZE_ID
    )


# El combinado (hybrid.py: x del interocular + y de ETH-XGaze) se saco del registro
# (2026-10-13): en vivo no paso la calibracion (el ruido en x del
# interocular duplico su noise_ref) y reprocesado no mejoro a ETH sola.


# Defecto: ETH-XGaze desde la primera prueba en vivo (validacion 35 px
# contra 60-109 del geometrico). Antes, INTEROCULAR.
DEFAULT_ESTIMATOR = ETH_XGAZE_ID

_REGISTRY: dict[str, Callable[[], Estimator]] = {
    "iris_eye_frame/v1": IrisEyeFrameEstimator,
    INTEROCULAR.estimator_id: lambda: INTEROCULAR,  # frozen: se puede compartir
    INTEROCULAR_LID.estimator_id: lambda: INTEROCULAR_LID,
    ETH_XGAZE_ID: _eth_xgaze,
}


def available() -> list[str]:
    return sorted(_REGISTRY)


def build_estimator(estimator_id: str) -> Estimator:
    try:
        factory = _REGISTRY[estimator_id]
    except KeyError:
        raise KeyError(
            f"estimador desconocido {estimator_id!r}; disponibles: {', '.join(available())}"
        ) from None
    return factory()
