"""Etapa de estimacion del loop: sincronica o encadenada un frame atras.

El loop le pasa una deteccion por vuelta y recibe una estimacion, en orden, cada una
con el `t` de captura de su propio frame. La encadenada no tiene nada que devolver en
la primera vuelta: devuelve `None` y el loop no le pasa nada al modo en esa vuelta
(devolver un invalido con el `t` del frame 0 haria salir ese frame dos veces).

- `SyncStage`: estima en el momento (estimadores baratos, los geometricos).
- `PipelinedStage`: entrega la deteccion k a un hilo de trabajo (un solo worker) y
  devuelve la estimacion de k-1, esperandola si hace falta. La CNN de k-1 corre en
  paralelo con la deteccion de k (onnxruntime y MediaPipe liberan el GIL). Un frame
  de retraso. El hilo no tiene loop, reloj ni estado: ejecuta una funcion pura por
  pedido. Es la unica concurrencia del loop: la CNN en serie con la deteccion no entra
  en el periodo de un frame.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Protocol

from gaze_tracker.core.types import Detection, Estimation, FaceObs
from gaze_tracker.estimation.base import Estimator


class EstimationStage(Protocol):
    def __call__(self, det: Detection) -> Estimation | None: ...
    def close(self) -> None: ...


def _estimate(estimator: Estimator, det: Detection) -> Estimation:
    # El estimador solo ve caras validas; lo invalido del detector pasa tal cual.
    return estimator(det) if isinstance(det, FaceObs) else det


class SyncStage:
    def __init__(self, estimator: Estimator):
        self.estimator = estimator

    def __call__(self, det: Detection) -> Estimation:
        return _estimate(self.estimator, det)

    def close(self) -> None:
        pass


class PipelinedStage:
    def __init__(self, estimator: Estimator):
        self.estimator = estimator
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="estimacion")
        self._pending: Future | None = None

    def __call__(self, det: Detection) -> Estimation | None:
        """La estimacion del frame anterior; None en la primera vuelta (todavia no hay)."""
        # Todo pasa por el worker (tambien lo invalido): asi el orden de salida es el de entrada.
        submitted = self._pool.submit(_estimate, self.estimator, det)
        previous, self._pending = self._pending, submitted
        if previous is None:
            return None
        return previous.result()  # relanza aca cualquier excepcion del estimador

    def close(self) -> None:
        """Espera lo que esta corriendo y descarta lo pendiente. Idempotente."""
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._pending = None


def make_stage(estimator: Estimator) -> EstimationStage:
    """Encadenada si el estimador lo pide (`pipelined = True`); si no, sincronica."""
    return (
        PipelinedStage(estimator)
        if getattr(estimator, "pipelined", False)
        else SyncStage(estimator)
    )
