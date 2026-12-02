"""Flujo de simulacion: corre una sesion con un usuario simulado y valida un mapper.

EXCEPCION a "un solo loop": run_session tiene su propio loop porque es un arnes
de simulacion que reemplaza al orquestador en tests y scripts. Nunca se usa en
produccion; el loop del sistema sigue siendo del orquestador.
"""

from __future__ import annotations

import numpy as np

from gaze_tracker.calibration.fit import aggregate_points
from gaze_tracker.calibration.session import CalibrationData, CalibrationSession, Phase
from gaze_tracker.core.types import Detection, FaceObs, GazeFeat
from gaze_tracker.estimation.base import Estimator
from gaze_tracker.estimation.iris_eye_frame import IrisEyeFrameEstimator
from gaze_tracker.mapping.base import Mapper
from gaze_tracker.sim.user import SimulatedUser, Target


def run_session(
    points: list[Target],
    user: SimulatedUser,
    fps: int = 30,
    max_s: float = 300.0,
    estimator: Estimator = IrisEyeFrameEstimator(),
) -> CalibrationData:
    """Avanza una sesion nueva a fps constante hasta que termine.

    Cada frame pasa por el estimador: cara sintetica -> GazeFeat | Invalid.
    Los Invalid (del usuario o del estimador) le llegan a la sesion como None.
    """
    session = CalibrationSession(points, estimator.noise_ref)
    prev_target, prev_phase = None, None
    k = 0
    while not session.done:
        t = k / fps  # sin acumular error de punto flotante
        if t > max_s:
            raise RuntimeError(f"la sesion no termino en {max_s} s simulados")
        cmd = session.step(_estimate(user.sample_face(t), estimator), t)
        # Punto nuevo o intento nuevo: el estimulo cambio, el usuario reacciona.
        new_attempt = cmd.phase is Phase.SETTLING and prev_phase is not Phase.SETTLING
        if cmd.target is not None and (cmd.target != prev_target or new_attempt):
            user.look_at(cmd.target, t)
        prev_target, prev_phase = cmd.target, cmd.phase
        k += 1
    return session.result()


def _estimate(obs: Detection, estimator: Estimator) -> np.ndarray | None:
    est = estimator(obs) if isinstance(obs, FaceObs) else obs
    return est.vec if isinstance(est, GazeFeat) else None


def validate(mapper: Mapper, data: CalibrationData) -> dict[int, float]:
    """Error en pixeles por punto de validacion aceptado (indice -> error)."""
    idx, X, Y, _ = aggregate_points(data)
    if not idx:
        return {}
    errors = np.linalg.norm(mapper.predict(X) - Y, axis=1)
    return {i: float(e) for i, e in zip(idx, errors)}
