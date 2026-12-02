"""Reprocesar una calibracion con otro estimador, sobre los mismos frames.

Necesita la grabacion de frames de la corrida (--record): sus timestamps de
captura coinciden con los de la calibracion, asi que cada ventana de recoleccion
se puede reconstruir exactamente.

Se mantienen las ventanas y que intento se acepto en cada punto: la secuencia de
puntos que vio el usuario dependio de esas decisiones, y volver a correr la sesion
con otro estimador cambiaria los reintentos y ya no corresponderia a lo que miro.
Lo unico que cambia es el feature de cada muestra.
"""

from __future__ import annotations

from collections.abc import Iterable

from gaze_tracker.calibration.session import Attempt, CalibrationData, PointRecord, SessionConfig
from gaze_tracker.core.types import Detection, FaceObs, GazeFeat
from gaze_tracker.estimation.base import Estimator

NO_SAMPLES = "sin muestras validas con este estimador"


def reestimate(
    data: CalibrationData,
    detections: Iterable[tuple[float, Detection]],
    estimator: Estimator,
    session_cfg: SessionConfig | None = None,
) -> CalibrationData:
    """Mismos puntos e intentos, con las muestras recalculadas por `estimator`.

    detections: (t de captura, FaceObs | Invalid) de toda la grabacion.
    session_cfg: la de la calibracion original (por defecto, data.config); define las ventanas.
    Un intento aceptado que con este estimador queda sin muestras validas pasa a rechazado.
    """
    cfg = session_cfg or data.config
    dets = sorted(detections, key=lambda d: d[0])
    points = []
    for rec in data.points:
        attempts = []
        for att in rec.attempts:
            new = Attempt(t_start=att.t_start, accepted=att.accepted, reason=att.reason)
            for t, det in dets:
                # Misma cuenta que CalibrationSession.step (elapsed = t - t_start): con
                # `t >= t_start + settle` el redondeo puede mover un frame de borde.
                elapsed = t - att.t_start
                if elapsed < cfg.settle_s:
                    continue
                if elapsed >= cfg.settle_s + cfg.collect_s:
                    break
                est = estimator(det) if isinstance(det, FaceObs) else det
                if isinstance(est, GazeFeat):
                    new.samples.append((t, est.vec))
                else:
                    new.n_invalid += 1
            if new.accepted and not new.samples:
                new.accepted, new.reason = False, NO_SAMPLES
            attempts.append(new)
        points.append(PointRecord(index=rec.index, target=rec.target, attempts=attempts))
    return CalibrationData(points=points, config=data.config)
