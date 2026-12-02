"""Usuario simulado: devuelve features crudos como si mirara la pantalla.

Herramienta de desarrollo (tests de integracion, evaluacion, orquestador).
Tiene reaccion, sacada, ruido y parpadeos. No mira el reloj: el tiempo llega
como argumento.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gaze_tracker.core.types import FaceObs, Invalid
from gaze_tracker.estimation.iris_eye_frame import EYE_1, EYE_2, N_LANDMARKS

Target = tuple[float, float]

# Cara sintetica de sample_face: frontal, ojos horizontales (como en test_iris_eye_frame.py).
# Con ojos horizontales el sistema del ojo coincide con el de la imagen.
FACE_EYE_WIDTH_PX = 60.0
FACE_EYE_CENTERS_PX = ((500.0, 400.0), (700.0, 400.0))  # ojo 1, ojo 2


def true_feature(x: float, y: float, screen: tuple[int, int] = (1920, 1080)) -> np.ndarray:
    """Feature por ojo (x1, y1, x2, y2) al mirar el pixel (x, y)."""
    W, H = screen
    u, v = x / W - 0.5, y / H - 0.5
    fx = 0.1 * u + 0.02 * u * abs(u)  # levemente no lineal hacia los bordes
    fy = 0.05 * v + 0.01 * v**2 + 0.005 * u * v
    cross = 0.3 * fx  # crosstalk x -> y, opuesto en cada ojo
    return np.array([fx + 0.02, fy + cross - 0.01, fx - 0.02, fy - cross + 0.01])


@dataclass(frozen=True)
class SimUserConfig:
    screen: tuple[int, int] = (1920, 1080)
    noise: tuple[float, float] = (0.003, 0.0015)  # std por muestra (x, y), por ojo
    reaction_s: float = 0.20  # demora hasta iniciar la sacada
    saccade_s: float = 0.05  # duracion de la sacada
    blink_prob: float = 0.0  # prob. de frame invalido (None / Invalid)
    seed: int = 0


class SimulatedUser:
    def __init__(self, cfg: SimUserConfig = SimUserConfig()):
        self.cfg = cfg
        self._rng = np.random.default_rng(cfg.seed)
        center = (cfg.screen[0] / 2, cfg.screen[1] / 2)  # arranca mirando el centro
        self._from = np.array(center, dtype=float)
        self._goal = self._from.copy()
        self._t_change = float("-inf")
        self._wrong: dict[Target, Target] = {}
        nx, ny = cfg.noise
        self._noise = np.array([nx, ny, nx, ny])

    def look_at(self, target: Target, t: float) -> None:
        """El estimulo cambio en t: el usuario reacciona hacia target."""
        self._from = self._gaze(t)
        key = (float(target[0]), float(target[1]))
        self._goal = np.array(self._wrong.get(key, key), dtype=float)
        self._t_change = t

    def sample(self, t: float) -> np.ndarray | None:
        """Feature crudo (x1, y1, x2, y2) en t, o None si parpadea."""
        return self._draw(t)

    def sample_face(self, t: float) -> FaceObs | Invalid:
        """Cara sintetica en t, o Invalid si parpadea.

        Los landmarks estan armados para que IrisEyeFrameEstimator devuelva el
        mismo feature que sample(t) (mismo consumo del RNG).
        """
        feat = self._draw(t)
        if feat is None:
            return Invalid(t, "parpadeo (simulado)")
        pts = np.zeros((N_LANDMARKS, 2))
        w = FACE_EYE_WIDTH_PX
        for (a, b, iris), center, f in zip(
            (EYE_1, EYE_2), FACE_EYE_CENTERS_PX, (feat[:2], feat[2:])
        ):
            c = np.array(center)
            pts[a] = c - (w / 2, 0.0)
            pts[b] = c + (w / 2, 0.0)
            pts[iris] = c + f * w
        return FaceObs(t=t, landmarks=pts)

    def set_wrong_fixation(self, target: Target, actual: Target) -> None:
        """Cuando le muestren `target`, mira fijo `actual` (fijacion equivocada)."""
        self._wrong[(float(target[0]), float(target[1]))] = (float(actual[0]), float(actual[1]))

    # ----------------------------------------------------------------------

    def _draw(self, t: float) -> np.ndarray | None:
        # Se sortean siempre ambos para que el consumo del RNG no dependa del resultado.
        blink = self._rng.random() < self.cfg.blink_prob
        noise = self._rng.normal(0, self._noise)
        if blink:
            return None
        return true_feature(*self._gaze(t), screen=self.cfg.screen) + noise

    def _gaze(self, t: float) -> np.ndarray:
        """Posicion de la mirada en pixeles: quieta, reaccion, sacada lineal."""
        start = self._t_change + self.cfg.reaction_s
        if t <= start:
            return self._from.copy()
        a = min(1.0, (t - start) / self.cfg.saccade_s)
        return self._from + a * (self._goal - self._from)
