"""Sesion de calibracion: maquina de estados que junta muestras por punto.

No lee la camara, no dibuja y no mira el reloj del sistema. El orquestador
la avanza un paso por frame con step(feature, t) y ella devuelve que mostrar.

Los umbrales de ruido y estabilidad son multiplos del ruido de referencia del
estimador (noise_ref, por dimension): asi no dependen de la escala del feature.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np

Target = tuple[float, float]  # posicion en pixeles de pantalla


# --------------------------------------------------------------------------
# Configuracion y tipos de datos
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionConfig:
    settle_s: float = 0.4  # tiempo de asentamiento (se descarta)
    collect_s: float = 1.0  # tiempo de recoleccion
    min_valid_frac: float = 0.6  # fraccion minima de frames validos
    min_samples: int = 15  # minimo absoluto de muestras validas
    max_mad_noise: float = 2.0  # ruido tolerado (MAD), en multiplos de noise_ref
    max_dev_noise: float = 4.0  # distancia a la mediana para ser inlier, en multiplos de noise_ref
    min_inlier_frac: float = 0.8  # fraccion minima de inliers (detecta mesetas)
    max_attempts: int = 3  # intentos por punto antes de darlo por fallido


class Phase(Enum):
    SETTLING = auto()
    COLLECTING = auto()
    DONE = auto()


@dataclass(frozen=True)
class DisplayCommand:
    """Lo que el presentador tiene que dibujar en este frame."""

    target: Target | None
    phase: Phase
    progress: float  # 0..1 dentro de la fase actual


@dataclass
class Attempt:
    """Un intento de medir un punto: una pasada de asentamiento + recoleccion."""

    t_start: float
    samples: list[tuple[float, np.ndarray]] = field(default_factory=list)
    n_invalid: int = 0
    accepted: bool = False
    reason: str = ""


@dataclass
class PointRecord:
    """Todo lo que paso con un punto, incluidos los intentos rechazados."""

    index: int
    target: Target
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def accepted_attempt(self) -> Attempt | None:
        return next((a for a in self.attempts if a.accepted), None)

    @property
    def status(self) -> str:
        if self.accepted_attempt is not None:
            return "accepted"
        return "failed" if self.attempts else "pending"


@dataclass
class CalibrationData:
    points: list[PointRecord]
    config: SessionConfig


# --------------------------------------------------------------------------
# Sesion
# --------------------------------------------------------------------------


class CalibrationSession:
    def __init__(self, targets: list[Target], noise_ref, config: SessionConfig = SessionConfig()):
        """noise_ref: ruido tipico de fijacion (MAD) por dimension del feature, el que
        declara el estimador. Obligatorio a proposito: un default con la escala de un
        estimador volveria permisivos (o imposibles) los umbrales para otro."""
        if noise_ref is None:
            # Caso tipico: una variante de estimador sin noise_ref medido.
            raise ValueError("el estimador no tiene noise_ref medido: medilo antes de calibrar")
        noise_ref = np.asarray(noise_ref, dtype=float)
        if noise_ref.ndim != 1 or noise_ref.size == 0:
            raise ValueError(
                f"noise_ref debe ser un vector no vacio (un valor por dimension), recibio forma {noise_ref.shape}"
            )
        if not np.all(np.isfinite(noise_ref)) or np.any(noise_ref <= 0):
            raise ValueError(
                f"noise_ref debe tener valores finitos > 0, recibio {noise_ref.tolist()}"
            )
        self.noise_ref = noise_ref
        self.config = config
        self._records = [PointRecord(i, (float(x), float(y))) for i, (x, y) in enumerate(targets)]
        self._queue: deque[int] = deque(range(len(self._records)))  # el frente es el punto actual
        self._current: Attempt | None = None
        self._phase = Phase.SETTLING if self._queue else Phase.DONE

    @property
    def done(self) -> bool:
        return self._phase is Phase.DONE

    def step(self, feat: np.ndarray | None, t: float) -> DisplayCommand:
        """Avanza un frame. feat=None significa frame invalido; t es el timestamp de captura."""
        if self.done:
            return DisplayCommand(None, Phase.DONE, 1.0)
        if feat is not None and np.size(feat) != self.noise_ref.size:
            raise ValueError(
                f"el feature tiene dimension {np.size(feat)} y noise_ref {self.noise_ref.size}: "
                "la sesion se creo con el noise_ref de otro estimador"
            )

        if self._current is None:
            self._current = Attempt(t_start=t)

        cfg = self.config
        elapsed = t - self._current.t_start

        if elapsed < cfg.settle_s:
            self._phase = Phase.SETTLING
            return self._command(elapsed / cfg.settle_s)

        if elapsed < cfg.settle_s + cfg.collect_s:
            self._phase = Phase.COLLECTING
            if feat is None:
                self._current.n_invalid += 1
            else:
                self._current.samples.append((t, np.asarray(feat, dtype=float)))
            return self._command((elapsed - cfg.settle_s) / cfg.collect_s)

        # Se termino la ventana de recoleccion: decidir y pasar al siguiente.
        self._finish_attempt()
        if self.done:
            return DisplayCommand(None, Phase.DONE, 1.0)
        self._current = Attempt(t_start=t)
        self._phase = Phase.SETTLING
        return self._command(0.0)

    def result(self) -> CalibrationData:
        if not self.done:
            raise RuntimeError("La sesion todavia no termino")
        return CalibrationData(points=self._records, config=self.config)

    # ----------------------------------------------------------------------

    def _command(self, progress: float) -> DisplayCommand:
        target = self._records[self._queue[0]].target
        return DisplayCommand(target, self._phase, min(1.0, max(0.0, progress)))

    def _finish_attempt(self) -> None:
        attempt = self._current
        idx = self._queue.popleft()
        record = self._records[idx]

        attempt.accepted, attempt.reason = self._check(attempt)
        record.attempts.append(attempt)

        if not attempt.accepted and len(record.attempts) < self.config.max_attempts:
            self._queue.append(idx)  # reintentar al final de la cola

        self._current = None
        if not self._queue:
            self._phase = Phase.DONE

    def _check(self, attempt: Attempt) -> tuple[bool, str]:
        cfg = self.config
        n_valid = len(attempt.samples)
        n_total = n_valid + attempt.n_invalid

        if n_valid < cfg.min_samples or n_valid < cfg.min_valid_frac * n_total:
            return False, f"pocas muestras validas ({n_valid}/{n_total})"

        X = np.stack([f for _, f in attempt.samples])
        med = np.median(X, axis=0)
        mad = 1.4826 * np.median(np.abs(X - med), axis=0)
        if np.any(mad > cfg.max_mad_noise * self.noise_ref):
            return False, f"ruido alto (MAD={np.round(mad, 4)})"

        # El MAD es robusto: ignora hasta ~50% de contaminacion. Para detectar
        # que miraste a otro lado hace falta contar cuantas muestras estan cerca.
        inliers = np.all(np.abs(X - med) <= cfg.max_dev_noise * self.noise_ref, axis=1)
        if inliers.mean() < cfg.min_inlier_frac:
            return False, f"mirada inestable ({inliers.mean():.0%} de inliers)"

        return True, "ok"
