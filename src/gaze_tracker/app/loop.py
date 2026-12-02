"""El loop unico del sistema.

Recibe todas las piezas ya construidas: asi se puede correr con piezas reales o
falsas. Lo unico que arma es la etapa de estimacion (app/stages.py): sincronica, o
encadenada un frame atras si el estimador lo pide (una CNN en serie con la deteccion no
entra en un frame). La unica tecla que maneja directamente es salir, porque es igual en
todos los modos; el resto la interpreta el modo actual.

Con control del cursor (--control) recibe ademas las teclas globales (`inputs`,
control/inputs.py) y el actuador del mouse (`mouse`, control/windows_mouse.py): junta
los eventos globales con la tecla de la ventana, ejecuta el CursorCommand de cada vuelta
y, pase lo que pase, suelta el boton al terminar.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from gaze_tracker.app.modes import Mode
from gaze_tracker.app.stages import make_stage
from gaze_tracker.core.types import GazeFeat

QUIT_KEYS = {"q", "esc"}


@dataclass
class RunStats:
    """Estadisticas simples de la corrida: frames, invalidos, tiempos de deteccion y latencia."""

    n_frames: int = 0
    n_invalid: int = 0
    invalid_reasons: dict[str, int] = field(default_factory=dict)
    detect_ms: list[float] = field(default_factory=list)
    latency_ms: list[float] = field(default_factory=list)  # captura del frame mostrado -> pantalla

    def summary(self) -> str:
        if not self.n_frames:
            return "sin frames"
        lines = [
            f"frames: {self.n_frames}, invalidos: {self.n_invalid} "
            f"({100 * self.n_invalid / self.n_frames:.0f}%) {self.invalid_reasons}",
        ]
        for name, values in (("deteccion", self.detect_ms), ("latencia", self.latency_ms)):
            if values:
                p50, p95 = np.percentile(values, [50, 95])
                lines.append(f"{name}: p50 {p50:.1f} ms, p95 {p95:.1f} ms")
        return "\n".join(lines)


def run(
    source,
    detector,
    estimator,
    presenter,
    mode: Mode,
    monotonic: Callable[[], float] = time.monotonic,
    inputs=None,
    mouse=None,
) -> RunStats:
    """Corre hasta que la fuente se termina o se aprieta una tecla de salida."""
    stats = RunStats()
    # La etapa decide que hacer con lo invalido del detector: el estimador solo ve caras validas.
    stage = make_stage(estimator)
    try:
        while True:
            frame = source.read()
            if frame is None:
                break

            t0 = time.perf_counter()
            det = detector(frame)
            stats.detect_ms.append((time.perf_counter() - t0) * 1000)

            # Encadenada: est es la del frame anterior, con su propio t de captura.
            est = stage(det)

            key = presenter.poll_key()
            if inputs is not None:
                # Un evento global gana: perder un clic_up dejaria el boton apretado; una
                # tecla de la ventana en la misma vuelta se pierde (se vuelve a apretar).
                key = inputs.poll() or key
            if key in QUIT_KEYS:
                break
            if est is None:
                continue  # primera vuelta de la etapa encadenada: todavia no hay estimacion

            if not isinstance(est, GazeFeat):
                stats.n_invalid += 1
                stats.invalid_reasons[est.reason] = stats.invalid_reasons.get(est.reason, 0) + 1

            step = mode.step(est, key)
            presenter.show(step.view)
            if step.cursor is not None and mouse is not None:
                mouse.apply(step.cursor)
            # Desde la captura del frame que se muestra (no del ultimo leido): incluye el retraso de la etapa.
            stats.latency_ms.append((monotonic() - est.t) * 1000)
            stats.n_frames += 1

            if step.next is not None:
                mode = step.next
    finally:
        stage.close()
        if mouse is not None:
            mouse.release()
    return stats
