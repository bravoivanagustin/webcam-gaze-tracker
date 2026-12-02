"""Composition root: el unico lugar que decide que implementaciones concretas se usan.

Uso:  uv run gaze-tracker --profile casa [--calibration latest]
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from functools import partial

from gaze_tracker.app.config import AppConfig, parse_args
from gaze_tracker.app.loop import run
from gaze_tracker.app.modes import Context, initial_mode
from gaze_tracker.app.store import ArtifactStore
from gaze_tracker.control.glide import CursorGlide
from gaze_tracker.control.inputs import GlobalInput, win_cursor_pos
from gaze_tracker.control.magic import MagicPointer
from gaze_tracker.control.screen import WindowsScreen
from gaze_tracker.control.windows_mouse import WindowsMouse
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.estimation.registry import build_estimator
from gaze_tracker.filtering.fixation import FixationFilter
from gaze_tracker.filtering.one_euro import OneEuroFilter
from gaze_tracker.mapping.poly import PolyMapper
from gaze_tracker.sources.camera import CameraSource
from gaze_tracker.sources.recording import RecordingSource
from gaze_tracker.ui.presenter import Presenter


def filter_factory(cfg: AppConfig):
    """Fabrica del filtro de USANDO segun la config (None: sin filtro)."""
    if not cfg.use_filter:
        return None
    if cfg.filter_kind == "fijacion":
        return partial(FixationFilter, cfg.fixation)
    return partial(OneEuroFilter, cfg.filter)


def cursor_factory(cfg: AppConfig, screen_size: tuple[int, int]):
    """Fabrica del movimiento del cursor segun --pointer (None: sin control)."""
    if not cfg.control:
        return None
    if cfg.pointer == "mouse":
        return partial(MagicPointer, cfg.magic, screen_size, cursor_pos=win_cursor_pos)
    return partial(CursorGlide, cfg.glide, screen_size)


CONTROL_HELP = {
    "mirada": "la mirada mueve el cursor; Ctrl derecho = clic (mantenido arrastra)",
    "mouse": "mové el mouse y el cursor salta a donde mirás; el clic es el del mouse",
    "zoom": "Ctrl derecho amplía donde mirás; mirá el objetivo y Ctrl derecho de nuevo = clic",
}


def build_and_run(cfg: AppConfig) -> None:
    # ExitStack: pase lo que pase (salida normal o excepcion), se cierra todo lo abierto.
    with ExitStack() as stack:
        # El presentador primero: declara DPI awareness antes de que exista cualquier ventana.
        presenter = stack.enter_context(Presenter(cfg.presenter))
        camera = stack.enter_context(CameraSource(cfg.camera))
        detector = stack.enter_context(MediaPipeDetector(cfg.detector))
        estimator = build_estimator(cfg.estimator)

        # --record: los frames se graban con sus timestamps de captura. Las calibraciones
        # anotan la carpeta, asi se pueden reprocesar con otro estimador sobre los mismos frames.
        source, recording = camera, None
        if cfg.record:
            recording = cfg.recordings_root / datetime.now().strftime("%Y%m%d-%H%M%S")
            source = stack.enter_context(
                RecordingSource(
                    camera,
                    recording,
                    meta={
                        "screen_size": list(presenter.screen_size),
                        "estimator": cfg.estimator,
                        "profile": cfg.profile,
                    },
                )
            )
            print(f"grabando frames en {recording}")

        store = ArtifactStore(
            cfg,
            estimator_id=estimator.estimator_id,
            noise_ref=estimator.noise_ref,
            camera_actual=camera.actual,
            recording=recording,
        )
        ctx = Context(
            screen_size=presenter.screen_size,
            layout=cfg.layout,
            session=cfg.session,
            noise_ref=estimator.noise_ref,
            fit=cfg.fit,
            mapper_factory=partial(PolyMapper, cfg.mapper),
            # Modelo rigido para detectar puntos incoherentes: el polinomico tiene flexibilidad
            # para doblarse hacia el punto malo y esconderlo.
            outlier_factory=partial(PolyMapper, replace(cfg.mapper, degree=1)),
            store=store,
            clock=datetime.now,
            message_s=cfg.message_s,
            validate=cfg.validate,
            diagnostic=cfg.diagnostic,
            filter_factory=filter_factory(cfg),
            cursor_factory=cursor_factory(cfg, presenter.screen_size),
            zoom=cfg.zoom if cfg.control and cfg.pointer == "zoom" else None,
            grab_screen=WindowsScreen().grab if cfg.control and cfg.pointer == "zoom" else None,
        )
        inputs = mouse = None
        if cfg.control:
            # Con mirada + mouse se va a las esquinas a proposito: solo F9 pausa.
            input_cfg = (
                replace(cfg.inputs, corner_px=None) if cfg.pointer == "mouse" else cfg.inputs
            )
            inputs, mouse = GlobalInput(input_cfg, presenter.screen_size), WindowsMouse()
            pause = "F9" if cfg.pointer == "mouse" else "F9 o mouse a una esquina"
            print(
                f"control del cursor ({cfg.pointer}): {CONTROL_HELP[cfg.pointer]}; {pause} = pausa"
            )
        stats = run(
            source,
            detector,
            estimator,
            presenter,
            initial_mode(ctx, cfg.calibration),
            inputs=inputs,
            mouse=mouse,
        )

    print(stats.summary())


def main(argv: list[str] | None = None) -> None:
    build_and_run(parse_args(argv))


if __name__ == "__main__":
    main()
