"""Modos del sistema (patron State).

Cada modo recibe lo que paso en este frame (la estimacion y la tecla) y devuelve
que mostrar y, si corresponde, a que modo pasar. No hay loop ni reloj aca: el
tiempo llega en est.t y la hora de pared (para seeds y fechas) via ctx.clock.

    INICIO --> LISTO --espacio--> CALIBRANDO --> AJUSTANDO --exito--> VALIDANDO --> USANDO <--> PAUSADO
                 ^                                   |                      |            |
                 +------------- falla ---------------+---------- c ---------+---- c -----+

En modo diagnostico, una calibracion imprecisa no vuelve a LISTO: se guarda marcada
como "imprecisa" y se valida igual. Sin validacion (--no-validation), AJUSTANDO va
directo a USANDO.

Con control del cursor (--control), USANDO mueve el mouse real: devuelve
un CursorCommand ademas de la vista, y oculta la ventana (HiddenView) una vez que expira
el mensaje de entrada. Las teclas globales llegan como eventos ("clic_down", "clic_up",
"pausa"; control/inputs.py), igual que las de la ventana.

Correccion del corrimiento (la mirada se corre entre la calibracion y el uso): desde
USANDO, `r` o F8 ("corregir") pasan a CORRIGIENDO: un punto en el centro, y el
desplazamiento entre la prediccion y el punto se suma desde ahi a todo lo que predice el
mapper. Desde PAUSADO, `v` revalida la calibracion actual (con la correccion vigente)
para medir el error en uso, y `r` corrige.
Ambas cosas se guardan en la calibracion (`uso/`).

Clic con zoom (--pointer zoom): en USANDO, el primer toque de la tecla de
clic captura la zona alrededor de la mirada y pasa a AMPLIANDO, que la muestra ampliada a
pantalla completa. Ahi el segundo toque oculta la ventana y aprieta el boton en el punto
real que se miraba; al soltar la tecla, USANDO suelta el boton. "pausa" cancela.
(Mirada + mouse, --pointer mouse, no cambia los modos: es otro CursorMotion.)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Protocol

import numpy as np

from gaze_tracker.calibration.fit import (
    CalibrationFitError,
    FitConfig,
    aggregate_points,
    fit_calibration,
)
from gaze_tracker.calibration.layout import LayoutConfig, calibration_points, validation_points
from gaze_tracker.calibration.session import CalibrationData, CalibrationSession, SessionConfig
from gaze_tracker.control.commands import CursorCommand
from gaze_tracker.control.inputs import CLICK_DOWN, CLICK_UP, CORRECT, PAUSE
from gaze_tracker.control.zoom import Rect, ZoomConfig, zoom_rect, zoom_to_screen
from gaze_tracker.core.types import Estimation, GazeFeat
from gaze_tracker.eval.validation import ValidationReport, validation_report
from gaze_tracker.mapping.base import Mapper
from gaze_tracker.mapping.offset import OffsetMapper
from gaze_tracker.ui.views import (
    CalibrationView,
    GazeView,
    HiddenView,
    MessageView,
    View,
    ZoomView,
)

READY_TEXT = "Mira cada punto hasta que desaparezca. Espacio para empezar"
PAUSED_TEXT = "Pausado. Espacio: seguir, r: corregir, v: revalidar, c: recalibrar"
PAUSED_CONTROL_TEXT = (
    "Pausado. F9 o espacio: seguir, r: corregir, v: revalidar, c: recalibrar, q: salir"
)
CORRECTING_TEXT = "Correccion: mira el punto"
# La correccion se pide con una tecla (F8, r): la mirada suele estar en el teclado y tarda en
# volver al punto. Con 0.4 s de asentamiento se median desplazamientos de 240-570 px en y.
CORRECTION_SETTLE_S = 1.5
# Un desplazamiento mayor es casi seguro un error de medicion (la validacion da ~60 px):
# no se aplica.
CORRECTION_MAX_OFFSET_PX = 250.0
ZOOM_TEXT = "Mira el objetivo. Ctrl derecho: clic, F9: cancelar"
VALIDATION_INTRO_S = 1.5
VALIDATION_MESSAGE_S = 5.0  # minimo que dura el mensaje con el resultado de la validacion
STATUS_OK = "ok"
STATUS_IMPRECISE = "imprecisa"


# --------------------------------------------------------------------------
# Contratos y contexto compartido
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    view: View
    next: Mode | None = None
    cursor: CursorCommand | None = None  # solo con control del cursor: lo ejecuta el loop


class Mode(Protocol):
    def step(self, est: Estimation, key: str | None) -> Step: ...


class PointFilter(Protocol):
    def step(self, point: tuple[float, float] | None, t: float) -> tuple[float, float] | None: ...


class CursorMotion(Protocol):
    """Punto filtrado -> posicion del cursor real (control/glide.py, control/magic.py)."""

    def step(self, point: tuple[float, float] | None, t: float) -> tuple[int, int] | None: ...


class CalibrationLoadError(Exception):
    """No se pudo cargar la calibracion pedida (no existe o es incompatible)."""


class CalibrationStore(Protocol):
    def save(
        self,
        result,
        data: CalibrationData,
        *,
        screen_size: tuple[int, int],
        created_at: datetime,
        layout_seed: int,
        status: str = STATUS_OK,
    ) -> str:
        """Guarda y devuelve una referencia a la calibracion. status: "ok" o "imprecisa"."""
        ...

    def add_validation(self, ref: str, report: ValidationReport, data: CalibrationData) -> None:
        """Agrega la validacion (y sus muestras crudas) a una calibracion ya guardada."""
        ...

    def save_failed(
        self,
        data: CalibrationData,
        error: CalibrationFitError,
        *,
        screen_size: tuple[int, int],
        created_at: datetime,
        layout_seed: int,
    ) -> str:
        """Guarda una calibracion que no paso el ajuste (para diagnosticarla). Devuelve un nombre legible."""
        ...

    def load(self, ref: str, *, screen_size: tuple[int, int]) -> tuple[Mapper, str]:
        """ref: 'latest' o una ruta. Devuelve (mapper, nombre). Lanza CalibrationLoadError."""
        ...

    def add_correction(
        self,
        ref: str,
        *,
        created_at: datetime,
        target: tuple[float, float],
        offset: tuple[float, float],
        previous_offset: tuple[float, float],
        data: CalibrationData,
    ) -> None:
        """Agrega a la calibracion una correccion de un punto."""
        ...

    def add_revalidation(
        self,
        ref: str,
        report: ValidationReport,
        data: CalibrationData,
        *,
        created_at: datetime,
        offset: tuple[float, float],
    ) -> None:
        """Agrega a la calibracion una revalidacion hecha durante el uso."""
        ...


@dataclass
class Context:
    """Dependencias que comparten los modos. Lo arma el composition root."""

    screen_size: tuple[int, int]
    layout: LayoutConfig
    session: SessionConfig
    noise_ref: tuple[float, ...]  # del estimador: escala de los umbrales de la sesion
    fit: FitConfig
    mapper_factory: Callable[[], Mapper]
    outlier_factory: Callable[[], Mapper]
    store: CalibrationStore
    clock: Callable[[], datetime]
    message_s: float = 2.5
    validate: bool = True  # validar despues de cada calibracion (--no-validation lo apaga)
    diagnostic: bool = (
        False  # guardar y validar tambien las calibraciones imprecisas (--diagnostic)
    )
    # Filtro del punto en USANDO; None: sin filtro (--no-filter).
    # La calibracion y la validacion usan siempre los features crudos.
    filter_factory: Callable[[], PointFilter] | None = None
    # Control del cursor real en USANDO; None: solo se dibuja el punto.
    cursor_factory: Callable[[], CursorMotion] | None = None
    # Clic con zoom: None, clic directo. grab_screen captura una zona de la
    # pantalla (control/screen.py); solo se usa con zoom.
    zoom: ZoomConfig | None = None
    grab_screen: Callable[[Rect], np.ndarray] | None = None

    def new_seed(self) -> int:
        """Seed nueva por calibracion: distinto orden cada vez, reproducible porque se guarda."""
        return int(self.clock().timestamp() * 1_000_000) % 2**32


# --------------------------------------------------------------------------
# Modos
# --------------------------------------------------------------------------


def initial_mode(ctx: Context, calibration_ref: str | None) -> Mode:
    """Por defecto calibrar; con una referencia, intentar cargarla."""
    if calibration_ref is None:
        return ReadyMode(ctx)
    try:
        mapper, name = ctx.store.load(calibration_ref, screen_size=ctx.screen_size)
    except CalibrationLoadError as e:
        return ReadyMode(ctx, message=f"No se pudo cargar la calibracion: {e}")
    return UsingMode(ctx, mapper, message=f"Calibracion cargada: {name}", store_ref=name)


class ReadyMode:
    """Espera a que el usuario este listo. Muestra un motivo si viene de una falla."""

    def __init__(self, ctx: Context, message: str | None = None):
        self.ctx = ctx
        self.message = message

    def step(self, est: Estimation, key: str | None) -> Step:
        text = f"{self.message}. Espacio para reintentar" if self.message else READY_TEXT
        if key == "space":
            return Step(MessageView(text), next=CalibratingMode(self.ctx))
        return Step(MessageView(text))


class CalibratingMode:
    """Avanza la sesion de calibracion. El espacio se ignora: no se pausa a mitad."""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.seed = ctx.new_seed()
        layout = replace(ctx.layout, seed=self.seed)
        self.session = CalibrationSession(
            calibration_points(*ctx.screen_size, layout), ctx.noise_ref, ctx.session
        )

    def step(self, est: Estimation, key: str | None) -> Step:
        if key == "c":
            restarted = CalibratingMode(self.ctx)
            return Step(MessageView("Reiniciando calibracion"), next=restarted)

        feat = est.vec if isinstance(est, GazeFeat) else None
        cmd = self.session.step(feat, est.t)
        view = CalibrationView(cmd)
        if self.session.done:
            return Step(view, next=FittingMode(self.ctx, self.session.result(), self.seed))
        return Step(view)


class FittingMode:
    """Instantaneo: ajusta en el primer frame y decide a donde ir."""

    def __init__(self, ctx: Context, data: CalibrationData, seed: int):
        self.ctx = ctx
        self.data = data
        self.seed = seed

    def step(self, est: Estimation, key: str | None) -> Step:
        # En diagnostico, una calibracion imprecisa se informa en vez de rechazarse.
        cfg = replace(self.ctx.fit, enforce_quality=not self.ctx.diagnostic)
        try:
            result = fit_calibration(
                self.data,
                self.ctx.mapper_factory,
                outlier_factory=self.ctx.outlier_factory,
                cfg=cfg,
            )
        except CalibrationFitError as e:
            # Se guarda igual (sin mapper) para poder diagnosticar por que fallo.
            name = self.ctx.store.save_failed(
                self.data,
                e,
                screen_size=self.ctx.screen_size,
                created_at=self.ctx.clock(),
                layout_seed=self.seed,
            )
            return Step(
                MessageView("Calibracion fallida"),
                next=ReadyMode(self.ctx, message=f"Calibracion fallida ({name}):\n{e}"),
            )

        imprecise = result.report.quality_failure is not None
        ref = self.ctx.store.save(
            result,
            self.data,
            screen_size=self.ctx.screen_size,
            created_at=self.ctx.clock(),
            layout_seed=self.seed,
            status=STATUS_IMPRECISE if imprecise else STATUS_OK,
        )
        if self.ctx.validate:
            mode = ValidatingMode(self.ctx, result.mapper, result.report, ref, imprecise)
            return Step(MessageView(mode.intro_text), next=mode)
        msg = f"Calibracion OK, error estimado ~{result.report.loo_median_px:.0f} px"
        if imprecise:
            msg = "IMPRECISA (diagnóstico) · " + msg
        return Step(
            MessageView(msg), next=UsingMode(self.ctx, result.mapper, message=msg, store_ref=ref)
        )


class ValidatingMode:
    """Mide el error real: una sesion sobre puntos nuevos (centros de celda) que el
    mapper no uso para ajustarse. La calibracion ya esta guardada; esto le agrega la
    validacion."""

    def __init__(
        self,
        ctx: Context,
        mapper: Mapper,
        fit_report,
        store_ref: str | None,
        imprecise: bool,
        resume: UsingMode | None = None,
    ):
        """Con `resume`, es una revalidacion durante el uso: se guarda en
        `uso/` en vez de como la validacion de la calibracion, y vuelve a ese modo de uso."""
        self.ctx = ctx
        self.resume = resume
        self.mapper = mapper
        self.fit_report = fit_report
        self.store_ref = store_ref
        self.imprecise = imprecise
        layout = replace(ctx.layout, seed=ctx.new_seed())
        points = validation_points(*ctx.screen_size, layout)
        self.session = CalibrationSession(points, ctx.noise_ref, ctx.session)
        self.intro_text = (
            f"Validación: mirá {len(points)} puntos más"
            if resume is None
            else f"Revalidación: mirá {len(points)} puntos"
        )
        self._intro_until: float | None = None  # se fija con el t del primer frame

    def step(self, est: Estimation, key: str | None) -> Step:
        if key == "c":  # la calibracion ya quedo guardada, sin validacion
            return Step(MessageView(READY_TEXT), next=ReadyMode(self.ctx))

        if self._intro_until is None:
            self._intro_until = est.t + VALIDATION_INTRO_S
        if est.t < self._intro_until:
            return Step(MessageView(self.intro_text))

        feat = est.vec if isinstance(est, GazeFeat) else None
        cmd = self.session.step(feat, est.t)
        if not self.session.done:
            return Step(CalibrationView(cmd))

        data = self.session.result()
        report = validation_report(data, self.mapper)
        if self.resume is not None:
            return self._finish_revalidation(report, data)
        if not report.errors_px:
            msg = "Validación sin puntos válidos"
        else:
            self.ctx.store.add_validation(self.store_ref, report, data)
            msg = (
                f"Validación: {report.median_px:.0f} px (x {report.median_x_px:.0f}, "
                f"y {report.median_y_px:.0f}) · LOO {self.fit_report.loo_median_px:.0f} px"
            )
        if self.imprecise:
            msg = "IMPRECISA (diagnóstico) · " + msg
        using = UsingMode(
            self.ctx,
            self.mapper,
            message=msg,
            message_s=max(self.ctx.message_s, VALIDATION_MESSAGE_S),
            store_ref=self.store_ref,
        )
        return Step(MessageView(msg), next=using)

    def _finish_revalidation(self, report: ValidationReport, data: CalibrationData) -> Step:
        if not report.errors_px:
            msg = "Revalidación sin puntos válidos"
        else:
            if self.store_ref is not None:
                self.ctx.store.add_revalidation(
                    self.store_ref,
                    report,
                    data,
                    created_at=self.ctx.clock(),
                    offset=self.resume.offset,
                )
            msg = (
                f"Revalidación: {report.median_px:.0f} px (x {report.median_x_px:.0f}, "
                f"y {report.median_y_px:.0f})"
            )
        self.resume.show_message(msg, max(self.ctx.message_s, VALIDATION_MESSAGE_S))
        return Step(MessageView(msg), next=self.resume)


class CorrectingMode:
    """Correccion de un punto: una sesion con un solo punto en el centro.
    El desplazamiento es el punto menos la prediccion del mapper base para la mediana del
    feature crudo (como en el ajuste). Reemplaza a la correccion anterior. Si el punto no
    pasa los chequeos de la sesion, o el desplazamiento es inverosimil
    (> CORRECTION_MAX_OFFSET_PX), el modo de uso sigue igual."""

    def __init__(self, ctx: Context, resume: UsingMode):
        self.ctx = ctx
        self.resume = resume
        self.target = (ctx.screen_size[0] / 2, ctx.screen_size[1] / 2)
        session_cfg = replace(ctx.session, settle_s=max(ctx.session.settle_s, CORRECTION_SETTLE_S))
        self.session = CalibrationSession([self.target], ctx.noise_ref, session_cfg)

    def step(self, est: Estimation, key: str | None) -> Step:
        if key == "c":
            return Step(MessageView(READY_TEXT), next=ReadyMode(self.ctx))

        feat = est.vec if isinstance(est, GazeFeat) else None
        cmd = self.session.step(feat, est.t)
        if not self.session.done:
            return Step(CalibrationView(cmd, CORRECTING_TEXT))

        data = self.session.result()
        _, X, _, _ = aggregate_points(data)
        if len(X) == 0:
            attempts = data.points[0].attempts
            reason = attempts[-1].reason if attempts else "sin muestras"
            msg = f"Correccion fallida ({reason}): sigue la anterior"
        else:
            pred = self.resume.mapper.predict(np.asarray(X)[:1])[0]
            offset = (float(self.target[0] - pred[0]), float(self.target[1] - pred[1]))
            if np.hypot(*offset) > CORRECTION_MAX_OFFSET_PX:
                msg = f"Correccion dudosa ({np.hypot(*offset):.0f} px): sigue la anterior, repeti"
                self.resume.show_message(msg, self.ctx.message_s)
                return Step(MessageView(msg), next=self.resume)
            previous = self.resume.offset
            self.resume.offset = offset
            if self.resume.store_ref is not None:
                self.ctx.store.add_correction(
                    self.resume.store_ref,
                    created_at=self.ctx.clock(),
                    target=self.target,
                    offset=offset,
                    previous_offset=previous,
                    data=data,
                )
            msg = f"Corregido: {offset[0]:+.0f}, {offset[1]:+.0f} px"
        self.resume.show_message(msg, self.ctx.message_s)
        return Step(MessageView(msg), next=self.resume)


class UsingMode:
    """Cada frame valido pasa por el mapper (y el filtro, si hay) y se muestra el punto.
    Con filtro, un frame invalido mantiene el ultimo punto hasta que la ausencia es larga."""

    def __init__(
        self,
        ctx: Context,
        mapper: Mapper,
        message: str | None = None,
        message_s: float | None = None,
        store_ref: str | None = None,
    ):
        self.ctx = ctx
        self.mapper = mapper  # el ajustado en la calibracion (sin correccion)
        self.offset = (0.0, 0.0)  # correccion de un punto vigente
        self.store_ref = store_ref  # calibracion en la que se guardan las correcciones
        self.message = message
        self.message_s = message_s if message_s is not None else ctx.message_s
        self._message_until: float | None = None  # se fija con el t del primer frame
        # Uno por modo de uso: al volver de una pausa larga se reinicia solo (reset_after_s).
        self.filter = ctx.filter_factory() if ctx.filter_factory is not None else None
        self.cursor = ctx.cursor_factory() if ctx.cursor_factory is not None else None
        self.button_down = False
        # Despues de un clic con zoom el cursor queda quieto en el punto elegido hasta soltar.
        self.holding = False

    def step(self, est: Estimation, key: str | None) -> Step:
        if key in ("space", PAUSE):
            text = PAUSED_TEXT if self.cursor is None else PAUSED_CONTROL_TEXT
            return Step(
                MessageView(text), next=PausedMode(self.ctx, resume=self), cursor=self._release()
            )
        if key == "c":
            return Step(MessageView(READY_TEXT), next=ReadyMode(self.ctx), cursor=self._release())
        if key in ("r", CORRECT):
            return Step(
                MessageView(CORRECTING_TEXT),
                next=CorrectingMode(self.ctx, resume=self),
                cursor=self._release(),
            )

        if self.message is not None and self._message_until is None:
            self._message_until = est.t + self.message_s
        message = (
            self.message
            if self._message_until is not None and est.t < self._message_until
            else None
        )

        point = None
        if isinstance(est, GazeFeat):
            x, y = self.current_mapper().predict(est.vec[None, :])[0]
            point = (float(x), float(y))
        if self.filter is not None:
            point = self.filter.step(point, est.t)
        if self.cursor is None:
            return Step(GazeView(point, message))

        # Control: con el mensaje de entrada todavia visible (p. ej. el resultado de la
        # validacion) la ventana tapa la pantalla, asi que el cursor recien se mueve despues.
        if message is not None:
            return Step(GazeView(point, message))
        if key == CLICK_DOWN and not self.button_down and self.ctx.zoom is not None:
            return self._open_zoom(point)
        button = None
        if key == CLICK_DOWN and not self.button_down:
            button, self.button_down = "down", True
        elif key == CLICK_UP and self.button_down:
            button = self._release().button
        position = self.cursor.step(point, est.t)
        if self.holding:
            position = None
        cmd = (
            CursorCommand(position, button) if position is not None or button is not None else None
        )
        return Step(HiddenView(), cursor=cmd)

    def current_mapper(self) -> Mapper:
        """El mapper con la correccion vigente (el base si no hay correccion)."""
        return self.mapper if self.offset == (0.0, 0.0) else OffsetMapper(self.mapper, self.offset)

    def show_message(self, message: str, message_s: float) -> None:
        """Muestra un mensaje al volver a este modo (p. ej. el resultado de una correccion)."""
        self.message, self.message_s, self._message_until = message, message_s, None

    def press_held(self) -> None:
        """El boton quedo apretado en un clic con zoom: el cursor no se mueve hasta soltar."""
        self.button_down = self.holding = True

    def _open_zoom(self, point: tuple[float, float] | None) -> Step:
        if point is None:  # sin mirada no hay zona que ampliar
            return Step(HiddenView())
        rect = zoom_rect(point, self.ctx.screen_size, self.ctx.zoom.factor)
        image = self.ctx.grab_screen(rect)  # con la ventana oculta: la pantalla tal cual
        zooming = ZoomingMode(self.ctx, resume=self, rect=rect, image=image)
        return Step(ZoomView(image, None, ZOOM_TEXT), next=zooming)

    def _release(self) -> CursorCommand | None:
        """Suelta el boton si estaba apretado (al pausar, recalibrar o soltar la tecla)."""
        self.holding = False
        if not self.button_down:
            return None
        self.button_down = False
        return CursorCommand(button="up")


class ZoomingMode:
    """AMPLIANDO: la zona capturada, ampliada a pantalla completa. La mirada
    se mide sobre la vista ampliada, asi su error vale 1/factor en la pantalla real. El
    segundo toque de la tecla de clic aprieta el boton en el punto real; "pausa" cancela."""

    def __init__(self, ctx: Context, resume: UsingMode, rect: Rect, image: np.ndarray):
        self.ctx = ctx
        self.resume = resume
        self.rect = rect
        self.image = image
        # Filtro propio: la mirada salta a la vista ampliada y no tiene que ver con la anterior.
        self.filter = ctx.filter_factory() if ctx.filter_factory is not None else None
        self.point: tuple[float, float] | None = None

    def step(self, est: Estimation, key: str | None) -> Step:
        if key == PAUSE:
            return Step(HiddenView(), next=self.resume)

        point = None
        if isinstance(est, GazeFeat):
            x, y = self.resume.current_mapper().predict(est.vec[None, :])[0]
            point = (float(x), float(y))
        if self.filter is not None:
            point = self.filter.step(point, est.t)
        self.point = point

        if key == CLICK_DOWN and point is not None:
            x, y = zoom_to_screen(point, self.rect, self.ctx.screen_size)
            w, h = self.ctx.screen_size
            target = (min(max(round(x), 0), w - 1), min(max(round(y), 0), h - 1))
            self.resume.press_held()
            # HiddenView primero: el loop oculta la ventana antes de ejecutar el clic.
            return Step(HiddenView(), next=self.resume, cursor=CursorCommand(target, "down"))
        return Step(ZoomView(self.image, point, ZOOM_TEXT))


class PausedMode:
    """No procesa la mirada. Vuelve al mismo modo de uso (mismo mapper)."""

    def __init__(self, ctx: Context, resume: UsingMode):
        self.ctx = ctx
        self.resume = resume

    def step(self, est: Estimation, key: str | None) -> Step:
        text = PAUSED_TEXT if self.resume.cursor is None else PAUSED_CONTROL_TEXT
        if key in ("space", PAUSE):
            return Step(MessageView(text), next=self.resume)
        if key == "c":
            return Step(MessageView(READY_TEXT), next=ReadyMode(self.ctx))
        if key in ("r", CORRECT):
            return Step(
                MessageView(CORRECTING_TEXT), next=CorrectingMode(self.ctx, resume=self.resume)
            )
        if key == "v":
            mode = ValidatingMode(
                self.ctx,
                self.resume.current_mapper(),
                None,
                self.resume.store_ref,
                imprecise=False,
                resume=self.resume,
            )
            return Step(MessageView(mode.intro_text), next=mode)
        return Step(MessageView(text))
