"""Tests del orquestador: modos aislados y el sistema completo con piezas falsas.

El "mundo falso" une un presentador falso, un detector falso y un usuario
simulado: el usuario mira lo que el presentador muestra, y el detector genera
la cara correspondiente. El estimador es el real. Asi se corre el sistema
completo (inicio, calibracion, ajuste, guardado y uso) sin camara ni pantalla.
"""

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np

from gaze_tracker.app.loop import run
from gaze_tracker.app.modes import (
    PAUSED_TEXT,
    READY_TEXT,
    CalibratingMode,
    CalibrationLoadError,
    Context,
    FittingMode,
    PausedMode,
    ReadyMode,
    UsingMode,
    ValidatingMode,
    initial_mode,
)
from gaze_tracker.calibration.fit import FitConfig
from gaze_tracker.calibration.layout import LayoutConfig
from gaze_tracker.calibration.session import CalibrationSession, SessionConfig
from gaze_tracker.core.types import FaceObs, Frame, GazeFeat, Invalid
from gaze_tracker.estimation.iris_eye_frame import EYE_1, EYE_2, IrisEyeFrameEstimator
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig
from gaze_tracker.ui.views import CalibrationView, GazeView, MessageView

W, H = 1920, 1080
FPS = 30
NOISE_REF = IrisEyeFrameEstimator().noise_ref
NOISE = np.array([0.003, 0.0015, 0.003, 0.0015])


# --------------------------------------------------------------------------
# Piezas falsas
# --------------------------------------------------------------------------


def true_feature(x, y):
    """Misma relacion pantalla -> feature que sim/user.py y tests/test_fit.py."""
    u, v = x / W - 0.5, y / H - 0.5
    fx = 0.1 * u + 0.02 * u * abs(u)
    fy = 0.05 * v + 0.01 * v**2 + 0.005 * u * v
    cross = 0.3 * fx
    return np.array([fx + 0.02, fy + cross - 0.01, fx - 0.02, fy - cross + 0.01])


def face_from_feature(vec, t, width=60.0):
    """Cara sintetica cuyo feature (con IrisEyeFrameEstimator) es exactamente vec."""
    pts = np.zeros((478, 2))
    for (a, b, iris), cx, (fx, fy) in ((EYE_1, 500.0, vec[:2]), (EYE_2, 700.0, vec[2:])):
        pts[a] = (cx - width / 2, 400.0)
        pts[b] = (cx + width / 2, 400.0)
        pts[iris] = (cx + fx * width, 400.0 + fy * width)
    return FaceObs(t=t, landmarks=pts)


class FakeSource:
    def __init__(self, seconds, t0=100.0):
        self.frames = [
            Frame(t=t0 + k / FPS, image=np.zeros((1, 1, 3), np.uint8), index=k)
            for k in range(int(seconds * FPS))
        ]

    def read(self):
        return self.frames.pop(0) if self.frames else None


class World:
    """Presentador + detector falsos unidos por un usuario simulado."""

    def __init__(self, keys=None, use_point=(700.0, 400.0), reaction_s=0.2, seed=0):
        self.keys = keys or {}
        self.use_point = use_point
        self.reaction_s = reaction_s
        self.rng = np.random.default_rng(seed)
        self.views = []
        self.frame_i = 0
        self.gaze = (W / 2, H / 2)
        self._goal, self._t_change, self._t = None, 0.0, 0.0

    # API de presentador
    def poll_key(self):
        return self.keys.get(self.frame_i)

    def show(self, view):
        self.views.append(view)
        goal = None
        if isinstance(view, CalibrationView) and view.cmd.target is not None:
            goal = view.cmd.target
        elif isinstance(view, GazeView):
            goal = self.use_point
        if goal is not None and goal != self._goal:
            self._goal, self._t_change = goal, self._t
        self.frame_i += 1

    # API de detector
    def detect(self, frame):
        self._t = frame.t
        if self._goal is not None and frame.t >= self._t_change + self.reaction_s:
            self.gaze = self._goal
        vec = true_feature(*self.gaze) + self.rng.normal(0, NOISE)
        return face_from_feature(vec, frame.t)


class FakeStore:
    def __init__(self, loadable=None):
        self.saved = []
        self.statuses = []
        self.failed = []
        self.validations = []
        self.loadable = loadable or {}

    def save(self, result, data, *, screen_size, created_at, layout_seed, status="ok"):
        self.saved.append((result, data, layout_seed))
        self.statuses.append(status)
        return f"cal-{len(self.saved)}"

    def add_validation(self, ref, report, data):
        self.validations.append((ref, report, data))

    def save_failed(self, data, error, *, screen_size, created_at, layout_seed):
        self.failed.append((data, error, layout_seed))
        return f"fallida-{len(self.failed)}"

    def load(self, ref, *, screen_size):
        if ref not in self.loadable:
            raise CalibrationLoadError(f"no existe {ref}")
        return self.loadable[ref], ref


class FakeClock:
    def __init__(self):
        self.now = datetime(2026, 10, 6, 15, 0, 0)

    def __call__(self):
        self.now += timedelta(seconds=1)
        return self.now


class ConstMapper:
    def __init__(self, point=(100.0, 200.0)):
        self.point = point

    def predict(self, X):
        return np.tile(self.point, (len(X), 1))


def make_ctx(store=None, **kw):
    ctx = Context(
        screen_size=(W, H),
        layout=LayoutConfig(),
        session=SessionConfig(),
        noise_ref=NOISE_REF,
        fit=FitConfig(),
        mapper_factory=PolyMapper,
        outlier_factory=lambda: PolyMapper(PolyMapperConfig(degree=1)),
        store=store or FakeStore(),
        clock=FakeClock(),
    )
    return replace(ctx, **kw)


def gaze(t, point=(960.0, 540.0)):
    return GazeFeat(t=t, vec=true_feature(*point), estimator_id="iris_eye_frame/v1")


# --------------------------------------------------------------------------
# Sistema completo
# --------------------------------------------------------------------------


def correr(ctx, seconds=45):
    world = World(keys={3: "space"}, use_point=(700.0, 400.0))
    run(
        FakeSource(seconds=seconds),
        world.detect,
        IrisEyeFrameEstimator(),
        world,
        initial_mode(ctx, None),
        monotonic=lambda: 0.0,
    )
    return world


def test_sistema_completo_calibra_valida_y_usa():
    store = FakeStore()
    world = correr(make_ctx(store))

    assert store.statuses == ["ok"]  # se guardo la calibracion
    [(ref, report, data)] = store.validations  # y despues su validacion
    assert ref == "cal-1" and len(data.points) == 4  # 3x3: 4 centros de celda
    assert report.median_px < 40
    assert any(
        isinstance(v, MessageView) and v.text.startswith("Validación: mirá") for v in world.views
    )
    gaze_views = [v for v in world.views if isinstance(v, GazeView)]
    assert gaze_views[0].message.startswith("Validación:")
    # El ultimo segundo: el punto predicho sigue a donde mira el usuario.
    points = np.array([v.point for v in gaze_views[-30:]])
    assert np.linalg.norm(points.mean(axis=0) - [700, 400]) < 40


IMPOSIBLE = FitConfig(max_loo_median_px=0.1)  # ninguna calibracion real pasa este control


def test_imprecisa_en_diagnostico_se_guarda_y_valida():
    store = FakeStore()
    world = correr(make_ctx(store, fit=IMPOSIBLE, diagnostic=True))

    assert store.statuses == ["imprecisa"]
    assert len(store.validations) == 1
    gaze_views = [v for v in world.views if isinstance(v, GazeView)]
    assert gaze_views[0].message.startswith("IMPRECISA")
    assert "Validación:" in gaze_views[0].message


def test_imprecisa_sin_diagnostico_vuelve_a_listo():
    store = FakeStore()
    world = correr(make_ctx(store, fit=IMPOSIBLE), seconds=25)

    assert store.saved == [] and store.validations == []
    assert len(store.failed) == 1  # se guarda como fallida, como hoy
    assert not any(isinstance(v, GazeView) for v in world.views)
    assert any(isinstance(v, MessageView) and "imprecisa" in v.text for v in world.views)


def test_sin_validacion_va_directo_a_usar():
    store = FakeStore()
    world = correr(make_ctx(store, validate=False))

    assert store.statuses == ["ok"] and store.validations == []
    assert not any(
        isinstance(v, MessageView) and v.text.startswith("Validación") for v in world.views
    )
    gaze_views = [v for v in world.views if isinstance(v, GazeView)]
    assert gaze_views[0].message.startswith("Calibracion OK")


def test_c_durante_validacion_vuelve_a_listo():
    store = FakeStore()
    mapper = ConstMapper((960.0, 540.0))
    mode = ValidatingMode(
        make_ctx(store), mapper, fit_report=None, store_ref="cal-1", imprecise=False
    )

    step = mode.step(gaze(0.0), "c")

    assert isinstance(step.next, ReadyMode)
    assert store.validations == []


def test_listo_espera_el_espacio():
    world = World()
    run(
        FakeSource(seconds=2),
        world.detect,
        IrisEyeFrameEstimator(),
        world,
        initial_mode(make_ctx(), None),
        monotonic=lambda: 0.0,
    )

    assert all(v == MessageView(READY_TEXT) for v in world.views)


def test_q_sale_inmediatamente():
    world = World(keys={10: "q"})
    stats = run(
        FakeSource(seconds=5),
        world.detect,
        IrisEyeFrameEstimator(),
        world,
        initial_mode(make_ctx(), None),
        monotonic=lambda: 0.0,
    )

    assert stats.n_frames == 10


def test_invalidos_se_cuentan_por_motivo():
    world = World()

    def detector(frame):
        return Invalid(frame.t, "parpadeo") if frame.index % 3 == 0 else world.detect(frame)

    stats = run(
        FakeSource(seconds=1),
        detector,
        IrisEyeFrameEstimator(),
        world,
        initial_mode(make_ctx(), None),
        monotonic=lambda: 0.0,
    )

    assert stats.invalid_reasons == {"parpadeo": 10}


# --------------------------------------------------------------------------
# Inicio
# --------------------------------------------------------------------------


def test_inicio_sin_referencia_va_a_listo():
    assert isinstance(initial_mode(make_ctx(), None), ReadyMode)


def test_inicio_con_referencia_valida_usa_esa_calibracion():
    mapper = ConstMapper()
    mode = initial_mode(make_ctx(FakeStore(loadable={"latest": mapper})), "latest")

    assert isinstance(mode, UsingMode) and mode.mapper is mapper


def test_inicio_con_referencia_invalida_muestra_el_motivo():
    mode = initial_mode(make_ctx(FakeStore()), "calibrations/casa/vieja")

    assert isinstance(mode, ReadyMode)
    assert "no existe" in mode.message


# --------------------------------------------------------------------------
# Calibracion y ajuste
# --------------------------------------------------------------------------


def test_espacio_no_pausa_la_calibracion():
    step = CalibratingMode(make_ctx()).step(gaze(0.0), "space")

    assert step.next is None
    assert isinstance(step.view, CalibrationView)


def test_c_reinicia_la_calibracion_con_seed_nueva():
    mode = CalibratingMode(make_ctx())
    step = mode.step(gaze(0.0), "c")

    assert isinstance(step.next, CalibratingMode)
    assert step.next.seed != mode.seed


def _sesion_fallida():
    # Una sesion donde todos los frames son invalidos: todos los puntos fallan.
    session = CalibrationSession([(100, 100), (900, 500), (1800, 1000)], NOISE_REF)
    t = 0.0
    while not session.done:
        session.step(None, t)
        t += 1 / FPS
    return session.result(), t


def test_calibracion_fallida_vuelve_a_listo_con_el_motivo():
    data, t = _sesion_fallida()
    store = FakeStore()

    step = FittingMode(make_ctx(store), data, seed=1).step(Invalid(t, "x"), None)

    assert isinstance(step.next, ReadyMode)
    assert "pocos puntos" in step.next.message
    assert store.saved == []


def test_calibracion_fallida_se_guarda_en_el_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # si algo escribiera en disco por su cuenta, apareceria aca
    data, t = _sesion_fallida()
    store = FakeStore()

    step = FittingMode(make_ctx(store), data, seed=7).step(Invalid(t, "x"), None)

    [(saved_data, error, seed)] = store.failed
    assert saved_data is data and seed == 7
    assert "pocos puntos" in str(error)
    assert "fallida-1" in step.next.message  # el usuario ve donde quedo guardada
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------
# Uso y pausa
# --------------------------------------------------------------------------


def test_invalido_en_uso_no_muestra_punto():
    step = UsingMode(make_ctx(), ConstMapper()).step(Invalid(1.0, "parpadeo"), None)

    assert step.view == GazeView(point=None, message=None)


def test_el_mensaje_expira():
    mode = UsingMode(make_ctx(), ConstMapper(), message="hola")  # message_s = 2.5

    assert mode.step(gaze(10.0), None).view.message == "hola"
    assert mode.step(gaze(12.0), None).view.message == "hola"
    assert mode.step(gaze(12.6), None).view.message is None


def test_pausa_y_reanuda_con_el_mismo_mapper():
    using = UsingMode(make_ctx(), ConstMapper())
    paused = using.step(gaze(1.0), "space").next

    assert isinstance(paused, PausedMode)
    assert paused.step(gaze(2.0), None).view == MessageView(PAUSED_TEXT)
    assert paused.step(gaze(3.0), "space").next is using


def test_c_desde_uso_va_a_listo():
    step = UsingMode(make_ctx(), ConstMapper()).step(gaze(1.0), "c")

    assert isinstance(step.next, ReadyMode)


def test_calibracion_usa_el_noise_ref_del_contexto():
    ctx = replace(make_ctx(), noise_ref=(0.01, 0.02, 0.03, 0.04))
    mode = CalibratingMode(ctx)
    np.testing.assert_array_equal(mode.session.noise_ref, ctx.noise_ref)


# --------------------------------------------------------------------------
# Filtro y estimacion encadenada
# --------------------------------------------------------------------------


class RecordingFilter:
    """Filtro falso: anota lo que recibe y mantiene el ultimo punto ante None."""

    def __init__(self):
        self.calls = []
        self.last = None

    def step(self, point, t):
        self.calls.append((point, t))
        if point is not None:
            self.last = point
        return self.last


def test_en_uso_el_punto_pasa_por_el_filtro_con_el_t_de_la_estimacion():
    filt = RecordingFilter()
    mode = UsingMode(make_ctx(filter_factory=lambda: filt), ConstMapper((100.0, 200.0)))

    assert mode.step(gaze(1.0), None).view.point == (100.0, 200.0)
    # Con filtro, un invalido mantiene el ultimo punto (lo decide el filtro).
    assert mode.step(Invalid(1.1, "parpadeo"), None).view.point == (100.0, 200.0)
    assert filt.calls == [((100.0, 200.0), 1.0), (None, 1.1)]


def test_cada_modo_de_uso_tiene_su_propio_filtro():
    made = []
    ctx = make_ctx(filter_factory=lambda: made.append(RecordingFilter()) or made[-1])

    UsingMode(ctx, ConstMapper())
    UsingMode(ctx, ConstMapper())

    assert len(made) == 2 and made[0] is not made[1]


class PipelinedIris(IrisEyeFrameEstimator):
    """El estimador geometrico, pero pidiendo la etapa encadenada."""

    pipelined = True


def test_sistema_completo_con_estimacion_encadenada():
    # Un frame de retraso no rompe la calibracion, la validacion ni el uso.
    store = FakeStore()
    world = World(keys={3: "space"}, use_point=(700.0, 400.0))
    stats = run(
        FakeSource(seconds=45),
        world.detect,
        PipelinedIris(),
        world,
        initial_mode(make_ctx(store), None),
        monotonic=lambda: 0.0,
    )

    assert store.statuses == ["ok"] and len(store.validations) == 1
    assert stats.n_frames == 45 * FPS - 1  # la primera vuelta no llega a los modos
    gaze_views = [v for v in world.views if isinstance(v, GazeView)]
    points = np.array([v.point for v in gaze_views[-30:]])
    assert np.linalg.norm(points.mean(axis=0) - [700, 400]) < 40


def test_la_latencia_se_mide_desde_la_captura_del_frame_mostrado():
    world = World(keys={})
    stats = run(
        FakeSource(seconds=1, t0=100.0),
        world.detect,
        PipelinedIris(),
        world,
        initial_mode(make_ctx(), None),
        monotonic=lambda: 101.0,
    )

    # Encadenada: cada vuelta muestra el frame anterior, 1/FPS mas viejo que el leido.
    # La primera vuelta no muestra nada (todavia no hay estimacion) y no se mide.
    first_frames = 100.0 + np.arange(int(FPS)) / FPS
    expected = (101.0 - first_frames[:-1]) * 1000
    np.testing.assert_allclose(stats.latency_ms, expected)


def test_arrancar_en_uso_con_filtro_y_estimacion_encadenada():
    # El caso de `--calibration latest` con la CNN: el primer frame llega directo al
    # filtro, que exige t estrictamente creciente. Ningun frame puede salir dos veces.
    from gaze_tracker.filtering.one_euro import OneEuroFilter

    ctx = make_ctx(
        FakeStore(loadable={"latest": ConstMapper((700.0, 400.0))}), filter_factory=OneEuroFilter
    )
    world = World(keys={})
    run(
        FakeSource(seconds=1),
        world.detect,
        PipelinedIris(),
        world,
        initial_mode(ctx, "latest"),
        monotonic=lambda: 0.0,
    )

    gaze_views = [v for v in world.views if isinstance(v, GazeView)]
    assert len(gaze_views) == FPS - 1  # todos los frames menos el primero
    assert all(v.point == (700.0, 400.0) for v in gaze_views)


# --------------------------------------------------------------------------
# Control del cursor real
# --------------------------------------------------------------------------

from functools import partial  # noqa: E402

import pytest  # noqa: E402

from gaze_tracker.app.config import parse_args  # noqa: E402
from gaze_tracker.app.modes import PAUSED_CONTROL_TEXT  # noqa: E402
from gaze_tracker.control.commands import CursorCommand  # noqa: E402
from gaze_tracker.control.glide import CursorGlide, GlideConfig  # noqa: E402
from gaze_tracker.ui.views import HiddenView  # noqa: E402


def control_ctx(**kw):
    return make_ctx(cursor_factory=partial(CursorGlide, GlideConfig(), (W, H)), **kw)


def test_con_control_el_cursor_sigue_la_mirada_con_la_ventana_oculta():
    mode = UsingMode(control_ctx(), ConstMapper((700.0, 400.0)))

    step = mode.step(gaze(1.0), None)
    assert step.view == HiddenView()
    assert step.cursor == CursorCommand((700, 400), None)


def test_con_control_el_mensaje_de_entrada_se_ve_antes_de_mover_el_cursor():
    mode = UsingMode(control_ctx(), ConstMapper((700.0, 400.0)), message="Validacion: 40 px")

    first = mode.step(gaze(10.0), None)
    assert first.view == GazeView((700.0, 400.0), "Validacion: 40 px") and first.cursor is None
    assert mode.step(gaze(13.0), None).view == HiddenView()  # message_s = 2.5


def test_con_control_un_invalido_mantiene_el_cursor_quieto():
    mode = UsingMode(control_ctx(), ConstMapper((700.0, 400.0)))
    mode.step(gaze(1.0), None)

    assert mode.step(Invalid(1.1, "parpadeo"), None).cursor == CursorCommand((700, 400), None)


def test_la_tecla_de_clic_aprieta_y_suelta_el_boton_una_sola_vez():
    mode = UsingMode(control_ctx(), ConstMapper((700.0, 400.0)))

    buttons = [
        mode.step(gaze(1.0 + k / FPS), key).cursor.button
        for k, key in enumerate(["clic_down", None, "clic_down", "clic_up", "clic_up"])
    ]
    assert buttons == ["down", None, None, "up", None]


def test_la_pausa_global_suelta_el_boton_y_reanuda_el_mismo_modo():
    using = UsingMode(control_ctx(), ConstMapper((700.0, 400.0)))
    using.step(gaze(1.0), "clic_down")

    step = using.step(gaze(1.1), "pausa")
    assert isinstance(step.next, PausedMode)
    assert step.view == MessageView(PAUSED_CONTROL_TEXT)
    assert step.cursor == CursorCommand(button="up")

    paused = step.next
    assert paused.step(gaze(1.2), None).cursor is None  # pausado: el cursor queda libre
    assert paused.step(gaze(1.3), "pausa").next is using


def test_recalibrar_suelta_el_boton():
    using = UsingMode(control_ctx(), ConstMapper())
    using.step(gaze(1.0), "clic_down")

    step = using.step(gaze(1.1), "c")
    assert isinstance(step.next, ReadyMode) and step.cursor == CursorCommand(button="up")


def test_sin_control_no_hay_comandos_de_cursor():
    step = UsingMode(make_ctx(), ConstMapper()).step(gaze(1.0), "clic_down")

    assert step.cursor is None and isinstance(step.view, GazeView)


class FakeInputs:
    def __init__(self, events):
        self.events = events  # {vuelta: evento}
        self.k = -1

    def poll(self):
        self.k += 1
        return self.events.get(self.k)


class FakeMouse:
    def __init__(self, fail_on=None):
        self.applied, self.released, self.fail_on = [], 0, fail_on

    def apply(self, cmd):
        if self.fail_on is not None and cmd.button == self.fail_on:
            raise RuntimeError("falla del actuador")
        self.applied.append(cmd)

    def release(self):
        self.released += 1


def test_el_loop_ejecuta_los_comandos_y_suelta_el_boton_al_terminar():
    ctx = control_ctx(store=FakeStore(loadable={"latest": ConstMapper((700.0, 400.0))}))
    world, mouse = World(keys={}), FakeMouse()
    run(
        FakeSource(seconds=4),
        world.detect,
        IrisEyeFrameEstimator(),
        world,
        initial_mode(ctx, "latest"),
        monotonic=lambda: 0.0,
        inputs=FakeInputs({100: "clic_down"}),
        mouse=mouse,
    )

    assert mouse.applied[0] == CursorCommand((700, 400), None)  # tras el mensaje de 2.5 s
    assert [c.button for c in mouse.applied if c.button] == ["down"]
    assert mouse.released == 1


def test_el_loop_suelta_el_boton_aunque_haya_una_excepcion():
    ctx = control_ctx(store=FakeStore(loadable={"latest": ConstMapper()}))
    world, mouse = World(keys={}), FakeMouse(fail_on="down")
    with pytest.raises(RuntimeError):
        run(
            FakeSource(seconds=4),
            world.detect,
            IrisEyeFrameEstimator(),
            world,
            initial_mode(ctx, "latest"),
            monotonic=lambda: 0.0,
            inputs=FakeInputs({100: "clic_down"}),
            mouse=mouse,
        )

    assert mouse.released == 1


def test_un_evento_global_gana_sobre_la_tecla_de_la_ventana():
    ctx = control_ctx(store=FakeStore(loadable={"latest": ConstMapper()}))
    world = World(keys={10: "c"})
    run(
        FakeSource(seconds=1),
        world.detect,
        IrisEyeFrameEstimator(),
        world,
        initial_mode(ctx, "latest"),
        monotonic=lambda: 0.0,
        inputs=FakeInputs({10: "pausa"}),
        mouse=FakeMouse(),
    )

    # En la misma vuelta: pausa (global) y c (ventana). Gana la pausa; la c se pierde.
    assert world.views[10] == MessageView(PAUSED_CONTROL_TEXT)
    assert world.views[-1] == MessageView(PAUSED_CONTROL_TEXT)


def test_control_usa_el_filtro_de_fijacion_salvo_que_se_pida_otro():
    assert parse_args([]).control is False
    assert parse_args(["--control"]).filter_kind == "fijacion"
    assert parse_args(["--control", "--filter", "one_euro"]).filter_kind == "one_euro"
    assert parse_args(["--filter", "fijacion"]).control is False


# --------------------------------------------------------------------------
# Correccion del corrimiento y revalidacion en uso
# --------------------------------------------------------------------------

from gaze_tracker.app.modes import CorrectingMode  # noqa: E402

CENTER = (W / 2, H / 2)
DRIFT = np.array([150.0, -80.0])  # el usuario se corrio: el mapper predice esto de mas


def true_mapper():
    xs, ys = np.meshgrid(np.linspace(100, W - 100, 7), np.linspace(100, H - 100, 5))
    Y = np.column_stack([xs.ravel(), ys.ravel()])
    return PolyMapper(PolyMapperConfig(degree=3)).fit(np.array([true_feature(*p) for p in Y]), Y)


class DriftedMapper:
    """El mapper real con un corrimiento: lo que pasa cuando el usuario cambio de postura."""

    def __init__(self):
        self.real = true_mapper()
        self.n_params = self.real.n_params

    def predict(self, X):
        return self.real.predict(X) + DRIFT


class UseStore(FakeStore):
    def __init__(self):
        super().__init__()
        self.corrections, self.revalidations = [], []

    def add_correction(self, ref, *, created_at, target, offset, previous_offset, data):
        self.corrections.append((ref, target, offset, previous_offset))

    def add_revalidation(self, ref, report, data, *, created_at, offset):
        self.revalidations.append((ref, report, offset))


def mirar_hasta_volver(mode, t, look=None):
    """Avanza un modo de una sesion (correccion o revalidacion) mirando lo que muestra."""
    step, point = None, CENTER
    for _ in range(2000):
        t += 1 / FPS
        if look is not None:
            point = look(point)
        step = mode.step(look_at(t, point), None)
        if step.next is not None:
            return step, t
        if isinstance(step.view, CalibrationView) and step.view.cmd.target is not None:
            point = step.view.cmd.target
    raise AssertionError("la sesion no termino")


def look_at(t, point):
    return GazeFeat(t=t, vec=true_feature(*point), estimator_id="iris_eye_frame/v1")


def test_la_correccion_compensa_el_corrimiento():
    store = UseStore()
    using = UsingMode(make_ctx(store), DriftedMapper(), store_ref="casa/cal")
    assert (
        np.linalg.norm(np.array(using.step(look_at(1.0, (700, 400)), None).view.point) - (700, 400))
        > 150
    )

    step = using.step(look_at(1.1, (700, 400)), "r")
    assert isinstance(step.next, CorrectingMode)
    back, t = mirar_hasta_volver(step.next, 1.1)

    assert back.next is using and "Corregido" in back.view.text
    np.testing.assert_allclose(using.offset, -DRIFT, atol=3)
    point = using.step(look_at(t + 1, (700, 400)), None).view.point
    assert np.linalg.norm(np.array(point) - (700, 400)) < 5
    assert store.corrections == [("casa/cal", CENTER, using.offset, (0.0, 0.0))]


def test_una_correccion_nueva_reemplaza_a_la_anterior():
    using = UsingMode(make_ctx(UseStore()), DriftedMapper(), store_ref="casa/cal")
    _, t = mirar_hasta_volver(CorrectingMode(using.ctx, using), 1.0)
    first = using.offset
    mirar_hasta_volver(CorrectingMode(using.ctx, using), t)

    np.testing.assert_allclose(using.offset, first, atol=1)  # no se acumula


def test_una_correccion_fallida_no_cambia_nada():
    store = UseStore()
    using = UsingMode(make_ctx(store), DriftedMapper(), store_ref="casa/cal")
    mode, t, step = CorrectingMode(using.ctx, using), 1.0, None
    while step is None or step.next is None:
        t += 1 / FPS
        step = mode.step(Invalid(t, "sin cara"), None)

    assert step.next is using and "fallida" in step.view.text
    assert using.offset == (0.0, 0.0) and store.corrections == []


def test_la_correccion_espera_a_que_la_mirada_vuelva_del_teclado():
    """La tecla que la pide hace mirar el teclado: los primeros 1.3 s no cuentan."""
    using = UsingMode(make_ctx(UseStore()), DriftedMapper(), store_ref="casa/cal")
    mode, t0 = CorrectingMode(using.ctx, using), 1.0
    keyboard = (W / 2, H + 400)  # debajo de la pantalla

    t, step = t0, None
    while step is None or step.next is None:
        t += 1 / FPS
        step = mode.step(look_at(t, keyboard if t - t0 < 1.3 else CENTER), None)

    assert "Corregido" in step.view.text
    np.testing.assert_allclose(using.offset, -DRIFT, atol=3)


def test_una_correccion_inverosimil_no_se_aplica():
    store = UseStore()
    using = UsingMode(make_ctx(store), DriftedMapper(), store_ref="casa/cal")
    back, _ = mirar_hasta_volver(
        CorrectingMode(using.ctx, using), 1.0, look=lambda p: (W / 2, H / 2 + 400)
    )

    assert back.next is using and "dudosa" in back.view.text
    assert using.offset == (0.0, 0.0) and store.corrections == []


def test_corregir_desde_la_pausa_y_con_f8():
    using = UsingMode(control_ctx(store=UseStore()), DriftedMapper(), store_ref="casa/cal")
    using.step(look_at(1.0, CENTER), "clic_down")

    step = using.step(look_at(1.1, CENTER), "corregir")
    assert isinstance(step.next, CorrectingMode) and step.cursor == CursorCommand(button="up")
    paused = using.step(look_at(1.2, CENTER), "pausa").next
    assert isinstance(paused.step(look_at(1.3, CENTER), "r").next, CorrectingMode)


def test_revalidar_desde_la_pausa_mide_con_la_correccion_vigente_y_vuelve():
    store = UseStore()
    using = UsingMode(make_ctx(store), DriftedMapper(), store_ref="casa/cal")
    _, t = mirar_hasta_volver(CorrectingMode(using.ctx, using), 1.0)
    paused = using.step(look_at(t + 0.1, CENTER), "space").next

    step = paused.step(look_at(t + 0.2, CENTER), "v")
    assert isinstance(step.next, ValidatingMode)
    back, _ = mirar_hasta_volver(step.next, t + 0.2)

    assert back.next is using and "Revalidación" in back.view.text
    ((ref, report, offset),) = store.revalidations
    assert ref == "casa/cal" and offset == using.offset
    assert report.median_px < 10  # con la correccion, el corrimiento desaparece
    assert store.validations == []  # no es la validacion de la calibracion


# --------------------------------------------------------------------------
# Clic con zoom y mirada + mouse
# --------------------------------------------------------------------------

from gaze_tracker.app.modes import ZoomingMode  # noqa: E402
from gaze_tracker.control.zoom import ZoomConfig, zoom_rect  # noqa: E402
from gaze_tracker.ui.views import ZoomView  # noqa: E402


class FakeScreen:
    def __init__(self):
        self.grabs = []

    def grab(self, rect):
        self.grabs.append(rect)
        return np.zeros((rect[3], rect[2], 3), dtype=np.uint8)


class MovingMapper:
    """Predice el punto que se le diga: la mirada del usuario en pantalla."""

    def __init__(self, point):
        self.point = point

    def predict(self, X):
        return np.tile(self.point, (len(X), 1))


def zoom_ctx(screen):
    return control_ctx(zoom=ZoomConfig(factor=3.0), grab_screen=screen.grab)


def test_con_zoom_el_primer_toque_amplia_la_zona_mirada():
    screen = FakeScreen()
    mode = UsingMode(zoom_ctx(screen), ConstMapper((700.0, 400.0)))
    mode.step(gaze(1.0), None)

    step = mode.step(gaze(1.1), "clic_down")
    assert isinstance(step.next, ZoomingMode) and isinstance(step.view, ZoomView)
    assert screen.grabs == [zoom_rect((700.0, 400.0), (W, H), 3.0)]
    assert step.cursor is None  # el primer toque no aprieta nada


def test_con_zoom_el_segundo_toque_hace_clic_en_el_punto_real():
    screen = FakeScreen()
    mapper = MovingMapper((700.0, 400.0))
    mode = UsingMode(zoom_ctx(screen), mapper)
    mode.step(gaze(1.0), None)
    zooming = mode.step(gaze(1.1), "clic_down").next
    rect = screen.grabs[0]

    assert zooming.step(gaze(1.2), "clic_up").view.__class__ is ZoomView  # soltar no hace nada
    mapper.point = (W * 0.75, H * 0.25)  # en la vista ampliada mira arriba a la derecha
    step = zooming.step(gaze(1.3), "clic_down")

    expected = (round(rect[0] + rect[2] * 0.75), round(rect[1] + rect[3] * 0.25))
    assert step.next is mode and step.view == HiddenView()
    assert step.cursor == CursorCommand(expected, "down")


def test_despues_del_clic_con_zoom_el_cursor_queda_quieto_hasta_soltar():
    screen = FakeScreen()
    mapper = MovingMapper((700.0, 400.0))
    mode = UsingMode(zoom_ctx(screen), mapper)
    mode.step(gaze(1.0), None)
    zooming = mode.step(gaze(1.1), "clic_down").next
    zooming.step(gaze(1.3), "clic_down")

    mapper.point = (200.0, 900.0)  # la mirada vuelve a la pantalla normal
    held = mode.step(gaze(1.4), None)
    assert held.cursor is None and held.view == HiddenView()
    released = mode.step(gaze(1.5), "clic_up")
    assert released.cursor == CursorCommand((200, 900), "up")
    assert mode.step(gaze(1.6), None).cursor == CursorCommand((200, 900), None)


def test_la_pausa_cancela_el_zoom_sin_clic():
    screen = FakeScreen()
    mode = UsingMode(zoom_ctx(screen), ConstMapper((700.0, 400.0)))
    mode.step(gaze(1.0), None)
    zooming = mode.step(gaze(1.1), "clic_down").next

    step = zooming.step(gaze(1.2), "pausa")
    assert step.next is mode and step.cursor is None and not mode.button_down
    assert mode.step(gaze(1.3), None).view == HiddenView()


def test_sin_mirada_el_primer_toque_no_amplia():
    screen = FakeScreen()
    mode = UsingMode(zoom_ctx(screen), ConstMapper((700.0, 400.0)))
    mode.step(gaze(1.0), None)

    step = mode.step(Invalid(1.1, "sin cara"), "clic_down")
    assert step.next is None and screen.grabs == []


def test_la_app_espera_un_segundo_antes_de_recolectar():
    assert parse_args([]).session.settle_s == 1.0


def test_flags_de_como_se_apunta():
    assert parse_args([]).pointer == "mirada" and not parse_args([]).control
    cfg = parse_args(["--pointer", "zoom", "--zoom-factor", "4"])
    assert cfg.control and cfg.pointer == "zoom" and cfg.zoom.factor == 4.0
    assert cfg.filter_kind == "fijacion"  # --pointer implica --control
    assert parse_args(["--pointer", "mouse"]).pointer == "mouse"
    with pytest.raises(SystemExit):
        parse_args(["--pointer", "zoom", "--zoom-factor", "1"])


def test_con_mirada_mas_mouse_el_cursor_lo_mueve_magic_pointer():
    from gaze_tracker.app.main import cursor_factory
    from gaze_tracker.control.magic import MagicPointer

    screen = (W, H)
    assert cursor_factory(parse_args([]), screen) is None
    assert cursor_factory(parse_args(["--pointer", "mouse"]), screen).func is MagicPointer
    assert cursor_factory(parse_args(["--pointer", "zoom"]), screen).func is CursorGlide
