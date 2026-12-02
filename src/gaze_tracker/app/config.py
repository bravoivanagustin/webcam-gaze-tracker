"""Configuracion de la aplicacion: reune las configs de todos los modulos."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from pathlib import Path

from gaze_tracker.calibration.fit import FitConfig
from gaze_tracker.calibration.layout import LayoutConfig
from gaze_tracker.calibration.session import SessionConfig
from gaze_tracker.control.glide import GlideConfig
from gaze_tracker.control.inputs import InputConfig
from gaze_tracker.control.magic import MagicConfig
from gaze_tracker.control.zoom import ZoomConfig
from gaze_tracker.detection.face_landmarker import DetectorConfig
from gaze_tracker.estimation.registry import DEFAULT_ESTIMATOR
from gaze_tracker.estimation.registry import available as available_estimators
from gaze_tracker.filtering.fixation import FixationConfig
from gaze_tracker.filtering.one_euro import FilterConfig
from gaze_tracker.mapping.poly import PolyMapperConfig
from gaze_tracker.sources.camera import CameraConfig
from gaze_tracker.ui.presenter import PresenterConfig

FILTERS = ("one_euro", "fijacion")
# Como se apunta con --control: la mirada mueve el cursor (mirada), la
# mirada lo acerca y la mano lo maneja (mouse), o la mirada lo mueve y el clic amplia (zoom).
POINTERS = ("mirada", "mouse", "zoom")


@dataclass(frozen=True)
class AppConfig:
    profile: str = "default"  # lugar de uso: casa, trabajo, facultad...
    calibration: str | None = None  # None: calibrar; "latest"; o ruta a una calibracion
    calibrations_root: Path = Path("calibrations")
    message_s: float = 2.5  # duracion de los mensajes en pantalla
    estimator: str = DEFAULT_ESTIMATOR  # id del registro (con noise_ref medido)
    record: bool = False  # grabar los frames de la corrida (diagnostico, ~2 MB/s)
    validate: bool = True  # validar despues de cada calibracion
    diagnostic: bool = False  # guardar y validar tambien las calibraciones imprecisas
    recordings_root: Path = Path("recordings") / "app"
    use_filter: bool = True  # filtro sobre el punto en uso
    filter_kind: str = "one_euro"  # "one_euro" o "fijacion"; con --control, fijacion por defecto
    control: bool = False  # mover el cursor real en USANDO
    pointer: str = "mirada"  # con control: una de POINTERS

    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    # Asentamiento de 1.0 s (no 0.4): en las guiadas, la mirada tarda ~1 s en acomodarse en
    # el punto; recolectando desde 0.4 s el LOO da ~88 px y desde 1.0 s ~72 px (nota de
    # investigacion, "Asentamiento"). En prueba en vivo, con criterio fijado.
    session: SessionConfig = field(default_factory=lambda: SessionConfig(settle_s=1.0))
    # 4x4: puntos interiores ademas de los del borde (con 3x3 casi todos son de borde).
    layout: LayoutConfig = field(default_factory=lambda: LayoutConfig(rows=4, cols=4))
    fit: FitConfig = field(default_factory=FitConfig)
    mapper: PolyMapperConfig = field(default_factory=PolyMapperConfig)
    presenter: PresenterConfig = field(default_factory=PresenterConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    fixation: FixationConfig = field(default_factory=FixationConfig)
    glide: GlideConfig = field(default_factory=GlideConfig)
    inputs: InputConfig = field(default_factory=InputConfig)
    magic: MagicConfig = field(default_factory=MagicConfig)
    zoom: ZoomConfig = field(default_factory=ZoomConfig)

    @property
    def profile_dir(self) -> Path:
        return self.calibrations_root / self.profile


def parse_args(argv: list[str] | None = None) -> AppConfig:
    p = argparse.ArgumentParser(
        prog="gaze-tracker", description="Seguimiento de la mirada con una webcam."
    )
    p.add_argument(
        "--profile",
        default="default",
        help="perfil de uso (agrupa calibraciones por lugar): casa, trabajo...",
    )
    p.add_argument(
        "--calibration",
        default=None,
        help="'latest' (la mas reciente del perfil) o ruta a una calibracion. "
        "Sin este flag, se calibra al arrancar.",
    )
    p.add_argument("--camera", type=int, default=0, help="indice de la camara")
    p.add_argument("--backend", default="auto", help="backend de OpenCV: auto, msmf, dshow, v4l2")
    p.add_argument(
        "--resolution",
        default="1280x720",
        metavar="WIDTHxHEIGHT",
        help="resolucion pedida a la camara, p. ej. 1920x1080 (si no la soporta, avisa y usa la real)",
    )
    p.add_argument(
        "--estimator",
        default=AppConfig.estimator,
        choices=available_estimators(),
        help="estimador de mirada (solo los que tienen noise_ref medido)",
    )
    p.add_argument(
        "--record",
        action="store_true",
        help="grabar los frames de la corrida en recordings/app/ (~2 MB/s) para "
        "reprocesar la calibracion offline con otros estimadores",
    )
    p.add_argument(
        "--no-validation",
        action="store_true",
        help="no validar despues de calibrar (se va directo a usar)",
    )
    p.add_argument(
        "--diagnostic",
        action="store_true",
        help="una calibracion imprecisa no se rechaza: se guarda marcada como tal y se valida igual",
    )
    p.add_argument(
        "--no-filter",
        action="store_true",
        help="mostrar el punto sin filtrar (el filtro One Euro suaviza el temblor)",
    )
    p.add_argument(
        "--filter-min-cutoff",
        type=float,
        default=None,
        metavar="HZ",
        help=f"filtro: corte con la mirada quieta (defecto {FilterConfig.min_cutoff_hz}); "
        "mas bajo, menos temblor y mas retraso",
    )
    p.add_argument(
        "--filter-beta",
        type=float,
        default=None,
        help=f"filtro: cuanto se abre con la velocidad (defecto {FilterConfig.beta}); "
        "mas alto, sigue mas rapido los saltos y tiembla mas",
    )
    p.add_argument(
        "--control",
        action="store_true",
        help="en uso, mover el cursor real con la mirada: Ctrl derecho hace clic (mantenido, "
        "arrastra), F9 o el mouse en una esquina pausan",
    )
    p.add_argument(
        "--pointer",
        default=None,
        choices=POINTERS,
        help="como se apunta (implica --control): mirada (defecto, la mirada mueve el cursor), "
        "mouse (el cursor salta a la mirada al empezar a mover el mouse; la mano hace el "
        "resto) o zoom (Ctrl derecho amplia la zona mirada y el segundo toque hace clic)",
    )
    p.add_argument(
        "--zoom-factor",
        type=float,
        default=None,
        metavar="X",
        help=f"clic con zoom: aumento de la zona ampliada (defecto {ZoomConfig.factor})",
    )
    p.add_argument(
        "--filter",
        default=None,
        choices=FILTERS,
        dest="filter_kind",
        help="filtro del punto en uso: one_euro (defecto) o fijacion (promedia desde el "
        "ultimo salto: tiembla menos y no sigue saltos chicos; defecto con --control)",
    )
    p.add_argument(
        "--fixation-radius",
        type=float,
        default=None,
        metavar="PX",
        help=f"filtro de fijacion: distancia que cuenta como salto (defecto {FixationConfig.radius_px:.0f})",
    )
    p.add_argument(
        "--fixation-window",
        type=float,
        default=None,
        metavar="S",
        help=f"filtro de fijacion: cuanto se promedia hacia atras (defecto {FixationConfig.window_s})",
    )
    p.add_argument(
        "--grid",
        default="4x4",
        metavar="ROWSxCOLS",
        help="grilla de calibracion, p. ej. 4x4 (defecto) o 3x3 (mas rapida)",
    )
    args = p.parse_args(argv)

    try:
        rows, cols = (int(n) for n in args.grid.lower().split("x"))
    except ValueError:
        p.error(f"--grid debe ser ROWSxCOLS, p. ej. 4x4 (recibido {args.grid!r})")
    if rows < 2 or cols < 2:
        p.error("--grid necesita al menos 2 filas y 2 columnas")
    try:
        width, height = (int(n) for n in args.resolution.lower().split("x"))
    except ValueError:
        p.error(
            f"--resolution debe ser WIDTHxHEIGHT, p. ej. 1920x1080 (recibido {args.resolution!r})"
        )

    if not args.profile or any(c in args.profile for c in "/\\. "):
        p.error("el perfil debe ser un nombre simple, sin espacios, puntos ni barras")

    defaults = AppConfig()
    filter_overrides = {
        k: v
        for k, v in (("min_cutoff_hz", args.filter_min_cutoff), ("beta", args.filter_beta))
        if v is not None
    }
    try:
        filter_cfg = replace(defaults.filter, **filter_overrides)
        fixation_cfg = replace(
            defaults.fixation,
            **{
                k: v
                for k, v in (
                    ("radius_px", args.fixation_radius),
                    ("window_s", args.fixation_window),
                )
                if v is not None
            },
        )
    except ValueError as e:
        p.error(f"filtro: {e}")
    try:
        zoom_cfg = (
            defaults.zoom
            if args.zoom_factor is None
            else replace(defaults.zoom, factor=args.zoom_factor)
        )
    except ValueError as e:
        p.error(f"zoom: {e}")
    control = args.control or args.pointer is not None
    return replace(
        defaults,
        profile=args.profile,
        calibration=args.calibration,
        estimator=args.estimator,
        record=args.record,
        validate=not args.no_validation,
        diagnostic=args.diagnostic,
        use_filter=not args.no_filter,
        control=control,
        pointer=args.pointer or defaults.pointer,
        zoom=zoom_cfg,
        filter_kind=args.filter_kind or ("fijacion" if control else defaults.filter_kind),
        filter=filter_cfg,
        fixation=fixation_cfg,
        layout=replace(defaults.layout, rows=rows, cols=cols),
        camera=replace(
            defaults.camera, index=args.camera, backend=args.backend, width=width, height=height
        ),
    )
