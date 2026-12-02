"""Artefacto de calibracion: guardar y cargar una calibracion completa.

Guarda el mapper ajustado, los metadatos que la hacen reproducible, el reporte
del ajuste y las muestras crudas de todos los intentos (aceptados y rechazados).
Con las muestras crudas se puede reajustar offline (`refit`) sin recalibrar.

Tambien guarda calibraciones FALLIDAS (`save_failed`): mismo formato sin mapper,
con `"status": "failed"` y el motivo. `load` las rechaza y `latest` las ignora,
pero `refit` y `load_data` funcionan: sirven para diagnosticar por que fallaron.

Calibraciones IMPRECISAS (modo diagnostico): se guardan con mapper y
`"status": "imprecisa"`. `latest` las ignora; `load` por ruta explicita las carga
con una advertencia. `add_validation` agrega despues el resultado de la validacion
(`validation.json`) y sus muestras crudas (`validation_samples.npz`).

No mira el reloj ni decide cuando guardar: el orquestador le pasa todo,
incluida la fecha.

SEGURIDAD: `mapper.joblib` es un pickle. Cargar un pickle ejecuta codigo
arbitrario: solo cargar artefactos propios, nunca de terceros.
"""

from __future__ import annotations

import json
import shutil
import uuid
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np

from gaze_tracker.calibration.fit import FitConfig, FitReport, FitResult, fit_calibration
from gaze_tracker.calibration.layout import LayoutConfig
from gaze_tracker.calibration.session import Attempt, CalibrationData, PointRecord, SessionConfig
from gaze_tracker.eval.validation import ValidationReport
from gaze_tracker.mapping.base import Mapper

FORMAT_VERSION = 2  # 2: noise_ref y umbrales de sesion relativos al noise_ref

META_FILE = "meta.json"
MAPPER_FILE = "mapper.joblib"
REPORT_FILE = "report.json"
SAMPLES_FILE = "samples.npz"
VALIDATION_FILE = "validation.json"
VALIDATION_SAMPLES_FILE = "validation_samples.npz"
USE_DIR = "uso"  # registros del uso: correcciones y revalidaciones
TMP_MARK = ".tmp-"  # carpetas temporales de save(): `.<nombre>.tmp-<id>`
STATUS_OK = "ok"
STATUS_IMPRECISE = "imprecisa"  # no paso el control de calidad; guardada en modo diagnostico
STATUS_FAILED = "failed"


@dataclass(frozen=True)
class ArtifactMeta:
    estimator_id: str
    noise_ref: tuple[float, ...]  # el del estimador: escala de los umbrales de la sesion
    screen_size: tuple[int, int]
    created_at: str  # ISO 8601, lo pasa el orquestador
    camera: dict  # CameraSource.actual
    session_config: SessionConfig
    layout_config: LayoutConfig
    fit_config: FitConfig
    mapper_config: dict  # dataclasses.asdict de la config del mapper
    mapper_class: str  # p. ej. "gaze_tracker.mapping.poly.PolyMapper"
    recording: str | None = None  # carpeta de la grabacion de frames (--record), si hubo


@dataclass
class StoredData:
    """Lo que se puede leer de cualquier artefacto, exitoso o fallido, sin cargar el pickle."""

    meta: ArtifactMeta
    report: FitReport
    data: CalibrationData
    failure: str | None  # motivo si la calibracion fallo; None si fue exitosa


@dataclass
class LoadedCalibration:
    mapper: Mapper
    meta: ArtifactMeta
    report: FitReport
    data: CalibrationData  # reconstruido desde las muestras crudas


class CalibrationMismatchError(Exception):
    """La calibracion guardada no es compatible con el sistema actual."""


# --------------------------------------------------------------------------
# API publica
# --------------------------------------------------------------------------


def save(
    path: Path,
    result: FitResult,
    data: CalibrationData,
    meta: ArtifactMeta,
    status: str = STATUS_OK,
) -> Path:
    """Guarda la calibracion en la carpeta `path` (que no debe existir). Devuelve `path`.

    status: "ok" o "imprecisa" (modo diagnostico: no paso el control de calidad).
    """
    if status not in (STATUS_OK, STATUS_IMPRECISE):
        raise ValueError(
            f"status debe ser {STATUS_OK!r} o {STATUS_IMPRECISE!r}, recibio {status!r}"
        )

    def write(tmp: Path) -> None:
        _write_json(tmp / META_FILE, _meta_to_json(meta, status=status))
        joblib.dump(result.mapper, tmp / MAPPER_FILE)
        _write_json(tmp / REPORT_FILE, _report_to_json(result.report))
        np.savez(tmp / SAMPLES_FILE, **_data_to_arrays(data))

    return _write_atomic(Path(path), write)


def save_failed(
    path: Path, data: CalibrationData, report: FitReport, meta: ArtifactMeta, reason: str
) -> Path:
    """Guarda una calibracion que no paso el ajuste: sin mapper, con el motivo y el reporte parcial."""

    def write(tmp: Path) -> None:
        _write_json(tmp / META_FILE, _meta_to_json(meta, status=STATUS_FAILED, failure=reason))
        _write_json(tmp / REPORT_FILE, _report_to_json(report))
        np.savez(tmp / SAMPLES_FILE, **_data_to_arrays(data))

    return _write_atomic(Path(path), write)


def load(
    path: Path,
    *,
    estimator_id: str,
    screen_size: tuple[int, int],
    camera: dict | None = None,
) -> LoadedCalibration:
    """Carga y valida una calibracion contra el sistema actual.

    Falla (CalibrationMismatchError) si el formato, el estimador o la pantalla no
    coinciden. Advierte si cambio scikit-learn o la resolucion de la camara.
    """
    path = Path(path)
    raw = _read_meta_json(path)  # 1. format_version
    meta = _meta_from_json(raw)
    if raw.get("status", STATUS_OK) == STATUS_FAILED:  # no tiene mapper
        raise CalibrationMismatchError(
            f"es una calibracion fallida ({raw.get('failure', 'sin motivo')}): no tiene mapper para usar"
        )

    if meta.estimator_id != estimator_id:  # 2. los features significan otra cosa
        raise CalibrationMismatchError(
            f"la calibracion es del estimador {meta.estimator_id!r} y el actual es {estimator_id!r}: recalibrar"
        )
    if tuple(meta.screen_size) != tuple(screen_size):  # 3. targets en pixeles de otra pantalla
        raise CalibrationMismatchError(
            f"la calibracion es para una pantalla de {_size(meta.screen_size)} y la actual es "
            f"{_size(screen_size)}: recalibrar"
        )

    saved_sklearn = raw.get("versions", {}).get("scikit-learn")
    current_sklearn = _version("scikit-learn")
    if saved_sklearn != current_sklearn:  # 4. pickles de sklearn sin compatibilidad garantizada
        warnings.warn(
            f"la calibracion se guardo con scikit-learn {saved_sklearn} y la actual es {current_sklearn}: "
            "el mapper podria no cargar o predecir distinto. Usar refit() para reajustarlo desde las muestras.",
            stacklevel=2,
        )

    if camera is not None:  # 5. solo aviso: el feature esta normalizado por el ancho del ojo
        saved_res, current_res = _resolution(meta.camera), _resolution(camera)
        if saved_res and current_res and saved_res != current_res:
            warnings.warn(
                f"la calibracion se hizo con la camara a {_size(saved_res)} y ahora esta a "
                f"{_size(current_res)}: se carga igual, pero la precision puede cambiar",
                stacklevel=2,
            )

    if raw.get("status", STATUS_OK) == STATUS_IMPRECISE:
        warnings.warn(
            "es una calibracion IMPRECISA (guardada en modo diagnostico): no paso el control de calidad",
            stacklevel=2,
        )

    mapper = joblib.load(path / MAPPER_FILE)  # 6.
    report = _report_from_json(_read_json(path / REPORT_FILE))
    data = _data_from_arrays(path / SAMPLES_FILE, meta.session_config)
    return LoadedCalibration(mapper=mapper, meta=meta, report=report, data=data)


def refit(
    path: Path,
    mapper_factory: Callable[[], Mapper],
    *,
    outlier_factory: Callable[[], Mapper],
    fit_config: FitConfig | None = None,
) -> FitResult:
    """Reajusta desde las muestras crudas guardadas. No carga el pickle ni modifica el artefacto.

    Sin `fit_config`, usa la FitConfig con la que se guardo la calibracion.
    """
    stored = load_data(path)
    return fit_calibration(
        stored.data,
        mapper_factory,
        outlier_factory=outlier_factory,
        cfg=fit_config or stored.meta.fit_config,
    )


def add_validation(
    path: Path, report: ValidationReport, data: CalibrationData | None = None
) -> Path:
    """Agrega a una calibracion ya guardada el resultado de su validacion.

    Escribe `validation.json` (y, si se pasa `data`, las muestras crudas de la sesion
    de validacion en `validation_samples.npz`). Falla si ya tiene validacion.
    """
    path = Path(path)
    if not (path / META_FILE).is_file():
        raise FileNotFoundError(f"no hay una calibracion en {path}")
    target = path / VALIDATION_FILE
    if target.exists():
        raise FileExistsError(f"{path} ya tiene validacion: nunca se sobrescribe")
    if data is not None:
        np.savez(path / VALIDATION_SAMPLES_FILE, **_data_to_arrays(data))
    tmp = path / f".{VALIDATION_FILE}{TMP_MARK}{uuid.uuid4().hex[:8]}"
    _write_json(tmp, validation_to_dict(report))
    tmp.rename(target)  # el json se escribe al final: si existe, la validacion esta completa
    return target


def validation_to_dict(report: ValidationReport) -> dict:
    """El reporte de validacion como se guarda en json (validation.json y revalidaciones)."""
    return {
        "errors_px": {str(i): list(e) for i, e in report.errors_px.items()},
        "excluded": {str(i): r for i, r in report.excluded.items()},
        "median_px": report.median_px,
        "median_x_px": report.median_x_px,
        "median_y_px": report.median_y_px,
        "max_px": report.max_px,
    }


def add_use_record(
    path: Path, name: str, record: dict, data: CalibrationData | None = None
) -> Path:
    """Agrega a una calibracion un registro del uso (correccion o revalidacion).

    Escribe `uso/<name>.json` (y, si se pasa `data`, las muestras crudas en
    `uso/<name>.npz`). No cambia nada de lo que ya estaba: falla si el nombre existe.
    """
    path = Path(path)
    if not (path / META_FILE).is_file():
        raise FileNotFoundError(f"no hay una calibracion en {path}")
    folder = path / USE_DIR
    folder.mkdir(exist_ok=True)
    target = folder / f"{name}.json"
    if target.exists():
        raise FileExistsError(f"{target} ya existe: nunca se sobrescribe")
    if data is not None:
        np.savez(folder / f"{name}.npz", **_data_to_arrays(data))
    tmp = folder / f".{name}.json{TMP_MARK}{uuid.uuid4().hex[:8]}"
    _write_json(tmp, record)
    tmp.rename(target)  # el json se escribe al final: si existe, el registro esta completo
    return target


def load_validation(path: Path) -> tuple[ValidationReport, CalibrationData | None] | None:
    """La validacion de una calibracion (reporte y, si se guardaron, sus muestras), o None."""
    path = Path(path)
    if not (path / VALIDATION_FILE).is_file():
        return None
    d = _read_json(path / VALIDATION_FILE)
    report = ValidationReport(
        errors_px={int(i): tuple(float(x) for x in e) for i, e in d["errors_px"].items()},
        excluded={int(i): r for i, r in d["excluded"].items()},
    )
    data = None
    if (path / VALIDATION_SAMPLES_FILE).is_file():
        session_config = _meta_from_json(_read_meta_json(path)).session_config
        data = _data_from_arrays(path / VALIDATION_SAMPLES_FILE, session_config)
    return report, data


def load_data(path: Path) -> StoredData:
    """Meta, reporte y datos crudos de un artefacto exitoso o fallido. No carga el pickle
    ni valida contra el sistema actual: es para analisis offline."""
    path = Path(path)
    raw = _read_meta_json(path)
    meta = _meta_from_json(raw)
    return StoredData(
        meta=meta,
        report=_report_from_json(_read_json(path / REPORT_FILE)),
        data=_data_from_arrays(path / SAMPLES_FILE, meta.session_config),
        failure=raw.get("failure") if raw.get("status", STATUS_OK) == STATUS_FAILED else None,
    )


def latest(root: Path) -> Path | None:
    """La calibracion exitosa mas reciente dentro de `root` segun `created_at` (no el nombre de carpeta)."""
    root = Path(root)
    if not root.is_dir():
        return None
    best: tuple[datetime, Path] | None = None
    for d in root.iterdir():
        if not d.is_dir() or TMP_MARK in d.name or not (d / META_FILE).is_file():
            continue
        try:
            raw = _read_json(d / META_FILE)
            created = datetime.fromisoformat(raw["created_at"])
        except ValueError, KeyError, OSError:
            continue  # artefacto ilegible: no se considera
        if raw.get("status", STATUS_OK) != STATUS_OK:
            continue  # fallida (sin mapper) o imprecisa: no se carga sin pedirla explicitamente
        if best is None or created > best[0]:
            best = (created, d)
    return best[1] if best else None


# --------------------------------------------------------------------------
# Meta y reporte
# --------------------------------------------------------------------------


def _meta_to_json(meta: ArtifactMeta, *, status: str, failure: str | None = None) -> dict:
    d = asdict(meta)  # asdict recorre las configs anidadas
    d["status"] = status
    if failure is not None:
        d["failure"] = failure
    d["screen_size"] = list(meta.screen_size)
    d["noise_ref"] = list(meta.noise_ref)
    d["format_version"] = FORMAT_VERSION
    d["versions"] = {
        name: _version(name) for name in ("numpy", "scikit-learn", "webcam-gaze-tracker")
    }
    return d


def _meta_from_json(d: dict) -> ArtifactMeta:
    return ArtifactMeta(
        estimator_id=d["estimator_id"],
        noise_ref=tuple(d["noise_ref"]),
        screen_size=tuple(d["screen_size"]),
        created_at=d["created_at"],
        camera=d["camera"],
        session_config=SessionConfig(**d["session_config"]),
        layout_config=LayoutConfig(**d["layout_config"]),
        fit_config=FitConfig(**d["fit_config"]),
        mapper_config=d["mapper_config"],
        mapper_class=d["mapper_class"],
        recording=d.get("recording"),  # opcional: los v2 anteriores no lo tienen
    )


def _read_meta_json(path: Path) -> dict:
    raw = _read_json(path / META_FILE)
    fv = raw.get("format_version")
    if fv != FORMAT_VERSION:
        raise CalibrationMismatchError(
            f"formato de artefacto {fv!r} no soportado (esta version lee el {FORMAT_VERSION}): {path}"
        )
    return raw


def _report_to_json(r: FitReport) -> dict:
    # JSON convierte las claves int en texto; se revierte en _report_from_json.
    return {
        "used": list(r.used),
        "excluded": {str(k): v for k, v in r.excluded.items()},
        "loo_errors_px": {str(k): v for k, v in r.loo_errors_px.items()},
        "check_errors_px": {str(k): v for k, v in r.check_errors_px.items()},
        "quality_failure": r.quality_failure,
    }


def _report_from_json(d: dict) -> FitReport:
    return FitReport(
        used=list(d["used"]),
        excluded={int(k): v for k, v in d["excluded"].items()},
        loo_errors_px={int(k): float(v) for k, v in d["loo_errors_px"].items()},
        check_errors_px={int(k): float(v) for k, v in d["check_errors_px"].items()},
        quality_failure=d.get(
            "quality_failure"
        ),  # opcional: los artefactos anteriores no lo tienen
    )


# --------------------------------------------------------------------------
# Muestras crudas
# --------------------------------------------------------------------------


def _data_to_arrays(data: CalibrationData) -> dict[str, np.ndarray]:
    """Arrays paralelos: una fila por muestra, una por intento y una por punto."""
    s_point, s_attempt, s_t, s_vec = [], [], [], []
    a_point, a_number, a_t_start, a_accepted, a_reason, a_n_invalid = [], [], [], [], [], []
    dim = 0
    for pos, rec in enumerate(data.points):
        for k, att in enumerate(rec.attempts):
            a_point.append(pos)
            a_number.append(k)
            a_t_start.append(att.t_start)
            a_accepted.append(att.accepted)
            a_reason.append(att.reason)
            a_n_invalid.append(att.n_invalid)
            for t, vec in att.samples:
                s_point.append(pos)
                s_attempt.append(k)
                s_t.append(t)
                s_vec.append(np.asarray(vec, dtype=float))
                dim = len(s_vec[-1])
    return {
        "point_index": np.array(s_point, dtype=np.int64),
        "attempt_index": np.array(s_attempt, dtype=np.int64),
        "t": np.array(s_t, dtype=float),
        # Forma explicita: con 0 muestras, reshape(-1, 0) no se puede inferir.
        "vec": np.array(s_vec, dtype=float).reshape(len(s_vec), dim),
        "attempt_point": np.array(a_point, dtype=np.int64),
        "attempt_number": np.array(a_number, dtype=np.int64),
        "attempt_t_start": np.array(a_t_start, dtype=float),
        "attempt_accepted": np.array(a_accepted, dtype=bool),
        "attempt_reason": np.array(a_reason, dtype=str),
        "attempt_n_invalid": np.array(a_n_invalid, dtype=np.int64),
        "targets": np.array([rec.target for rec in data.points], dtype=float).reshape(-1, 2),
        "point_ids": np.array([rec.index for rec in data.points], dtype=np.int64),
    }


def _data_from_arrays(file: Path, session_config: SessionConfig) -> CalibrationData:
    with np.load(file, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}

    points = [
        PointRecord(index=int(pid), target=(float(x), float(y)))
        for pid, (x, y) in zip(a["point_ids"], a["targets"])
    ]
    attempts: dict[tuple[int, int], Attempt] = {}
    for pos, k, t0, acc, reason, n_inv in zip(
        a["attempt_point"],
        a["attempt_number"],
        a["attempt_t_start"],
        a["attempt_accepted"],
        a["attempt_reason"],
        a["attempt_n_invalid"],
    ):
        att = Attempt(
            t_start=float(t0), n_invalid=int(n_inv), accepted=bool(acc), reason=str(reason)
        )
        attempts[(int(pos), int(k))] = att
        points[int(pos)].attempts.append(att)  # vienen en orden de intento
    for pos, k, t, vec in zip(a["point_index"], a["attempt_index"], a["t"], a["vec"]):
        attempts[(int(pos), int(k))].samples.append((float(t), vec.copy()))
    return CalibrationData(points=points, config=session_config)


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------


def _write_atomic(path: Path, write: Callable[[Path], None]) -> Path:
    """Escribe en una carpeta temporal y la renombra al final: un corte a mitad de
    camino no deja un artefacto incompleto con el nombre definitivo."""
    if path.exists():
        raise FileExistsError(f"ya existe {path}: un artefacto nunca se sobrescribe")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}{TMP_MARK}{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    try:
        write(tmp)
        tmp.rename(path)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return path


def _write_json(file: Path, obj: dict) -> None:
    file.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(file: Path) -> dict:
    return json.loads(Path(file).read_text(encoding="utf-8"))


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _resolution(camera: dict) -> tuple[int, int] | None:
    if "width" in camera and "height" in camera:
        return int(camera["width"]), int(camera["height"])
    return None


def _size(wh) -> str:
    return f"{wh[0]}x{wh[1]}"
