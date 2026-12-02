"""Store de calibraciones sobre el artefacto en disco, por perfil.

Traduce lo que necesitan los modos (guardar un resultado, cargar por referencia)
a las funciones de calibration/artifact.py. Los modos no conocen ArtifactMeta
ni el formato en disco; en los tests se reemplaza por uno en memoria.

Las calibraciones fallidas van a `<perfil>/failed/`, separadas de las buenas.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from gaze_tracker.app.config import AppConfig
from gaze_tracker.app.modes import CalibrationLoadError
from gaze_tracker.calibration import artifact
from gaze_tracker.calibration.fit import CalibrationFitError
from gaze_tracker.calibration.session import CalibrationData
from gaze_tracker.eval.validation import ValidationReport
from gaze_tracker.mapping.base import Mapper
from gaze_tracker.mapping.poly import PolyMapper

FAILED_DIR = "failed"


class ArtifactStore:
    def __init__(
        self,
        cfg: AppConfig,
        *,
        estimator_id: str,
        noise_ref: tuple[float, ...],
        camera_actual: dict,
        recording: Path | None = None,
    ):
        self.cfg = cfg
        self.root = cfg.profile_dir
        self.estimator_id = estimator_id
        self.noise_ref = tuple(noise_ref)
        self.camera_actual = camera_actual
        self.recording = str(recording) if recording is not None else None  # --record
        self._loaded: dict[str, Path] = {}  # nombre devuelto por load() -> carpeta

    def save(
        self,
        result,
        data: CalibrationData,
        *,
        screen_size: tuple[int, int],
        created_at: datetime,
        layout_seed: int,
        status: str = artifact.STATUS_OK,
    ) -> str:
        name = _name(created_at)
        artifact.save(
            self.root / name,
            result,
            data,
            self._meta(screen_size, created_at, layout_seed),
            status=status,
        )
        return f"{self.cfg.profile}/{name}"

    def add_validation(self, ref: str, report: ValidationReport, data: CalibrationData) -> None:
        # ref es lo que devolvio save(): "<perfil>/<nombre>", relativo a calibrations_root.
        artifact.add_validation(self.cfg.calibrations_root / ref, report, data)

    def save_failed(
        self,
        data: CalibrationData,
        error: CalibrationFitError,
        *,
        screen_size: tuple[int, int],
        created_at: datetime,
        layout_seed: int,
    ) -> str:
        name = _name(created_at)
        artifact.save_failed(
            self.root / FAILED_DIR / name,
            data,
            error.report,
            self._meta(screen_size, created_at, layout_seed),
            reason=str(error),
        )
        return f"{self.cfg.profile}/{FAILED_DIR}/{name}"

    def load(self, ref: str, *, screen_size: tuple[int, int]) -> tuple[Mapper, str]:
        if ref == "latest":
            path = artifact.latest(self.root)
            if path is None:
                raise CalibrationLoadError(
                    f"no hay calibraciones en el perfil '{self.cfg.profile}'"
                )
        else:
            path = Path(ref)
            if not path.exists():
                raise CalibrationLoadError(f"no existe {path}")
        try:
            loaded = artifact.load(
                path,
                estimator_id=self.estimator_id,
                screen_size=screen_size,
                camera=self.camera_actual,
            )
        except artifact.CalibrationMismatchError as e:
            raise CalibrationLoadError(str(e)) from e
        self._loaded[path.name] = path
        return loaded.mapper, path.name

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
        self._add_use_record(
            ref,
            created_at,
            "correccion",
            {
                "kind": "correction",
                "created_at": created_at.isoformat(timespec="seconds"),
                "target": list(target),
                "offset_px": list(offset),
                "previous_offset_px": list(previous_offset),
            },
            data,
        )

    def add_revalidation(
        self,
        ref: str,
        report: ValidationReport,
        data: CalibrationData,
        *,
        created_at: datetime,
        offset: tuple[float, float],
    ) -> None:
        self._add_use_record(
            ref,
            created_at,
            "revalidacion",
            {
                "kind": "revalidation",
                "created_at": created_at.isoformat(timespec="seconds"),
                "offset_px": list(offset),
                **artifact.validation_to_dict(report),
            },
            data,
        )

    def _add_use_record(
        self, ref: str, created_at: datetime, kind: str, record: dict, data: CalibrationData
    ) -> None:
        # ref: lo que devolvio save() ("<perfil>/<nombre>") o load() (el nombre de la carpeta).
        path = self._loaded.get(ref, self.cfg.calibrations_root / ref)
        artifact.add_use_record(path, f"{_name(created_at)}-{kind}", record, data)

    def _meta(self, screen_size, created_at: datetime, layout_seed: int) -> artifact.ArtifactMeta:
        return artifact.ArtifactMeta(
            estimator_id=self.estimator_id,
            noise_ref=self.noise_ref,
            screen_size=screen_size,
            created_at=created_at.isoformat(timespec="seconds"),
            camera=self.camera_actual,
            session_config=self.cfg.session,
            layout_config=replace(self.cfg.layout, seed=layout_seed),
            fit_config=self.cfg.fit,
            mapper_config=asdict(self.cfg.mapper),
            mapper_class=f"{PolyMapper.__module__}.{PolyMapper.__qualname__}",
            recording=self.recording,
        )


def _name(created_at: datetime) -> str:
    return created_at.strftime("%Y%m%d-%H%M%S")
