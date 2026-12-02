"""Reprocesa una calibracion guardada (exitosa o fallida) con otros estimadores.

Necesita que la calibracion se haya hecho con --record (su meta.json anota la
carpeta de la grabacion). Detecta una sola vez y, para cada estimador, recalcula
las muestras en las mismas ventanas, ajusta y muestra el error estimado. Con
grillas >= 4x4 muestra ademas la validacion en los puntos interiores (ajuste solo
con el borde): el "error real".

Uso:  uv run preliminaries/reprocess_calibration.py calibrations/<perfil>/[failed/]<fecha>
"""
import argparse
from pathlib import Path

import numpy as np

from gaze_tracker.calibration import artifact
from gaze_tracker.calibration.fit import CalibrationFitError, aggregate_points, fit_calibration
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.estimation.iris_eye_frame_v2 import all_variants
from gaze_tracker.estimation.registry import available, build_estimator
from gaze_tracker.eval.estimator_metrics import interior_validation_px
from gaze_tracker.eval.reprocess import reestimate
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig
from gaze_tracker.sources.replay import ReplaySource

TOP = 15

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("calibration", type=Path)
args = parser.parse_args()

stored = artifact.load_data(args.calibration)
meta = stored.meta
if not meta.recording:
    raise SystemExit("esta calibracion no tiene grabacion de frames: hacela con `gaze-tracker --record`")
recording = Path(meta.recording)
if not recording.is_dir():
    raise SystemExit(f"no existe la grabacion {recording} (se movio o se borro)")

estado = f"FALLIDA: {stored.failure}" if stored.failure else "exitosa"
grid = f"{meta.layout_config.rows}x{meta.layout_config.cols}"
print(f"calibracion {args.calibration} ({estado}, grilla {grid})")
print(f"estimador original: {meta.estimator_id}")
print(f"grabacion: {recording}")

detections = []
with ReplaySource(recording) as src, MediaPipeDetector() as det:
    while (frame := src.read()) is not None:
        detections.append((frame.t, det(frame)))
print(f"{len(detections)} frames detectados\n")

# Registrados (con noise_ref) + todas las variantes, sin repetir ids.
estimators = {eid: build_estimator(eid) for eid in available()}
for v in all_variants():
    estimators.setdefault(v.estimator_id, v)

mapper_cfg = PolyMapperConfig(**meta.mapper_config)
mapper = lambda: PolyMapper(mapper_cfg)                                   # noqa: E731
outlier = lambda: PolyMapper(PolyMapperConfig(**{**meta.mapper_config, "degree": 1}))  # noqa: E731

rows = []
for eid, est in estimators.items():
    data = reestimate(stored.data, detections, est)
    n_ok = sum(p.accepted_attempt is not None for p in data.points)
    _, X, Y, _ = aggregate_points(data)
    inner = interior_validation_px(X, Y, mapper) if len(X) >= 8 else None
    interior = float(np.mean(inner)) if inner is not None else np.nan
    try:
        r = fit_calibration(data, mapper, outlier_factory=outlier, cfg=meta.fit_config).report
        rows.append((eid, n_ok, r.loo_median_px, r.loo_max_px, interior, "pasa"))
    except CalibrationFitError as e:
        loo = list(e.report.loo_errors_px.values())
        med, mx = (float(np.median(loo)), float(np.max(loo))) if loo else (np.nan, np.nan)
        rows.append((eid, n_ok, med, mx, interior, str(e).split(":")[0]))


def key(r):
    k = r[4] if not np.isnan(r[4]) else r[2]     # interior si hay, si no LOO mediana
    return (np.isnan(k), k)


rows.sort(key=key)
by = "validacion interior" if not np.isnan(rows[0][4]) else "LOO mediana"
shown = rows[:TOP] + [r for r in rows[TOP:] if r[0] == meta.estimator_id]
print(f"{TOP} mejores de {len(rows)}, ordenadas por {by}:")
print(f"{'estimador':80s} {'puntos':>6s} {'LOO med':>8s} {'LOO max':>8s} {'interior':>9s}  resultado")
for eid, n_ok, med, mx, interior, res in shown:
    mark = "  <- original" if eid == meta.estimator_id else ""
    print(f"{eid:80s} {n_ok:6d} {med:8.0f} {mx:8.0f} {interior:9.0f}  {res}{mark}")
