"""Diagnostico de calibraciones grabadas (--record): ¿el error viene de la cabeza?

Para cada calibracion: pose de cabeza por punto (de la grabacion), orden en el
tiempo, LOO por punto, y si agregar la pose como entrada baja el error. Al final,
un resumen de todas juntas.

Uso:  uv run preliminaries/diagnose_calibration.py [calibrations/<perfil>/[failed/]<fecha> ...]
      Sin argumentos: todas las calibraciones con grabacion.
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gaze_tracker.calibration import artifact
from gaze_tracker.calibration.fit import aggregate_points
from gaze_tracker.core.types import FaceObs
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.eval.estimator_metrics import loo_px
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig
from gaze_tracker.sources.replay import ReplaySource

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("calibrations", nargs="*", type=Path)
args = parser.parse_args()

paths = args.calibrations or sorted(
    p for p in Path("calibrations").glob("*/**/") if (p / "meta.json").is_file()
)


def pose(M) -> np.ndarray:
    """(tx, ty, tz cm, yaw, pitch, roll grados) de la matriz 4x4 de MediaPipe."""
    R, T = M[:3, :3], M[:3, 3]
    return np.r_[T,
                 np.degrees(np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2]))),
                 np.degrees(np.arctan2(R[2, 1], R[2, 2])),
                 np.degrees(np.arctan2(R[1, 0], R[0, 0]))]


def loo_linear(F, Y) -> np.ndarray:
    err = []
    for i in range(len(F)):
        k = np.arange(len(F)) != i
        m = make_pipeline(StandardScaler(), Ridge(alpha=1e-3)).fit(F[k], Y[k])
        err.append(np.linalg.norm(m.predict(F[i:i + 1])[0] - Y[i]))
    return np.array(err)


_detections: dict[str, list] = {}  # una deteccion por grabacion, aunque tenga varias calibraciones


def detections(recording: str) -> list:
    if recording not in _detections:
        out = []
        with ReplaySource(recording) as src, MediaPipeDetector() as det:
            while (f := src.read()) is not None:
                out.append((f.t, det(f)))
        _detections[recording] = out
    return _detections[recording]


summary = []
for path in paths:
    try:
        stored = artifact.load_data(path)
    except artifact.CalibrationMismatchError:
        continue  # formato viejo
    if not stored.meta.recording or not Path(stored.meta.recording).is_dir():
        continue
    data, cfg = stored.data, stored.data.config
    dets = detections(stored.meta.recording)
    idx, X, Y, _ = aggregate_points(data)
    if len(idx) < 8:
        print(f"\n=== {path}: solo {len(idx)} puntos aceptados, se saltea")
        continue

    t_first = min(p.attempts[0].t_start for p in data.points if p.attempts)
    P, T = [], []
    for i in idx:
        a = data.points[i].accepted_attempt
        w = [pose(d.head_pose) for t, d in dets
             if isinstance(d, FaceObs) and d.head_pose is not None
             and cfg.settle_s <= t - a.t_start < cfg.settle_s + cfg.collect_s]
        P.append(np.median(w, axis=0))
        T.append(a.t_start - t_first)
    P, T = np.array(P), np.array(T)

    loo = loo_px(X, Y, PolyMapper)                      # grado 2, por eje
    err = np.hypot(loo[:, 0], loo[:, 1])
    dev = np.hypot(*(P[:, 3:5] - np.median(P[:, 3:5], axis=0)).T)   # desvio de yaw/pitch
    corr = float(np.corrcoef(dev, err)[0, 1])
    E = (X[:, :2] + X[:, 2:]) / 2
    lin, lin_pose = loo_linear(E, Y), loo_linear(np.c_[E, P[:, 3:5]], Y)
    rng = np.ptp(P, axis=0)

    estado = "FALLIDA" if stored.failure else "ok"
    print(f"\n=== {path} ({estado}) ===")
    print(f"{'pt':>3s} {'target':>12s} {'t s':>5s} {'int':>3s} {'LOO px':>7s} "
          f"{'tx':>5s} {'ty':>5s} {'tz':>6s} {'yaw':>5s} {'pitch':>5s} {'roll':>5s}")
    for k in np.argsort(T):
        i = idx[k]
        print(f"{i:3d} ({Y[k, 0]:4.0f},{Y[k, 1]:4.0f}) {T[k]:5.1f} {len(data.points[i].attempts):3d} "
              f"{err[k]:7.0f} " + " ".join(f"{v:5.1f}" for v in P[k]))
    print(f"rango de pose: traslacion {rng[:3].max():.1f} cm, yaw {rng[3]:.1f}°, pitch {rng[4]:.1f}°, roll {rng[5]:.1f}°")
    print(f"correlacion (desvio de yaw/pitch, error LOO por punto): {corr:+.2f}")
    print(f"LOO lineal: solo ojos mediana {np.median(lin):.0f} px | ojos + yaw/pitch mediana {np.median(lin_pose):.0f} px")
    summary.append((path.name, np.median(err), rng[3], rng[4], corr, np.median(lin), np.median(lin_pose)))

if summary:
    print("\n=== Resumen ===")
    print(f"{'calibracion':18s} {'LOO med':>8s} {'yaw rng':>8s} {'pitch rng':>9s} {'corr':>6s} "
          f"{'lin ojos':>9s} {'lin+pose':>9s}")
    for name, e, yr, pr, c, l0, l1 in summary:
        print(f"{name:18s} {e:8.0f} {yr:8.1f} {pr:9.1f} {c:+6.2f} {l0:9.0f} {l1:9.0f}")
