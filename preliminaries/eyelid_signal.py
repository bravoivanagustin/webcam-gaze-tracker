"""¿Sirven los parpados como señal vertical? Prueba offline sobre calibraciones grabadas.

Para cada calibracion con grabacion (--record), en las mismas ventanas de recoleccion:
- senales verticales: y del iris (estimador por defecto), posicion del parpado
  superior y apertura del ojo (superior - inferior), en el sistema de cada ojo y
  normalizadas por la distancia entre ojos; promedio de ambos ojos.
- separacion = (fila de abajo - fila de arriba) / ruido dentro de cada punto.
- LOO (mapper grado 2) con x del iris + cada señal vertical.
- En grillas >= 4x4: validacion en los puntos interiores (ajuste solo con el borde).

Uso:  uv run preliminaries/eyelid_signal.py [calibraciones ...]   (sin args: todas)
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from gaze_tracker.calibration import artifact
from gaze_tracker.core.types import FaceObs
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.estimation.registry import build_estimator
from gaze_tracker.sources.replay import ReplaySource

# (esquina_a, esquina_b, parpado superior, parpado inferior) por ojo (mesh de MediaPipe).
LIDS = ((33, 133, 159, 145), (362, 263, 386, 374))

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("calibrations", nargs="*", type=Path)
args = parser.parse_args()
paths = args.calibrations or sorted(p for p in Path("calibrations").glob("*/**/") if (p / "meta.json").is_file())


def lid_features(L: np.ndarray) -> tuple[float, float]:
    """(posicion del parpado superior, apertura), y de imagen hacia abajo, / distancia entre ojos."""
    centers = [(L[a] + L[b]) / 2 for a, b, _, _ in LIDS]
    io = np.linalg.norm(centers[1] - centers[0])
    up, ap = [], []
    for (a, b, top, bot), c in zip(LIDS, centers):
        u = (L[b] - L[a]) / np.linalg.norm(L[b] - L[a])
        v = np.array([-u[1], u[0]])
        up.append((L[top] - c) @ v / io)
        ap.append((L[bot] - L[top]) @ v / io)
    return float(np.mean(up)), float(np.mean(ap))


def loo(F, Y) -> float:
    e = []
    for i in range(len(F)):
        k = np.arange(len(F)) != i
        m = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=1e-3))
        e.append(np.linalg.norm(m.fit(F[k], Y[k]).predict(F[i:i + 1])[0] - Y[i]))
    return float(np.median(e))


def holdout_interior(F, Y) -> float | None:
    xs, ys = np.unique(Y[:, 0]), np.unique(Y[:, 1])
    if len(xs) < 4 or len(ys) < 4:
        return None
    inner = ~np.isin(Y[:, 0], xs[[0, -1]]) & ~np.isin(Y[:, 1], ys[[0, -1]])
    m = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=1e-3))
    m.fit(F[~inner], Y[~inner])
    return float(np.mean(np.linalg.norm(m.predict(F[inner]) - Y[inner], axis=1)))


cache: dict[str, list] = {}
SIGNALS = ("iris y", "parpado sup", "apertura")
rows = []
for path in paths:
    try:
        st = artifact.load_data(path)
    except artifact.CalibrationMismatchError:
        continue
    if not st.meta.recording or not Path(st.meta.recording).is_dir():
        continue
    if st.meta.recording not in cache:
        with ReplaySource(st.meta.recording) as src, MediaPipeDetector() as det:
            cache[st.meta.recording] = [(f.t, det(f)) for f in iter(src.read, None)]
    dets, cfg = cache[st.meta.recording], st.data.config
    est = build_estimator(st.meta.estimator_id)

    med, noise, Y = [], [], []
    for p in st.data.points:
        a = p.accepted_attempt
        if a is None:
            continue
        obs = [d for t, d in dets if isinstance(d, FaceObs)
               and cfg.settle_s <= t - a.t_start < cfg.settle_s + cfg.collect_s]
        S = []
        for o in obs:
            v = est(o).vec
            S.append([(v[0] + v[2]) / 2, (v[1] + v[3]) / 2, *lid_features(o.landmarks)])
        S = np.array(S)
        m = np.median(S, axis=0)
        med.append(m)
        noise.append(1.4826 * np.median(np.abs(S - m), axis=0))
        Y.append(p.target)
    med, noise, Y = np.array(med), np.array(noise), np.array(Y, dtype=float)
    top, bot = Y[:, 1] == Y[:, 1].min(), Y[:, 1] == Y[:, 1].max()

    sep = [(med[bot, k].mean() - med[top, k].mean()) / np.median(noise[:, k]) for k in (1, 2, 3)]
    ix = med[:, :1]
    looes = [loo(np.c_[ix, med[:, k]], Y) for k in (1, 2, 3)]
    hold = [holdout_interior(np.c_[ix, med[:, k]], Y) for k in (1, 2, 3)]
    grid = f"{len(np.unique(Y[:, 1]))}x{len(np.unique(Y[:, 0]))}"
    rows.append((path.name, grid, sep, looes, hold))

print("Separacion vertical (abajo - arriba) / ruido; el signo indica la direccion.")
print(f"{'calibracion':18s} {'grilla':6s} " + " ".join(f"{s:>12s}" for s in SIGNALS))
for name, grid, sep, _, _ in rows:
    print(f"{name:18s} {grid:6s} " + " ".join(f"{v:+12.1f}" for v in sep))

print("\nLOO mediana (px) con x del iris + cada señal vertical (mapper grado 2):")
print(f"{'calibracion':18s} {'grilla':6s} " + " ".join(f"{s:>12s}" for s in SIGNALS))
for name, grid, _, looes, _ in rows:
    print(f"{name:18s} {grid:6s} " + " ".join(f"{v:12.0f}" for v in looes))
print(f"{'mediana':25s} " + " ".join(f"{v:12.0f}" for v in np.median([r[3] for r in rows], axis=0)))

hold_rows = [r for r in rows if r[4][0] is not None]
if hold_rows:
    print("\nValidacion en puntos interiores (ajuste solo con el borde), error medio px:")
    for name, grid, _, _, hold in hold_rows:
        print(f"{name:18s} {grid:6s} " + " ".join(f"{v:12.0f}" for v in hold))
