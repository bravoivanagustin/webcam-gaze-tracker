"""Variantes de ETH-XGaze: promedio con la imagen espejada y contraste normalizado (CLAHE).

Misma red INT8 y misma geometria que estimation/eth_xgaze.py; solo cambia el recorte
que entra a la red. Criterio de exito fijado antes de correr.

Por conjunto (grabacion guiada o calibracion con --record):
1. Detecta todos los frames y calcula el feature de cada variante (cache en
   preliminaries/out/spike_eth_variants/<nombre>.npz).
2. Error real: media en los puntos interiores de la grilla 4x4, ajustando con el borde.
3. Temblor: std del punto predicho dentro de cada fijacion (mapper ajustado con todos
   los puntos), mediana entre puntos; sin filtro y con el One Euro por defecto.

Uso:  uv run preliminaries/spike_eth_variants.py [--time] <grabaciones o calibraciones...>
"""
import argparse
import json
import time
from pathlib import Path

import gaze_tracker  # noqa: F401  (antes que cv2)
import cv2
import numpy as np

from gaze_tracker.calibration import artifact
from gaze_tracker.calibration.fit import aggregate_points
from gaze_tracker.core.types import FaceObs, GazeFeat, Invalid
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.estimation.eth_xgaze import (
    EYE_1_CORNERS, EYE_2_CORNERS, N_MESH, OnnxGazeModel, angles_to_vector, camera_matrix, head_pose,
    intersect_camera_plane, normalize_face, normalizing_rotation, preprocess,
)
from gaze_tracker.estimation.registry import ETH_XGAZE_MODEL
from gaze_tracker.eval.reprocess import reestimate
from gaze_tracker.filtering.one_euro import FilterConfig, OneEuroFilter
from gaze_tracker.mapping.poly import PolyMapper
from gaze_tracker.sources.replay import ReplaySource

VARIANTS = ("base", "flip", "clahe", "clahe+flip")
SKIP_START_S = 0.8
SKIP_END_S = 0.2
OUT = Path("preliminaries/out/spike_eth_variants")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("datasets", nargs="+", type=Path)
parser.add_argument("--time", action="store_true", help="mide el estimador completo de cada variante")
args = parser.parse_args()

model = OnnxGazeModel(ETH_XGAZE_MODEL)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def equalize(patch: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def angles(patch: np.ndarray, flip: bool) -> tuple[float, float]:
    pitch, yaw = np.asarray(model(preprocess(patch)), dtype=np.float64)[:2]
    if flip:
        p2, y2 = np.asarray(model(preprocess(np.ascontiguousarray(patch[:, ::-1]))), dtype=np.float64)[:2]
        pitch, yaw = (pitch + p2) / 2, (yaw - y2) / 2
    return pitch, yaw


def features(obs: FaceObs, variants=VARIANTS) -> dict[str, np.ndarray]:
    nan = np.full(4, np.nan)
    pts = np.asarray(obs.landmarks, dtype=np.float64)[:N_MESH]
    if np.linalg.norm(pts[EYE_2_CORNERS[1]] - pts[EYE_1_CORNERS[0]]) < 20:
        return dict.fromkeys(variants, nan)
    h, w = obs.image.shape[:2]
    K = camera_matrix(w, h)
    pose = head_pose(pts, K)
    if pose is None:
        return dict.fromkeys(variants, nan)
    rot, center = pose
    R = normalizing_rotation(center, rot)
    patch = normalize_face(obs.image, K, R, float(np.linalg.norm(center)))
    eq = None
    out = {}
    for v in variants:
        if "clahe" in v and eq is None:
            eq = equalize(patch)
        pitch, yaw = angles(eq if "clahe" in v else patch, "flip" in v)
        hit = intersect_camera_plane(center, angles_to_vector(pitch, yaw) @ R)
        out[v] = nan if hit is None else np.array([hit[0], hit[1], hit[0], hit[1]])
    return out


def recording_of(path: Path) -> Path:
    if (path / "labels.json").exists():
        return path
    return Path(artifact.load_data(path).meta.recording)


def compute(path: Path) -> dict:
    cache = OUT / f"{path.name}.npz"
    if cache.exists():
        return dict(np.load(cache))
    ts, has_face, F = [], [], {v: [] for v in VARIANTS}
    with ReplaySource(recording_of(path)) as src, MediaPipeDetector() as det:
        while (frame := src.read()) is not None:
            d = det(frame)
            ts.append(frame.t)
            has_face.append(not isinstance(d, Invalid))
            f = features(d) if has_face[-1] else dict.fromkeys(VARIANTS, np.full(4, np.nan))
            for v in VARIANTS:
                F[v].append(f[v])
    res = {"t": np.array(ts), "has_face": np.array(has_face)}
    res.update({f"feat::{v}": np.array(F[v]) for v in VARIANTS})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **res)
    return res


# ---------------------------------------------------------------- metricas

def interior(X: np.ndarray, Y: np.ndarray) -> tuple[float, float, float]:
    xs, ys = np.unique(Y[:, 0]), np.unique(Y[:, 1])
    inner = ~np.isin(Y[:, 0], xs[[0, -1]]) & ~np.isin(Y[:, 1], ys[[0, -1]])
    e = np.abs(PolyMapper().fit(X[~inner], Y[~inner]).predict(X[inner]) - Y[inner])
    return float(np.mean(np.linalg.norm(e, axis=1))), float(e[:, 0].mean()), float(e[:, 1].mean())


def jitter(t: np.ndarray, P: np.ndarray, windows: list[tuple[float, float]]) -> tuple[float, float]:
    """(sin filtro, con One Euro): std del punto en cada ventana de fijacion, mediana."""
    f = OneEuroFilter(FilterConfig())
    Pf = np.array([f.step(None if np.isnan(p).any() else tuple(p), ti) or (np.nan, np.nan)
                   for ti, p in zip(t, P)])
    raw, filt = [], []
    for a, b in windows:
        sel = (t >= a) & (t < b)
        if np.sum(~np.isnan(P[sel]).any(axis=1)) >= 5:
            raw.append(np.nanstd(P[sel], axis=0).mean())
            filt.append(np.nanstd(Pf[sel], axis=0).mean())
    return float(np.median(raw)), float(np.median(filt))


class Cached:
    def __init__(self, res: dict, v: str):
        self.estimator_id = v
        self._by_t = {float(t): f for t, f in zip(res["t"], res[f"feat::{v}"])}

    def __call__(self, obs):
        f = self._by_t.get(float(obs.t))
        if f is None or np.isnan(f).any():
            return Invalid(obs.t, "sin feature")
        return GazeFeat(obs.t, f.copy(), self.estimator_id)


def evaluate(path: Path, res: dict, v: str) -> dict:
    F, t = res[f"feat::{v}"], res["t"]
    ok = ~np.isnan(F).any(axis=1)
    if (path / "labels.json").exists():
        labels = {s["name"]: s for s in json.loads((path / "labels.json").read_text(encoding="utf-8"))}
        tr = t - t[0]
        X, Y, windows = [], [], []
        for p in labels["recorrido"]["points"]:
            a, b = p["t_start"] + SKIP_START_S, p["t_end"] - SKIP_END_S
            sel = ok & (tr >= a) & (tr < b)
            if sel.any():
                X.append(np.median(F[sel], axis=0))
                Y.append(p["target"])
                windows.append((a + t[0], b + t[0]))
        X, Y = np.array(X), np.array(Y, dtype=float)
    else:
        stored = artifact.load_data(path)
        dets = [(float(ti), FaceObs(float(ti), None) if face else Invalid(float(ti), "sin cara"))
                for ti, face in zip(t, res["has_face"])]
        data = reestimate(stored.data, dets, Cached(res, v))
        _, X, Y, _ = aggregate_points(data)
        X, Y = np.asarray(X), np.asarray(Y, dtype=float)
        cfg = data.config
        windows = [(p.accepted_attempt.t_start + cfg.settle_s, p.accepted_attempt.t_start + cfg.settle_s + cfg.collect_s)
                   for p in data.points if p.accepted_attempt is not None]
    err, ex, ey = interior(X, Y)
    P = np.full((len(t), 2), np.nan)
    P[ok] = PolyMapper().fit(X, Y).predict(F[ok])
    jr, jf = jitter(t, P, windows)
    return {"err": err, "ex": ex, "ey": ey, "jit": jr, "jit_f": jf}


# ---------------------------------------------------------------- tiempo

def time_variants(path: Path, n: int = 150) -> None:
    obs = []
    with ReplaySource(recording_of(path)) as src, MediaPipeDetector() as det:
        while len(obs) < n and (frame := src.read()) is not None:
            d = det(frame)
            if not isinstance(d, Invalid):
                obs.append(d)
    times = {v: [] for v in VARIANTS}
    for _ in range(3):   # bloques rotando entre variantes (la CPU varia entre corridas)
        for v in VARIANTS:
            for o in obs:
                t0 = time.perf_counter()
                features(o, (v,))
                times[v].append(1000 * (time.perf_counter() - t0))
    print("\nestimador completo por variante (ms):")
    for v in VARIANTS:
        print(f"  {v:12s} p50 {np.percentile(times[v], 50):5.1f}  p95 {np.percentile(times[v], 95):5.1f}")


rows = []
for path in args.datasets:
    t0 = time.perf_counter()
    res = compute(path)
    print(f"{path.name}: {len(res['t'])} frames ({time.perf_counter() - t0:.0f} s)", flush=True)
    for v in VARIANTS:
        rows.append((path.name, v, evaluate(path, res, v)))

print(f"\n{'conjunto':28s} {'variante':12s} {'error':>6s} {'x':>5s} {'y':>5s} {'temblor':>8s} {'filtrado':>9s}")
for name, v, m in rows:
    print(f"{name:28s} {v:12s} {m['err']:6.0f} {m['ex']:5.0f} {m['ey']:5.0f} {m['jit']:8.0f} {m['jit_f']:9.0f}")
if args.time:
    time_variants(args.datasets[0])
