"""ETH-XGaze con la entrada promediada o desenfocada, y efecto de mover la cabeza.

Criterio de exito fijado antes de correr.

Variantes (misma red INT8, misma geometria; cambia la imagen que entra a la red):
- base: el estimador actual.
- promN: promedio de los recortes normalizados de los ultimos N frames validos (causal;
  cada uno normalizado con su propia pose). Se reinicia ante un frame invalido.
- blurS: desenfoque gaussiano del recorte con sigma S px.
Ademas se guarda el feature del interocular (para la medicion de cabeza).

Cache por conjunto en preliminaries/out/spike_eth_patch_avg/<nombre>.npz.

Uso:  uv run preliminaries/spike_eth_patch_avg.py [--time] <grabaciones o calibraciones...>
"""
import argparse
import json
import time
from collections import deque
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
from gaze_tracker.estimation.registry import ETH_XGAZE_MODEL, build_estimator
from gaze_tracker.eval.reprocess import reestimate
from gaze_tracker.filtering.one_euro import FilterConfig, OneEuroFilter
from gaze_tracker.mapping.poly import PolyMapper
from gaze_tracker.sources.replay import ReplaySource

AVG = {"prom2": 2, "prom3": 3, "prom5": 5}
BLUR = {"blur1": 1.0, "blur2": 2.0}
VARIANTS = ("base", *AVG, *BLUR)
INTEROCULAR = "iris_eye_frame/v2?iris=center&ref=corners&norm=interocular"
SKIP_START_S = 0.8
SKIP_END_S = 0.2
RADIUS = 60.0
OUT = Path("preliminaries/out/spike_eth_patch_avg")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("datasets", nargs="+", type=Path)
parser.add_argument("--time", action="store_true", help="mide el estimador completo de cada variante")
args = parser.parse_args()

model = OnnxGazeModel(ETH_XGAZE_MODEL)
interocular = build_estimator(INTEROCULAR)


class Variants:
    """Calcula todas las variantes de un frame; guarda los recortes previos para promN."""

    def __init__(self):
        self.history = deque(maxlen=max(AVG.values()))

    def reset(self):
        self.history.clear()

    def __call__(self, obs: FaceObs, only=VARIANTS) -> dict[str, np.ndarray]:
        nan = np.full(4, np.nan)
        pts = np.asarray(obs.landmarks, dtype=np.float64)[:N_MESH]
        if np.linalg.norm(pts[EYE_2_CORNERS[1]] - pts[EYE_1_CORNERS[0]]) < 20:
            self.reset()
            return dict.fromkeys(only, nan)
        h, w = obs.image.shape[:2]
        K = camera_matrix(w, h)
        pose = head_pose(pts, K)
        if pose is None:
            self.reset()
            return dict.fromkeys(only, nan)
        rot, center = pose
        R = normalizing_rotation(center, rot)
        patch = normalize_face(obs.image, K, R, float(np.linalg.norm(center)))
        self.history.append(patch.astype(np.float32))
        out = {}
        for v in only:
            if v in AVG:
                last = list(self.history)[-AVG[v]:]
                inp = np.clip(np.mean(last, axis=0) + 0.5, 0, 255).astype(np.uint8)
            elif v in BLUR:
                inp = cv2.GaussianBlur(patch, (0, 0), BLUR[v])
            else:
                inp = patch
            pitch, yaw = np.asarray(model(preprocess(inp)), dtype=np.float64)[:2]
            hit = intersect_camera_plane(center, angles_to_vector(pitch, yaw) @ R)
            out[v] = nan if hit is None else np.array([hit[0], hit[1], hit[0], hit[1]])
        return out


def is_guided(path: Path) -> bool:
    return (path / "labels.json").exists()


def recording_of(path: Path) -> Path:
    return path if is_guided(path) else Path(artifact.load_data(path).meta.recording)


def compute(path: Path) -> dict:
    cache = OUT / f"{path.name}.npz"
    if cache.exists():
        return dict(np.load(cache))
    keys = (*VARIANTS, "interocular")
    ts, has_face, F = [], [], {k: [] for k in keys}
    var = Variants()
    with ReplaySource(recording_of(path)) as src, MediaPipeDetector() as det:
        while (frame := src.read()) is not None:
            d = det(frame)
            ts.append(frame.t)
            has_face.append(isinstance(d, FaceObs))
            if isinstance(d, FaceObs):
                f = var(d)
                e = interocular(d)
                f["interocular"] = e.vec if isinstance(e, GazeFeat) else np.full(4, np.nan)
            else:
                var.reset()
                f = dict.fromkeys(keys, np.full(4, np.nan))
            for k in keys:
                F[k].append(f[k])
    res = {"t": np.array(ts), "has_face": np.array(has_face)}
    res.update({f"feat::{k}": np.array(F[k]) for k in keys})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **res)
    return res


# ---------------------------------------------------------------- metricas

class Cached:
    def __init__(self, res: dict, v: str):
        self.estimator_id = v
        self._by_t = {float(t): f for t, f in zip(res["t"], res[f"feat::{v}"])}

    def __call__(self, obs):
        f = self._by_t.get(float(obs.t))
        if f is None or np.isnan(f).any():
            return Invalid(obs.t, "sin feature")
        return GazeFeat(obs.t, f.copy(), self.estimator_id)


def points_of(path: Path, res: dict, v: str):
    """[(t de aparicion, inicio y fin de la fijacion, target)] + medianas del feature (X, Y)."""
    F, t = res[f"feat::{v}"], res["t"]
    ok = ~np.isnan(F).any(axis=1)
    if is_guided(path):
        labels = {s["name"]: s for s in json.loads((path / "labels.json").read_text(encoding="utf-8"))}
        pts = [(p["t_start"] + t[0], p["t_start"] + SKIP_START_S + t[0], p["t_end"] - SKIP_END_S + t[0],
                tuple(p["target"])) for p in labels["recorrido"]["points"]]
        X = [np.median(F[ok & (t >= a) & (t < b)], axis=0) for _, a, b, _ in pts]
        return pts, np.array(X), np.array([p[3] for p in pts], dtype=float)
    stored = artifact.load_data(path)
    dets = [(float(ti), FaceObs(float(ti), None) if face else Invalid(float(ti), "sin cara"))
            for ti, face in zip(t, res["has_face"])]
    data = reestimate(stored.data, dets, Cached(res, v))
    cfg = data.config
    pts = sorted((p.accepted_attempt.t_start, p.accepted_attempt.t_start + cfg.settle_s,
                  p.accepted_attempt.t_start + cfg.settle_s + cfg.collect_s, tuple(p.target))
                 for p in data.points if p.accepted_attempt is not None)
    _, X, Y, _ = aggregate_points(data)
    return pts, np.asarray(X), np.asarray(Y, dtype=float)


def interior(X: np.ndarray, Y: np.ndarray) -> float:
    xs, ys = np.unique(Y[:, 0]), np.unique(Y[:, 1])
    inner = ~np.isin(Y[:, 0], xs[[0, -1]]) & ~np.isin(Y[:, 1], ys[[0, -1]])
    e = PolyMapper().fit(X[~inner], Y[~inner]).predict(X[inner]) - Y[inner]
    return float(np.mean(np.linalg.norm(e, axis=1)))


def evaluate(path: Path, res: dict, v: str) -> dict:
    F, t = res[f"feat::{v}"], res["t"]
    ok = ~np.isnan(F).any(axis=1)
    pts, X, Y = points_of(path, res, v)
    P = np.full((len(t), 2), np.nan)
    P[ok] = PolyMapper().fit(X, Y).predict(F[ok])
    f = OneEuroFilter(FilterConfig())
    Pf = np.array([f.step(None if np.isnan(p).any() else tuple(p), ti) or (np.nan, np.nan) for ti, p in zip(t, P)])
    jit, jit_f, lag = [], [], []
    for k, (t0, a, b, _) in enumerate(pts):
        sel = (t >= a) & (t < b)
        if np.sum(~np.isnan(P[sel]).any(axis=1)) < 5:
            continue
        jit.append(np.nanstd(P[sel], axis=0).mean())
        jit_f.append(np.nanstd(Pf[sel], axis=0).mean())
        if k:
            goal = np.nanmedian(P[sel], axis=0)
            win = (t >= t0) & (t < b)
            hit = np.flatnonzero(np.linalg.norm(Pf[win] - goal, axis=1) < RADIUS)
            lag.append(t[win][hit[0]] - t0 if len(hit) else b - t0)
    return {"err": interior(X, Y), "jit": float(np.median(jit)), "jit_f": float(np.median(jit_f)),
            "lag": float(np.median(lag))}


def head(path: Path, res: dict, v: str) -> dict | None:
    """Error contra el centro en fijacion_quieta y en fijacion_cabeza (mediana y p90, px)."""
    if not is_guided(path):
        return None
    F, t = res[f"feat::{v}"], res["t"]
    ok = ~np.isnan(F).any(axis=1)
    _, X, Y = points_of(path, res, v)
    mapper = PolyMapper().fit(X, Y)
    labels = {s["name"]: s for s in json.loads((path / "labels.json").read_text(encoding="utf-8"))}
    out = {}
    for seg in ("fijacion_quieta", "fijacion_cabeza"):
        s = labels[seg]
        sel = ok & (t >= s["t_start"] + SKIP_START_S + t[0]) & (t < s["t_end"] - SKIP_END_S + t[0])
        d = np.linalg.norm(mapper.predict(F[sel]) - s["target"], axis=1)
        out[seg] = (float(np.median(d)), float(np.percentile(d, 90)), int(sel.sum()))
    return out


# ---------------------------------------------------------------- tiempo

def time_variants(path: Path, n: int = 150) -> None:
    obs = []
    with ReplaySource(recording_of(path)) as src, MediaPipeDetector() as det:
        while len(obs) < n and (frame := src.read()) is not None:
            d = det(frame)
            if isinstance(d, FaceObs):
                obs.append(d)
    times = {v: [] for v in VARIANTS}
    var = Variants()
    for _ in range(3):   # bloques rotando entre variantes (la CPU varia entre corridas)
        for v in VARIANTS:
            var.reset()
            for o in obs:
                t0 = time.perf_counter()
                var(o, (v,))
                times[v].append(1000 * (time.perf_counter() - t0))
    print("\nestimador completo por variante (ms):")
    for v in VARIANTS:
        print(f"  {v:8s} p50 {np.percentile(times[v], 50):5.1f}  p95 {np.percentile(times[v], 95):5.1f}")


rows, heads = [], []
for path in args.datasets:
    t0 = time.perf_counter()
    res = compute(path)
    print(f"{path.name}: {len(res['t'])} frames ({time.perf_counter() - t0:.0f} s)", flush=True)
    for v in VARIANTS:
        rows.append((path.name, v, evaluate(path, res, v)))
    for v in ("base", "interocular"):
        h = head(path, res, v)
        if h is not None:
            heads.append((path.name, v, h))

print(f"\n{'conjunto':32s} {'variante':9s} {'error':>6s} {'temblor':>8s} {'filtrado':>9s} {'llegada ms':>11s}")
for name, v, m in rows:
    print(f"{name:32s} {v:9s} {m['err']:6.0f} {m['jit']:8.0f} {m['jit_f']:9.0f} {1000 * m['lag']:11.0f}")

print("\nresumen (media del error; mediana del temblor y de la llegada):")
for v in VARIANTS:
    ms = [m for _, vv, m in rows if vv == v]
    print(f"  {v:9s} error {np.mean([m['err'] for m in ms]):5.0f}  temblor {np.median([m['jit'] for m in ms]):4.0f}"
          f"  filtrado {np.median([m['jit_f'] for m in ms]):4.0f}  llegada {1000 * np.median([m['lag'] for m in ms]):5.0f} ms")

if heads:
    print(f"\ncabeza: error contra el centro, mediana / p90 (px)")
    print(f"{'conjunto':32s} {'estimador':12s} {'quieta':>14s} {'moviendo':>14s}")
    for name, v, h in heads:
        q, c = h["fijacion_quieta"], h["fijacion_cabeza"]
        print(f"{name:32s} {v:12s} {q[0]:6.0f} / {q[1]:4.0f}   {c[0]:6.0f} / {c[1]:4.0f}")

if args.time:
    time_variants(args.datasets[0])
