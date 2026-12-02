"""Spike: estimadores de mirada por apariencia (CNN, ptgaze) contra el estimador actual.

Compara, sobre los mismos frames, el estimador por defecto con dos modelos de ptgaze
(ETH-XGaze: cara entera; MPIIGaze: un modelo por ojo) usando nuestros landmarks de
MediaPipe. Cada candidato sale en el formato [x1, y1, x2, y2], asi que el mapper, el
ajuste y las metricas se usan sin cambios:
  - `angulos`: (yaw, pitch) del vector de mirada en coordenadas de camara;
  - `plano`:   el rayo de mirada cortado con el plano de la camara (z = 0), en metros.
ETH-XGaze da un solo vector: se repite en los dos "ojos".

Cada configuracion se corre con dos focales: f = ancho de la imagen (la aproximacion de
ptgaze) y la focal que hace que la distancia estimada a la cara sea --distance-cm
(asume que en la grabacion el usuario estaba a esa distancia).

Entradas (se reconocen solas):
  - grabaciones guiadas (recordings/<x>/ con labels.json): ruido, sensibilidad, LOO y,
    en grillas >= 4x4, error real en los puntos interiores (ajuste solo con el borde);
  - calibraciones con validacion y grabacion (--record): ajusta con los puntos de
    calibracion y mide en los de validacion, sobre las mismas ventanas.
Las rutas posicionales cuentan para el criterio de exito; las de --extra se informan
pero no cuentan. Criterio fijado antes de correr (ver IMPROVEMENT y el final del script).

Uso:  uv run --group spike preliminaries/spike_cnn_gaze.py <rutas> [--extra <rutas>] [--viz]
      [--models eth8 --focals f=ancho]   # solo ETH-XGaze INT8 (cache aparte)
"""
import argparse
import csv
import json
import pathlib
import time
from pathlib import Path

import gaze_tracker  # noqa: F401  # primero: desactiva las HW transforms de MSMF antes de importar cv2
import cv2
import numpy as np
import onnxruntime as ort
import ptgaze
import torch
from omegaconf import OmegaConf
from ptgaze.common import Camera, Face
from ptgaze.gaze_estimator import GazeEstimator
from ptgaze.head_pose_estimation import HeadPoseNormalizer
from ptgaze.utils import download_ethxgaze_model, download_mpiigaze_model, get_3d_face_model

from gaze_tracker.calibration import artifact
from gaze_tracker.calibration.fit import aggregate_points
from gaze_tracker.core.types import FaceObs, GazeFeat, Invalid
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.estimation.registry import DEFAULT_ESTIMATOR, build_estimator
from gaze_tracker.eval.estimator_metrics import fixation_noise, jitter_px, loo_px, sensitivity
from gaze_tracker.eval.reprocess import reestimate
from gaze_tracker.eval.validation import validation_report
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig
from gaze_tracker.sources.replay import ReplaySource

SKIP_START_S = 0.8          # igual que compare_estimators.py
SKIP_END_S = 0.2
MIN_POINTS = 8
MODEL_BUDGET_MS = 10.0      # 33 ms por frame - ~23 ms de deteccion
IMPROVEMENT = 0.30          # criterio: al menos 30% menos de error real...
MIN_WINS = 3                # ...en al menos 3 conjuntos
ACTUAL = "actual"
MODELS = {"eth": ("eth-xgaze", download_ethxgaze_model), "mpii": ("mpiigaze", download_mpiigaze_model),
          # ETH-XGaze cuantizada a INT8 y corrida con onnxruntime (preliminaries/quantize_eth.py).
          "eth8": ("eth-xgaze", download_ethxgaze_model)}
ETH_INT8 = Path("preliminaries/out/quantize_eth/eth_int8.onnx")
ALL_FOCALS = ("f=ancho", "f=dist")
OUT = Path("preliminaries/out/spike_cnn")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("paths", nargs="+", type=Path, help="conjuntos que cuentan para el criterio")
parser.add_argument("--extra", nargs="*", type=Path, default=[], help="conjuntos informativos")
parser.add_argument("--distance-cm", type=float, default=50.0, help="distancia ojos-camara medida")
parser.add_argument("--viz", action="store_true", help="PNG con las flechas de mirada por punto (guiadas)")
parser.add_argument("--no-cache", action="store_true", help="recalcula aunque exista el cache")
parser.add_argument("--models", default="eth,mpii", help=f"modelos a correr, de {','.join(MODELS)}")
parser.add_argument("--focals", default=",".join(ALL_FOCALS), help="focales a correr")
args = parser.parse_args()
RUN_MODELS = args.models.split(",")
FOCALS = tuple(args.focals.split(","))
# Cache por combinacion de modelos y focales (el de la corrida por defecto se llama cache.npz).
DEFAULT_RUN = RUN_MODELS == ["eth", "mpii"] and FOCALS == ALL_FOCALS
CACHE_NAME = "cache.npz" if DEFAULT_RUN else f"cache_{'-'.join(RUN_MODELS)}_{'-'.join(FOCALS)}.npz"

ESTIMATOR = build_estimator(DEFAULT_ESTIMATOR)
FACE_MODEL = get_3d_face_model(OmegaConf.create({"face_detector": {"mode": "mediapipe"}}))
CANDIDATES = [ACTUAL] + [f"{m}/{feat} {f}" for m in RUN_MODELS for feat in ("angulos", "plano") for f in FOCALS]
# Post hoc (agregados despues de ver la primera corrida: la CNN mejora y pero empeora x):
# x del estimador actual + y de una CNN. Se arman desde el cache; no cuentan como prueba.
HYBRIDS = {"hib x=actual y=eth/plano": "eth/plano f=ancho", "hib x=actual y=eth/angulos": "eth/angulos f=ancho",
           "hib x=actual y=eth8/plano": "eth8/plano f=ancho"}
HYBRIDS = {h: src for h, src in HYBRIDS.items() if src in CANDIDATES}


# ---------------------------------------------------------------- conjuntos de datos

class Dataset:
    """Una grabacion guiada o una calibracion con validacion; sabe que frames importan."""

    def __init__(self, path: Path):
        self.path = path
        if (path / "labels.json").exists():
            self.kind = "guiada"
            self.recording = path
            self.labels = json.loads((path / "labels.json").read_text(encoding="utf-8"))
            segs = {s["name"]: s for s in self.labels}
            # Ventanas relativas al primer frame (como en record_gaze_clips.py).
            self.rel_windows = [(segs["fijacion_quieta"]["t_start"], segs["fijacion_quieta"]["t_end"])]
            self.rel_windows += [(p["t_start"], p["t_end"]) for p in segs["recorrido"]["points"]]
        else:
            self.kind = "calibracion"
            self.stored = artifact.load_data(path)
            val = artifact.load_validation(path)
            if val is None or val[1] is None:
                raise SystemExit(f"{path}: la calibracion no tiene validacion con muestras")
            self.val_data = val[1]
            if not self.stored.meta.recording:
                raise SystemExit(f"{path}: la calibracion no tiene grabacion (--record)")
            self.recording = Path(self.stored.meta.recording)
            self.abs_windows = []
            for data in (self.stored.data, self.val_data):
                cfg = data.config
                for rec in data.points:
                    for att in rec.attempts:
                        lo = att.t_start + cfg.settle_s
                        self.abs_windows.append((lo, lo + cfg.collect_s))

    def needed(self, t: float, t0: float) -> bool:
        """Si el frame cae en alguna ventana que se mide (solo ahi se corren las CNN)."""
        if self.kind == "guiada":
            r = t - t0
            return any(a <= r < b for a, b in self.rel_windows)
        return any(a <= t < b for a, b in self.abs_windows)


# ---------------------------------------------------------------- ptgaze

def make_estimator(model: str, w: int, h: int, focal: float) -> GazeEstimator:
    name, download = MODELS[model]
    root = pathlib.Path(ptgaze.__file__).parent
    cfg = OmegaConf.load(root / f"data/configs/{name}.yaml")
    cfg.PACKAGE_ROOT = str(root)
    cfg.gaze_estimator.checkpoint = str(download())
    cfg.gaze_estimator.use_dummy_camera_params = True
    cfg.gaze_estimator.dummy_camera_size = [w, h]
    cfg.face_detector.mediapipe_model_path = str(Path("models/face_landmarker.task").resolve())
    ge = GazeEstimator(cfg)
    # Camara con la focal pedida (centro en el medio, sin distorsion); atributos privados de ptgaze.
    K = np.array([[focal, 0, w // 2], [0, focal, h // 2], [0, 0, 1]], dtype=float)
    ge.camera = Camera(width=w, height=h, camera_matrix=K, dist_coefficients=np.zeros((5, 1)))
    ge._head_pose_normalizer = HeadPoseNormalizer(
        ge.camera, ge._normalized_camera, cfg.gaze_estimator.normalized_camera_distance)
    if model == "eth8":
        if not ETH_INT8.exists():
            raise SystemExit(f"falta {ETH_INT8}: correr antes preliminaries/quantize_eth.py")
        sess = ort.InferenceSession(str(ETH_INT8), providers=["CPUExecutionProvider"])
        ge._gaze_estimation_model = lambda x: torch.from_numpy(sess.run(None, {"input": x.numpy()})[0])
    return ge


def to_face(obs: FaceObs) -> Face:
    pts = np.asarray(obs.landmarks, dtype=np.float64)[:468]   # la malla 3D de ptgaze no usa el iris
    return Face(np.vstack([pts.min(0), pts.max(0)]), pts)


def face_distance(obs: FaceObs, camera: Camera) -> float:
    hp = FACE_MODEL.estimate_head_pose(to_face(obs).landmarks, camera)
    return float(np.linalg.norm(hp.position))


def angles(g: np.ndarray) -> tuple[float, float]:
    """(yaw, pitch) en radianes; x de la imagen sin espejar, y hacia abajo."""
    return float(np.arctan2(g[0], -g[2])), float(np.arcsin(np.clip(g[1], -1, 1)))


def on_plane(c: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    """Corte del rayo c + s*g con el plano de la camara (z = 0), en metros."""
    if g[2] >= -1e-6:               # no mira hacia la camara: el rayo no corta el plano
        return np.nan, np.nan
    s = -c[2] / g[2]
    p = c + s * g
    return float(p[0]), float(p[1])


def features(model: str, face: Face) -> dict[str, list[float]]:
    if model.startswith("eth"):
        parts = [(face.center, face.gaze_vector)] * 2
    else:
        parts = [(face.reye.center, face.reye.gaze_vector), (face.leye.center, face.leye.gaze_vector)]
    return {"angulos": [v for _, g in parts for v in angles(g)],
            "plano": [v for c, g in parts for v in on_plane(c, g)]}


# ---------------------------------------------------------------- procesamiento (con cache)

def process(ds: Dataset, out: Path) -> dict:
    cache = out / CACHE_NAME
    if cache.exists() and not args.no_cache:
        z = np.load(cache, allow_pickle=False)
        if float(z["distance_cm"]) == args.distance_cm:
            print(f"  cache: {cache}")
            return {k: z[k] for k in z.files}

    # Pasada 1: deteccion de todos los frames (MediaPipe necesita la secuencia completa).
    dets, ts = [], []
    with ReplaySource(ds.recording) as src, MediaPipeDetector() as det:
        while (frame := src.read()) is not None:
            dets.append(det(frame))
            ts.append(frame.t)
            size = frame.image.shape[1], frame.image.shape[0]
    ts = np.array(ts)
    t0 = ts[0]
    w, h = size
    need = np.array([isinstance(d, FaceObs) and ds.needed(t, t0) for d, t in zip(dets, ts)])
    print(f"  {len(dets)} frames, {need.sum()} con cara dentro de las ventanas")

    # Focal: la que lleva la mediana de la distancia estimada a --distance-cm (d es proporcional a f).
    approx = Camera.create_dummy(w, h)
    sample = [dets[i] for i in np.flatnonzero(need)[::10]]
    d_approx = float(np.median([face_distance(o, approx) for o in sample]))
    focal = {"f=ancho": float(w), "f=dist": w * (args.distance_cm / 100) / d_approx}
    print(f"  distancia estimada con f=ancho ({w}): {100 * d_approx:.0f} cm -> "
          f"focal para {args.distance_cm:.0f} cm: {focal['f=dist']:.0f} px "
          f"({np.degrees(2 * np.arctan(w / 2 / focal['f=dist'])):.0f} grados de campo horizontal)")

    n = len(dets)
    feats = {c: np.full((n, 4), np.nan) for c in CANDIDATES}
    for i, d in enumerate(dets):
        if isinstance(d, FaceObs):
            e = ESTIMATOR(d)
            if isinstance(e, GazeFeat):
                feats[ACTUAL][i] = e.vec
    ms = {f"{m} {f}": [] for m in RUN_MODELS for f in FOCALS}
    estimators = {(m, f): make_estimator(m, w, h, focal[f]) for m in RUN_MODELS for f in FOCALS}
    # Las flechas comparan eth y mpii con f=dist: solo en la corrida por defecto.
    viz_frames = viz_targets(ds, ts, need) if args.viz and DEFAULT_RUN and ds.kind == "guiada" else {}

    # Pasada 2: las CNN, solo en los frames que se miden.
    with ReplaySource(ds.recording) as src:
        i = -1
        while (frame := src.read()) is not None:
            i += 1
            if not need[i]:
                continue
            faces = {}
            for (m, f), ge in estimators.items():
                face = to_face(dets[i])
                t_a = time.perf_counter()
                ge.estimate_gaze(frame.image, face)
                ms[f"{m} {f}"].append(1000 * (time.perf_counter() - t_a))
                for feat, vec in features(m, face).items():
                    feats[f"{m}/{feat} {f}"][i] = vec
                faces[(m, f)] = face
            if i in viz_frames:
                draw(frame.image, faces, estimators, out / "viz" / f"{viz_frames[i]}.png")
            if i % 300 == 0:
                print(f"    frame {i}/{n}", flush=True)
    for ge in estimators.values():
        ge.close()

    res = {"t": ts, "t0": np.array(t0), "distance_cm": np.array(args.distance_cm),
           "focal_ancho": np.array(focal["f=ancho"]), "focal_dist": np.array(focal["f=dist"]),
           "d_approx_cm": np.array(100 * d_approx), "has_face": np.array([isinstance(d, FaceObs) for d in dets])}
    for c, F in feats.items():
        res[f"feat::{c}"] = F
    for k, v in ms.items():
        res[f"ms::{k}"] = np.array(v)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **res)
    return res


# ---------------------------------------------------------------- verificacion visual

def viz_targets(ds: Dataset, ts: np.ndarray, need: np.ndarray) -> dict[int, str]:
    """Un frame por punto del recorrido: el del medio de la ventana."""
    segs = {s["name"]: s for s in ds.labels}
    out = {}
    for p in segs["recorrido"]["points"]:
        mid = ts[0] + (p["t_start"] + SKIP_START_S + p["t_end"]) / 2
        cands = np.flatnonzero(need)
        if len(cands):
            i = int(cands[np.argmin(np.abs(ts[cands] - mid))])
            tx, ty = p["target"]
            out[i] = f"punto_{p['index']:02d}_x{tx:.0f}_y{ty:.0f}"
    return out


def draw(image: np.ndarray, faces: dict, estimators: dict, file: Path) -> None:
    """Flechas de mirada (f=dist) sobre la imagen SIN espejar, mas los recortes normalizados."""
    img = image.copy()
    colors = {"eth": (0, 0, 255), "mpii": (0, 200, 0)}
    for m in colors:
        face, cam = faces[(m, "f=dist")], estimators[(m, "f=dist")].camera
        parts = [face] if m == "eth" else [face.reye, face.leye]
        for part in parts:
            a, b = cam.project_points(np.vstack([part.center, part.center + 0.08 * part.gaze_vector]))
            cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b), colors[m], 2, tipLength=0.2)
    patch = faces[("eth", "f=dist")].normalized_image
    img[10:10 + patch.shape[0], 10:10 + patch.shape[1]] = patch
    y = 20 + patch.shape[0]
    for eye in (faces[("mpii", "f=dist")].reye, faces[("mpii", "f=dist")].leye):
        e = cv2.resize(eye.normalized_image, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        img[y:y + e.shape[0], 10:10 + e.shape[1]] = cv2.cvtColor(e, cv2.COLOR_GRAY2BGR)
        y += e.shape[0] + 5
    cv2.putText(img, "rojo: eth-xgaze  verde: mpiigaze (imagen sin espejar)", (10, image.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(file), img)


# ---------------------------------------------------------------- metricas

def mean_eyes(F):
    return (F[:, :2] + F[:, 2:]) / 2


def interior_axes(X: np.ndarray, Y: np.ndarray, factory) -> np.ndarray | None:
    """Como interior_validation_px, pero por eje: (n_interior, 2) con |dx|, |dy|."""
    xs, ys = np.unique(Y[:, 0]), np.unique(Y[:, 1])
    if len(xs) < 4 or len(ys) < 4:
        return None
    inner = ~np.isin(Y[:, 0], xs[[0, -1]]) & ~np.isin(Y[:, 1], ys[[0, -1]])
    mapper = factory().fit(X[~inner], Y[~inner])
    return np.abs(mapper.predict(X[inner]) - Y[inner])


def eval_guided(ds: Dataset, res: dict, cand: str) -> dict:
    F, t = res[f"feat::{cand}"], res["t"] - float(res["t0"])
    ok = ~np.isnan(F).any(axis=1)

    def window(a, b):
        sel = ok & (t >= a + SKIP_START_S) & (t < b - SKIP_END_S)
        return F[sel]

    segs = {s["name"]: s for s in ds.labels}
    q = segs["fijacion_quieta"]
    nan = float("nan")
    m = dict.fromkeys(("err", "err_x", "err_y", "jit_x", "jit_y", "loo_x", "loo_y"), nan)
    noise2 = fixation_noise(mean_eyes(window(q["t_start"], q["t_end"])))
    med4, targets = [], []
    for p in segs["recorrido"]["points"]:
        P = window(p["t_start"], p["t_end"])
        if len(P):
            med4.append(np.median(P, axis=0))
            targets.append(p["target"])
    if len(med4) < MIN_POINTS:
        return m
    X, Y = np.array(med4), np.array(targets, dtype=float)
    sx, sy = sensitivity(mean_eyes(X), Y)
    m["jit_x"], m["jit_y"] = jitter_px(noise2, sx, sy)
    loo = loo_px(X, Y, PolyMapper)
    m["loo_x"], m["loo_y"] = float(np.median(loo[:, 0])), float(np.median(loo[:, 1]))
    inner = interior_axes(X, Y, PolyMapper)
    if inner is not None:   # media, igual que compare_estimators.py
        m["err"] = float(np.mean(np.linalg.norm(inner, axis=1)))
        m["err_x"], m["err_y"] = float(np.mean(inner[:, 0])), float(np.mean(inner[:, 1]))
    return m


class Cached:
    """Estimador que devuelve el feature ya calculado para el frame de ese timestamp."""

    def __init__(self, res: dict, cand: str):
        self.estimator_id = cand
        F = res[f"feat::{cand}"]
        self._by_t = {float(t): F[i] for i, t in enumerate(res["t"])}

    def __call__(self, obs: FaceObs):
        v = self._by_t.get(float(obs.t))
        if v is None or np.isnan(v).any():
            return Invalid(obs.t, "sin feature")
        return GazeFeat(obs.t, v.copy(), self.estimator_id)


def eval_calibration(ds: Dataset, res: dict, cand: str) -> dict:
    nan = float("nan")
    m = dict.fromkeys(("err", "err_x", "err_y", "jit_x", "jit_y", "loo_x", "loo_y"), nan)
    est = Cached(res, cand)
    # FaceObs livianas con el t de cada frame con cara: reestimate solo necesita (t, deteccion).
    dets = [(float(t), FaceObs(float(t), None, None, None) if face else Invalid(float(t), "sin cara"))
            for t, face in zip(res["t"], res["has_face"])]
    cal = reestimate(ds.stored.data, dets, est)
    val = reestimate(ds.val_data, dets, est, session_cfg=ds.val_data.config)
    _, X, Y, _ = aggregate_points(cal)
    if len(X) < MIN_POINTS:
        return m
    mapper = PolyMapper(PolyMapperConfig(**ds.stored.meta.mapper_config)).fit(X, Y)
    rep = validation_report(val, mapper)   # medianas, igual que el modo VALIDANDO
    m["err"], m["err_x"], m["err_y"] = rep.median_px, rep.median_x_px, rep.median_y_px
    loo = loo_px(X, Y, lambda: PolyMapper(PolyMapperConfig(**ds.stored.meta.mapper_config)))
    m["loo_x"], m["loo_y"] = float(np.median(loo[:, 0])), float(np.median(loo[:, 1]))
    return m


# ---------------------------------------------------------------- main

def fmt(v, w=7):
    return f"{v:{w}.0f}" if not np.isnan(v) else f"{'-':>{w}s}"


print(f"torch {torch.__version__}, {torch.get_num_threads()} hilos; distancia {args.distance_cm:.0f} cm")
rows, timings = [], {}
for path in args.paths + args.extra:
    primary = path in args.paths
    ds = Dataset(path)
    print(f"\n=== {path} ({ds.kind}{'' if primary else ', informativo'}) ===")
    res = process(ds, OUT / path.name)
    for hyb, cnn in HYBRIDS.items():
        H = res[f"feat::{ACTUAL}"].copy()
        H[:, [1, 3]] = res[f"feat::{cnn}"][:, [1, 3]]
        res[f"feat::{hyb}"] = H
    print(f"  focal f=dist: {float(res['focal_dist']):.0f} px (distancia con f=ancho: {float(res['d_approx_cm']):.0f} cm)")
    for k in res:
        if k.startswith("ms::"):
            timings.setdefault(k[4:], []).extend(res[k].tolist())
    print(f"  {'candidato':24s} {'error':>7s} {'err x':>7s} {'err y':>7s} {'temb x':>7s} {'temb y':>7s} "
          f"{'LOO x':>7s} {'LOO y':>7s}")
    for cand in CANDIDATES + list(HYBRIDS):
        m = eval_guided(ds, res, cand) if ds.kind == "guiada" else eval_calibration(ds, res, cand)
        rows.append({"dataset": path.name, "kind": ds.kind, "primary": primary, "candidate": cand, **m})
        print(f"  {cand:24s} {fmt(m['err'])} {fmt(m['err_x'])} {fmt(m['err_y'])} {fmt(m['jit_x'])} "
              f"{fmt(m['jit_y'])} {fmt(m['loo_x'])} {fmt(m['loo_y'])}")
    if ds.kind == "guiada":
        print("  error = media del error real interior (ajuste con el borde)")
    else:
        print("  error = mediana en los puntos de validacion (ajuste con los de calibracion); "
              "temblor: no aplica")

print("\nTiempo de inferencia por frame (solo el modelo, sin deteccion):")
for k, v in timings.items():
    p50, p95 = np.percentile(v, [50, 95])
    print(f"  {k:14s} p50 {p50:5.1f} ms  p95 {p95:5.1f} ms  {'entra' if p50 <= MODEL_BUDGET_MS else 'NO entra'}"
          f" (presupuesto {MODEL_BUDGET_MS:.0f} ms)")

# Criterio de exito (fijado antes de correr): >= 30% menos error real en >= 3 de los conjuntos
# principales, sin empeorar el eje x (media de err_x sobre esos conjuntos) y dentro del presupuesto.
prim = [r for r in rows if r["primary"]]
base = {r["dataset"]: r for r in prim if r["candidate"] == ACTUAL}
print(f"\nCriterio sobre {len(base)} conjuntos principales "
      f"(>= {IMPROVEMENT:.0%} menos error en >= {MIN_WINS}, x no peor, tiempo):")
print(f"  {'candidato':24s} {'gana en':>8s} {'err medio':>10s} {'x medio':>8s} {'y medio':>8s}  tiempo")
for cand in CANDIDATES + list(HYBRIDS):
    rs = [r for r in prim if r["candidate"] == cand]
    wins = sum(r["err"] <= (1 - IMPROVEMENT) * base[r["dataset"]]["err"] for r in rs)
    err, ex, ey = (float(np.mean([r[k] for r in rs])) for k in ("err", "err_x", "err_y"))
    if cand == ACTUAL:
        print(f"  {cand:24s} {'-':>8s} {err:10.0f} {ex:8.0f} {ey:8.0f}  (control)")
        continue
    x_ok = ex <= np.mean([b["err_x"] for b in base.values()])
    src = HYBRIDS.get(cand, cand)
    model_key = src.split("/")[0] + " " + src.split(" ")[1]
    t_ok = np.percentile(timings[model_key], 50) <= MODEL_BUDGET_MS
    verdict = "CUMPLE" if wins >= MIN_WINS and x_ok and t_ok else "no cumple"
    print(f"  {cand:24s} {wins:5d}/{len(rs)} {err:10.0f} {ex:8.0f} {ey:8.0f}  "
          f"{'ok' if t_ok else 'excede'}  x {'ok' if x_ok else 'peor'}  -> {verdict}"
          + ("  (post hoc)" if cand in HYBRIDS else ""))

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "resultados.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"\n-> {OUT / 'resultados.csv'}" + (f"; flechas en {OUT}/<grabacion>/viz/" if args.viz else ""))
