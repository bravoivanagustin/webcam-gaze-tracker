"""Sondeo lineal de ETH-XGaze: la penultima capa de la red tiene informacion que el feature tira?

Criterio de exito fijado antes de correr.

1. Para cada sesion (guiada o calibracion grabada), detecta todos los frames y, en las
   ventanas de fijacion etiquetadas, calcula con la red FP32 (PyTorch, ptgaze):
   - la descripcion de 512 numeros (penultima capa);
   - el feature plano de ETH (angulos -> rayo -> plano de la camara), como el estimador.
   Cache en preliminaries/out/spike_personal_probe/<sesion>.npz.
2. Compara, en los puntos de prueba de cada sesion (interiores de la guiada, o los de
   validacion de la calibracion):
   A. el feature plano + PolyMapper de la sesion (el pipeline actual);
   B. Ridge de las descripciones a la pantalla, solo con la sesion;
   C. Ridge global entrenado con los otros dias + PolyMapper de la sesion sobre su prediccion.

Necesita el grupo `spike` (torch, timm, ptgaze).
Uso:  uv run --group spike preliminaries/spike_personal_probe.py
"""
import json
from pathlib import Path

import gaze_tracker  # noqa: F401  (antes que cv2)
import numpy as np
import timm
import torch
from ptgaze.utils import download_ethxgaze_model
from safetensors.torch import load_file
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gaze_tracker.calibration import artifact
from gaze_tracker.core.types import FaceObs
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.estimation.eth_xgaze import (
    EYE_1_CORNERS, EYE_2_CORNERS, N_MESH, angles_to_vector, camera_matrix, head_pose,
    intersect_camera_plane, normalize_face, normalizing_rotation, preprocess,
)
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig
from gaze_tracker.sources.replay import ReplaySource

OUT = Path("preliminaries/out/spike_personal_probe")
SKIP_START_S, SKIP_END_S = 0.8, 0.2
GUIDED = ["20261006-202140-lampara-frontal", "20261006-202604-lampara-trasera",
          "20261007-003715-lampara-frontal", "20261007-003842-lampara-trasera",
          "20261009-122529", "20261009-122639", "20261013-112101-buena-luz", "20261013-112220-buena-luz"]
CALIBS = ["20261007-005850", "20261007-013129", "20261009-085608", "20261009-122841",
          "20261009-160724", "20261009-164324", "20261013-112419"]
ALPHAS = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]

net = timm.create_model("resnet18", num_classes=2)
net.load_state_dict(load_file(download_ethxgaze_model()))
net.eval()


# ---------------------------------------------------------------- ventanas etiquetadas

def windows(name: str):
    """(grabacion, [(a, b, target, split)], tiempos relativos?). split: 'train' o 'test'."""
    if name in GUIDED:
        rec = Path("recordings") / name
        labels = {s["name"]: s for s in json.loads((rec / "labels.json").read_text(encoding="utf-8"))}
        pts = labels["recorrido"]["points"]
        xs = sorted({p["target"][0] for p in pts})
        ys = sorted({p["target"][1] for p in pts})
        out = []
        for p in pts:
            x, y = p["target"]
            border = x in (xs[0], xs[-1]) or y in (ys[0], ys[-1])
            out.append((p["t_start"] + SKIP_START_S, p["t_end"] - SKIP_END_S, tuple(p["target"]),
                        "train" if border else "test"))
        return rec, out, True
    path = Path("calibrations/default") / name
    stored = artifact.load_data(path)
    cfg = stored.data.config
    out = []

    def add(data, split):
        for p in data.points:
            att = p.accepted_attempt
            if att is not None:
                a = att.t_start + cfg.settle_s
                out.append((a, a + cfg.collect_s, tuple(p.target), split))

    add(stored.data, "train")
    val = artifact.load_validation(path)
    if val is not None and val[1] is not None:
        add(val[1], "test")
    return Path(stored.meta.recording), sorted(out), False


def describe(image: np.ndarray, landmarks: np.ndarray):
    """(descripcion 512, feature plano 2) o None."""
    pts = np.asarray(landmarks, dtype=np.float64)[:N_MESH]
    if np.linalg.norm(pts[EYE_2_CORNERS[1]] - pts[EYE_1_CORNERS[0]]) < 20:
        return None
    h, w = image.shape[:2]
    K = camera_matrix(w, h)
    pose = head_pose(pts, K)
    if pose is None:
        return None
    rot, center = pose
    R = normalizing_rotation(center, rot)
    patch = normalize_face(image, K, R, float(np.linalg.norm(center)))
    with torch.no_grad():
        feats = net.forward_head(net.forward_features(torch.from_numpy(preprocess(patch))), pre_logits=True)
        pitch, yaw = net.fc(feats)[0].numpy().astype(np.float64)
    hit = intersect_camera_plane(center, angles_to_vector(pitch, yaw) @ R)
    if hit is None:
        return None
    return feats[0].numpy().astype(np.float32), np.array([hit[0], hit[1]])


def compute(name: str) -> dict:
    cache = OUT / f"{name}.npz"
    if cache.exists():
        return dict(np.load(cache))
    rec, wins, relative = windows(name)
    end = max(b for _, b, _, _ in wins)
    E, F, T, P, S = [], [], [], [], []
    t0 = None
    with ReplaySource(rec) as src, MediaPipeDetector() as det:
        while (frame := src.read()) is not None:
            t0 = frame.t if t0 is None else t0
            t = frame.t - t0 if relative else frame.t
            if t > end:
                break
            d = det(frame)   # todos los frames: el tracking de MediaPipe depende de la secuencia
            k = next((i for i, (a, b, _, _) in enumerate(wins) if a <= t < b), None)
            if k is None or not isinstance(d, FaceObs):
                continue
            r = describe(frame.image, d.landmarks)
            if r is None:
                continue
            E.append(r[0])
            F.append(r[1])
            P.append(k)
    res = {"emb": np.array(E), "feat": np.array(F), "point": np.array(P),
           "target": np.array([w[2] for w in wins], dtype=float),
           "split": np.array([w[3] for w in wins])}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **res)
    return res


# ---------------------------------------------------------------- metodos

def per_point(values: np.ndarray, point: np.ndarray, ids) -> np.ndarray:
    return np.array([np.median(values[point == k], axis=0) for k in ids])


def as4(X2: np.ndarray) -> np.ndarray:
    """PolyMapper promedia ojos (x1, y1, x2, y2): el feature 2-d va repetido, como el de ETH."""
    return np.hstack([X2, X2])


def split_ids(res, split):
    present = set(np.unique(res["point"]))
    return [k for k in range(len(res["target"])) if res["split"][k] == split and k in present]


def errors(pred: np.ndarray, Y: np.ndarray) -> tuple[float, float, float]:
    e = np.abs(pred - Y)
    return float(np.linalg.norm(e, axis=1).mean()), float(e[:, 0].mean()), float(e[:, 1].mean())


def method_a(res):
    tr, te = split_ids(res, "train"), split_ids(res, "test")
    m = PolyMapper().fit(as4(per_point(res["feat"], res["point"], tr)), res["target"][tr])
    return errors(m.predict(as4(per_point(res["feat"], res["point"], te))), res["target"][te])


def ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def method_b(res):
    tr, te = split_ids(res, "train"), split_ids(res, "test")
    emb, pt, Yall = res["emb"], res["point"], res["target"]
    in_tr = np.isin(pt, tr)
    best, best_alpha = np.inf, None
    for alpha in ALPHAS:   # elegir alpha dejando un punto afuera, dentro del entrenamiento
        errs = []
        for k in tr:
            fit = in_tr & (pt != k)
            m = ridge(alpha).fit(emb[fit], Yall[pt[fit]])
            errs.append(np.linalg.norm(np.median(m.predict(emb[pt == k]), axis=0) - Yall[k]))
        if np.mean(errs) < best:
            best, best_alpha = np.mean(errs), alpha
    m = ridge(best_alpha).fit(emb[in_tr], Yall[pt[in_tr]])
    pred = np.array([np.median(m.predict(emb[pt == k]), axis=0) for k in te])
    return errors(pred, Yall[te])


def frames_xy(res):
    return res["emb"], res["target"][res["point"]]


def fit_global(train_sessions: dict) -> object:
    """Ridge global; alpha por validacion cruzada dejando un dia afuera (entre los de entrenamiento)."""
    days = sorted({day(n) for n in train_sessions})
    best, best_alpha = np.inf, None
    for alpha in ALPHAS:
        errs = []
        for d in days:
            fit = [frames_xy(r) for n, r in train_sessions.items() if day(n) != d]
            held = [frames_xy(r) for n, r in train_sessions.items() if day(n) == d]
            if not fit or not held:
                continue
            m = ridge(alpha).fit(np.vstack([f[0] for f in fit]), np.vstack([f[1] for f in fit]))
            errs += [np.linalg.norm(m.predict(h[0]) - h[1], axis=1).mean() for h in held]
        if errs and np.mean(errs) < best:
            best, best_alpha = np.mean(errs), alpha
    X = np.vstack([frames_xy(r)[0] for r in train_sessions.values()])
    Y = np.vstack([frames_xy(r)[1] for r in train_sessions.values()])
    return ridge(best_alpha).fit(X, Y), best_alpha


def method_c(res, glob, degree=None):
    tr, te = split_ids(res, "train"), split_ids(res, "test")
    G = glob.predict(res["emb"])
    m = PolyMapper() if degree is None else PolyMapper(PolyMapperConfig(degree=degree))
    m.fit(as4(per_point(G, res["point"], tr)), res["target"][tr])
    return errors(m.predict(as4(per_point(G, res["point"], te))), res["target"][te])


def day(name: str) -> str:
    return name[:8]


# ---------------------------------------------------------------- corrida

sessions = {}
for name in GUIDED + CALIBS:
    sessions[name] = compute(name)
    r = sessions[name]
    print(f"{name}: {len(r['emb'])} frames, {len(split_ids(r, 'train'))} entrenamiento / "
          f"{len(split_ids(r, 'test'))} prueba", flush=True)

evaluated = [n for n in sessions if split_ids(sessions[n], "test")]
globals_by_day = {}
for d in sorted({day(n) for n in evaluated}):
    globals_by_day[d] = fit_global({n: r for n, r in sessions.items() if day(n) != d})
    print(f"global sin {d}: alpha {globals_by_day[d][1]:g}", flush=True)

rows = []
for n in evaluated:
    r = sessions[n]
    g = globals_by_day[day(n)][0]
    rows.append((n, method_a(r), method_b(r), method_c(r, g), method_c(r, g, degree=1)))

print(f"\n{'sesion':34s} {'A actual':>16s} {'B propio':>16s} {'C global':>16s} {'C grado 1':>16s}   (error / y)")
for n, a, b, c, c1 in rows:
    print(f"{n:34s} " + " ".join(f"{m[0]:9.0f} / {m[2]:4.0f}" for m in (a, b, c, c1)))
A = np.array([r[1] for r in rows])
B = np.array([r[2] for r in rows])
C = np.array([r[3] for r in rows])
C1 = np.array([r[4] for r in rows])
print("\nmedia:")
for label, M in (("A actual", A), ("B propio", B), ("C global", C), ("C grado 1", C1)):
    print(f"  {label:10s} error {M[:, 0].mean():5.0f}   x {M[:, 1].mean():4.0f}   y {M[:, 2].mean():4.0f}")
wins = int(np.sum(C[:, 0] < A[:, 0]))
checks = {"error <= 0.8 A": C[:, 0].mean() <= 0.8 * A[:, 0].mean(),
          "y <= 0.8 A": C[:, 2].mean() <= 0.8 * A[:, 2].mean(),
          f"mejor en >= 9 de {len(rows)} (gana en {wins})": wins >= 9}
print("\nC contra A: " + ", ".join(f"{k}: {'si' if v else 'NO'}" for k, v in checks.items()))
print("PASA: vale la pena el nivel 2" if all(checks.values()) else "NO pasa el criterio")
