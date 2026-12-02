"""L2CS-Net (Gaze360, ResNet-50) contra ETH-XGaze sobre las mismas grabaciones.

Criterio de exito fijado antes de correr. ETH `base` sale del cache de spike_eth_patch_avg.py;
L2CS se calcula aca sobre los mismos frames y se guarda en preliminaries/out/spike_l2cs/<nombre>.npz
(angulos crudos de las dos cabezas a 448 y 224, y el centro de la cara del PnP).

Pesos: models/l2cs_gaze360_resnet50.safetensors (py-feat/l2cs en Hugging Face).

Uso:  uv run --group spike preliminaries/spike_l2cs.py
"""

import json
import time
from pathlib import Path

import gaze_tracker  # noqa: F401  # primero: desactiva las HW transforms de MSMF antes de importar cv2

import cv2
import numpy as np
import torch
import torchvision
from safetensors.torch import load_file

from gaze_tracker.calibration import artifact
from gaze_tracker.calibration.fit import aggregate_points
from gaze_tracker.core.types import FaceObs, GazeFeat, Invalid
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.estimation.eth_xgaze import N_MESH, camera_matrix, head_pose
from gaze_tracker.eval.reprocess import reestimate
from gaze_tracker.filtering.one_euro import FilterConfig, OneEuroFilter
from gaze_tracker.mapping.poly import PolyMapper
from gaze_tracker.sources.replay import ReplaySource

WEIGHTS = Path("models/l2cs_gaze360_resnet50.safetensors")
ETH_CACHE = Path("preliminaries/out/spike_eth_patch_avg")
OUT = Path("preliminaries/out/spike_l2cs")
GUIDED = [
    "20261007-003715-lampara-frontal",
    "20261007-003842-lampara-trasera",
    "20261009-122529",
    "20261009-122639",
    "20261013-112101-buena-luz",
    "20261013-112220-buena-luz",
]
CALIBS = ["20261007-013129", "20261009-085608", "20261009-122841", "20261009-160724", "20261009-164324", "20261013-112419"]
CONVENTION_REC = "20261013-112101-buena-luz"  # donde se fijan las convenciones (antes de mirar errores)
SIZES = (448, 224)
CROP_SCALE = 1.1  # lado del recorte = 1.1 x el lado mayor del rectangulo de los landmarks
SKIP_START_S = 0.8
SKIP_END_S = 0.2
RADIUS = 60.0
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------- modelo


class L2CS:
    def __init__(self):
        net = torchvision.models.resnet50()
        net.fc = torch.nn.Identity()
        sd = load_file(WEIGHTS)
        self.heads = {}
        for name in ("fc_yaw_gaze", "fc_pitch_gaze"):
            lin = torch.nn.Linear(2048, 90)
            lin.load_state_dict({"weight": sd.pop(f"{name}.weight"), "bias": sd.pop(f"{name}.bias")})
            self.heads[name] = lin.eval()
        for k in [k for k in sd if k.startswith("fc_finetune")]:
            sd.pop(k)
        net.load_state_dict(sd, strict=True)
        self.net = net.eval()
        self.idx = torch.arange(90, dtype=torch.float32)

    @torch.inference_mode()
    def __call__(self, crop_rgb: np.ndarray, size: int) -> tuple[float, float]:
        """(cabeza fc_yaw_gaze, cabeza fc_pitch_gaze) en grados, sin interpretar."""
        img = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        x = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1)[None].copy())
        f = self.net(x)
        out = []
        for name in ("fc_yaw_gaze", "fc_pitch_gaze"):
            p = torch.softmax(self.heads[name](f), dim=1)
            out.append(float((p * self.idx).sum() * 4 - 180))
        return out[0], out[1]


def face_crop(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    pts = np.asarray(landmarks, dtype=np.float64)[:N_MESH]
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, CROP_SCALE * max(x1 - x0, y1 - y0) / 2
    a, b = int(round(cx - half)), int(round(cy - half))
    side = int(round(2 * half))
    h, w = image.shape[:2]
    pad = max(0, -a, -b, a + side - w, b + side - h)
    if pad:
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        a, b = a + pad, b + pad
    return cv2.cvtColor(image[b : b + side, a : a + side], cv2.COLOR_BGR2RGB)


def recording_of(name: str) -> Path:
    if name in GUIDED:
        return Path("recordings") / name
    return Path(artifact.load_data(Path("calibrations/default") / name).meta.recording)


def compute(name: str, model: L2CS) -> dict:
    cache = OUT / f"{name}.npz"
    if cache.exists():
        return dict(np.load(cache))
    eth = np.load(ETH_CACHE / f"{name}.npz")
    ts, ang, origin = [], {s: [] for s in SIZES}, []
    t0 = time.perf_counter()
    with ReplaySource(recording_of(name)) as src, MediaPipeDetector() as det:
        while (frame := src.read()) is not None:
            d = det(frame)
            ts.append(frame.t)
            pose = None
            if isinstance(d, FaceObs):
                h, w = frame.image.shape[:2]
                pose = head_pose(np.asarray(d.landmarks)[:N_MESH], camera_matrix(w, h))
            if pose is None:
                origin.append(np.full(3, np.nan))
                for s in SIZES:
                    ang[s].append((np.nan, np.nan))
                continue
            origin.append(pose[1])
            crop = face_crop(frame.image, d.landmarks)
            for s in SIZES:
                ang[s].append(model(crop, s))
    t = np.array(ts)
    if not np.allclose(t, eth["t"]):
        raise RuntimeError(f"{name}: los frames no coinciden con el cache de ETH")
    res = {"t": t, "origin": np.array(origin)}
    res.update({f"ang{s}": np.array(ang[s]) for s in SIZES})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **res)
    print(f"  {name}: {len(t)} frames en {time.perf_counter() - t0:.0f} s")
    return res


# ---------------------------------------------------------------- features


def plane(ang: np.ndarray, origin: np.ndarray, conv: dict) -> np.ndarray:
    """[X, Y, X, Y] con el corte del rayo con el plano de la camara (como el feature plano de ETH)."""
    hor, ver = ang[:, conv["hor"]], ang[:, 1 - conv["hor"]]
    X = origin[:, 0] + conv["sx"] * origin[:, 2] * np.tan(np.radians(hor))
    Y = origin[:, 1] + conv["sy"] * origin[:, 2] * np.tan(np.radians(ver))
    return np.column_stack([X, Y, X, Y])


def raw(ang: np.ndarray, conv: dict) -> np.ndarray:
    hor, ver = ang[:, conv["hor"]], ang[:, 1 - conv["hor"]]
    return np.column_stack([hor, ver, hor, ver])


def labels_of(name: str) -> dict:
    path = Path("recordings") / name / "labels.json"
    return {s["name"]: s for s in json.loads(path.read_text(encoding="utf-8"))}


def fix_convention(res: dict) -> dict:
    """Regla fijada antes de correr: cabeza horizontal por correlacion con la x del recorrido; signos
    por quietud del punto en fijacion_cabeza. Solo en CONVENTION_REC, a 448."""
    t, ang, o = res["t"] - res["t"][0], res["ang448"], res["origin"]
    lab = labels_of(CONVENTION_REC)
    ok = ~np.isnan(ang).any(axis=1)
    tx, ty, sel = [], [], []
    for p in lab["recorrido"]["points"]:
        m = ok & (t >= p["t_start"] + SKIP_START_S) & (t < p["t_end"] - SKIP_END_S)
        sel.append(m)
        tx += [p["target"][0]] * int(m.sum())
    rows = np.concatenate([ang[m] for m in sel])
    corr = [abs(np.corrcoef(rows[:, k], tx)[0, 1]) for k in (0, 1)]
    hor = int(np.argmax(corr))
    s = lab["fijacion_cabeza"]
    m = ok & (t >= s["t_start"] + SKIP_START_S) & (t < s["t_end"] - SKIP_END_S)
    conv = {"hor": hor}
    for axis, key in ((0, "sx"), (1, "sy")):
        spread = {}
        for sign in (1, -1):
            f = plane(ang[m], o[m], {"hor": hor, "sx": sign, "sy": sign})[:, axis]
            spread[sign] = np.std(f)
        conv[key] = min(spread, key=spread.get)
    print(f"convencion: correlacion con x {corr[0]:.2f} / {corr[1]:.2f} -> {conv}")
    return conv


# ---------------------------------------------------------------- metricas (de spike_eth_patch_avg)


class Cached:
    def __init__(self, t, F, estimator_id):
        self.estimator_id = estimator_id
        self._by_t = {float(ti): f for ti, f in zip(t, F)}

    def __call__(self, obs):
        f = self._by_t.get(float(obs.t))
        if f is None or np.isnan(f).any():
            return Invalid(obs.t, "sin feature")
        return GazeFeat(obs.t, f.copy(), self.estimator_id)


def points_of(name, t, F, has_face):
    ok = ~np.isnan(F).any(axis=1)
    if name in GUIDED:
        lab = labels_of(name)
        pts = [
            (p["t_start"] + t[0], p["t_start"] + SKIP_START_S + t[0], p["t_end"] - SKIP_END_S + t[0], tuple(p["target"]))
            for p in lab["recorrido"]["points"]
        ]
        X = [np.median(F[ok & (t >= a) & (t < b)], axis=0) for _, a, b, _ in pts]
        return pts, np.array(X), np.array([p[3] for p in pts], dtype=float)
    stored = artifact.load_data(Path("calibrations/default") / name)
    dets = [(float(ti), FaceObs(float(ti), None) if face else Invalid(float(ti), "sin cara")) for ti, face in zip(t, has_face)]
    data = reestimate(stored.data, dets, Cached(t, F, "spike"))
    cfg = data.config
    pts = sorted(
        (p.accepted_attempt.t_start, p.accepted_attempt.t_start + cfg.settle_s,
         p.accepted_attempt.t_start + cfg.settle_s + cfg.collect_s, tuple(p.target))
        for p in data.points
        if p.accepted_attempt is not None
    )
    _, X, Y, _ = aggregate_points(data)
    return pts, np.asarray(X), np.asarray(Y, dtype=float)


def interior(X, Y):
    xs, ys = np.unique(Y[:, 0]), np.unique(Y[:, 1])
    inner = ~np.isin(Y[:, 0], xs[[0, -1]]) & ~np.isin(Y[:, 1], ys[[0, -1]])
    e = PolyMapper().fit(X[~inner], Y[~inner]).predict(X[inner]) - Y[inner]
    return float(np.mean(np.linalg.norm(e, axis=1)))


def evaluate(name, t, F, has_face):
    ok = ~np.isnan(F).any(axis=1)
    pts, X, Y = points_of(name, t, F, has_face)
    P = np.full((len(t), 2), np.nan)
    mapper = PolyMapper().fit(X, Y)
    P[ok] = mapper.predict(F[ok])
    f = OneEuroFilter(FilterConfig())
    Pf = np.array([f.step(None if np.isnan(p).any() else tuple(p), ti) or (np.nan, np.nan) for ti, p in zip(t, P)])
    jit, jit_f = [], []
    for _, a, b, _ in pts:
        sel = (t >= a) & (t < b)
        if np.sum(~np.isnan(P[sel]).any(axis=1)) >= 5:
            jit.append(np.nanstd(P[sel], axis=0).mean())
            jit_f.append(np.nanstd(Pf[sel], axis=0).mean())
    out = {"err": interior(X, Y), "jit": float(np.median(jit)), "jit_f": float(np.median(jit_f))}
    if name in GUIDED:
        s = labels_of(name)["fijacion_cabeza"]
        sel = ok & (t >= s["t_start"] + SKIP_START_S + t[0]) & (t < s["t_end"] - SKIP_END_S + t[0])
        out["cabeza"] = float(np.median(np.linalg.norm(mapper.predict(F[sel]) - s["target"], axis=1)))
    return out


# ---------------------------------------------------------------- main

torch.set_num_threads(max(1, torch.get_num_threads()))
model = L2CS()
names = [CONVENTION_REC] + [n for n in GUIDED + CALIBS if n != CONVENTION_REC]
results = {n: compute(n, model) for n in names}
conv = fix_convention(results[CONVENTION_REC])

VARIANTS = {
    "ETH": lambda r, e: e["feat::base"],
    "L2CS plano 448": lambda r, e: plane(r["ang448"], r["origin"], conv),
    "L2CS angulos 448": lambda r, e: raw(r["ang448"], conv),
    "L2CS plano 224": lambda r, e: plane(r["ang224"], r["origin"], conv),
}
table = {v: {} for v in VARIANTS}
for n in GUIDED + CALIBS:
    r, e = results[n], dict(np.load(ETH_CACHE / f"{n}.npz"))
    for v, make in VARIANTS.items():
        table[v][n] = evaluate(n, r["t"], make(r, e), e["has_face"])

print(f"\n{'conjunto':34}" + "".join(f" | {v:>20}" for v in VARIANTS) + "   (error interior / temblor filtrado)")
for n in GUIDED + CALIBS:
    print(f"{n:34}" + "".join(f" | {table[v][n]['err']:9.0f} / {table[v][n]['jit_f']:6.0f}  " for v in VARIANTS))
print("\nmedia:")
for v in VARIANTS:
    rows = table[v].values()
    head = [x["cabeza"] for x in rows if "cabeza" in x]
    print(
        f"  {v:18} error {np.mean([x['err'] for x in rows]):5.0f}  temblor {np.mean([x['jit'] for x in rows]):5.0f}"
        f"  filtrado {np.mean([x['jit_f'] for x in rows]):5.0f}  cabeza en movimiento {np.mean(head):5.0f}"
    )

eth = np.array([table["ETH"][n]["err"] for n in GUIDED + CALIBS])
cand = np.array([table["L2CS plano 448"][n]["err"] for n in GUIDED + CALIBS])
wins = int((cand < eth).sum())
ratio = cand.mean() / eth.mean()
print(f"\nL2CS plano 448 contra ETH: error {ratio:.2f} x (hace falta <= 0.80), gana en {wins} de 12 (hacen falta 8)")
print("PASA el criterio" if ratio <= 0.8 and wins >= 8 else "NO pasa el criterio")
