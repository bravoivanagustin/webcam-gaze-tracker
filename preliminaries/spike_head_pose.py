"""¿Cuanto del error de ETH explica la pose de la cabeza? Diagnostico sobre las guiadas.

Criterio de exito fijado antes de correr. El feature de ETH sale del cache de
spike_eth_patch_avg.py; la pose (PnP de produccion) se calcula aca sobre los mismos frames y se
guarda en preliminaries/out/spike_head_pose/<nombre>.npz.

Uso:  uv run preliminaries/spike_head_pose.py
"""

import json
from pathlib import Path

import gaze_tracker  # noqa: F401  # primero: desactiva las HW transforms de MSMF antes de importar cv2

import cv2
import numpy as np
from sklearn.linear_model import Ridge

from gaze_tracker.core.types import FaceObs
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.estimation.eth_xgaze import N_MESH, camera_matrix, head_pose
from gaze_tracker.mapping.poly import PolyMapper
from gaze_tracker.sources.replay import ReplaySource

ETH_CACHE = Path("preliminaries/out/spike_eth_patch_avg")
OUT = Path("preliminaries/out/spike_head_pose")
GUIDED = [
    "20261007-003715-lampara-frontal",
    "20261007-003842-lampara-trasera",
    "20261009-122529",
    "20261009-122639",
    "20261013-112101-buena-luz",
    "20261013-112220-buena-luz",
]
SKIP_START_S = 0.8
SKIP_END_S = 0.2
ALPHA = 1.0  # Ridge sobre la pose estandarizada


def compute(name: str) -> dict:
    """Por frame: t, centro de la cara (cm) y matriz de rotacion de la cabeza."""
    cache = OUT / f"{name}.npz"
    if cache.exists():
        return dict(np.load(cache))
    ts, pos, rot = [], [], []
    with ReplaySource(Path("recordings") / name) as src, MediaPipeDetector() as det:
        while (frame := src.read()) is not None:
            d = det(frame)
            ts.append(frame.t)
            pose = None
            if isinstance(d, FaceObs):
                h, w = frame.image.shape[:2]
                pose = head_pose(np.asarray(d.landmarks)[:N_MESH], camera_matrix(w, h))
            if pose is None:
                pos.append(np.full(3, np.nan))
                rot.append(np.full((3, 3), np.nan))
            else:
                pos.append(pose[1] * 100)
                rot.append(pose[0])
    res = {"t": np.array(ts), "pos": np.array(pos), "rot": np.array(rot)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **res)
    return res


def pose_features(res: dict) -> np.ndarray:
    """(n, 6): posicion (cm) y rotacion relativa a la mediana de la grabacion (grados)."""
    rot, ok = res["rot"], ~np.isnan(res["pos"]).any(axis=1)
    ref = rot[ok][len(rot[ok]) // 2]  # un frame del medio como referencia
    rel = np.full((len(rot), 3), np.nan)
    for i in np.flatnonzero(ok):
        rel[i] = np.degrees(cv2.Rodrigues(ref.T @ rot[i])[0].ravel())
    # Angulos chicos: restar la mediana deja la rotacion relativa a la postura tipica.
    return np.column_stack([res["pos"], rel - np.nanmedian(rel, axis=0)])


def segment(t, lab, name):
    s = lab[name]
    return (t >= s["t_start"] + SKIP_START_S) & (t < s["t_end"] - SKIP_END_S)


def fit_correct(P_train, E_train, P_test):
    mu, sd = P_train.mean(axis=0), P_train.std(axis=0) + 1e-9
    m = Ridge(alpha=ALPHA).fit((P_train - mu) / sd, E_train)
    return m.predict((P_test - mu) / sd)


rows, desc = [], []
for name in GUIDED:
    pose = compute(name)
    eth = np.load(ETH_CACHE / f"{name}.npz")
    if not np.allclose(pose["t"], eth["t"]):
        raise RuntimeError(f"{name}: los frames no coinciden con el cache de ETH")
    t = eth["t"] - eth["t"][0]
    F = eth["feat::base"]
    P = pose_features(pose)
    ok = ~np.isnan(F).any(axis=1) & ~np.isnan(P).any(axis=1)
    lab = {s["name"]: s for s in json.loads((Path("recordings") / name / "labels.json").read_text(encoding="utf-8"))}

    pts = lab["recorrido"]["points"]
    sels = [ok & (t >= p["t_start"] + SKIP_START_S) & (t < p["t_end"] - SKIP_END_S) for p in pts]
    X = np.array([np.median(F[m], axis=0) for m in sels])
    Y = np.array([p["target"] for p in pts], dtype=float)
    mapper = PolyMapper().fit(X, Y)

    # Prueba principal: fijacion_cabeza, dos mitades.
    m = ok & segment(t, lab, "fijacion_cabeza")
    idx = np.flatnonzero(m)
    target = np.array(lab["fijacion_cabeza"]["target"], dtype=float)
    E = mapper.predict(F[idx]) - target
    half = len(idx) // 2
    a, b = np.arange(half), np.arange(half, len(idx))
    corrected = E.copy()
    corrected[b] -= fit_correct(P[idx][a], E[a], P[idx][b])
    corrected[a] -= fit_correct(P[idx][b], E[b], P[idx][a])
    before = float(np.median(np.linalg.norm(E, axis=1)))
    after = float(np.median(np.linalg.norm(corrected, axis=1)))
    rows.append((name, before, after))

    # Descriptivo: cuanto se mueve la cabeza por segmento.
    def span(mask):
        q = np.percentile(P[mask], [5, 95], axis=0)
        return q[1] - q[0]

    rec = np.zeros(len(t), bool)
    for s in sels:
        rec |= s
    d = {"recorrido": span(rec), "quieta": span(ok & segment(t, lab, "fijacion_quieta")), "cabeza": span(m)}

    # Descriptivo: deriva dentro de cada punto del recorrido explicada por la pose (CV por puntos).
    res_e, res_p, grp = [], [], []
    for k, s in enumerate(sels):
        e = mapper.predict(F[s]) - Y[k]
        res_e.append(e - np.median(e, axis=0))
        res_p.append(P[s] - np.median(P[s], axis=0))
        grp += [k] * int(s.sum())
    res_e, res_p, grp = np.concatenate(res_e), np.concatenate(res_p), np.array(grp)
    pred = np.zeros_like(res_e)
    for k in range(len(sels)):
        test = grp == k
        pred[test] = fit_correct(res_p[~test], res_e[~test], res_p[test])
    r2 = 1 - ((res_e - pred) ** 2).sum(axis=0) / (res_e**2).sum(axis=0)
    desc.append((name, d, r2))

print("Prueba principal (fijacion_cabeza): mediana del error contra el centro (px)")
print(f"{'grabacion':34} | antes | corregido | cambio")
wins = 0
for name, before, after in rows:
    change = after / before - 1
    wins += change <= -0.30
    print(f"{name:34} | {before:5.0f} | {after:9.0f} | {change:+.0%}")
print(f"\nbaja >= 30% en {wins} de 6 (hacen falta 4): " + ("la cabeza EXPLICA MUCHO" if wins >= 4 else "NO pasa el criterio"))

print("\nDescriptivo: rango p5-p95 de la pose por segmento (x, y, z en cm | rot x, y, z en grados)")
for name, d, r2 in desc:
    for seg, v in d.items():
        print(f"  {name[:22]:22} {seg:9}  pos {v[0]:4.1f} {v[1]:4.1f} {v[2]:4.1f} cm | rot {v[3]:4.1f} {v[4]:4.1f} {v[5]:4.1f} grados")
print("\nDescriptivo: deriva dentro de cada punto del recorrido explicada por la pose (R2 x, y; CV por puntos)")
for name, d, r2 in desc:
    print(f"  {name:34} R2 x {r2[0]:+.2f}  y {r2[1]:+.2f}")
