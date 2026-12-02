"""¿Recolectar mas tiempo por punto baja el error? Ventanas de 0.5 a 2 s sobre las guiadas.

Usa los features de ETH (`base`, red INT8) ya calculados por spike_eth_patch_avg.py.
Criterio de exito fijado antes de correr.

Uso:  uv run preliminaries/spike_collect_window.py
"""

import json
from pathlib import Path

import numpy as np

from gaze_tracker.mapping.poly import PolyMapper

CACHE = Path("preliminaries/out/spike_eth_patch_avg")
GUIDED = [
    "20261007-003715-lampara-frontal",
    "20261007-003842-lampara-trasera",
    "20261009-122529",
    "20261009-122639",
    "20261013-112101-buena-luz",
    "20261013-112220-buena-luz",
]
START_S = 0.8  # desde el comienzo de cada punto del recorrido
QUIET_SKIP_S = 1.0  # desde el comienzo de la fijacion quieta
WINDOWS = (0.5, 1.0, 1.5, 2.0)


def load(name):
    z = np.load(CACHE / f"{name}.npz")
    labels = {s["name"]: s for s in json.loads((Path("recordings") / name / "labels.json").read_text(encoding="utf-8"))}
    t, F = z["t"] - z["t"][0], z["feat::base"]
    ok = ~np.isnan(F).any(axis=1)
    return t[ok], F[ok], labels


def medians(t, F, points, w):
    X, Y = [], []
    for p in points:
        a = p["t_start"] + START_S
        sel = (t >= a) & (t < a + w)
        X.append(np.median(F[sel], axis=0))
        Y.append(p["target"])
    return np.array(X), np.array(Y, dtype=float)


def test_error(X, Y):
    xs, ys = np.unique(Y[:, 0]), np.unique(Y[:, 1])
    border = np.isin(Y[:, 0], xs[[0, -1]]) | np.isin(Y[:, 1], ys[[0, -1]])
    m = PolyMapper().fit(X[border], Y[border])
    return float(np.mean(np.linalg.norm(m.predict(X[~border]) - Y[~border], axis=1)))


def loo(X, Y):
    e = []
    for i in range(len(X)):
        k = np.arange(len(X)) != i
        e.append(np.linalg.norm(PolyMapper().fit(X[k], Y[k]).predict(X[i : i + 1])[0] - Y[i]))
    return float(np.median(e))


def quiet_spread(t, F, labels, mapper, w):
    q = labels["fijacion_quieta"]
    a, b = q["t_start"] + QUIET_SKIP_S, q["t_end"]
    meds = []
    while a + w <= b + 1e-9:
        sel = (t >= a) & (t < a + w)
        if sel.sum() >= 5:
            meds.append(mapper.predict(np.median(F[sel], axis=0)[None])[0])
        a += w
    if len(meds) < 2:
        return np.nan
    meds = np.array(meds)
    return float(np.mean(np.linalg.norm(meds - meds.mean(axis=0), axis=1)))


rows = {w: {"test": [], "loo": [], "quiet": []} for w in WINDOWS}
print(f"{'grabacion':34}" + "".join(f" | W={w:<3} prueba/LOO/quieta" for w in WINDOWS))
for name in GUIDED:
    t, F, labels = load(name)
    points = labels["recorrido"]["points"]
    Xfull, Yfull = medians(t, F, points, 2.0)
    mapper = PolyMapper().fit(Xfull, Yfull)  # para pasar la fijacion quieta a px
    line = f"{name:34}"
    for w in WINDOWS:
        X, Y = medians(t, F, points, w)
        te, lo, qs = test_error(X, Y), loo(X, Y), quiet_spread(t, F, labels, mapper, w)
        rows[w]["test"].append(te)
        rows[w]["loo"].append(lo)
        rows[w]["quiet"].append(qs)
        line += f" | {te:6.0f} {lo:5.0f} {qs:5.0f}        "
    print(line)

print("\nmedia:")
for w in WINDOWS:
    r = rows[w]
    print(f"  W={w}: prueba {np.mean(r['test']):5.0f}  LOO {np.mean(r['loo']):5.0f}  quieta {np.nanmean(r['quiet']):5.0f}")

dt = 1 - np.mean(rows[2.0]["test"]) / np.mean(rows[1.0]["test"])
dl = 1 - np.mean(rows[2.0]["loo"]) / np.mean(rows[1.0]["loo"])
print(f"\n1.0 -> 2.0 s: prueba {-dt:+.0%} (hace falta <= -20%), LOO {-dl:+.0%} (hace falta <= -15%)")
print("PASA el criterio" if dt >= 0.20 and dl >= 0.15 else "NO pasa el criterio")
