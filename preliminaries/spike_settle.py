"""Asentamiento: ventana de 1 s que empieza a distintos tiempos despues de que aparece el punto.

Si el asentamiento (0.4 s en la app hasta 2026-10-15) es corto, empezar antes da mas error.
Exploratorio (sin criterio fijado). Usa los features de ETH (`base`, red INT8) ya calculados por
spike_eth_patch_avg.py para las guiadas.

Uso:  uv run preliminaries/spike_settle.py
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
STARTS = (0.2, 0.4, 0.6, 0.8, 1.2, 1.6)
W = 1.0
BIN_S = 0.1


def load(name):
    z = np.load(CACHE / f"{name}.npz")
    rec = Path("recordings") / name
    labels = {s["name"]: s for s in json.loads((rec / "labels.json").read_text(encoding="utf-8"))}
    t, F = z["t"] - z["t"][0], z["feat::base"]
    ok = ~np.isnan(F).any(axis=1)
    return t[ok], F[ok], labels["recorrido"]["points"]


def medians(t, F, points, a, b):
    """Mediana del feature entre a y b s despues del comienzo de cada punto."""
    return np.array(
        [np.median(F[(t >= p["t_start"] + a) & (t < p["t_start"] + b)], axis=0) for p in points]
    )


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


res = {s: ([], []) for s in STARTS}
curves = []
for name in GUIDED:
    t, F, points = load(name)
    Y = np.array([p["target"] for p in points], dtype=float)
    for s in STARTS:
        X = medians(t, F, points, s, s + W)
        res[s][0].append(test_error(X, Y))
        res[s][1].append(loo(X, Y))
    # Error por tramo de 0.1 s, con el mapper ajustado con lo ya asentado (0.8-2.8 s).
    mapper = PolyMapper().fit(medians(t, F, points, 0.8, 2.8), Y)
    curve = []
    for k in range(28):
        d = []
        for p in points[1:]:  # el primero no viene de otro punto
            sel = (t >= p["t_start"] + k * BIN_S) & (t < p["t_start"] + (k + 1) * BIN_S)
            if sel.any():
                pred = mapper.predict(np.median(F[sel], axis=0)[None])[0]
                d.append(np.linalg.norm(pred - p["target"]))
        curve.append(np.median(d))
    curves.append(curve)

for s in STARTS:
    print(f"ventana {s:.1f}-{s + W:.1f} s: prueba {np.mean(res[s][0]):5.0f}  LOO {np.mean(res[s][1]):5.0f}")
c = np.median(curves, axis=0)
print("\nerror mediano por tramo de 0.1 s desde que aparece el punto (px):")
print("  " + "  ".join(f"{k * BIN_S:.1f}:{v:.0f}" for k, v in enumerate(c)))
