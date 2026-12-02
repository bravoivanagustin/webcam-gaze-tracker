"""Diagnostico por ojo de una calibracion guardada (.pkl con CalibrationData).

1. Graficos: x de cada ojo vs x del target (por fila), y de cada ojo vs y del target (por columna).
2. Corrimiento vertical de cada columna respecto de las otras (crosstalk x -> y).
3. Error leave-one-out separado por eje, usando solo el ojo 1, solo el ojo 2, o el promedio.

Uso:  uv run preliminaries/plot_calib_eyes.py calib_fallida_XXXX.pkl
"""
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np

from gaze_tracker.calibration.fit import aggregate_points
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig, mean_eyes

data = pickle.load(open(sys.argv[1], "rb"))
idx, X, Y, _ = aggregate_points(data)

feats = {
    "ojo 1": X[:, [0, 1]],
    "ojo 2": X[:, [2, 3]],
    "promedio": mean_eyes(X),
}
cols = sorted(set(Y[:, 0]))
rows = sorted(set(Y[:, 1]))


def value_at(F, dim, tx, ty):
    m = (Y[:, 0] == tx) & (Y[:, 1] == ty)
    return F[m, dim][0] if m.any() else np.nan


# --- 1. Graficos por ojo --------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
for e, name in enumerate(["ojo 1", "ojo 2"]):
    F = feats[name]
    for ty in rows:
        m = Y[:, 1] == ty
        o = np.argsort(Y[m, 0])
        ax[0, e].plot(Y[m, 0][o], F[m, 0][o], "o-", label=f"fila y={ty:.0f}")
    ax[0, e].set_title(f"{name}: x del feature vs x del target")
    ax[0, e].set_xlabel("target x")
    ax[0, e].legend()
    for tx in cols:
        m = Y[:, 0] == tx
        o = np.argsort(Y[m, 1])
        ax[1, e].plot(Y[m, 1][o], F[m, 1][o], "o-", label=f"columna x={tx:.0f}")
    ax[1, e].set_title(f"{name}: y del feature vs y del target")
    ax[1, e].set_xlabel("target y")
    ax[1, e].legend()
plt.tight_layout()

# --- 2. Corrimiento vertical por columna ----------------------------------
print("\nCorrimiento vertical de cada columna respecto de las otras (crosstalk x -> y)")
for name, F in feats.items():
    v_range = np.nanmean([value_at(F, 1, tx, rows[-1]) - value_at(F, 1, tx, rows[0]) for tx in cols])
    print(f"  {name}: rango vertical {v_range:.4f}")
    for tx in cols:
        others = [c for c in cols if c != tx]
        offset = np.nanmean([
            value_at(F, 1, tx, ty) - np.nanmean([value_at(F, 1, c, ty) for c in others])
            for ty in rows
        ])
        print(f"    columna x={tx:>6.0f}: {offset:+.4f}  ({offset / v_range:+.0%} del rango vertical)")

# --- 3. Leave-one-out por eje ----------------------------------------------
print("\nLeave-one-out (polinomio grado 2), error por eje en pixeles")
for name, F in feats.items():
    errors = []
    for i in range(len(F)):
        keep = np.arange(len(F)) != i
        mapper = PolyMapper(PolyMapperConfig(mean_eyes=False, n_inputs=2)).fit(F[keep], Y[keep])
        errors.append(np.abs(mapper.predict(F[i : i + 1])[0] - Y[i]))
    errors = np.array(errors)
    print(f"  {name:9s} mediana: x {np.median(errors[:, 0]):5.0f}  y {np.median(errors[:, 1]):5.0f}"
          f"   |  max: x {errors[:, 0].max():5.0f}  y {errors[:, 1].max():5.0f}")

plt.show()