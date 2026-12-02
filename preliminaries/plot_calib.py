# preliminaries/plot_calib.py
import pickle, sys
import matplotlib.pyplot as plt
import numpy as np
from gaze_tracker.calibration.fit import aggregate_points
from gaze_tracker.mapping.poly import mean_eyes

data = pickle.load(open(sys.argv[1], "rb"))
idx, X, Y, _ = aggregate_points(data)
F = mean_eyes(X)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].scatter(F[:, 0], F[:, 1])
for (fx, fy), (tx, ty) in zip(F, Y):
    ax[0].annotate(f"({tx:.0f},{ty:.0f})", (fx, fy), fontsize=8)
ax[0].invert_yaxis(); ax[0].set_title("feature promedio (deberia ser una grilla)")
ax[0].set_xlabel("x"); ax[0].set_ylabel("y")

for ty in sorted(set(Y[:, 1])):
    m = Y[:, 1] == ty
    ax[1].plot(Y[m, 0], F[m, 0], "o-", label=f"fila y={ty:.0f}")
ax[1].set_title("x del feature vs x del target"); ax[1].set_xlabel("target x"); ax[1].legend()

for tx in sorted(set(Y[:, 0])):
    m = Y[:, 0] == tx
    o = np.argsort(Y[m, 1])
    ax[2].plot(Y[m, 1][o], F[m, 1][o], "o-", label=f"columna x={tx:.0f}")
ax[2].set_title("y del feature vs y del target"); ax[2].set_xlabel("target y"); ax[2].legend()
plt.tight_layout(); plt.show()