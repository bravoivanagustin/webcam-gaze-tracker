"""Simulacion de punta a punta: layout -> sesion -> fit -> mapper -> validacion.

Sin camara ni pantalla: un usuario simulado mira los puntos que pide la sesion.

Uso:
  uv run preliminaries/sim_end_to_end.py
  uv run preliminaries/sim_end_to_end.py --wrong-fixation 1 --blink-prob 0.3 --seed 3
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from gaze_tracker.calibration.fit import CalibrationFitError, FitReport, aggregate_points, fit_calibration
from gaze_tracker.calibration.layout import LayoutConfig, calibration_points, validation_points
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig
from gaze_tracker.sim.flow import run_session, validate
from gaze_tracker.sim.user import SimulatedUser, SimUserConfig

W, H = 1920, 1080

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--seed", type=int, default=0, help="seed del layout y del usuario")
parser.add_argument("--blink-prob", type=float, default=0.0, help="prob. de frame invalido")
parser.add_argument("--wrong-fixation", type=int, metavar="N",
                    help="punto de calibracion N (orden mezclado) mirado +400 px en x")
args = parser.parse_args()


def print_report(r: FitReport) -> None:
    print(f"usados:    {r.used}")
    for i, motivo in r.excluded.items():
        print(f"excluido:  punto {i} -> {motivo}")
    if r.check_errors_px:
        print("deteccion (lineal) LOO px: "
              + ", ".join(f"{i}:{e:.0f}" for i, e in r.check_errors_px.items()))


# --- Calibracion -------------------------------------------------------------
layout = LayoutConfig(seed=args.seed)
user = SimulatedUser(SimUserConfig(screen=(W, H), blink_prob=args.blink_prob, seed=args.seed))
calib = calibration_points(W, H, layout)
if args.wrong_fixation is not None:
    x, y = calib[args.wrong_fixation]
    user.set_wrong_fixation((x, y), (x + 400, y))

data = run_session(calib, user)
n_attempts = sum(len(p.attempts) for p in data.points)
print(f"== Calibracion: {len(calib)} puntos, {n_attempts} intentos ==")
for p in data.points:
    rechazos = [a.reason for a in p.attempts if not a.accepted]
    extra = f"  (rechazos: {rechazos})" if rechazos else ""
    print(f"punto {p.index} {p.target}: {p.status}{extra}")

try:
    result = fit_calibration(
        data, PolyMapper, outlier_factory=lambda: PolyMapper(PolyMapperConfig(degree=1))
    )
except CalibrationFitError as e:
    print(f"\n== Ajuste FALLIDO: {e} ==")
    print_report(e.report)
    raise SystemExit(1)

r = result.report
print("\n== Ajuste ==")
print_report(r)
print(f"LOO mapper px: media {r.loo_mean_px:.1f}, mediana {r.loo_median_px:.1f}, max {r.loo_max_px:.1f}")

# --- Validacion --------------------------------------------------------------
valid = validation_points(W, H, layout)
vdata = run_session(valid, user)
errors = validate(result.mapper, vdata)
print("\n== Validacion ==")
for i, e in errors.items():
    print(f"punto {i} {valid[i]}: {e:.1f} px")
if errors:
    print(f"media {np.mean(list(errors.values())):.1f} px, max {max(errors.values()):.1f} px")

# --- Figura ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 10 * H / W + 0.8))
ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, color="0.4"))

for i, (x, y) in enumerate(calib):
    if i in r.excluded:
        ax.plot(x, y, "x", color="tab:red", ms=12, mew=2)
        ax.annotate(f"{i}: {r.excluded[i][:20]}", (x, y), xytext=(8, 8),
                    textcoords="offset points", color="tab:red", fontsize=8)
    else:
        ax.plot(x, y, "o", mfc="none", color="tab:blue", ms=12)

if errors:
    _, X, Y, _ = aggregate_points(vdata)
    pred = result.mapper.predict(X)
    for (tx, ty), (px, py) in zip(Y, pred):
        ax.plot([tx, px], [ty, py], "-", color="tab:orange", lw=1)
        ax.plot(px, py, ".", color="tab:orange", ms=8)
for x, y in valid:
    ax.plot(x, y, "+", color="tab:green", ms=14, mew=2)

ax.set_xlim(-50, W + 50)
ax.set_ylim(H + 50, -50)  # y hacia abajo, como la pantalla
ax.set_aspect("equal")
ax.set_title("o calibracion | x excluido | + validacion | . prediccion")
plt.tight_layout()
plt.show()
