"""Simulacion offline de la sesion de calibracion: sin camara ni pantalla.

Un "usuario falso" mira el punto que la sesion pide mostrar, con latencia de
reaccion, sacada y el ruido medido en el spike. Se inyectan perturbaciones
para ver que la sesion las rechaza y reencola esos puntos.

Uso:  uv run sim_session.py
"""
import matplotlib.pyplot as plt
import numpy as np

from gaze_tracker.calibration.session import CalibrationSession, Phase, SessionConfig

FPS = 30
SCREEN = (1920, 1080)
NOISE = (0.003, 0.0015)   # piso de ruido medido (x, y)
REACTION_S = 0.20         # demora hasta que el ojo arranca la sacada
SACCADE_S = 0.05          # duracion de la sacada

# (indice de punto, numero de intento) -> perturbacion
DISTURB = {(1, 0): "mirada", (2, 0): "parpadeos"}

rng = np.random.default_rng(0)
targets = [(200, 150), (960, 540), (1720, 930)]


def true_feature(target):
    """Feature 'verdadero' al mirar un punto (rangos como los del spike)."""
    x, y = target
    return np.array([(x / SCREEN[0] - 0.5) * 0.1, (y / SCREEN[1] - 0.5) * 0.05])


session = CalibrationSession(targets, NOISE, SessionConfig())  # feature 2D: noise_ref = (x, y)
dt = 1 / FPS
t = 0.0
gaze = np.zeros(2)
cmd = session.step(gaze.copy(), t)   # primer frame: aparece el primer punto
prev_phase = None
attempts = {}
log = []

while not session.done:
    # Si la sesion acaba de mostrar un punto nuevo, el usuario reacciona.
    if cmd.phase is Phase.SETTLING and prev_phase is not Phase.SETTLING:
        idx = targets.index(cmd.target)
        n = attempts.get(idx, 0)
        attempts[idx] = n + 1
        key, t_attempt = (idx, n), t
        from_gaze, saccade_start = gaze.copy(), t + REACTION_S
    prev_phase = cmd.phase

    t += dt
    goal = true_feature(cmd.target)
    a = np.clip((t - saccade_start) / SACCADE_S, 0, 1)
    gaze = from_gaze + a * (goal - from_gaze)
    feat = gaze + rng.normal(0, NOISE)

    elapsed = t - t_attempt
    if DISTURB.get(key) == "mirada" and 0.7 < elapsed < 1.0:
        feat = feat + np.array([0.06, 0.0])          # mira a otro lado 0.3 s
    if DISTURB.get(key) == "parpadeos" and rng.random() < 0.5:
        feat = None                                  # la mitad de frames invalidos

    cmd = session.step(feat, t)
    log.append((t, np.nan if feat is None else feat[0]))

# --- Resultado -------------------------------------------------------------
data = session.result()
cfg = data.config
ts, xs = np.array(log).T

fig, ax = plt.subplots(figsize=(12, 4))
for rec in data.points:
    for k, att in enumerate(rec.attempts):
        s = att.t_start
        ax.axvspan(s, s + cfg.settle_s, color="0.85")
        ax.axvspan(s + cfg.settle_s, s + cfg.settle_s + cfg.collect_s,
                   color="tab:green" if att.accepted else "tab:red", alpha=0.25)
        ax.text(s + 0.05, 0.085, f"p{rec.index} #{k + 1}", fontsize=9)
        print(f"punto {rec.index} intento {k + 1}: "
              f"{'OK' if att.accepted else 'RECHAZADO'} - {att.reason}")
    print(f"  -> punto {rec.index}: {rec.status}")

ax.plot(ts, xs, ".", ms=3, color="tab:blue")
ax.set_ylim(-0.07, 0.1)
ax.set_xlabel("tiempo (s)")
ax.set_ylabel("feature x")
ax.set_title("gris: asentamiento | verde: recoleccion aceptada | rojo: rechazada")
plt.tight_layout()
plt.show()