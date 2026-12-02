"""Ajusta el filtro One Euro con grabaciones guiadas: temblor en fijacion contra retraso.

Usa los features ya calculados por el spike (preliminaries/out/spike_cnn/<grabacion>/
cache_eth8_f=ancho.npz, o cache.npz para el estimador actual). Por grabacion:
1. Ajusta el mapper con las medianas de todos los puntos del recorrido.
2. Predice el punto en pantalla de cada frame y lo pasa por el filtro, en orden.
3. Mide, por punto del recorrido:
   - temblor: std del punto filtrado en la ventana de fijacion (despues de 0.8 s);
   - retraso: desde que aparece el punto hasta que el filtrado queda a < RADIUS px de
     la mediana sin filtrar de esa fijacion (llegar a donde el usuario realmente mira).

Tambien compara un filtro de fijaciones (FixationFilter, aca abajo): promedia los puntos
desde el ultimo salto y reinicia cuando el punto crudo se aleja de forma sostenida.
`--feature hibrido` usa x del estimador actual e y de ETH-XGaze INT8.

Uso:  uv run preliminaries/tune_filter.py [--feature "eth8/plano f=ancho"] <grabaciones...>
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from gaze_tracker.filtering.one_euro import FilterConfig, OneEuroFilter
from gaze_tracker.mapping.poly import PolyMapper

SKIP_START_S = 0.8
SKIP_END_S = 0.2
RADIUS = 60.0

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("recordings", nargs="+", type=Path)
parser.add_argument("--feature", default="eth8/plano f=ancho")
args = parser.parse_args()


def load(rec: Path):
    base = Path("preliminaries/out/spike_cnn") / rec.name
    labels = {s["name"]: s for s in json.loads((rec / "labels.json").read_text(encoding="utf-8"))}
    if args.feature == "hibrido":
        z, z8 = np.load(base / "cache.npz"), np.load(base / "cache_eth8_f=ancho.npz")
        assert np.array_equal(z["t"], z8["t"])
        F = z["feat::actual"].copy()
        F[:, [1, 3]] = z8["feat::eth8/plano f=ancho"][:, [1, 3]]
        return z["t"] - float(z["t0"]), F, labels["recorrido"]["points"]
    name = "cache_eth8_f=ancho.npz" if args.feature.startswith("eth8") else "cache.npz"
    z = np.load(base / name)
    return z["t"] - float(z["t0"]), z[f"feat::{args.feature}"], labels["recorrido"]["points"]


class FixationFilter:
    """Promedio de los puntos desde el ultimo salto (hasta `window_s`). Un salto es
    `confirm` puntos seguidos a mas de `radius` px de la salida: ahi se reinicia con ellos."""

    def __init__(self, radius=150.0, confirm=2, window_s=0.6, reset_after_s=0.5):
        self.radius, self.confirm, self.window_s, self.reset_after_s = radius, confirm, window_s, reset_after_s
        self.buf, self.far, self.out, self.t_last = [], [], None, None

    def step(self, p, t):
        if self.t_last is not None and t - self.t_last > self.reset_after_s:
            self.buf, self.far, self.out = [], [], None
        if p is None:
            return None if self.out is None else tuple(self.out)
        self.t_last = t
        p = np.asarray(p, dtype=float)
        if self.out is not None and np.linalg.norm(p - self.out) > self.radius:
            self.far.append((t, p))
            if len(self.far) < self.confirm:
                return tuple(self.out)
            self.buf, self.far = list(self.far), []
        else:
            self.far = []
            self.buf.append((t, p))
        self.buf = [(ti, pi) for ti, pi in self.buf if t - ti <= self.window_s]
        self.out = np.mean([pi for _, pi in self.buf], axis=0)
        return tuple(self.out)


def predictions(t, F, points):
    ok = ~np.isnan(F).any(axis=1)
    X, Y = [], []
    for p in points:
        sel = ok & (t >= p["t_start"] + SKIP_START_S) & (t < p["t_end"] - SKIP_END_S)
        if sel.any():
            X.append(np.median(F[sel], axis=0))
            Y.append(p["target"])
    mapper = PolyMapper().fit(np.array(X), np.array(Y, dtype=float))
    P = np.full((len(t), 2), np.nan)
    P[ok] = mapper.predict(F[ok])
    return P


def evaluate(cfg, data):
    """cfg: None (sin filtro), FilterConfig (One Euro) o una fabrica de filtros."""
    jit, lag = [], []
    for t, P, points in data:
        if cfg is None:
            out = P
        else:
            f = OneEuroFilter(cfg) if isinstance(cfg, FilterConfig) else cfg()
            out = np.array([f.step(None if np.isnan(p).any() else tuple(p), ti) or (np.nan, np.nan)
                            for ti, p in zip(t, P)])
        for p in points[1:]:   # el primero no tiene sacada de llegada
            fix = (t >= p["t_start"] + SKIP_START_S) & (t < p["t_end"] - SKIP_END_S)
            raw_fix = P[fix][~np.isnan(P[fix]).any(axis=1)]
            if len(raw_fix) < 5:
                continue
            goal = np.median(raw_fix, axis=0)
            jit.append(np.nanstd(out[fix], axis=0).mean())
            win = (t >= p["t_start"]) & (t < p["t_end"])
            dist = np.linalg.norm(out[win] - goal, axis=1)
            hit = np.flatnonzero(dist < RADIUS)
            lag.append(t[win][hit[0]] - p["t_start"] if len(hit) else p["t_end"] - p["t_start"])
    return float(np.median(jit)), float(np.median(lag))


data = []
for rec in args.recordings:
    t, F, points = load(rec)
    data.append((t, predictions(t, F, points), points))

raw_jit, raw_lag = evaluate(None, data)
print(f"feature {args.feature}, {len(args.recordings)} grabaciones; sin filtro: temblor {raw_jit:.0f} px, "
      f"llegada {1000 * raw_lag:.0f} ms (incluye la reaccion del usuario)")
rows = []
for mc, beta in itertools.product((0.3, 0.5, 1.0, 1.5, 2.0), (0.0, 0.0005, 0.001, 0.002)):
    rows.append((f"one euro mc={mc} beta={beta}", *evaluate(FilterConfig(min_cutoff_hz=mc, beta=beta), data)))
for radius, confirm, window in itertools.product((100.0, 150.0, 200.0), (2, 3), (0.4, 0.6, 1.0)):
    factory = lambda r=radius, c=confirm, w=window: FixationFilter(radius=r, confirm=c, window_s=w)  # noqa: E731
    rows.append((f"fijacion r={radius:.0f} k={confirm} w={window}", *evaluate(factory, data)))
print(f"{'filtro':34s} {'temblor px':>11s} {'llegada ms':>11s} {'retraso extra':>14s}")
for name, jit, lag in sorted(rows, key=lambda r: r[1]):
    print(f"{name:34s} {jit:11.0f} {1000 * lag:11.0f} {1000 * (lag - raw_lag):14.0f}")
