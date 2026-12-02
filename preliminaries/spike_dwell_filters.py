"""Filtros comparados por dwell: cuanto tarda un clic por permanencia sobre el punto filtrado.

Usa los features de ETH (`base`) ya calculados por spike_eth_patch_avg.py
(preliminaries/out/spike_eth_patch_avg/<grabacion>.npz). Criterio de exito fijado antes
de correr.

Por grabacion guiada: ajusta el mapper con las medianas del recorrido, predice cada
frame, filtra en orden y simula un dwell (radio R alrededor del centroide, dispara a los
D s) que se reinicia en cada punto del recorrido.

Uso:  uv run preliminaries/spike_dwell_filters.py --dev <guiadas...> [--confirm <guiadas...>]
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from gaze_tracker.filtering.one_euro import FilterConfig, OneEuroFilter
from gaze_tracker.mapping.poly import PolyMapper

CACHE = Path("preliminaries/out/spike_eth_patch_avg")
SKIP_START_S = 0.8
SKIP_END_S = 0.2
DWELL_R = 60.0
DWELL_S = 0.6

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--dev", nargs="+", type=Path, required=True)
parser.add_argument("--confirm", nargs="*", type=Path, default=[])
args = parser.parse_args()


class FixationFilter:
    """Copia de preliminaries/tune_filter.py: promedio de los puntos desde el ultimo salto."""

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


class DeadZone:
    """One Euro y despues zona muerta: la salida queda quieta hasta que el filtrado se aleja > rz."""

    def __init__(self, rz: float):
        self.inner, self.rz, self.out = OneEuroFilter(FilterConfig()), rz, None

    def step(self, p, t):
        q = self.inner.step(p, t)
        if q is None:
            self.out = None
        elif self.out is None or np.hypot(q[0] - self.out[0], q[1] - self.out[1]) > self.rz:
            self.out = q
        return self.out


def load(rec: Path):
    z = np.load(CACHE / f"{rec.name}.npz")
    t, F = z["t"] - z["t"][0], z["feat::base"]
    points = {s["name"]: s for s in json.loads((rec / "labels.json").read_text(encoding="utf-8"))}["recorrido"]["points"]
    ok = ~np.isnan(F).any(axis=1)
    X, Y = [], []
    for p in points:
        sel = ok & (t >= p["t_start"] + SKIP_START_S) & (t < p["t_end"] - SKIP_END_S)
        X.append(np.median(F[sel], axis=0))
        Y.append(p["target"])
    P = np.full((len(t), 2), np.nan)
    P[ok] = PolyMapper().fit(np.array(X), np.array(Y, dtype=float)).predict(F[ok])
    return t, P, points


def dwell(t: np.ndarray, out: np.ndarray, a: float, b: float):
    """Primer disparo en [a, b): (tiempo desde a, centroide) o None."""
    pts, t0 = [], None
    for ti, p in zip(t, out):
        if ti < a or np.isnan(p).any():
            continue
        if ti >= b:
            break
        if pts and np.linalg.norm(p - np.mean(pts, axis=0)) > DWELL_R:
            pts, t0 = [], None
        if not pts:
            t0 = ti
        pts.append(p)
        if ti - t0 >= DWELL_S:
            return ti - a, np.mean(pts, axis=0)
    return None


def evaluate(make, data) -> dict:
    """make: None (sin filtro) o fabrica de filtros con step(punto | None, t)."""
    times, errs, jit, n = [], [], [], 0
    for t, P, points in data:
        if make is None:
            out = P
        else:
            f = make()
            out = np.array([f.step(None if np.isnan(p).any() else tuple(p), ti) or (np.nan, np.nan)
                            for ti, p in zip(t, P)], dtype=float)
        for p in points[1:]:
            n += 1
            fix = (t >= p["t_start"] + SKIP_START_S) & (t < p["t_end"] - SKIP_END_S)
            jit.append(np.nanstd(out[fix], axis=0).mean())
            hit = dwell(t, out, p["t_start"], p["t_end"])
            if hit is not None:
                times.append(hit[0])
                errs.append(np.linalg.norm(hit[1] - p["target"]))
    return {"t": 1000 * float(np.median(times)) if times else np.inf, "ok": len(times) / n,
            "err": float(np.median(errs)) if errs else np.inf, "jit": float(np.median(jit))}


CANDIDATES = {"sin filtro": None}
for mc, beta in ((0.5, 0.0005), (1.5, 0.0), (0.3, 0.0)):
    CANDIDATES[f"one euro {mc}/{beta}"] = lambda mc=mc, beta=beta: OneEuroFilter(FilterConfig(min_cutoff_hz=mc, beta=beta))
for r, k, w in itertools.product((100.0, 150.0, 200.0), (2, 3), (0.4, 0.6, 1.0)):
    CANDIDATES[f"fijacion r={r:.0f} k={k} w={w}"] = lambda r=r, k=k, w=w: FixationFilter(radius=r, confirm=k, window_s=w)
for rz in (40.0, 60.0, 80.0):
    CANDIDATES[f"zona muerta {rz:.0f}"] = lambda rz=rz: DeadZone(rz)
DEFAULT = "one euro 0.5/0.0005"


def table(title: str, res: dict) -> None:
    print(f"\n{title}\n{'filtro':28s} {'clic ms':>8s} {'exito':>6s} {'error':>6s} {'temblor':>8s}")
    for name, m in sorted(res.items(), key=lambda kv: kv[1]["t"]):
        mark = " <- defecto" if name == DEFAULT else ""
        print(f"{name:28s} {m['t']:8.0f} {m['ok']:6.0%} {m['err']:6.0f} {m['jit']:8.0f}{mark}")


dev = [load(r) for r in args.dev]
res = {name: evaluate(make, dev) for name, make in CANDIDATES.items()}
table(f"etapa 1, {len(dev)} guiadas", res)
d = res[DEFAULT]
elegibles = {k: m for k, m in res.items() if m["ok"] >= d["ok"] and m["err"] <= 1.1 * d["err"]}
cand = min(elegibles, key=lambda k: elegibles[k]["t"])
print(f"\ncandidato: {cand}")

if args.confirm:
    conf = [load(r) for r in args.confirm]
    rc = {k: evaluate(CANDIDATES[k], conf) for k in dict.fromkeys(("sin filtro", DEFAULT, cand, *CANDIDATES))}
    table(f"etapa 2, {len(conf)} guiadas (todas, como referencia)", rc)
    c, d = rc[cand], rc[DEFAULT]
    checks = {"clic -15%": c["t"] <= 0.85 * d["t"], "exito no baja": c["ok"] >= d["ok"],
              "error <= +10%": c["err"] <= 1.1 * d["err"]}
    print(f"\n{cand} contra el defecto: " + ", ".join(f"{k}: {'si' if v else 'NO'}" for k, v in checks.items()))
    print("RECOMENDADO" if all(checks.values()) else "NO se recomienda")
