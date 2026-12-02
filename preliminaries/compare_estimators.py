"""Compara las variantes del estimador (mas v1 como control) sobre grabaciones guiadas.

Detecta una sola vez por grabacion y aplica todos los estimadores a las mismas
observaciones. Con grabaciones de grilla >= 4x4
(`record_gaze_clips.py --grid 4x4`) calcula ademas la validacion en los puntos
interiores (ajuste solo con el borde): el "error real", la metrica mas confiable.

Uso:  uv run preliminaries/compare_estimators.py recordings/<a> [recordings/<b> ...]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gaze_tracker.core.types import FaceObs, GazeFeat
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.estimation.iris_eye_frame import IrisEyeFrameEstimator
from gaze_tracker.estimation.iris_eye_frame_v2 import IrisEyeFrameV2, all_variants
from gaze_tracker.eval.estimator_metrics import (
    fixation_noise,
    interior_validation_px,
    jitter_px,
    loo_px,
    sensitivity,
)
from gaze_tracker.mapping.poly import PolyMapper
from gaze_tracker.sources.replay import ReplaySource

SKIP_START_S = 0.8   # el usuario todavia esta llegando al punto
SKIP_END_S = 0.2
MIN_POINTS = 8       # LOO con grado 2 (6 parametros por eje) necesita al menos 7 para ajustar
TOP = 15
CONTROL = "v1 (control)"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("recordings", nargs="+", type=Path)
args = parser.parse_args()


def variant_name(v: IrisEyeFrameV2) -> str:
    vertical = f"mix{v.lid_weight:g}" if v.vertical == "mix" else v.vertical
    return f"{v.iris}/{v.ref}/{v.norm}/{vertical}"


V1 = IrisEyeFrameEstimator()
VARIANTS = all_variants()
ESTIMATORS = [(CONTROL, V1)] + [(variant_name(v), v) for v in VARIANTS]
FACTORS = {"iris": lambda v: v.iris, "ref": lambda v: v.ref, "norm": lambda v: v.norm,
           "vertical": lambda v: f"mix{v.lid_weight:g}" if v.vertical == "mix" else v.vertical}
COLUMNS = ["invalid_pct", "jitter_x_px", "jitter_y_px", "loo_x_px", "loo_y_px", "interior_px"]


def detect(path: Path) -> list[tuple[float, object]]:
    """[(t relativo al primer frame, FaceObs | Invalid)] de toda la grabacion."""
    out = []
    with ReplaySource(path) as src, MediaPipeDetector() as det:
        t0 = None
        while (frame := src.read()) is not None:
            t0 = frame.t if t0 is None else t0
            out.append((frame.t - t0, det(frame)))
    return out


def window(feats, t_start, t_end):
    lo, hi = t_start + SKIP_START_S, t_end - SKIP_END_S
    return np.array([v for t, v in feats if v is not None and lo <= t < hi]).reshape(-1, 4)


def mean_eyes(F):
    return (F[:, :2] + F[:, 2:]) / 2


def evaluate(est, detections, labels) -> dict:
    outs = [(t, est(d) if isinstance(d, FaceObs) else d) for t, d in detections]
    feats = [(t, o.vec if isinstance(o, GazeFeat) else None) for t, o in outs]
    segs = {s["name"]: s for s in labels}

    m = {"estimator_id": est.estimator_id,
         "invalid_pct": 100 * np.mean([v is None for _, v in feats])}

    quiet = segs["fijacion_quieta"]
    F = window(feats, quiet["t_start"], quiet["t_end"])
    noise4 = fixation_noise(F) if len(F) else np.full(4, np.nan)
    noise2 = fixation_noise(mean_eyes(F)) if len(F) else np.full(2, np.nan)
    m.update({f"noise_{k}": v for k, v in zip(("x1", "y1", "x2", "y2"), noise4)})
    m.update({"noise_x": noise2[0], "noise_y": noise2[1]})

    med4, targets = [], []
    for p in segs["recorrido"]["points"]:
        P = window(feats, p["t_start"], p["t_end"])
        if len(P):
            med4.append(np.median(P, axis=0))
            targets.append(p["target"])
    m["n_points"] = len(med4)
    nan = float("nan")
    if len(med4) < MIN_POINTS:
        m.update(sx=nan, sy=nan, jitter_x_px=nan, jitter_y_px=nan, loo_x_px=nan, loo_y_px=nan,
                 loo_x_max_px=nan, loo_y_max_px=nan, interior_px=nan)
        return m
    med4, targets = np.array(med4), np.array(targets, dtype=float)
    sx, sy = sensitivity(mean_eyes(med4), targets)
    jx, jy = jitter_px(noise2, sx, sy)
    loo = loo_px(med4, targets, PolyMapper)
    inner = interior_validation_px(med4, targets, PolyMapper)
    m.update(sx=sx, sy=sy, jitter_x_px=jx, jitter_y_px=jy,
             loo_x_px=float(np.median(loo[:, 0])), loo_y_px=float(np.median(loo[:, 1])),
             loo_x_max_px=float(loo[:, 0].max()), loo_y_max_px=float(loo[:, 1].max()),
             interior_px=float(np.mean(inner)) if inner is not None else nan)
    return m


def check_control(detections) -> None:
    """v1 tiene que coincidir con la variante por defecto (si no, hay un bug en v2)."""
    default = IrisEyeFrameV2()
    for _, d in detections:
        if isinstance(d, FaceObs):
            a, b = V1(d), default(d)
            if isinstance(a, GazeFeat) != isinstance(b, GazeFeat) or (
                isinstance(a, GazeFeat) and not np.array_equal(a.vec, b.vec)
            ):
                print("  ATENCION: v1 y la variante por defecto NO coinciden")
                return
    print("  control: v1 coincide con la variante por defecto")


def sort_key(r):
    """Por error real interior si existe; si no, por LOO vertical."""
    k = r["interior_px"] if not np.isnan(r["interior_px"]) else r["loo_y_px"]
    return (np.isnan(k), k)


def print_table(title, rows) -> None:
    rows = sorted(rows, key=sort_key)
    shown = rows[:TOP] + [r for r in rows[TOP:] if r["variant"] == CONTROL]
    by = "validacion interior" if not np.isnan(rows[0]["interior_px"]) else "LOO vertical (mediana)"
    print(f"\n{title} — {TOP} mejores de {len(rows)}, ordenadas por {by}")
    print(f"  {'variante':38s} {'inval %':>7s} {'temb x':>7s} {'temb y':>7s} "
          f"{'LOO x':>7s} {'LOO y':>7s} {'interior':>9s}")
    for r in shown:
        print(f"  {r['variant']:38s} {r['invalid_pct']:7.1f} {r['jitter_x_px']:7.1f} {r['jitter_y_px']:7.1f} "
              f"{r['loo_x_px']:7.1f} {r['loo_y_px']:7.1f} {r['interior_px']:9.1f}")


def print_factors(rows) -> None:
    """Promedio de cada nivel de cada factor sobre las variantes (sin el control)."""
    by_name = {variant_name(v): v for v in VARIANTS}
    print("\n  Resumen por factor (promedio sobre las variantes con ese nivel):")
    print(f"    {'factor':10s} {'nivel':12s} {'LOO y px':>9s} {'interior px':>12s}")
    for factor, level_of in FACTORS.items():
        levels: dict[str, list] = {}
        for r in rows:
            if r["variant"] in by_name:
                levels.setdefault(level_of(by_name[r["variant"]]), []).append(r)
        for level, rs in levels.items():
            loo_y = np.nanmean([r["loo_y_px"] for r in rs])
            inner = [r["interior_px"] for r in rs]
            inner_s = f"{np.nanmean(inner):12.1f}" if not all(np.isnan(inner)) else f"{'-':>12s}"
            print(f"    {factor:10s} {level:12s} {loo_y:9.1f} {inner_s}")


all_rows: dict[str, list[dict]] = {name: [] for name, _ in ESTIMATORS}
for path in args.recordings:
    print(f"\n=== {path} ===")
    labels = json.loads((path / "labels.json").read_text(encoding="utf-8"))
    detections = detect(path)
    print(f"  {len(detections)} frames detectados")
    check_control(detections)

    rows = []
    for name, est in ESTIMATORS:
        r = {"variant": name, **evaluate(est, detections, labels)}
        rows.append(r)
        all_rows[name].append(r)
    print_table(f"Grabacion {path.name}", rows)
    print_factors(rows)

    print(f"\n  noise_ref candidato (MAD 4D en fijacion_quieta) de las {TOP} mejores:")
    for r in sorted(rows, key=sort_key)[:TOP]:
        nr = [r[f"noise_{k}"] for k in ("x1", "y1", "x2", "y2")]
        print(f"    {r['variant']:38s} ({', '.join(f'{v:.5f}' for v in nr)})")

    with open(path / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n  -> {path / 'comparison.csv'} (las {len(rows)} variantes)")

if len(args.recordings) > 1:
    means = [{"variant": name, **{c: float(np.nanmean([r[c] for r in rs])) if not all(np.isnan([r[c] for r in rs]))
                                  else float("nan") for c in COLUMNS}}
             for name, rs in all_rows.items()]
    print_table(f"Promedio de {len(args.recordings)} grabaciones", means)
    print_factors(means)
