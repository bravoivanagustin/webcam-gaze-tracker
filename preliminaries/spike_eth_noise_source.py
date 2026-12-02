"""De donde viene el temblor de ETH-XGaze: del recorte (landmarks -> pose) o de la imagen.

Dentro de cada fijacion (ventanas de los puntos de una guiada, o intentos aceptados de
una calibracion), se calcula el feature de cada frame de tres maneras:
- `base`: como el estimador (pose y recorte de cada frame, imagen de cada frame).
- `pose fija`: la pose promediada en la fijacion para todos los frames; solo cambia la
  imagen. Mide el temblor que aporta la imagen.
- `imagen fija`: la imagen del frame del medio para todos los frames, con la pose de
  cada frame. Mide el temblor que aporta el recorte (landmarks -> PnP -> normalizacion).

Temblor: std del punto predicho en la fijacion (mapper ajustado con las medianas de
`base`), mediana entre fijaciones. Diagnostico, no para adoptar.

Uso:  uv run preliminaries/spike_eth_noise_source.py <grabaciones o calibraciones...>
"""
import argparse
import json
from pathlib import Path

import gaze_tracker  # noqa: F401  (antes que cv2)
import cv2
import numpy as np

from gaze_tracker.calibration import artifact
from gaze_tracker.core.types import Invalid
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.estimation.eth_xgaze import (
    N_MESH, OnnxGazeModel, angles_to_vector, camera_matrix, head_pose, intersect_camera_plane,
    normalize_face, normalizing_rotation, preprocess,
)
from gaze_tracker.estimation.registry import ETH_XGAZE_MODEL
from gaze_tracker.mapping.poly import PolyMapper
from gaze_tracker.sources.replay import ReplaySource

SKIP_START_S = 0.8
SKIP_END_S = 0.2
MODES = ("base", "pose fija", "imagen fija")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("datasets", nargs="+", type=Path)
args = parser.parse_args()
model = OnnxGazeModel(ETH_XGAZE_MODEL)


def windows_of(path: Path) -> tuple[Path, list[tuple[float, float, tuple]], bool]:
    """(grabacion, [(a, b, target)], tiempos relativos al primer frame?)."""
    if (path / "labels.json").exists():
        labels = {s["name"]: s for s in json.loads((path / "labels.json").read_text(encoding="utf-8"))}
        return path, [(p["t_start"] + SKIP_START_S, p["t_end"] - SKIP_END_S, tuple(p["target"]))
                      for p in labels["recorrido"]["points"]], True
    stored = artifact.load_data(path)
    cfg = stored.data.config
    wins = []
    for p in stored.data.points:
        att = p.accepted_attempt
        if att is not None:
            a = att.t_start + cfg.settle_s
            wins.append((a, a + cfg.collect_s, tuple(p.target)))
    return Path(stored.meta.recording), sorted(wins), False   # en orden temporal (hay reintentos)


def feature(image, K, rot, center):
    R = normalizing_rotation(center, rot)
    patch = normalize_face(image, K, R, float(np.linalg.norm(center)))
    pitch, yaw = np.asarray(model(preprocess(patch)), dtype=np.float64)[:2]
    hit = intersect_camera_plane(center, angles_to_vector(pitch, yaw) @ R)
    return None if hit is None else np.array([hit[0], hit[1], hit[0], hit[1]])


def fixation(buf: list) -> dict[str, np.ndarray]:
    """buf: [(imagen, rot, center)] de una fijacion -> features (n, 4) por modo."""
    K = camera_matrix(buf[0][0].shape[1], buf[0][0].shape[0])
    rvec = np.mean([cv2.Rodrigues(r)[0].ravel() for _, r, _ in buf], axis=0)
    rot_m, center_m = cv2.Rodrigues(rvec)[0], np.mean([c for _, _, c in buf], axis=0)
    mid = buf[len(buf) // 2][0]
    out = {m: [] for m in MODES}
    for image, rot, center in buf:
        for m, args_ in (("base", (image, K, rot, center)), ("pose fija", (image, K, rot_m, center_m)),
                         ("imagen fija", (mid, K, rot, center))):
            f = feature(*args_)
            if f is not None:
                out[m].append(f)
    return {m: np.array(v) for m, v in out.items()}


def process(path: Path):
    rec, wins, relative = windows_of(path)
    fixes, targets = [], []
    buf, k, t0 = [], 0, None
    with ReplaySource(rec) as src, MediaPipeDetector() as det:
        while (frame := src.read()) is not None and k < len(wins):
            t0 = frame.t if t0 is None else t0
            t = frame.t - t0 if relative else frame.t
            d = det(frame)   # todos los frames: el tracking de MediaPipe depende de la secuencia
            a, b, target = wins[k]
            if t >= b:
                if len(buf) >= 5:
                    fixes.append(fixation(buf))
                    targets.append(target)
                buf, k = [], k + 1
                continue
            if t >= a and not isinstance(d, Invalid):
                K = camera_matrix(frame.image.shape[1], frame.image.shape[0])
                pose = head_pose(np.asarray(d.landmarks, dtype=np.float64)[:N_MESH], K)
                if pose is not None:
                    buf.append((frame.image, *pose))
    X = np.array([np.median(f["base"], axis=0) for f in fixes])
    mapper = PolyMapper().fit(X, np.array(targets, dtype=float))
    jit = {m: float(np.median([mapper.predict(f[m]).std(axis=0).mean() for f in fixes])) for m in MODES}
    jit_y = {m: float(np.median([mapper.predict(f[m]).std(axis=0)[1] for f in fixes])) for m in MODES}
    return jit, jit_y, len(fixes)


print(f"{'conjunto':32s} {'fij':>4s}  " + "  ".join(f"{m:>16s}" for m in MODES) + "   (px, total / y)")
for path in args.datasets:
    jit, jit_y, n = process(path)
    print(f"{path.name:32s} {n:4d}  " + "  ".join(f"{jit[m]:9.0f} / {jit_y[m]:4.0f}" for m in MODES), flush=True)
