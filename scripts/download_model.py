"""Descarga el modelo de MediaPipe FaceLandmarker a models/.

Uso:  uv run scripts/download_model.py [--force]
"""

import argparse
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--force", action="store_true", help="sobrescribir si ya existe")
args = parser.parse_args()

if MODEL_PATH.exists() and not args.force:
    print(f"ya existe {MODEL_PATH} (usar --force para descargarlo de nuevo)")
    raise SystemExit(0)

MODEL_PATH.parent.mkdir(exist_ok=True)
tmp = MODEL_PATH.with_suffix(".part")
print(f"descargando {MODEL_URL} ...")
urllib.request.urlretrieve(MODEL_URL, tmp)
tmp.replace(MODEL_PATH)  # no deja un modelo a medio bajar si se corta
print(f"listo: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
