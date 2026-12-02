"""Genera models/eth_xgaze_int8.onnx: ETH-XGaze (ResNet-18 de ptgaze) cuantizada a INT8.

1. Baja los pesos de ETH-XGaze de Hugging Face (hysts/ptgaze-eth-xgaze-resnet18).
2. Arma recortes de cara normalizados de grabaciones propias, con el mismo codigo que
   usa el estimador en uso (estimation/eth_xgaze.py). Una grabacion calibra la
   cuantizacion y otra la verifica.
3. Exporta a ONNX y cuantiza (onnxruntime, estatica, QDQ, pesos por canal).
4. Verifica: diferencia angular INT8 contra la red original en la grabacion de prueba.

Necesita el grupo de dependencias `spike` (torch, timm, ptgaze, onnx); la app solo
usa onnxruntime y el archivo generado.

Uso:  uv run --group spike scripts/build_gaze_model.py --calib recordings/<a> --test recordings/<b>
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from ptgaze.utils import download_ethxgaze_model
from safetensors.torch import load_file

import gaze_tracker  # noqa: F401  # primero: desactiva las HW transforms de MSMF antes de importar cv2
from gaze_tracker.core.types import FaceObs
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.estimation.eth_xgaze import (
    N_MESH,
    camera_matrix,
    head_pose,
    normalize_face,
    normalizing_rotation,
    preprocess,
)
from gaze_tracker.estimation.registry import ETH_XGAZE_MODEL
from gaze_tracker.sources.replay import ReplaySource

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--calib", type=Path, required=True, help="grabacion para calibrar la cuantizacion"
)
parser.add_argument("--test", type=Path, required=True, help="otra grabacion, para verificar")
parser.add_argument("--patches", type=int, default=300, help="recortes por grabacion")
parser.add_argument("--out", type=Path, default=ETH_XGAZE_MODEL)
parser.add_argument(
    "--max-error-deg",
    type=float,
    default=2.0,
    help="falla si el p95 de la diferencia contra la red original supera esto",
)
args = parser.parse_args()


def patches(recording: Path) -> np.ndarray:
    """Entradas de la red (n, 3, 224, 224), 1 de cada 4 frames con cara."""
    out = []
    with ReplaySource(recording) as src, MediaPipeDetector() as det:
        i = 0
        while (frame := src.read()) is not None and len(out) < args.patches:
            obs = det(frame)
            i += 1
            if not isinstance(obs, FaceObs) or i % 4:
                continue
            h, w = frame.image.shape[:2]
            K = camera_matrix(w, h)
            pose = head_pose(obs.landmarks[:N_MESH], K)
            if pose is None:
                continue
            rot, center = pose
            patch = normalize_face(
                frame.image, K, normalizing_rotation(center, rot), float(np.linalg.norm(center))
            )
            out.append(preprocess(patch)[0])
    if not out:
        raise SystemExit(f"{recording}: no hay frames con cara")
    return np.stack(out)


class Reader(CalibrationDataReader):
    def __init__(self, X: np.ndarray):
        self._it = iter(X)

    def get_next(self):
        x = next(self._it, None)
        return None if x is None else {"input": x[None]}


print("armando recortes...")
X_cal, X_test = patches(args.calib), patches(args.test)
print(f"  calibracion: {len(X_cal)} ({args.calib}); prueba: {len(X_test)} ({args.test})")

net = timm.create_model("resnet18", num_classes=2)
net.load_state_dict(load_file(download_ethxgaze_model()))
net.eval()

with tempfile.TemporaryDirectory() as tmp:
    fp32 = Path(tmp) / "eth_fp32.onnx"
    torch.onnx.export(
        net,
        torch.from_numpy(X_cal[:1]),
        fp32,
        input_names=["input"],
        output_names=["gaze"],
        opset_version=17,
        dynamo=False,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        str(fp32),
        str(args.out),
        Reader(X_cal),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
    )

session = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
with torch.no_grad():
    ref = net(torch.from_numpy(X_test)).numpy()
out = np.concatenate([session.run(None, {"input": x[None]})[0] for x in X_test])
d = np.degrees(np.abs(out - ref))
p95 = np.percentile(d, 95, axis=0)
print(
    f"diferencia INT8 contra la red original (grados): pitch mediana {np.median(d[:, 0]):.2f} p95 {p95[0]:.2f}, "
    f"yaw mediana {np.median(d[:, 1]):.2f} p95 {p95[1]:.2f}"
)
if p95.max() > args.max_error_deg:
    args.out.unlink()
    raise SystemExit(
        f"la cuantizacion cambia demasiado la salida (p95 > {args.max_error_deg} grados): se borro {args.out}"
    )
print(f"-> {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")
