"""Cuantiza ETH-XGaze a INT8 (onnxruntime, estatica) y mide velocidad y cuanto cambia la salida.

1. Junta recortes de cara normalizados reales: los de calibracion de una grabacion y
   los de prueba de OTRA, para no evaluar con los mismos datos que se usaron para cuantizar.
2. Exporta la red a ONNX y la cuantiza (QDQ, pesos por canal, calibracion con los recortes).
3. Precision: diferencia angular de cada motor contra PyTorch FP32 en los recortes de
   prueba, comparada con el ruido de fijacion de la propia red.
4. Velocidad: bloques cortos por motor, rotando, para que todos sufran por igual los
   cambios de frecuencia de la CPU (en esta notebook el mismo modelo vario 23-51 ms).
   Turnarlos inferencia por inferencia no sirve: los hilos de un motor le roban CPU al siguiente.

Uso:  uv run --group spike preliminaries/quantize_eth.py [--rounds 10]
"""
import argparse
import pathlib
import time
from pathlib import Path

import gaze_tracker  # noqa: F401  # primero: desactiva las HW transforms de MSMF antes de importar cv2
import numpy as np
import onnxruntime as ort
import openvino as ov
import ptgaze
import timm
import torch
from omegaconf import OmegaConf
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from ptgaze.common import Face
from ptgaze.gaze_estimator import GazeEstimator
from ptgaze.utils import download_ethxgaze_model
from safetensors.torch import load_file

from gaze_tracker.core.types import FaceObs
from gaze_tracker.detection.face_landmarker import MediaPipeDetector
from gaze_tracker.sources.replay import ReplaySource

CALIB_REC = Path("recordings/20261007-003715-lampara-frontal")
TEST_REC = Path("recordings/20261009-122529")
OUT = Path("preliminaries/out/quantize_eth")
BLOCK, WARM = 15, 3

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--rounds", type=int, default=10, help="rondas; en cada una, un bloque por motor")
parser.add_argument("--patches", type=int, default=300, help="recortes por grabacion")
args = parser.parse_args()


def make_estimator(w: int, h: int) -> GazeEstimator:
    root = pathlib.Path(ptgaze.__file__).parent
    cfg = OmegaConf.load(root / "data/configs/eth-xgaze.yaml")
    cfg.PACKAGE_ROOT = str(root)
    cfg.gaze_estimator.checkpoint = str(download_ethxgaze_model())
    cfg.gaze_estimator.use_dummy_camera_params = True
    cfg.gaze_estimator.dummy_camera_size = [w, h]
    cfg.face_detector.mediapipe_model_path = str(Path("models/face_landmarker.task").resolve())
    return GazeEstimator(cfg)


def patches(rec: Path) -> np.ndarray:
    """Entradas de la red (n, 3, 224, 224), ya normalizadas como las usa ptgaze."""
    out, ge = [], None
    with ReplaySource(rec) as src, MediaPipeDetector() as det:
        i = 0
        while (frame := src.read()) is not None and len(out) < args.patches:
            obs = det(frame)
            i += 1
            if not isinstance(obs, FaceObs) or i % 4:
                continue
            if ge is None:
                ge = make_estimator(frame.image.shape[1], frame.image.shape[0])
            pts = np.asarray(obs.landmarks, dtype=np.float64)[:468]
            face = Face(np.vstack([pts.min(0), pts.max(0)]), pts)
            ge.estimate_gaze(frame.image, face)
            out.append(ge._transform(face.normalized_image).numpy())
    ge.close()
    return np.stack(out).astype(np.float32)


class Reader(CalibrationDataReader):
    def __init__(self, X: np.ndarray):
        self._it = iter(X)

    def get_next(self):
        x = next(self._it, None)
        return None if x is None else {"input": x[None]}


OUT.mkdir(parents=True, exist_ok=True)
print("juntando recortes...")
X_cal, X_test = patches(CALIB_REC), patches(TEST_REC)
print(f"  calibracion: {len(X_cal)} ({CALIB_REC.name}); prueba: {len(X_test)} ({TEST_REC.name})")

net = timm.create_model("resnet18", num_classes=2)
net.load_state_dict(load_file(download_ethxgaze_model()))
net.eval()

fp32_path, int8_path = OUT / "eth_fp32.onnx", OUT / "eth_int8.onnx"
torch.onnx.export(net, torch.from_numpy(X_cal[:1]), fp32_path, input_names=["input"], output_names=["gaze"],
                  opset_version=17, dynamo=False)
quantize_static(str(fp32_path), str(int8_path), Reader(X_cal), quant_format=QuantFormat.QDQ,
                per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
print(f"  ONNX: {fp32_path.stat().st_size / 1e6:.0f} MB FP32 -> {int8_path.stat().st_size / 1e6:.0f} MB INT8")

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
# Sin espera activa: si no, los hilos de onnxruntime siguen girando despues de cada
# inferencia y le roban CPU al motor que se mide despues.
so.add_session_config_entry("session.intra_op.allow_spinning", "0")
ort_fp32 = ort.InferenceSession(str(fp32_path), so, providers=["CPUExecutionProvider"])
ort_int8 = ort.InferenceSession(str(int8_path), so, providers=["CPUExecutionProvider"])
core = ov.Core()
ov_int8 = core.compile_model(core.read_model(str(int8_path)), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
ov_fp32 = core.compile_model(core.read_model(str(fp32_path)), "CPU", {"PERFORMANCE_HINT": "LATENCY"})

engines = {
    "PyTorch FP32": lambda x: net(torch.from_numpy(x)).detach().numpy(),
    "onnxruntime FP32": lambda x: ort_fp32.run(None, {"input": x})[0],
    "onnxruntime INT8": lambda x: ort_int8.run(None, {"input": x})[0],
    "OpenVINO FP32": lambda x: ov_fp32(x)[0],
    "OpenVINO INT8": lambda x: ov_int8(x)[0],
}

# Precision contra PyTorch FP32, en grados (salida = pitch, yaw en radianes).
with torch.no_grad():
    ref = np.concatenate([engines["PyTorch FP32"](x[None]) for x in X_test])
    print("\nDiferencia contra PyTorch FP32 en los recortes de prueba (grados):")
    print(f"  {'motor':18s} {'pitch med':>9s} {'pitch p95':>9s} {'yaw med':>8s} {'yaw p95':>8s}")
    for name, fn in engines.items():
        if name == "PyTorch FP32":
            continue
        out = np.concatenate([fn(x[None]) for x in X_test])
        d = np.degrees(np.abs(out - ref))
        print(f"  {name:18s} {np.median(d[:, 0]):9.2f} {np.percentile(d[:, 0], 95):9.2f} "
              f"{np.median(d[:, 1]):8.2f} {np.percentile(d[:, 1], 95):8.2f}")
    # Referencia de escala: cuanto se mueve la salida FP32 entre recortes consecutivos de la prueba.
    step = np.degrees(np.abs(np.diff(ref, axis=0)))
    print(f"  (referencia: cambio mediano entre recortes consecutivos de FP32: pitch "
          f"{np.median(step[:, 0]):.2f}, yaw {np.median(step[:, 1]):.2f} grados)")

    # Velocidad: bloques de BLOCK inferencias por motor, rotando los motores; las
    # primeras WARM de cada bloque no se cuentan (el motor anterior puede dejar hilos activos).
    times = {name: [] for name in engines}
    x = X_test[:1]
    for _ in range(args.rounds):
        for name, fn in engines.items():
            for k in range(WARM + BLOCK):
                t0 = time.perf_counter()
                fn(x)
                if k >= WARM:
                    times[name].append(1000 * (time.perf_counter() - t0))
print(f"\nTiempo por inferencia ({args.rounds} rondas de {BLOCK} por motor; torch {torch.get_num_threads()} hilos):")
for name, ts in times.items():
    p50, p95 = np.percentile(ts, [50, 95])
    print(f"  {name:18s} p50 {p50:6.1f} ms   p95 {p95:6.1f} ms")
