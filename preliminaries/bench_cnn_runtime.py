"""Mide cuanto tarda la red de ETH-XGaze (ResNet-18, 224x224) en esta CPU, por motor.

Solo la red, con una entrada fija: el resto de ptgaze (pose por PnP y normalizacion de
la imagen) se mide aparte, sobre frames reales. Correr con la CPU libre (sin otros
procesos pesados) para que los tiempos sean comparables.

Uso:  uv run --group spike preliminaries/bench_cnn_runtime.py [--runs 300]
"""
import argparse
import time

import numpy as np
import openvino as ov
import timm
import torch
from ptgaze.utils import download_ethxgaze_model
from safetensors.torch import load_file

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--runs", type=int, default=300)
args = parser.parse_args()


def bench(name: str, fn) -> np.ndarray:
    for _ in range(20):   # calentamiento
        fn()
    ts = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        fn()
        ts.append(1000 * (time.perf_counter() - t0))
    p50, p95 = np.percentile(ts, [50, 95])
    print(f"  {name:34s} p50 {p50:6.1f} ms   p95 {p95:6.1f} ms")
    return np.array(ts)


model = timm.create_model("resnet18", num_classes=2)
model.load_state_dict(load_file(download_ethxgaze_model()))
model.eval()
x = torch.randn(1, 3, 224, 224)
default_threads = torch.get_num_threads()

print(f"ETH-XGaze ResNet-18, entrada 1x3x224x224, {args.runs} corridas")
with torch.no_grad():
    ref = model(x).numpy()
    for n in sorted({default_threads, 4, 2, 1}, reverse=True):
        torch.set_num_threads(n)
        bench(f"PyTorch, {n} hilos", lambda: model(x))
torch.set_num_threads(default_threads)

core = ov.Core()
ov_model = ov.convert_model(model, example_input=x)
for hint in ("LATENCY", "THROUGHPUT"):
    compiled = core.compile_model(ov_model, "CPU", {"PERFORMANCE_HINT": hint})
    out = compiled(x.numpy())[0]
    print(f"  (OpenVINO {hint}: diferencia maxima con PyTorch {np.abs(out - ref).max():.2e} rad)")
    bench(f"OpenVINO FP32, hint {hint}", lambda: compiled(x.numpy()))
for n in (4, 2):
    compiled = core.compile_model(ov_model, "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": n})
    bench(f"OpenVINO FP32, LATENCY, {n} hilos", lambda: compiled(x.numpy()))
