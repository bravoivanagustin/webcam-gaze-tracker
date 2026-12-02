"""Tests del paquete: lo que hace al importarse."""

import os
import subprocess
import sys

VAR = "OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"
CODE = f"import os, gaze_tracker; print(os.environ.get('{VAR}'))"


def run(env_value):
    env = {k: v for k, v in os.environ.items() if k != VAR}
    if env_value is not None:
        env[VAR] = env_value
    return subprocess.run(
        [sys.executable, "-c", CODE], env=env, capture_output=True, text=True
    ).stdout.strip()


def test_desactiva_las_hw_transforms_de_msmf():
    # Con las HW transforms de MSMF, abrir una camara USB tardo 92 s (0.3 s sin ellas).
    assert run(None) == "0"


def test_respeta_el_valor_del_entorno():
    assert run("1") == "1"
