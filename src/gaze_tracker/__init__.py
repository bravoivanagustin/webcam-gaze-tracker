"""gaze-tracker: seguimiento de la mirada con una webcam comun."""

import os

# OpenCV en Windows (backend MSMF) activa por defecto transformaciones por hardware
# que pueden hacer que abrir una camara tarde mas de un minuto (medido: 94 s contra
# 0.4 s con una camara USB; preliminaries/time_camera_open.py). Se desactivan aca,
# en el paquete, para que valga antes de que cualquier modulo importe cv2.
# setdefault: si el usuario la definio en el entorno, se respeta su valor.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
