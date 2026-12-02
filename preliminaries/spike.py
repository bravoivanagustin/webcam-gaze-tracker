"""Spike: MediaPipe FaceLandmarker sobre la webcam en vivo.

Muestra iris, esquinas de los ojos, el feature abstracto por ojo,
deteccion de parpadeo, fps reales y tiempo de deteccion.
Codigo descartable: sirve para mirar los datos, no es la arquitectura.

Uso:  uv run spike_detector.py      (q para salir)
"""
import time
import urllib.request
from pathlib import Path

import gaze_tracker  # noqa: F401  # primero: desactiva las HW transforms de MSMF antes de importar cv2
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path("models/face_landmarker.task")

# Indices del mesh de 478 puntos: (esquina_a, esquina_b, centro_iris).
# En ambos ojos a -> b va de izquierda a derecha en la imagen.
EYES = {
    "ojo 1": (33, 133, 468),
    "ojo 2": (362, 263, 473),
}
BLINK_THRESHOLD = 0.5


def ensure_model() -> None:
    if not MODEL_PATH.exists():
        print("Descargando modelo...")
        MODEL_PATH.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def open_camera(index: int = 0, width: int = 1280, height: int = 720, fps: int = 30):
    cap = cv2.VideoCapture(index)  # En Windows probar: cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError("No pude abrir la camara")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camara: {w}x{h} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps (segun el driver)")
    return cap


def create_detector():
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def eye_feature(pts: np.ndarray, a: int, b: int, iris: int) -> np.ndarray:
    """Iris en el sistema de coordenadas propio del ojo, normalizado por su ancho."""
    pa, pb, pi = pts[a], pts[b], pts[iris]
    axis = pb - pa
    width = np.linalg.norm(axis)
    u = axis / width                  # eje esquina a esquina
    v = np.array([-u[1], u[0]])       # perpendicular
    rel = pi - (pa + pb) / 2          # iris relativo al centro del ojo
    return np.array([rel @ u, rel @ v]) / width


def draw_text(img, text: str, y: int, color=(255, 255, 255)) -> None:
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def main() -> None:
    ensure_model()
    cap = open_camera()
    detector = create_detector()
    t_prev = time.perf_counter()
    fps_ema = 0.0

    try:
        samples = []
        recording = False
        while True:
            ok, frame = cap.read()
            t_ms = time.monotonic_ns() // 1_000_000   # timestamp al capturar
            if not ok:
                print("Fallo la lectura de la camara")
                break

            frame = cv2.flip(frame, 1)  # vista espejo
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            t0 = time.perf_counter()
            result = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t_ms
            )
            det_ms = (time.perf_counter() - t0) * 1000

            if result.face_landmarks:
                # Pasar a pixeles: las coords normalizadas distorsionan el aspecto.
                pts = np.array([[lm.x * w, lm.y * h] for lm in result.face_landmarks[0]])
                blend = {c.category_name: c.score for c in result.face_blendshapes[0]}
                blink = max(blend["eyeBlinkLeft"], blend["eyeBlinkRight"])

                for i, (name, (a, b, iris)) in enumerate(EYES.items()):
                    for idx in (a, b):
                        cv2.circle(frame, tuple(pts[idx].astype(int)), 2, (0, 255, 0), -1)
                    cv2.circle(frame, tuple(pts[iris].astype(int)), 3, (0, 0, 255), -1)
                    fx, fy = eye_feature(pts, a, b, iris)
                    draw_text(frame, f"{name}: x={fx:+.3f}  y={fy:+.3f}", 30 + 30 * i)
                    if recording and blink <= BLINK_THRESHOLD:
                        samples.append((i, fx, fy))     

                if blink > BLINK_THRESHOLD:
                    draw_text(frame, f"PARPADEO ({blink:.2f})", 90, (0, 0, 255))
                else:
                    draw_text(frame, f"ojos abiertos ({blink:.2f})", 90, (0, 255, 0))
            else:
                draw_text(frame, "sin cara", 30, (0, 0, 255))

            now = time.perf_counter()
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / (now - t_prev))
            t_prev = now
            draw_text(frame, f"{fps_ema:.1f} fps | deteccion {det_ms:.1f} ms", h - 20)

            cv2.imshow("spike detector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                recording = not recording
                if not recording:
                    if len(samples) < 40:
                        print("muy pocas muestras, descartado")
                    else:
                        s = np.array(samples)
                        np.save(f"fijacion_{int(time.time())}.npy", s)
                        for eye in (0, 1):
                            e = s[s[:, 0] == eye][:, 1:]
                            med = np.median(e, axis=0)
                            mad = 1.4826 * np.median(np.abs(e - med), axis=0)
                            p5, p95 = np.percentile(e, [5, 95], axis=0)
                            print(f"ojo {eye+1}: n={len(e)}  med={med.round(3)}  "
                                  f"std={e.std(0).round(4)}  mad={mad.round(4)}  "
                                  f"p5={p5.round(3)}  p95={p95.round(3)}  "
                                  f"min={e.min(0).round(3)}  max={e.max(0).round(3)}")
                    samples.clear()
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()