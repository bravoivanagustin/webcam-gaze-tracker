"""Estimador iris-en-el-ojo parametrizado: variantes del v1 para comparar con datos.

Cuatro factores:
- iris: centro del iris = landmark 468/473 ("center") o promedio de sus 5 landmarks ("mean5").
- ref:  centro del ojo = punto medio de las esquinas ("corners") o centroide del contorno ("contour").
- norm: escala = ancho de cada ojo ("eye_width") o distancia entre los centros de los ojos ("interocular").
- vertical: señal del eje y = iris ("iris"), parpado superior ("lid") o mezcla
  (iris_y + w * lid_y) / (1 + w) ("mix", w = lid_weight). Al mirar abajo el parpado
  superior baja: aporta informacion vertical que el centro del iris pierde cuando
  los parpados lo tapan.

El eje de cada ojo sigue siendo la linea entre sus esquinas (invariancia a la
inclinacion lateral). El x no depende de `vertical`. Con los parametros por
defecto da lo mismo que el v1. Salida en orden [x1, y1, x2, y2].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from gaze_tracker.core.types import Estimation, FaceObs, GazeFeat, Invalid
from gaze_tracker.estimation.iris_eye_frame import EYE_1, EYE_2, N_LANDMARKS

# Iris: centro + 4 puntos del borde.
IRIS_1 = (468, 469, 470, 471, 472)
IRIS_2 = (473, 474, 475, 476, 477)

# Contornos de los ojos: indices unicos de las conexiones de MediaPipe Tasks
# (vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE / _LEFT_EYE, iguales a
# FACEMESH_RIGHT_EYE / _LEFT_EYE de la API legacy). MediaPipe nombra los ojos desde
# la persona: su "RIGHT_EYE" contiene las esquinas 33/133 (nuestro ojo 1) y su
# "LEFT_EYE" las 362/263 (nuestro ojo 2). Se asignan por las esquinas que contienen.
CONTOUR_1 = (7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246)
CONTOUR_2 = (249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466)

# Parpado superior, punto central del contorno de arriba (pertenece a cada contorno).
LID_1 = 159
LID_2 = 386

# (esquina_a, esquina_b, iris, contorno, parpado superior) por ojo.
EYES = (
    (EYE_1[0], EYE_1[1], IRIS_1, CONTOUR_1, LID_1),
    (EYE_2[0], EYE_2[1], IRIS_2, CONTOUR_2, LID_2),
)

IrisMode = Literal["center", "mean5"]
RefMode = Literal["corners", "contour"]
NormMode = Literal["eye_width", "interocular"]
VerticalMode = Literal["iris", "lid", "mix"]

LID_WEIGHTS = (0.5, 1.0, 2.0)  # pesos de "mix" que barre el experimento


@dataclass(frozen=True)
class IrisEyeFrameV2:
    iris: IrisMode = "center"
    ref: RefMode = "corners"
    norm: NormMode = "eye_width"
    vertical: VerticalMode = "iris"
    lid_weight: float = 1.0  # solo con vertical="mix"
    noise_ref: tuple[float, ...] | None = None  # None: todavia no medido (no se puede calibrar)
    min_eye_width_px: float = 5.0

    def __post_init__(self):
        for name, value, options in (
            ("iris", self.iris, ("center", "mean5")),
            ("ref", self.ref, ("corners", "contour")),
            ("norm", self.norm, ("eye_width", "interocular")),
            ("vertical", self.vertical, ("iris", "lid", "mix")),
        ):
            if value not in options:
                raise ValueError(f"{name}={value!r} invalido; opciones: {options}")
        if not self.lid_weight > 0:
            raise ValueError(f"lid_weight debe ser > 0, recibio {self.lid_weight}")

    @property
    def estimator_id(self) -> str:
        eid = f"iris_eye_frame/v2?iris={self.iris}&ref={self.ref}&norm={self.norm}"
        # Solo se agrega si no es el v2 original: los ids existentes (y las calibraciones
        # guardadas con ellos) no cambian.
        if self.vertical == "lid":
            eid += "&vertical=lid"
        elif self.vertical == "mix":
            eid += f"&vertical=mix&w={self.lid_weight:g}"
        return eid

    def __call__(self, obs: FaceObs) -> Estimation:
        pts = np.asarray(obs.landmarks, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < N_LANDMARKS or pts.shape[1] != 2:
            raise ValueError(f"landmarks debe ser ({N_LANDMARKS}, 2), recibio {pts.shape}")

        eyes = []
        for name, (a, b, iris_idx, contour_idx, lid_idx) in zip(("ojo 1", "ojo 2"), EYES):
            pa, pb = pts[a], pts[b]
            width = np.linalg.norm(pb - pa)
            if width < self.min_eye_width_px:
                return Invalid(obs.t, f"geometria degenerada en {name} (ancho {width:.1f} px)")
            u = (pb - pa) / width  # eje esquina a esquina
            iris = pts[iris_idx[0]] if self.iris == "center" else pts[list(iris_idx)].mean(axis=0)
            center = (pa + pb) / 2 if self.ref == "corners" else pts[list(contour_idx)].mean(axis=0)
            eyes.append((u, iris, center, width, pts[lid_idx]))

        if self.norm == "interocular":
            scale = np.linalg.norm(eyes[1][2] - eyes[0][2])  # misma escala para los dos ojos
            if scale < self.min_eye_width_px:
                return Invalid(obs.t, f"geometria degenerada (distancia entre ojos {scale:.1f} px)")
        parts = []
        for u, iris, center, width, lid in eyes:
            v = np.array([-u[1], u[0]])  # perpendicular (y de imagen hacia abajo)
            s = width if self.norm == "eye_width" else scale
            rel = iris - center
            x, y_iris = rel @ u / s, rel @ v / s
            if self.vertical == "iris":
                y = y_iris
            else:
                y_lid = (lid - center) @ v / s
                w = self.lid_weight
                y = y_lid if self.vertical == "lid" else (y_iris + w * y_lid) / (1 + w)
            parts.append(np.array([x, y]))

        return GazeFeat(t=obs.t, vec=np.concatenate(parts), estimator_id=self.estimator_id)


def all_variants() -> list[IrisEyeFrameV2]:
    """Las 40 combinaciones del diseño factorial (8 de geometria x 5 de señal vertical),
    con la variante por defecto (igual al v1) primero."""
    verticals = [dict(vertical="iris"), dict(vertical="lid")] + [
        dict(vertical="mix", lid_weight=w) for w in LID_WEIGHTS
    ]
    return [
        IrisEyeFrameV2(iris=i, ref=r, norm=n, **vt)
        for vt in verticals
        for i in ("center", "mean5")
        for r in ("corners", "contour")
        for n in ("eye_width", "interocular")
    ]
