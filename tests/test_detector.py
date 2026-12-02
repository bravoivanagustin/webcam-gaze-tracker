"""Tests del detector MediaPipe.

Los que necesitan el modelo o el clip grabado se saltean si no estan.
El clip se procesa una sola vez (fixture de modulo) y lo comparten los tests.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from gaze_tracker.core.types import FaceObs, Frame, Invalid
from gaze_tracker.detection.face_landmarker import (
    BLINK,
    NO_FACE,
    NON_MONOTONIC,
    OUT_OF_FRAME,
    DetectorConfig,
    MediaPipeDetector,
)
from gaze_tracker.sources.replay import ReplaySource

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "face_landmarker.task"
CLIP = ROOT / "tests" / "data" / "face_clip"
EDGE_S = 0.5  # se excluye en cada borde de tramo: el usuario no cambia instantaneamente
MIN_FRAC = 0.9

needs_model = pytest.mark.skipif(
    not MODEL.is_file(), reason=f"falta {MODEL}: correr `uv run scripts/download_model.py`"
)
needs_clip = pytest.mark.skipif(
    not CLIP.is_dir(), reason=f"falta {CLIP}: grabarlo con `uv run preliminaries/record_fixture.py`"
)


def black(t, w=640, h=480):
    return Frame(t=t, image=np.zeros((h, w, 3), np.uint8), index=0)


@pytest.fixture
def detector():
    with MediaPipeDetector(DetectorConfig(model_path=MODEL)) as det:
        yield det


# --------------------------------------------------------------------------
# Sin clip (solo modelo)
# --------------------------------------------------------------------------


@needs_model
def test_frame_negro_es_sin_cara(detector):
    out = detector(black(1.0))
    assert isinstance(out, Invalid) and out.reason == NO_FACE


@needs_model
def test_timestamp_no_creciente_es_invalido(detector):
    detector(black(1.0))
    out = detector(black(1.0))
    assert isinstance(out, Invalid) and out.reason == NON_MONOTONIC


@needs_model
def test_reset_permite_volver_a_empezar(detector):
    detector(black(5.0))
    detector.reset()
    out = detector(black(1.0))
    assert out.reason == NO_FACE  # se proceso: no es NON_MONOTONIC


def test_modelo_inexistente_falla_con_mensaje_util(tmp_path):
    with pytest.raises(FileNotFoundError, match="scripts/download_model.py"):
        MediaPipeDetector(DetectorConfig(model_path=tmp_path / "no_existe.task"))


# --------------------------------------------------------------------------
# Con el clip
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def clip():
    """[(frame_t, salida)] de todo el clip, el tamaño de imagen y los tramos."""
    if not MODEL.is_file():
        pytest.skip(f"falta {MODEL}: correr `uv run scripts/download_model.py`")
    if not CLIP.is_dir():
        pytest.skip(f"falta {CLIP}: grabarlo con `uv run preliminaries/record_fixture.py`")

    labels = json.loads((CLIP / "labels.json").read_text(encoding="utf-8"))
    results, shape = [], None
    with ReplaySource(CLIP) as src, MediaPipeDetector(DetectorConfig(model_path=MODEL)) as det:
        while (frame := src.read()) is not None:
            shape = frame.image.shape[:2]
            results.append((frame.t, det(frame)))
    return {
        "results": results,
        "shape": shape,
        "t0": labels["t0"],
        "segments": {s["name"]: s for s in labels["segments"]},
    }


def in_segment(clip, *names):
    """Salidas dentro de los tramos, sin EDGE_S en cada borde."""
    out = []
    for name in names:
        seg = clip["segments"][name]
        lo, hi = clip["t0"] + seg["start"] + EDGE_S, clip["t0"] + seg["end"] - EDGE_S
        out += [r for t, r in clip["results"] if lo <= t < hi]
    assert out, f"no hay frames en {names}"
    return out


@needs_clip
@needs_model
def test_mirando_da_faceobs(clip):
    for name in ("mirando", "mirando_2", "vuelta"):
        outs = in_segment(clip, name)
        frac = np.mean([isinstance(o, FaceObs) for o in outs])
        assert frac >= MIN_FRAC, f"{name}: {frac:.0%} FaceObs"


@needs_clip
@needs_model
def test_faceobs_tiene_forma_y_unidades_correctas(clip):
    h, w = clip["shape"]
    obs = [r for _, r in clip["results"] if isinstance(r, FaceObs)]
    assert obs
    for o in obs:
        assert o.landmarks.shape == (478, 2)
        assert {"eyeBlinkLeft", "eyeBlinkRight"} <= o.blendshapes.keys()
    pts = np.concatenate([o.landmarks for o in obs])
    assert pts[:, 0].max() > 1 and pts[:, 1].max() > 1  # pixeles, no [0, 1]
    # Los ojos estan garantizados dentro de la imagen; el resto del contorno, casi siempre.
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    assert inside.mean() > 0.99


@needs_clip
@needs_model
def test_sin_cara_da_invalid(clip):
    outs = in_segment(clip, "sin_cara")
    frac = np.mean([isinstance(o, Invalid) and o.reason in (NO_FACE, OUT_OF_FRAME) for o in outs])
    assert frac >= MIN_FRAC, f"sin_cara: {frac:.0%} Invalid"


@needs_clip
@needs_model
def test_parpadeo_detectado(clip):
    outs = in_segment(clip, "parpadeo")
    assert any(isinstance(o, Invalid) and o.reason == BLINK for o in outs)


@needs_clip
@needs_model
def test_timestamps_se_propagan(clip):
    assert all(out.t == t for t, out in clip["results"])


@needs_clip
@needs_model
def test_no_espeja(clip):
    # Sin espejar, el ojo derecho del usuario (ojo 1, iris 468) aparece a la izquierda.
    h, w = clip["shape"]
    obs = [r for _, r in clip["results"] if isinstance(r, FaceObs)]
    assert all(o.landmarks[468, 0] < w / 2 for o in obs)
    # Independiente de donde este parado el usuario: ojo 1 a la izquierda del ojo 2.
    assert all(o.landmarks[468, 0] < o.landmarks[473, 0] for o in obs)


@needs_clip
@needs_model
def test_faceobs_lleva_la_imagen_del_frame_sin_copiar():
    # Los estimadores por apariencia (CNN) necesitan la imagen sin espejar.
    with ReplaySource(CLIP) as src, MediaPipeDetector(DetectorConfig(model_path=MODEL)) as det:
        while (frame := src.read()) is not None:
            out = det(frame)
            if isinstance(out, FaceObs):
                assert out.image is frame.image
                return
    pytest.fail("el clip no tiene ninguna cara")
