"""Tests de las fuentes de frames, sin camara.

Las grabaciones se generan en tmp_path con frames sinteticos de colores planos.
CameraSource se prueba con un cv2.VideoCapture falso.
"""

import csv
import json
import time

import cv2
import numpy as np
import pytest
from fakes import FakeSource

from gaze_tracker.core.types import Frame
from gaze_tracker.sources import camera as camera_mod
from gaze_tracker.sources.base import META_FILE, TIMESTAMPS_FILE
from gaze_tracker.sources.camera import CameraConfig, CameraSource
from gaze_tracker.sources.recording import RecordingSource
from gaze_tracker.sources.replay import ReplaySource

W, H = 160, 120


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def make_frames(n, dt=1 / 30, t0=1000.0, index0=0):
    """Frames de colores planos distintos, con t e index conocidos."""
    frames = []
    for k in range(n):
        color = ((37 * k) % 256, (91 * k + 60) % 256, (151 * k + 120) % 256)
        img = np.full((H, W, 3), color, dtype=np.uint8)
        frames.append(Frame(t=t0 + k * dt, image=img, index=index0 + k))
    return frames


def record(path, frames, meta=None):
    """Graba frames con RecordingSource y devuelve lo que entrego."""
    out = []
    with RecordingSource(FakeSource(frames), path, meta=meta) as rec:
        while (f := rec.read()) is not None:
            out.append(f)
    return out


def read_all(source):
    out = []
    while (f := source.read()) is not None:
        out.append(f)
    return out


# --------------------------------------------------------------------------
# ReplaySource
# --------------------------------------------------------------------------


def test_replay_entrega_t_e_index_del_csv(tmp_path):
    frames = make_frames(5, t0=12345.678901234, index0=40)
    record(tmp_path, frames)

    with ReplaySource(tmp_path) as src:
        out = read_all(src)

    assert [f.index for f in out] == [40, 41, 42, 43, 44]
    assert [f.t for f in out] == pytest.approx([f.t for f in frames], abs=1e-9)


def test_replay_devuelve_none_al_final(tmp_path):
    record(tmp_path, make_frames(3))
    with ReplaySource(tmp_path) as src:
        assert len(read_all(src)) == 3
        assert src.read() is None
        assert src.read() is None


def test_replay_rapido_no_espera(tmp_path):
    record(tmp_path, make_frames(100, dt=1.0))
    with ReplaySource(tmp_path) as src:
        start = time.monotonic()
        assert len(read_all(src)) == 100
        assert time.monotonic() - start < 1.0


def test_replay_realtime_respeta_tiempos(tmp_path):
    record(tmp_path, make_frames(5, dt=0.1))
    with ReplaySource(tmp_path, realtime=True) as src:
        start = time.monotonic()
        assert len(read_all(src)) == 5
        elapsed = time.monotonic() - start
    assert 0.3 < elapsed < 0.8


def test_replay_falla_si_video_y_csv_no_coinciden(tmp_path):
    record(tmp_path, make_frames(5))
    with open(tmp_path / TIMESTAMPS_FILE, "a", encoding="utf-8") as f:
        f.write("5,9999.000000000\n")  # fila sin frame en el video

    with pytest.raises(ValueError, match="5 frames.*6 filas"):
        ReplaySource(tmp_path)


# --------------------------------------------------------------------------
# RecordingSource
# --------------------------------------------------------------------------


def test_recording_devuelve_frames_sin_modificar(tmp_path):
    frames = make_frames(5)
    originals = [f.image.copy() for f in frames]
    out = record(tmp_path, frames)

    assert len(out) == 5
    for got, frame, img in zip(out, frames, originals):
        assert got is frame
        assert np.array_equal(got.image, img)


def test_recording_y_replay_ida_y_vuelta(tmp_path):
    frames = make_frames(20)
    record(tmp_path, frames)

    with ReplaySource(tmp_path) as src:
        out = read_all(src)

    assert [f.index for f in out] == [f.index for f in frames]
    assert [f.t for f in out] == pytest.approx([f.t for f in frames], abs=1e-9)
    for got, orig in zip(out, frames):
        diff = np.abs(got.image.astype(int) - orig.image.astype(int)).mean()
        assert diff < 3, f"frame {orig.index}: diferencia media {diff:.2f}"


def test_recording_escribe_csv_durante_la_grabacion(tmp_path):
    rec = RecordingSource(FakeSource(make_frames(5)), tmp_path)
    for _ in range(3):
        rec.read()

    with open(tmp_path / TIMESTAMPS_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["index"]) for r in rows] == [0, 1, 2]
    rec.close()


def test_recording_guarda_meta(tmp_path):
    record(tmp_path, make_frames(2), meta={"guion": "prueba", "n": 2})

    info = json.loads((tmp_path / META_FILE).read_text(encoding="utf-8"))
    assert info["meta"] == {"guion": "prueba", "n": 2}
    assert "created" in info
    assert "camera" not in info  # la fuente interna no es una camara

    with ReplaySource(tmp_path) as src:
        assert src.meta == info


def test_context_manager_cierra(tmp_path):
    inner = FakeSource(make_frames(2))
    with RecordingSource(inner, tmp_path) as rec:
        rec.read()
    assert inner.closed


def test_recording_no_pisa_una_grabacion_existente(tmp_path):
    record(tmp_path, make_frames(2))
    with pytest.raises(FileExistsError):
        RecordingSource(FakeSource(make_frames(2)), tmp_path)


# --------------------------------------------------------------------------
# CameraSource con un VideoCapture falso
# --------------------------------------------------------------------------


class FakeCapture:
    """Imita cv2.VideoCapture: `reads` es la secuencia de resultados de read()."""

    def __init__(self, opened=True, reads=(), props=None):
        self.opened = opened
        self.reads = list(reads)
        self.props = {
            cv2.CAP_PROP_FRAME_WIDTH: 1280,
            cv2.CAP_PROP_FRAME_HEIGHT: 720,
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*"MJPG"),
        }
        self.props.update(props or {})
        self.released = False

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        return True  # la camara "acepta" pero reporta lo de props

    def get(self, prop):
        return self.props.get(prop, 0)

    def read(self):
        if not self.reads:
            return False, None
        ok = self.reads.pop(0)
        return (True, np.zeros((H, W, 3), np.uint8)) if ok else (False, None)

    def release(self):
        self.released = True


@pytest.fixture
def fake_capture(monkeypatch):
    def install(cap):
        monkeypatch.setattr(camera_mod.cv2, "VideoCapture", lambda *a, **k: cap)
        return cap

    return install


def test_camara_que_no_abre_falla_con_indice_y_backend(fake_capture):
    fake_capture(FakeCapture(opened=False))
    with pytest.raises(RuntimeError, match=r"camara 3.*'dshow'"):
        CameraSource(CameraConfig(index=3, backend="dshow"))


def test_camara_reintenta_fallas_aisladas(fake_capture):
    fake_capture(FakeCapture(reads=[True, False, False, True, True]))
    with CameraSource() as cam:
        frames = [cam.read() for _ in range(3)]
    assert [f.index for f in frames] == [0, 1, 2]
    assert frames[0].t <= frames[1].t <= frames[2].t


def test_camara_perdida_devuelve_none_con_aviso(fake_capture):
    fake_capture(FakeCapture(reads=[True] + [False] * 10))
    with CameraSource(CameraConfig(max_read_failures=10)) as cam:
        assert cam.read() is not None
        with pytest.warns(UserWarning, match="perdida"):
            assert cam.read() is None
        assert cam.read() is None


def test_camara_avisa_si_no_acepta_la_config(fake_capture):
    fake_capture(FakeCapture(props={cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480}))
    with pytest.warns(UserWarning, match="1280x720 -> 640x480"):
        cam = CameraSource()
    assert (cam.actual["width"], cam.actual["height"]) == (640, 480)
    cam.close()


@pytest.mark.parametrize("code", [0, -1, 0x01020304])
def test_fourcc_ilegible_se_informa_sin_advertir(fake_capture, recwarn, code):
    fake_capture(FakeCapture(props={cv2.CAP_PROP_FOURCC: code}))
    with CameraSource() as cam:
        assert cam.actual["fourcc"] == "no informado por el backend"
    assert not [w for w in recwarn if "config pedida" in str(w.message)]


class FakeClock:
    """Reemplaza time.monotonic: avanza `dt` por llamada (una llamada por lectura)."""

    def __init__(self, dt):
        self.t, self.dt = 100.0, dt

    def monotonic(self):
        self.t += self.dt
        return self.t


def leer_camara(fake_capture, monkeypatch, fps_reales, segundos=3):
    n = int(segundos * fps_reales)
    fake_capture(FakeCapture(reads=[True] * n))
    monkeypatch.setattr(camera_mod, "time", FakeClock(1 / fps_reales))
    cam = CameraSource()  # pide 30 fps
    for _ in range(n):
        cam.read()
    return cam


def test_fps_bajos_al_arrancar_advierten(fake_capture, monkeypatch):
    with pytest.warns(UserWarning, match=r"fps medidos.*15\.0"):
        cam = leer_camara(fake_capture, monkeypatch, fps_reales=15)
    assert cam.measured_fps == pytest.approx(15)


def test_fps_normales_no_advierten(fake_capture, monkeypatch, recwarn):
    cam = leer_camara(fake_capture, monkeypatch, fps_reales=25)  # 83% de 30: alcanza
    assert cam.measured_fps == pytest.approx(25)
    assert not [w for w in recwarn if "fps medidos" in str(w.message)]


def test_backend_desconocido_falla():
    with pytest.raises(ValueError, match="backend"):
        CameraSource(CameraConfig(backend="nope"))
