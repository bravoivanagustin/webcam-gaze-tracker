"""Tests de la etapa de estimacion del loop: sincronica y encadenada."""

import threading

import numpy as np
import pytest

from gaze_tracker.app.stages import PipelinedStage, SyncStage, make_stage
from gaze_tracker.core.types import FaceObs, GazeFeat, Invalid


class FakeEstimator:
    """Devuelve un GazeFeat con el t de la observacion; anota en que hilo corrio."""

    estimator_id = "fake"
    noise_ref = (1.0, 1.0, 1.0, 1.0)

    def __init__(self, pipelined=False, fail_at=None):
        self.pipelined = pipelined
        self.fail_at = fail_at
        self.threads = set()

    def __call__(self, obs):
        self.threads.add(threading.get_ident())
        if obs.t == self.fail_at:
            raise RuntimeError("fallo del estimador")
        return GazeFeat(t=obs.t, vec=np.full(4, obs.t), estimator_id=self.estimator_id)


def face(t):
    return FaceObs(t=t, landmarks=np.zeros((478, 2)))


def test_sincronica_estima_en_el_momento_y_deja_pasar_lo_invalido():
    stage = SyncStage(FakeEstimator())

    assert stage(face(1.0)).t == 1.0
    assert stage(Invalid(2.0, "parpadeo")) == Invalid(2.0, "parpadeo")
    stage.close()


def test_encadenada_entrega_el_frame_anterior_en_orden():
    stage = PipelinedStage(FakeEstimator())
    try:
        outs = [stage(face(float(t))) for t in range(1, 6)]
    finally:
        stage.close()

    assert outs[0] is None  # primera vuelta: todavia no hay nada
    assert [o.t for o in outs[1:]] == [1.0, 2.0, 3.0, 4.0]  # cada uno con el t de SU frame
    assert all(isinstance(o, GazeFeat) for o in outs[1:])


def test_encadenada_mantiene_el_orden_con_invalidos_en_el_medio():
    stage = PipelinedStage(FakeEstimator())
    try:
        dets = [face(1.0), Invalid(2.0, "sin cara"), face(3.0), Invalid(4.0, "parpadeo"), face(5.0)]
        outs = [stage(d) for d in dets]
    finally:
        stage.close()

    assert [o.t for o in outs[1:]] == [1.0, 2.0, 3.0, 4.0]
    assert outs[2] == Invalid(2.0, "sin cara") and outs[4] == Invalid(4.0, "parpadeo")


def test_encadenada_corre_el_estimador_en_otro_hilo():
    est = FakeEstimator()
    stage = PipelinedStage(est)
    try:
        for t in range(1, 4):
            stage(face(float(t)))
    finally:
        stage.close()

    assert est.threads and threading.get_ident() not in est.threads


def test_encadenada_relanza_en_el_loop_el_error_del_estimador():
    stage = PipelinedStage(FakeEstimator(fail_at=2.0))
    try:
        stage(face(1.0))
        stage(face(2.0))  # se envia el que falla; devuelve el de t=1
        with pytest.raises(RuntimeError, match="fallo del estimador"):
            stage(face(3.0))  # aca se recoge el de t=2
    finally:
        stage.close()


def test_close_es_idempotente():
    stage = PipelinedStage(FakeEstimator())
    stage(face(1.0))
    stage.close()
    stage.close()


def test_make_stage_elige_segun_el_estimador():
    sync = make_stage(FakeEstimator(pipelined=False))
    piped = make_stage(FakeEstimator(pipelined=True))
    try:
        assert isinstance(sync, SyncStage)
        assert isinstance(piped, PipelinedStage)
    finally:
        sync.close()
        piped.close()
