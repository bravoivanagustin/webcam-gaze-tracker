"""Tests del mapper corregido por un desplazamiento (mapping/offset.py)."""

import numpy as np
import pytest

from gaze_tracker.mapping.offset import OffsetMapper


class Base:
    n_params = 6

    def predict(self, X):
        return np.asarray(X)[:, :2] * 1000.0


def test_suma_el_desplazamiento_a_la_prediccion_del_base():
    m = OffsetMapper(Base(), (10.0, -20.0))
    out = m.predict(np.array([[0.1, 0.2, 0, 0], [0.3, 0.4, 0, 0]]))

    np.testing.assert_allclose(out, [[110.0, 180.0], [310.0, 380.0]])


def test_no_modifica_al_base_y_expone_sus_parametros():
    base = Base()
    m = OffsetMapper(base, (5, 5))

    np.testing.assert_allclose(base.predict(np.array([[0.1, 0.2]])), [[100.0, 200.0]])
    assert m.n_params == 6 and m.offset == (5.0, 5.0)


def test_no_se_ajusta():
    with pytest.raises(NotImplementedError):
        OffsetMapper(Base(), (0, 0)).fit(np.zeros((3, 4)), np.zeros((3, 2)))
