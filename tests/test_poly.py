"""Tests del mapper polinomico."""

import numpy as np
import pytest

from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig, mean_eyes

rng = np.random.default_rng(0)


def eyes_from_mean(F, d=0.01):
    """Construye features por ojo (n, 4) cuyo promedio es F (n, 2), con diferencia entre ojos."""
    return np.hstack([F + d, F - d])


def test_reproduce_un_polinomio_de_grado_2():
    F = rng.uniform(-0.05, 0.05, size=(30, 2))
    x, y = F[:, 0], F[:, 1]
    Y = np.column_stack(
        [
            960 + 19000 * x + 30000 * x**2 + 5000 * x * y,
            540 + 21000 * y - 40000 * y**2 + 2000 * x,
        ]
    )
    mapper = PolyMapper(PolyMapperConfig(alpha=1e-9)).fit(eyes_from_mean(F), Y)

    assert np.allclose(mapper.predict(eyes_from_mean(F)), Y, atol=0.5)


def test_mean_eyes_equivale_a_promediar_antes():
    F = rng.uniform(-0.05, 0.05, size=(20, 2))
    Y = rng.uniform(0, 1000, size=(20, 2))
    X4 = eyes_from_mean(F, d=0.007)

    con_promedio = PolyMapper().fit(X4, Y).predict(X4)
    # Mismo modelo sin promedio interno, alimentado con los ojos ya promediados
    # (n_inputs=2 para que acepte 2 columnas).
    sin = PolyMapper(PolyMapperConfig(mean_eyes=False, n_inputs=2))
    ya_promediado = sin.fit(mean_eyes(X4), Y).predict(mean_eyes(X4))

    assert np.allclose(con_promedio, ya_promediado)


def test_n_params():
    assert PolyMapper().n_params == 6
    assert PolyMapper(PolyMapperConfig(mean_eyes=False)).n_params == 15


def test_predict_antes_de_fit_falla():
    with pytest.raises(RuntimeError):
        PolyMapper().predict(np.zeros((1, 4)))


@pytest.mark.parametrize("n_cols", [2, 3, 5])
def test_dimension_incorrecta_falla(n_cols):
    with pytest.raises(ValueError):
        PolyMapper().fit(np.zeros((10, n_cols)), np.zeros((10, 2)))
