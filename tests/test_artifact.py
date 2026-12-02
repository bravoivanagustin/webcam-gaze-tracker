"""Tests del artefacto de calibracion.

Los datos salen del flujo real de simulacion (sesion + fit), con parpadeos para
que haya intentos rechazados con motivo y n_invalid.
"""

import json
from dataclasses import asdict

import numpy as np
import pytest

from gaze_tracker.calibration import artifact
from gaze_tracker.calibration.artifact import (
    ArtifactMeta,
    CalibrationMismatchError,
    latest,
    load,
    refit,
    save,
)
from gaze_tracker.calibration.fit import FitConfig, fit_calibration
from gaze_tracker.calibration.layout import LayoutConfig, calibration_points
from gaze_tracker.estimation.iris_eye_frame import IrisEyeFrameEstimator
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig
from gaze_tracker.sim.flow import run_session
from gaze_tracker.sim.user import SimulatedUser, SimUserConfig, true_feature

W, H = 1920, 1080
EST_ID = IrisEyeFrameEstimator().estimator_id
CAMERA = {"width": 1280, "height": 720, "fps": 30.0, "fourcc": "MJPG", "backend": "auto"}
LAYOUT = LayoutConfig(seed=1)


def linear():
    return PolyMapper(PolyMapperConfig(degree=1))


@pytest.fixture(scope="module")
def calib():
    """(FitResult, CalibrationData) de una calibracion simulada con reintentos."""
    user = SimulatedUser(SimUserConfig(blink_prob=0.3, seed=1))
    data = run_session(calibration_points(W, H, LAYOUT), user)
    assert any(not a.accepted for p in data.points for a in p.attempts), (
        "se necesitan intentos rechazados"
    )
    return fit_calibration(data, PolyMapper, outlier_factory=linear), data


def make_meta(data, created_at="2026-10-06T15:30:12", **kw):
    fields = dict(
        estimator_id=EST_ID,
        noise_ref=IrisEyeFrameEstimator().noise_ref,
        screen_size=(W, H),
        created_at=created_at,
        camera=CAMERA,
        session_config=data.config,
        layout_config=LAYOUT,
        fit_config=FitConfig(),
        mapper_config=asdict(PolyMapperConfig()),
        mapper_class="gaze_tracker.mapping.poly.PolyMapper",
    )
    fields.update(kw)
    return ArtifactMeta(**fields)


@pytest.fixture
def saved(tmp_path, calib):
    result, data = calib
    return save(tmp_path / "cal", result, data, make_meta(data))


def edit_meta(path, **changes):
    file = path / "meta.json"
    d = json.loads(file.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if "." in key:
            outer, inner = key.split(".")
            d[outer][inner] = value
        else:
            d[key] = value
    file.write_text(json.dumps(d), encoding="utf-8")


def cargar(path, **kw):
    return load(
        path,
        estimator_id=kw.pop("estimator_id", EST_ID),
        screen_size=kw.pop("screen_size", (W, H)),
        **kw,
    )


def grid_features():
    return np.array([true_feature(x, y) for x in (100, 700, 1800) for y in (80, 500, 1000)])


# --------------------------------------------------------------------------
# Ida y vuelta
# --------------------------------------------------------------------------


def test_ida_y_vuelta_predice_igual(saved, calib):
    result, _ = calib
    X = grid_features()
    np.testing.assert_array_equal(cargar(saved).mapper.predict(X), result.mapper.predict(X))


def test_ida_y_vuelta_conserva_meta_y_reporte(saved, calib):
    result, data = calib
    loaded = cargar(saved)
    assert loaded.meta == make_meta(data)
    assert loaded.report == result.report


def test_ida_y_vuelta_reconstruye_los_datos(saved, calib):
    _, data = calib
    loaded = cargar(saved).data

    assert loaded.config == data.config
    assert [p.index for p in loaded.points] == [p.index for p in data.points]
    assert [p.target for p in loaded.points] == [p.target for p in data.points]
    for got, orig in zip(loaded.points, data.points):
        assert len(got.attempts) == len(orig.attempts)
        for ga, oa in zip(got.attempts, orig.attempts):
            assert (ga.t_start, ga.accepted, ga.reason, ga.n_invalid) == (
                oa.t_start,
                oa.accepted,
                oa.reason,
                oa.n_invalid,
            )
            assert [t for t, _ in ga.samples] == [t for t, _ in oa.samples]
            for (_, gv), (_, ov) in zip(ga.samples, oa.samples):
                np.testing.assert_array_equal(gv, ov)


def test_no_sobrescribe(saved, calib):
    result, data = calib
    with pytest.raises(FileExistsError):
        save(saved, result, data, make_meta(data))


# --------------------------------------------------------------------------
# Validaciones al cargar
# --------------------------------------------------------------------------


def test_estimador_distinto_falla(saved):
    with pytest.raises(CalibrationMismatchError, match="estimador"):
        cargar(saved, estimator_id="otro/v9")


def test_pantalla_distinta_falla(saved):
    with pytest.raises(CalibrationMismatchError, match="pantalla"):
        cargar(saved, screen_size=(2560, 1440))


def test_format_version_no_soportada_falla(saved):
    edit_meta(saved, format_version=99)
    with pytest.raises(CalibrationMismatchError, match="formato"):
        cargar(saved)


def test_sklearn_distinto_advierte(saved):
    edit_meta(saved, **{"versions.scikit-learn": "0.0.1"})
    with pytest.warns(UserWarning, match="refit"):
        cargar(saved)


def test_camara_con_otra_resolucion_advierte_pero_carga(saved):
    with pytest.warns(UserWarning, match="1280x720.*640x480"):
        loaded = cargar(saved, camera={**CAMERA, "width": 640, "height": 480})
    assert loaded.mapper is not None


# --------------------------------------------------------------------------
# refit y latest
# --------------------------------------------------------------------------


def test_refit_reproduce_el_ajuste(saved, calib):
    result, _ = calib
    again = refit(saved, PolyMapper, outlier_factory=linear)
    X = grid_features()
    np.testing.assert_allclose(again.mapper.predict(X), result.mapper.predict(X), rtol=0, atol=1e-9)
    assert again.report == result.report


def test_latest_elige_la_mas_reciente(tmp_path, calib):
    result, data = calib
    # Los nombres de carpeta estan al reves que las fechas: manda created_at.
    save(tmp_path / "a", result, data, make_meta(data, created_at="2026-10-06T18:00:00"))
    save(tmp_path / "z", result, data, make_meta(data, created_at="2026-10-06T09:00:00"))
    assert latest(tmp_path) == tmp_path / "a"
    assert latest(tmp_path / "no_existe") is None


def test_save_no_deja_basura_si_falla(tmp_path, calib, monkeypatch):
    result, data = calib

    def boom(*a, **k):
        raise OSError("disco lleno (simulado)")

    monkeypatch.setattr(artifact.np, "savez", boom)  # falla despues de meta, mapper y reporte

    with pytest.raises(OSError, match="disco lleno"):
        save(tmp_path / "cal", result, data, make_meta(data))
    assert list(tmp_path.iterdir()) == []  # ni la carpeta destino ni la temporal


def test_noise_ref_ida_y_vuelta(saved):
    meta = json.loads((saved / "meta.json").read_text(encoding="utf-8"))
    assert meta["noise_ref"] == list(IrisEyeFrameEstimator().noise_ref)
    loaded = cargar(saved)
    assert loaded.meta.noise_ref == IrisEyeFrameEstimator().noise_ref
    assert isinstance(loaded.meta.noise_ref, tuple)


# --------------------------------------------------------------------------
# Calibraciones fallidas y grabacion
# --------------------------------------------------------------------------


@pytest.fixture
def failed(tmp_path, calib):
    result, data = calib
    return artifact.save_failed(
        tmp_path / "fallida",
        data,
        result.report,
        make_meta(data),
        reason="calibracion imprecisa: error estimado mediana 120 px",
    )


def test_fallida_ida_y_vuelta(failed, calib):
    result, data = calib
    stored = artifact.load_data(failed)
    assert stored.failure.startswith("calibracion imprecisa")
    assert stored.meta == make_meta(data)
    assert stored.report == result.report
    assert [len(p.attempts) for p in stored.data.points] == [len(p.attempts) for p in data.points]
    assert not (failed / "mapper.joblib").exists()


def test_fallida_no_se_puede_cargar_para_usar(failed):
    with pytest.raises(CalibrationMismatchError, match="fallida"):
        cargar(failed)


def test_latest_ignora_las_fallidas(tmp_path, calib):
    result, data = calib
    save(tmp_path / "buena", result, data, make_meta(data, created_at="2026-10-06T09:00:00"))
    artifact.save_failed(
        tmp_path / "mala",
        data,
        result.report,
        make_meta(data, created_at="2026-10-06T18:00:00"),
        reason="x",
    )
    assert latest(tmp_path) == tmp_path / "buena"


def test_refit_funciona_sobre_una_fallida(failed, calib):
    result, _ = calib
    again = refit(failed, PolyMapper, outlier_factory=linear)
    X = grid_features()
    np.testing.assert_allclose(again.mapper.predict(X), result.mapper.predict(X), rtol=0, atol=1e-9)


def test_exitosa_no_tiene_failure(saved):
    assert artifact.load_data(saved).failure is None


def test_recording_ida_y_vuelta(tmp_path, calib):
    result, data = calib
    path = save(
        tmp_path / "cal", result, data, make_meta(data, recording="recordings/app/20261006-210000")
    )
    assert cargar(path).meta.recording == "recordings/app/20261006-210000"


def test_recording_es_opcional_en_v2_anteriores(saved):
    edit_meta(saved, recording=None)
    meta = json.loads((saved / "meta.json").read_text(encoding="utf-8"))
    del meta["recording"], meta["status"]  # como un v2 guardado antes de este cambio
    (saved / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    loaded = cargar(saved)
    assert loaded.meta.recording is None


def test_fallida_sin_ninguna_muestra(tmp_path, calib):
    # Todos los frames invalidos (p. ej. la cara fuera de cuadro): no hay ni una muestra.
    from gaze_tracker.calibration.session import Attempt, CalibrationData, PointRecord

    result, data = calib
    vacia = CalibrationData(
        points=[
            PointRecord(
                i,
                p.target,
                [Attempt(t_start=float(i), n_invalid=30, reason="pocas muestras validas")],
            )
            for i, p in enumerate(data.points)
        ],
        config=data.config,
    )
    path = artifact.save_failed(
        tmp_path / "vacia", vacia, result.report, make_meta(data), reason="pocos puntos"
    )
    stored = artifact.load_data(path)
    assert [a.n_invalid for p in stored.data.points for a in p.attempts] == [30] * len(data.points)
    assert all(not a.samples for p in stored.data.points for a in p.attempts)


# --------------------------------------------------------------------------
# Validacion y calibraciones imprecisas
# --------------------------------------------------------------------------


def _validation(calib):
    from gaze_tracker.calibration.layout import validation_points
    from gaze_tracker.eval.validation import validation_report

    result, _ = calib
    vdata = run_session(validation_points(W, H, LAYOUT), SimulatedUser(SimUserConfig(seed=5)))
    return validation_report(vdata, result.mapper), vdata


def test_add_validation_ida_y_vuelta(saved, calib):
    report, vdata = _validation(calib)
    artifact.add_validation(saved, report, vdata)

    got, gdata = artifact.load_validation(saved)
    assert got.errors_px == pytest.approx(report.errors_px)
    assert got.excluded == report.excluded
    assert got.median_px == pytest.approx(report.median_px)
    assert [p.target for p in gdata.points] == [p.target for p in vdata.points]
    assert artifact.load_validation(saved.parent / "no_existe") is None


def test_add_validation_no_sobrescribe(saved, calib):
    report, vdata = _validation(calib)
    artifact.add_validation(saved, report, vdata)
    with pytest.raises(FileExistsError):
        artifact.add_validation(saved, report, vdata)


def test_latest_ignora_imprecisas(tmp_path, calib):
    result, data = calib
    save(tmp_path / "buena", result, data, make_meta(data, created_at="2026-10-06T09:00:00"))
    save(
        tmp_path / "imprecisa",
        result,
        data,
        make_meta(data, created_at="2026-10-06T18:00:00"),
        status="imprecisa",
    )
    assert latest(tmp_path) == tmp_path / "buena"


def test_imprecisa_por_ruta_carga_con_advertencia(tmp_path, calib):
    result, data = calib
    path = save(tmp_path / "imprecisa", result, data, make_meta(data), status="imprecisa")
    with pytest.warns(UserWarning, match="IMPRECISA"):
        assert cargar(path).mapper is not None


def test_status_ausente_se_asume_ok(saved):
    meta = json.loads((saved / "meta.json").read_text(encoding="utf-8"))
    del meta["status"]
    (saved / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert latest(saved.parent) == saved
    assert artifact.load_data(saved).failure is None


def test_quality_failure_ida_y_vuelta(tmp_path, calib):
    from dataclasses import replace as dc_replace

    result, data = calib
    report = dc_replace(result.report, quality_failure="calibracion imprecisa: prueba")
    path = save(
        tmp_path / "cal",
        type(result)(mapper=result.mapper, report=report),
        data,
        make_meta(data),
        status="imprecisa",
    )
    assert artifact.load_data(path).report.quality_failure == "calibracion imprecisa: prueba"


def test_guarda_la_version_del_propio_paquete(saved):
    # Se busca por el nombre de la distribucion: si no coincide, queda None sin avisar.
    versions = json.loads((saved / "meta.json").read_text(encoding="utf-8"))["versions"]
    assert versions["webcam-gaze-tracker"] is not None
