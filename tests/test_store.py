"""Tests del store de calibraciones sobre disco (ArtifactStore)."""

import json
from datetime import datetime

import pytest

from gaze_tracker.app.config import AppConfig, parse_args
from gaze_tracker.app.modes import CalibrationLoadError
from gaze_tracker.app.store import ArtifactStore
from gaze_tracker.calibration.fit import CalibrationFitError, fit_calibration
from gaze_tracker.calibration.layout import LayoutConfig, calibration_points
from gaze_tracker.estimation.iris_eye_frame import IrisEyeFrameEstimator
from gaze_tracker.mapping.poly import PolyMapper, PolyMapperConfig
from gaze_tracker.sim.flow import run_session
from gaze_tracker.sim.user import SimulatedUser

W, H = 1920, 1080
EST = IrisEyeFrameEstimator()
CAMERA = {"width": 1280, "height": 720}


def linear():
    return PolyMapper(PolyMapperConfig(degree=1))


@pytest.fixture(scope="module")
def calib():
    data = run_session(
        calibration_points(W, H, LayoutConfig(seed=0)), SimulatedUser(), estimator=EST
    )
    return fit_calibration(data, PolyMapper, outlier_factory=linear), data


def make_store(tmp_path, recording=None):
    cfg = AppConfig(profile="casa", calibrations_root=tmp_path)
    return ArtifactStore(
        cfg,
        estimator_id=EST.estimator_id,
        noise_ref=EST.noise_ref,
        camera_actual=CAMERA,
        recording=recording,
    )


def test_fallida_va_a_la_carpeta_failed(tmp_path, calib):
    result, data = calib
    store = make_store(tmp_path)
    error = CalibrationFitError(
        "calibracion imprecisa: error estimado mediana 120 px", result.report
    )

    name = store.save_failed(
        data, error, screen_size=(W, H), created_at=datetime(2026, 10, 6, 21, 0, 0), layout_seed=3
    )

    assert name == "casa/failed/20261006-210000"
    meta = json.loads(
        (tmp_path / "casa" / "failed" / "20261006-210000" / "meta.json").read_text(encoding="utf-8")
    )
    assert meta["status"] == "failed"
    assert meta["failure"].startswith("calibracion imprecisa")
    assert meta["layout_config"]["seed"] == 3


def test_latest_no_carga_una_fallida(tmp_path, calib):
    result, data = calib
    store = make_store(tmp_path)
    store.save_failed(
        data,
        CalibrationFitError("x", result.report),
        screen_size=(W, H),
        created_at=datetime(2026, 10, 6, 21, 0, 0),
        layout_seed=1,
    )
    with pytest.raises(CalibrationLoadError, match="no hay calibraciones"):
        store.load("latest", screen_size=(W, H))

    store.save(
        result, data, screen_size=(W, H), created_at=datetime(2026, 10, 6, 20, 0, 0), layout_seed=1
    )
    _, name = store.load("latest", screen_size=(W, H))
    assert name == "20261006-200000"


def test_la_grabacion_queda_anotada(tmp_path, calib):
    result, data = calib
    store = make_store(tmp_path, recording=tmp_path / "rec" / "20261006-205959")
    store.save(
        result, data, screen_size=(W, H), created_at=datetime(2026, 10, 6, 21, 0, 0), layout_seed=1
    )
    meta = json.loads(
        (tmp_path / "casa" / "20261006-210000" / "meta.json").read_text(encoding="utf-8")
    )
    assert meta["recording"] == str(tmp_path / "rec" / "20261006-205959")


def test_flag_record():
    assert parse_args([]).record is False
    assert parse_args(["--record"]).record is True


def test_flag_grid():
    assert (parse_args([]).layout.rows, parse_args([]).layout.cols) == (4, 4)
    cfg = parse_args(["--grid", "3x3"])
    assert (cfg.layout.rows, cfg.layout.cols) == (3, 3)
    for bad in ("4", "4x", "1x4", "axb"):
        with pytest.raises(SystemExit):
            parse_args(["--grid", bad])


def test_flag_resolution():
    assert (parse_args([]).camera.width, parse_args([]).camera.height) == (1280, 720)
    cfg = parse_args(["--resolution", "1920x1080"])
    assert (cfg.camera.width, cfg.camera.height) == (1920, 1080)
    with pytest.raises(SystemExit):
        parse_args(["--resolution", "full-hd"])


def test_imprecisa_y_validacion_por_el_store(tmp_path, calib):
    from gaze_tracker.calibration import artifact
    from gaze_tracker.eval.validation import validation_report

    result, data = calib
    store = make_store(tmp_path)
    ref = store.save(
        result,
        data,
        screen_size=(W, H),
        created_at=datetime(2026, 10, 7, 1, 0, 0),
        layout_seed=1,
        status="imprecisa",
    )
    assert ref == "casa/20261007-010000"
    store.add_validation(ref, validation_report(data, result.mapper), data)

    path = tmp_path / "casa" / "20261007-010000"
    assert json.loads((path / "meta.json").read_text(encoding="utf-8"))["status"] == "imprecisa"
    assert artifact.load_validation(path) is not None
    with pytest.raises(CalibrationLoadError, match="no hay calibraciones"):  # latest la ignora
        store.load("latest", screen_size=(W, H))


def test_flags_validacion_y_diagnostico():
    cfg = parse_args([])
    assert (cfg.validate, cfg.diagnostic) == (True, False)
    cfg = parse_args(["--no-validation", "--diagnostic"])
    assert (cfg.validate, cfg.diagnostic) == (False, True)


def test_flags_del_filtro():
    from gaze_tracker.filtering.one_euro import FilterConfig

    cfg = parse_args([])
    assert cfg.use_filter is True and cfg.filter == FilterConfig()
    assert parse_args(["--no-filter"]).use_filter is False
    cfg = parse_args(["--filter-min-cutoff", "1.5", "--filter-beta", "0"])
    assert (cfg.filter.min_cutoff_hz, cfg.filter.beta) == (1.5, 0.0)
    assert cfg.filter.reset_after_s == FilterConfig().reset_after_s  # lo demas queda igual
    for bad in (["--filter-min-cutoff", "0"], ["--filter-beta", "-1"], ["--filter-beta", "mucho"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


# --------------------------------------------------------------------------
# Registros del uso: correcciones y revalidaciones
# --------------------------------------------------------------------------


def test_correccion_y_revalidacion_se_guardan_en_uso(tmp_path, calib):
    import numpy as np

    from gaze_tracker.eval.validation import validation_report

    result, data = calib
    store = make_store(tmp_path)
    ref = store.save(
        result, data, screen_size=(W, H), created_at=datetime(2026, 10, 6, 20, 0, 0), layout_seed=1
    )

    store.add_correction(
        ref,
        created_at=datetime(2026, 10, 6, 20, 10, 0),
        target=(960.0, 540.0),
        offset=(-30.0, 45.0),
        previous_offset=(0.0, 0.0),
        data=data,
    )
    report = validation_report(data, result.mapper)
    store.add_revalidation(
        ref, report, data, created_at=datetime(2026, 10, 6, 20, 11, 0), offset=(-30.0, 45.0)
    )

    uso = tmp_path / "casa" / "20261006-200000" / "uso"
    corr = json.loads((uso / "20261006-201000-correccion.json").read_text(encoding="utf-8"))
    assert corr["kind"] == "correction" and corr["offset_px"] == [-30.0, 45.0]
    reval = json.loads((uso / "20261006-201100-revalidacion.json").read_text(encoding="utf-8"))
    assert reval["kind"] == "revalidation" and reval["median_px"] == pytest.approx(report.median_px)
    assert (uso / "20261006-201000-correccion.npz").is_file()
    assert not (tmp_path / "casa" / "20261006-200000" / "validation.json").exists()
    assert np.load(uso / "20261006-201100-revalidacion.npz").files  # muestras crudas


def test_los_registros_van_a_la_calibracion_cargada(tmp_path, calib):
    result, data = calib
    store = make_store(tmp_path)
    store.save(
        result, data, screen_size=(W, H), created_at=datetime(2026, 10, 6, 20, 0, 0), layout_seed=1
    )
    _, name = store.load("latest", screen_size=(W, H))

    store.add_correction(
        name,
        created_at=datetime(2026, 10, 6, 20, 10, 0),
        target=(960.0, 540.0),
        offset=(1.0, 2.0),
        previous_offset=(0.0, 0.0),
        data=data,
    )
    assert (tmp_path / "casa" / name / "uso" / "20261006-201000-correccion.json").is_file()


def test_un_registro_de_uso_nunca_se_sobrescribe(tmp_path, calib):
    result, data = calib
    store = make_store(tmp_path)
    ref = store.save(
        result, data, screen_size=(W, H), created_at=datetime(2026, 10, 6, 20, 0, 0), layout_seed=1
    )
    kw = dict(
        created_at=datetime(2026, 10, 6, 20, 10, 0),
        target=(960.0, 540.0),
        offset=(1.0, 2.0),
        previous_offset=(0.0, 0.0),
        data=data,
    )
    store.add_correction(ref, **kw)
    with pytest.raises(FileExistsError):
        store.add_correction(ref, **kw)
