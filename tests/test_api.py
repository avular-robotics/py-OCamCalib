"""calibrate(): same algorithm as CalibrationEngine, plus order, fixed centre and per-image rms."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from conftest import DATA, FISH_1, FISH_1_BOARD

from pyocamcalib import Camera, CalibrationError, calibrate, calibrate_images
from pyocamcalib.modelling.calibration import CalibrationEngine

SENSOR = (1032, 778)


@pytest.fixture(scope="module")
def golden_points(fish_1_golden):
    return [fish_1_golden[name] for name in sorted(fish_1_golden)]


@pytest.fixture(scope="module")
def result(golden_points, tmp_path_factory):
    cwd = os.getcwd()
    folder = tmp_path_factory.mktemp("calibrate_writes_nothing")
    os.chdir(folder)
    try:
        return calibrate(golden_points, FISH_1_BOARD, SENSOR, names=sorted(DATA_NAMES()))
    finally:
        os.chdir(cwd)
        assert list(folder.iterdir()) == []


def DATA_NAMES():
    with np.load(DATA / "fish_1_detections_main.npz") as data:
        return list(data.files)


@pytest.mark.slow
def test_same_result_as_the_engine(result, fish_1_golden):
    engine = CalibrationEngine(str(FISH_1), FISH_1_BOARD, "fish_1")
    engine.detections = {
        str(FISH_1 / name): {"image_points": points,
                             "world_points": np.squeeze(engine_world_points())}
        for name, points in fish_1_golden.items()
    }
    engine.estimate_fisheye_parameters()
    assert np.array_equal(result.taylor_coefficient, np.asarray(engine.taylor_coefficient))
    assert result.distortion_center == tuple(engine.distortion_center)
    assert np.array_equal(result.stretch_matrix, engine.stretch_matrix)
    assert result.valid == list(engine.valid_pattern)
    assert result.mean_error == pytest.approx(engine.rms_overall, rel=1e-12)


def engine_world_points():
    from pyocamcalib.modelling.utils import generate_checkerboard_points

    return generate_checkerboard_points(FISH_1_BOARD, 1, z_axis=True)


@pytest.mark.slow
def test_close_to_main_before_the_world2cam_fix(result):
    """main fitted with the world2cam bug; the fix moves the result only slightly."""
    with np.load(DATA / "fish_1_calibration_main.npz") as main:
        assert result.valid == main["valid"].tolist()
        assert np.allclose(result.distortion_center, main["center"], atol=0.5)
        assert result.mean_error == pytest.approx(float(main["rms"]), abs=0.01)
        assert result.taylor_coefficient[0] == pytest.approx(main["taylor"][0], rel=1e-3)


@pytest.mark.slow
def test_per_image_errors(result):
    n = len(result.valid)
    assert len(result.rms_per_image) == len(result.mean_error_per_image) == n
    assert len(result.extrinsics) == n
    for ok, rms, mean, extrinsics in zip(result.valid, result.rms_per_image,
                                         result.mean_error_per_image, result.extrinsics):
        if ok:
            assert 0 < mean <= rms < 1.0
            assert extrinsics.shape == (3, 4)
        else:
            assert rms is None and mean is None and extrinsics is None
    used = [r for r in result.rms_per_image if r is not None]
    assert min(used) <= result.rms <= max(used)
    assert result.rms < 0.5
    assert result.order == 4 and len(result.taylor_coefficient) == 5
    assert result.taylor_coefficient[1] == 0
    assert result.inverse_poly is not None


@pytest.mark.slow
def test_higher_order(golden_points, result):
    order_6 = calibrate(golden_points, FISH_1_BOARD, SENSOR, order=6, inverse_poly=False)
    assert len(order_6.taylor_coefficient) == 7
    assert order_6.taylor_coefficient[1] == 0
    assert order_6.rms <= result.rms * 1.05


@pytest.mark.slow
def test_fixed_center(golden_points, result):
    center = (result.distortion_center[0] + 3.0, result.distortion_center[1] - 2.0)
    fixed = calibrate(golden_points, FISH_1_BOARD, SENSOR, distortion_center=center, inverse_poly=False)
    assert fixed.distortion_center == center
    assert fixed.fixed_center
    assert fixed.rms < 1.0


@pytest.mark.slow
def test_save_writes_one_file(result, tmp_path):
    path = result.save(tmp_path, name="fish_1", camera_name="fisheye_1")
    assert list(tmp_path.iterdir()) == [path]
    data = json.loads(path.read_text())
    camera = Camera.load_parameters_dict(data)
    assert np.allclose(camera.taylor_coefficient, result.taylor_coefficient)
    assert data["rms"] == result.rms
    assert data["camera_name"] == "fisheye_1"
    assert len(data["rms_per_image"]) == len(result.valid)


def test_too_few_images(golden_points):
    with pytest.raises(CalibrationError):
        calibrate(golden_points[:2], FISH_1_BOARD, SENSOR)


def test_wrong_corner_count(golden_points):
    with pytest.raises(ValueError):
        calibrate([p[:10] for p in golden_points], FISH_1_BOARD, SENSOR)


def test_world2cam_inverts_cam2world():
    camera = Camera(taylor_coefficient=np.array([340.0, 0.0, -1.2e-3, 1.4e-6, -3.0e-9]),
                    distortion_center=(520.0, 380.0),
                    stretch_matrix=np.array([[1.02, 0.03], [-0.02, 1.0]]))
    pixels = np.array([[520.0 + dx, 380.0 + dy] for dx in (-300, -40, 0, 70, 250) for dy in (-200, 15, 180)])
    rays = camera.cam2world(pixels.copy())
    assert np.abs(camera.world2cam(rays * 5.0) - pixels).max() < 1e-6


def test_import_is_headless():
    code = ("import sys, pyocamcalib; "
            "print(sorted(m for m in ('matplotlib', 'typer', 'tqdm', 'loguru') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


@pytest.mark.slow
def test_calibrate_images(fish_1_images):
    result, detections = calibrate_images(fish_1_images[:8], FISH_1_BOARD, square_size=32.5,
                                          inverse_poly=False)
    assert len(detections) == 8
    assert len(result.valid) == sum(d is not None for d in detections)
    assert result.rms < 0.5
    assert all(name.endswith(".jpg") for name in result.names)
