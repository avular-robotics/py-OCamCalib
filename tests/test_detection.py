"""detect_corners on one in-memory image behaves exactly as the original detection."""

import time

import cv2 as cv
import numpy as np
import pytest
from conftest import FISH_1_BOARD

from pyocamcalib import ThresholdSetting, board_points, detect_corners, threshold_sweep
from pyocamcalib.modelling.utils import generate_checkerboard_points


@pytest.fixture(scope="module")
def detections(fish_1_images):
    return {p.name: detect_corners(cv.imread(str(p)), FISH_1_BOARD) for p in fish_1_images}


def test_same_corners_as_main(detections, fish_1_golden):
    """Same images found, same corners. main's result depended on the calls before it (OpenCV's
    random generator, see detect_corners), which made it pick the other orientation of the
    symmetric board in one image: the same corners in reverse order."""
    found = {name for name, d in detections.items() if d is not None}
    assert found == set(fish_1_golden)
    reversed_order = []
    for name, expected in fish_1_golden.items():
        got = detections[name].image_points
        if not np.array_equal(got, expected):
            assert np.array_equal(got, expected[::-1]), name
            reversed_order.append(name)
    assert reversed_order == ["Fisheye1_14.jpg"]


def test_repeated_calls_give_the_same_result(fish_1_images, detections):
    # Run after the module fixture detected every image: no state carries over between calls.
    for path in fish_1_images[:5]:
        again = detect_corners(cv.imread(str(path)), FISH_1_BOARD)
        before = detections[path.name]
        assert (again is None) == (before is None)
        if again is not None:
            assert np.array_equal(again.corners, before.corners)


def test_first_try_alone_is_one_attempt(fish_1_images, detections):
    """The setting that worked is tried alone: one attempt, and usually the board again.

    The detector is randomised, so a setting alone does not always find the board it found in
    the sweep (the service then runs the full sweep on candidate shots)."""
    found = tried = 0
    for path in fish_1_images:
        previous = detections[path.name]
        if previous is None:
            continue
        tried += 1
        again = detect_corners(cv.imread(str(path)), FISH_1_BOARD, first_try=previous.setting,
                               full_sweep=False)
        if again is None:
            continue
        found += 1
        assert again.attempts == 1
        assert again.setting == previous.setting
        # The same corners; possibly the board's other orientation (see detect_corners).
        assert (np.array_equal(again.corners, previous.corners)
                or np.array_equal(again.corners, previous.corners[::-1]))
    assert found >= 0.75 * tried


def test_first_try_then_sweep_finds_the_board(fish_1_images, detections):
    for path in fish_1_images:
        if detections[path.name] is not None:
            assert detect_corners(cv.imread(str(path)), FISH_1_BOARD,
                                  first_try=ThresholdSetting(21, 0)) is not None


def test_grey_image(fish_1_images, detections):
    path = next(p for p in fish_1_images if detections[p.name] is not None)
    grey = cv.cvtColor(cv.imread(str(path)), cv.COLOR_BGR2GRAY)
    detection = detect_corners(grey, FISH_1_BOARD)
    assert detection is not None
    assert np.abs(detection.corners - detections[path.name].corners).max() < 0.2


def test_adaptive_subpix_window(fish_1_images, detections):
    path = next(p for p in fish_1_images if detections[p.name] is not None)
    detection = detect_corners(cv.imread(str(path)), FISH_1_BOARD, subpix_window="adaptive")
    assert detection is not None
    # A larger window may move single corners a little; most stay where they were.
    assert np.median(np.abs(detection.corners - detections[path.name].corners)) < 0.3


def test_frame_without_board_is_cheap():
    blank = np.full((1300, 1600), 128, np.uint8)
    start = time.monotonic()
    assert detect_corners(blank, FISH_1_BOARD, first_try=ThresholdSetting(25, 5), full_sweep=False) is None
    cheap = time.monotonic() - start
    start = time.monotonic()
    assert detect_corners(blank, FISH_1_BOARD) is None
    full = time.monotonic() - start
    assert cheap < full


def test_sweep_order():
    sweep = threshold_sweep()
    assert len(sweep) == 36
    assert sweep[0] == ThresholdSetting(21, -10)
    assert sweep[-1] == ThresholdSetting(35, 30)
    assert all(s.block % 2 == 1 for s in sweep)


def test_board_points():
    assert np.array_equal(board_points((8, 6), 30.0),
                          generate_checkerboard_points((8, 6), 30.0, z_axis=True))


def test_bad_image_shape():
    with pytest.raises(ValueError):
        detect_corners(np.zeros((2, 2, 2, 2), np.uint8), FISH_1_BOARD)
