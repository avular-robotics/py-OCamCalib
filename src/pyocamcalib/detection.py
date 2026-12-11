"""
Checkerboard corner detection on one in-memory image, without windows or files.

This is the detection of ``CalibrationEngine.detect_corners`` (which now calls it): the image is
shrunk to ``max_height`` (520 px) high, binarised with an adaptive threshold over a sweep of
block sizes and offsets, searched with ``findChessboardCornersSB`` (exhaustive, then default
flags), and the corners are refined with ``cornerSubPix`` on the full-resolution image.

For live use, pass the setting that worked last as ``first_try`` (it is tried before the sweep)
and ``full_sweep=False`` on frames that only need a cheap look.
"""

from dataclasses import dataclass
from itertools import product
from typing import List, Optional, Tuple, Union

import cv2 as cv
import numpy as np

from pyocamcalib.modelling.utils import generate_checkerboard_points

MAX_HEIGHT = 520


@dataclass(frozen=True)
class ThresholdSetting:
    """One adaptive-threshold setting of the sweep."""

    block: int
    """Block size of ``cv.adaptiveThreshold`` (odd)."""
    bias: int
    """The constant ``C`` subtracted from the mean."""


@dataclass
class Detection:
    """Corners found on one image."""

    corners: np.ndarray
    """Nx2 float32, sub-pixel corners in full-resolution pixels, in OpenCV's order."""
    setting: ThresholdSetting
    """The threshold setting that found the board: pass it as ``first_try`` next time."""
    exhaustive: bool
    """Found with ``CALIB_CB_EXHAUSTIVE`` (else with default flags)."""
    attempts: int
    """Thresholds tried (each with up to two ``findChessboardCornersSB`` calls)."""

    @property
    def image_points(self) -> np.ndarray:
        """The corners in the order the calibration uses (that of ``board_points``)."""
        return self.corners[::-1]


def threshold_sweep() -> List[ThresholdSetting]:
    """The settings ``detect_corners`` tries, in order (as in py-OCamCalib's original sweep)."""
    return [
        ThresholdSetting((block // 2) * 2 + 1, bias)
        for block, bias in product(range(20, 40, 5), range(-10, 31, 5))
    ]


def board_points(chessboard_size: Tuple[int, int], square_size: float = 1.0) -> np.ndarray:
    """Nx3 board coordinates (z = 0) matching ``Detection.image_points``."""
    return generate_checkerboard_points(chessboard_size, square_size, z_axis=True)


def _subpix_window(corners: np.ndarray, subpix_window: Union[int, str]) -> int:
    if subpix_window == "adaptive":
        # Half the smallest distance between two corners, at least 5 (from added-fov-filter).
        diff = corners[:, None, :] - corners[None, :, :]
        distances = np.sqrt((diff ** 2).sum(-1))
        distances = distances[np.triu_indices(len(corners), k=1)]
        return max(int(distances.min() / 2), 5)
    return int(subpix_window)


def detect_corners(image: np.ndarray,
                   chessboard_size: Tuple[int, int],
                   *,
                   max_height: int = MAX_HEIGHT,
                   first_try: Optional[ThresholdSetting] = None,
                   full_sweep: bool = True,
                   subpix_window: Union[int, str] = 5) -> Optional[Detection]:
    """
    Find the checkerboard's inner corners in one image.

    :param image: BGR (as ``cv.imread`` gives it) or single-channel grey image.
    :param chessboard_size: inner corners (per row, per column), OpenCV's ``patternSize``.
    :param max_height: height the image is shrunk to for the search.
    :param first_try: a threshold setting to try before the sweep.
    :param full_sweep: when False, only ``first_try`` is tried (or the first setting of the sweep).
    :param subpix_window: half window of ``cornerSubPix`` in px (5 as before), or ``"adaptive"``.
    :return: the detection, or None when the whole board is not found.
    """
    if image.ndim == 3:
        height, width = image.shape[:2]
        ratio = width / height
        # Resize the colour image, then convert: the same order as CalibrationEngine always used.
        image_resize = cv.resize(image, (round(ratio * max_height), max_height))
        gray_resize = cv.cvtColor(image_resize, cv.COLOR_BGR2GRAY)
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        height, width = image.shape
        ratio = width / height
        gray = image
        gray_resize = cv.resize(gray, (round(ratio * max_height), max_height))
    else:
        raise ValueError(f"expected a BGR or grey image, got shape {image.shape}")
    r_h = height / max_height
    r_w = width / (ratio * max_height)

    # findChessboardCornersSB draws from OpenCV's global random generator, so without a reset its
    # result depends on every call made before in the process (CalibrationEngine's results
    # depended on the order of the images). Seed 0 is the generator's state at process start, so
    # a call now gives the same result every time, and what it gave as the first call of a fresh
    # process. With first_try the sequence of attempts differs, so the board can be found in the
    # other orientation (the same corners in reverse order) than by the full sweep.
    cv.setRNGSeed(0)

    sweep = threshold_sweep()
    if first_try is not None:
        settings = [first_try] + ([s for s in sweep if s != first_try] if full_sweep else [])
    else:
        settings = sweep if full_sweep else sweep[:1]

    for attempt, setting in enumerate(settings, start=1):
        img_bw = cv.adaptiveThreshold(gray_resize, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY,
                                      setting.block, setting.bias)
        exhaustive = True
        ret, corners = cv.findChessboardCornersSB(img_bw, chessboard_size, flags=cv.CALIB_CB_EXHAUSTIVE)
        if not ret:
            exhaustive = False
            ret, corners = cv.findChessboardCornersSB(img_bw, chessboard_size, flags=0)
        if not ret:
            continue

        corners = np.squeeze(corners)
        corners[:, 0] *= r_w
        corners[:, 1] *= r_h
        window = _subpix_window(corners, subpix_window)
        criteria = (cv.TERM_CRITERIA_EPS + cv.TermCriteria_COUNT, 40, 0.001)
        corners = np.expand_dims(corners, axis=0)
        cv.cornerSubPix(gray, corners, (window, window), (-1, -1), criteria)
        return Detection(corners=np.squeeze(corners, axis=0), setting=setting, exhaustive=exhaustive,
                         attempts=attempt)
    return None
