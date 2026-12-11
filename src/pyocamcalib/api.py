"""
Headless library API: calibrate from in-memory corner detections or images.

No windows, no prompts, no logging setup, no files written except by ``CalibrationResult.save``
into the folder it is given. Same algorithm as ``CalibrationEngine.estimate_fisheye_parameters``
(linear estimate with a distortion-centre search, then bundle adjustment), with options for the
polynomial order and a fixed distortion centre, and per-image reprojection errors in the result.

    from pyocamcalib import calibrate, detect_corners

    detections = [detect_corners(image, (8, 6)) for image in images]
    result = calibrate([d.image_points for d in detections if d], (8, 6),
                       sensor_size=(1600, 1300), square_size=30.0)
    result.rms, result.rms_per_image, result.taylor_coefficient
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2 as cv
import numpy as np

from pyocamcalib.core.linear_estimation import (
    get_first_linear_estimate,
    get_taylor_linear,
    independente_calibration,
)
from pyocamcalib.core.optim import bundle_adjustement
from pyocamcalib.detection import Detection, board_points, detect_corners
from pyocamcalib.modelling.camera import Camera

MIN_IMAGES = 3


class CalibrationError(Exception):
    """Calibration is not possible with these detections."""


@dataclass
class CalibrationResult:
    """The fitted camera model and how well it fits each image."""

    taylor_coefficient: np.ndarray
    """[a0, a1 = 0, a2, …, aN], lowest power first."""
    distortion_center: Tuple[float, float]
    """(x, y) in pixels."""
    stretch_matrix: np.ndarray
    """[[c, d], [e, 1]]: sensor = stretch_matrix · ideal + distortion_center."""
    valid: List[bool]
    """Per input image: used in the calibration (False: rejected by the linear estimate)."""
    extrinsics: List[Optional[np.ndarray]]
    """Per input image: 3x4 [R | t] of the board in camera coordinates, None when not valid."""
    rms: float
    """Reprojection RMS over every corner of the valid images, in pixels."""
    rms_per_image: List[Optional[float]]
    """Per input image: reprojection RMS in pixels, None when not valid."""
    mean_error_per_image: List[Optional[float]]
    """Per input image: mean reprojection error (py-OCamCalib's ``rms_mean_list``)."""
    std_error_per_image: List[Optional[float]]
    """Per input image: std of the reprojection error (py-OCamCalib's ``rms_std_list``)."""
    sensor_size: Tuple[int, int]
    """(width, height) in pixels."""
    order: int
    fixed_center: bool
    inverse_poly: Optional[np.ndarray] = None
    """Polynomial theta → rho (highest power first, as ``np.polyval``), for world2cam_fast."""
    names: List[str] = field(default_factory=list)

    @property
    def mean_error(self) -> float:
        """py-OCamCalib's ``rms_overall``: the mean of the per-image mean errors."""
        values = [v for v in self.mean_error_per_image if v is not None]
        return float(np.mean(values))

    def camera(self) -> Camera:
        return Camera(taylor_coefficient=self.taylor_coefficient,
                      distortion_center=self.distortion_center,
                      stretch_matrix=self.stretch_matrix,
                      inverse_poly=self.inverse_poly)

    def to_dict(self, camera_name: str = "camera") -> Dict:
        """JSON-ready, with the keys of ``CalibrationEngine.save_calibration`` plus the new ones."""
        valid_means = [v for v in self.mean_error_per_image if v is not None]
        valid_stds = [v for v in self.std_error_per_image if v is not None]
        return {
            "date": datetime.now(timezone.utc).strftime("%d%m%Y_%H%M%S"),
            "camera_name": camera_name,
            "valid": list(self.valid),
            "taylor_coefficient": np.asarray(self.taylor_coefficient, dtype=float).tolist(),
            "distortion_center": [float(v) for v in self.distortion_center],
            "stretch_matrix": np.asarray(self.stretch_matrix, dtype=float).tolist(),
            "inverse_poly": None if self.inverse_poly is None else np.asarray(self.inverse_poly).tolist(),
            "extrinsics_t": [e.tolist() for e in self.extrinsics if e is not None],
            "img_path": list(self.names),
            "rms_overall": self.mean_error,
            "rms_mean_list": valid_means,
            "rms_std_list": valid_stds,
            "rms": self.rms,
            "rms_per_image": list(self.rms_per_image),
            "sensor_size": list(self.sensor_size),
            "order": self.order,
            "fixed_center": self.fixed_center,
        }

    def save(self, folder: Union[str, Path], name: str = "calibration", camera_name: str = "camera") -> Path:
        """Write ``<folder>/<name>.json`` (the folder must exist) and nothing else."""
        path = Path(folder) / f"{name}.json"
        path.write_text(json.dumps(self.to_dict(camera_name), indent=4))
        return path


def fit_inverse_poly(taylor_coefficient: Sequence[float],
                     nb_sample: int = 100,
                     sample_ratio: float = 0.9,
                     max_degree_inverse_poly: int = 25) -> np.ndarray:
    """
    Polynomial approximation theta → rho of the inverse projection (as
    ``CalibrationEngine.find_poly_inv``): the lowest degree whose error is below 0.01 px.
    """
    if sample_ratio < 0 or sample_ratio > 1:
        raise ValueError(f"sample_ratio have to be between 0 and 1. sample_ratio={sample_ratio} is not allow.")
    taylor_coefficient = np.asarray(taylor_coefficient, dtype=float)
    theta = np.linspace(0, np.pi * sample_ratio, nb_sample)
    rho = []
    for i in range(nb_sample):
        taylor_tmp = taylor_coefficient[::-1].copy()
        taylor_tmp[-2] -= np.tan(np.pi / 2 - theta[i])
        roots = np.roots(taylor_tmp)
        roots = roots[(roots > 0) & (np.imag(roots) == 0)]
        roots = np.array([float(np.real(e)) for e in roots])
        rho.append(np.nan if roots.shape[0] == 0 else np.min(roots))
    rho = np.array(rho)
    max_error = float("inf")
    deg = 1
    inv_coefficient = None
    while (max_error > 0.01) & (deg < max_degree_inverse_poly):
        inv_coefficient = np.polyfit(theta, rho, deg)
        rho_inv = np.polyval(inv_coefficient, theta)
        max_error = np.max(np.abs(rho - rho_inv))
        deg += 1
    return inv_coefficient


def reprojection_errors(camera: Camera, image_points: np.ndarray, world_points: np.ndarray,
                        extrinsics: np.ndarray) -> np.ndarray:
    """Distance in pixels between each detected corner and its reprojection."""
    reprojected = camera.world2cam(np.array(world_points, dtype=float), extrinsics)
    return np.linalg.norm(reprojected - image_points, axis=-1)


def calibrate(image_points: Sequence[np.ndarray],
              chessboard_size: Tuple[int, int],
              sensor_size: Tuple[int, int],
              square_size: float = 1.0,
              *,
              order: int = 4,
              distortion_center: Optional[Tuple[float, float]] = None,
              grid_size: int = 5,
              inverse_poly: bool = True,
              names: Optional[Sequence[str]] = None) -> CalibrationResult:
    """
    Calibrate from corner detections.

    :param image_points: per image, the Nx2 corners in the order of ``board_points`` (as
        ``Detection.image_points`` gives them).
    :param chessboard_size: inner corners (per row, per column), as given to ``detect_corners``.
    :param sensor_size: (width, height) of the images in pixels.
    :param square_size: side of a square; the extrinsics come out in this unit.
    :param order: polynomial order N of the Taylor model [a0, 0, a2, …, aN] (default 4).
    :param distortion_center: when given, (x, y) stays fixed instead of being estimated.
    :param grid_size: grid of the distortion-centre search of the linear estimate.
    :param inverse_poly: also fit the inverse polynomial (for ``world2cam_fast``).
    :param names: optional per-image names, kept in the result.
    """
    if order < 2:
        raise ValueError("order must be at least 2")
    if len(image_points) < MIN_IMAGES:
        raise CalibrationError(f"{len(image_points)} images with corners; at least {MIN_IMAGES} are needed")
    world_points = board_points(chessboard_size, square_size)
    # The core sorts the detections by key, so zero-padded indices keep the input order.
    keys = [f"{i:06d}" for i in range(len(image_points))]
    data = {}
    for key, points in zip(keys, image_points):
        points = np.asarray(points)
        if points.shape != (len(world_points), 2):
            raise ValueError(f"image {key}: expected {len(world_points)}x2 corners, got {points.shape}")
        data[key] = {"image_points": points, "world_points": world_points}

    fixed = distortion_center is not None
    if fixed:
        d_center = (float(distortion_center[0]), float(distortion_center[1]))
        valid, extrinsics_t, _, _ = independente_calibration(data, distortion_center=d_center)
    else:
        valid, d_center, _, extrinsics_t, _ = get_first_linear_estimate(data, sensor_size, grid_size)
    if valid is None or not any(valid):
        raise CalibrationError("the linear estimate found no usable image: check the corner detections")
    if sum(valid) < MIN_IMAGES:
        raise CalibrationError(f"only {sum(valid)} usable images; at least {MIN_IMAGES} are needed")

    taylor_linear, extrinsics_t = get_taylor_linear(data, valid, extrinsics_t, d_center, taylor_order=order)
    extrinsics_opt, stretch_matrix, center_opt, taylor = bundle_adjustement(
        data, valid, extrinsics_t, d_center, taylor_linear, fix_center=fixed)

    camera = Camera(taylor, center_opt, stretch_matrix)
    extrinsics: List[Optional[np.ndarray]] = []
    rms_list, mean_list, std_list = [], [], []
    squares, count, used = 0.0, 0, 0
    for key, ok in zip(keys, valid):
        if not ok:
            extrinsics.append(None)
            rms_list.append(None)
            mean_list.append(None)
            std_list.append(None)
            continue
        e = np.asarray(extrinsics_opt[used])
        used += 1
        errors = reprojection_errors(camera, data[key]["image_points"], world_points, e)
        extrinsics.append(e)
        rms_list.append(float(np.sqrt(np.mean(errors ** 2))))
        mean_list.append(float(errors.mean()))
        std_list.append(float(errors.std()))
        squares += float((errors ** 2).sum())
        count += errors.size

    return CalibrationResult(
        taylor_coefficient=np.asarray(taylor, dtype=float),
        distortion_center=(float(center_opt[0]), float(center_opt[1])),
        stretch_matrix=np.asarray(stretch_matrix, dtype=float),
        valid=[bool(v) for v in valid],
        extrinsics=extrinsics,
        rms=float(np.sqrt(squares / count)),
        rms_per_image=rms_list,
        mean_error_per_image=mean_list,
        std_error_per_image=std_list,
        sensor_size=(int(sensor_size[0]), int(sensor_size[1])),
        order=order,
        fixed_center=fixed,
        inverse_poly=fit_inverse_poly(taylor) if inverse_poly else None,
        names=list(names) if names is not None else list(keys),
    )


def calibrate_images(images: Sequence[Union[str, Path, np.ndarray]],
                     chessboard_size: Tuple[int, int],
                     square_size: float = 1.0,
                     *,
                     subpix_window: Union[int, str] = 5,
                     **calibrate_options) -> Tuple[CalibrationResult, List[Optional[Detection]]]:
    """
    Detect corners on every image (file paths or arrays) and calibrate on those with a board.

    Returns the result and the per-image detections (None where no board was found). The
    result's ``valid``/``rms_per_image`` refer to the images with a detection, in input order.
    """
    detections: List[Optional[Detection]] = []
    sensor_size = None
    names = []
    for index, image in enumerate(images):
        if isinstance(image, (str, Path)):
            name = str(image)
            image = cv.imread(name)
            if image is None:
                raise ValueError(f"cannot read image {name}")
        else:
            name = f"{index:06d}"
        size = (image.shape[1], image.shape[0])
        if sensor_size is None:
            sensor_size = size
        elif size != sensor_size:
            raise ValueError(f"image {name} is {size}, the first image is {sensor_size}")
        detection = detect_corners(image, chessboard_size, subpix_window=subpix_window)
        detections.append(detection)
        if detection is not None:
            names.append(name)
    found = [d.image_points for d in detections if d is not None]
    result = calibrate(found, chessboard_size, sensor_size, square_size, names=names, **calibrate_options)
    return result, detections
