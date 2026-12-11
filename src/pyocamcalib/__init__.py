"""py-OCamCalib: Scaramuzza's OCamCalib toolbox in Python.

Library API (headless, no windows or files): ``detect_corners`` on one image, ``calibrate`` from
corner detections, ``calibrate_images`` for both. The command-line tool is
``src/pyocamcalib/script/calibration_script.py``.
"""

__version__ = "0.2.0"

from pyocamcalib.api import (  # noqa: E402,F401
    CalibrationError,
    CalibrationResult,
    calibrate,
    calibrate_images,
    fit_inverse_poly,
)
from pyocamcalib.detection import (  # noqa: E402,F401
    Detection,
    ThresholdSetting,
    board_points,
    detect_corners,
    threshold_sweep,
)
from pyocamcalib.modelling.camera import Camera  # noqa: E402,F401
