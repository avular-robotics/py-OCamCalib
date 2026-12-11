"""The command-line tool still runs end to end (headless matplotlib, corners from a file)."""

import json
import os
import subprocess
import sys

import pytest
from conftest import ROOT

CHECKPOINT = (ROOT / "src" / "pyocamcalib" / "checkpoints" / "corners_detection"
              / "detections_fisheye_1_09092022_053310.pickle")


@pytest.mark.slow
def test_calibration_script(tmp_path):
    # The script writes relative to its working directory: ../checkpoints and ../../../docs.
    # The checkpoint's image paths are ../../test_images/... from there.
    root = tmp_path / "repo"
    cwd = root / "src" / "script"
    cwd.mkdir(parents=True)
    for sub in ("corners_detection", "calibration"):
        (root / "src" / "checkpoints" / sub).mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (root / "test_images").symlink_to(ROOT / "test_images")

    env = dict(os.environ, MPLBACKEND="Agg")
    subprocess.run(
        [sys.executable, "-m", "pyocamcalib.script.calibration_script", "../../test_images/fish_1",
         "8", "6", "--camera-name", "fisheye_1", "--corners-path", str(CHECKPOINT)],
        cwd=cwd, env=env, check=True, capture_output=True, timeout=600,
    )
    outputs = list((root / "src" / "checkpoints" / "calibration").glob("calibration_fisheye_1_*.json"))
    assert len(outputs) == 1
    result = json.loads(outputs[0].read_text())
    assert result["rms_overall"] < 0.5
    assert sorted(p.name for p in (tmp_path / "docs").iterdir()) == [
        "Mean_reprojection_error_fisheye_1.png", "Model_projection_fisheye_1.png"]
