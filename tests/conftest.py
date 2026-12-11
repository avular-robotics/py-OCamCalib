from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FISH_1 = ROOT / "test_images" / "fish_1"
DATA = Path(__file__).parent / "data"
FISH_1_BOARD = (8, 6)  # inner corners per row, per column (README: "fish_1 8 6")


@pytest.fixture(scope="session")
def fish_1_golden():
    """Corners found by the unchanged main-branch detect_corners, per image name."""
    with np.load(DATA / "fish_1_detections_main.npz") as data:
        return {name: data[name] for name in data.files}


@pytest.fixture(scope="session")
def fish_1_images():
    return sorted(p for p in FISH_1.iterdir() if p.suffix.lower() == ".jpg")
