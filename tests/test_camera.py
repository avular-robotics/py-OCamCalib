import numpy as np
import pytest

from pyocamcalib.modelling.camera import smallest_positive_roots


def _one_by_one(taylor, z_scaled):
    """world2cam's original loop."""
    rho = []
    for z in z_scaled:
        taylor_tmp = np.asarray(taylor, dtype=float)[::-1].copy()
        taylor_tmp[-2] -= z
        roots = np.roots(taylor_tmp)
        roots = roots[(roots > 0) & (np.imag(roots) == 0)]
        roots = np.array([float(np.real(e)) for e in roots])
        rho.append(np.nan if roots.shape[0] == 0 else np.min(roots))
    return np.array(rho)


@pytest.mark.parametrize("taylor", [
    [-442.27, 0, 1.1e-3, -1.5e-6, 2.3e-9],
    [-300.0, 0, 1e-3],
    [-350.0, 0, 8e-4, 1e-7, -2e-9, 1e-12, -1e-15],
    [0.0, 0, 1e-3, 1e-6],  # a0 = 0: falls back to np.roots point by point
])
def test_batched_roots_equal_np_roots(taylor):
    z = np.random.default_rng(0).uniform(-5, 5, 2000)
    np.testing.assert_array_equal(smallest_positive_roots(np.array(taylor), z), _one_by_one(taylor, z))
