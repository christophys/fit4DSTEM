"""Distortion polynomial: inverse."""
import numpy as np

from fit4dstem.calibration import Distortion, undistorted_pixel_grid


def test_distortion_inverse_stays_finite():
    """Regression: the fixed-point inverse diverged (inf / nan pixel grid -> "'x' must be finite" in the test fit)
    for a strong high-order distortion; the damped Newton inverse is finite and exact where the map is 1:1."""
    rng = np.random.default_rng(0)
    D = Distortion(3, (90, 90), 90.0, rng.normal(0, 30, 7), rng.normal(0, 30, 7))
    U = undistorted_pixel_grid((180, 180), D)
    assert np.isfinite(U).all()
    D2 = Distortion(3, (90, 90), 90.0, rng.normal(0, 8, 7), rng.normal(0, 8, 7))
    assert D2.check_invertible((180, 180)) < 1e-4
    q = np.array([[10.0, 170.0], [90.0, 90.0]])
    assert np.allclose(D2.forward(D2.inverse(q)), q, atol=1e-5)
