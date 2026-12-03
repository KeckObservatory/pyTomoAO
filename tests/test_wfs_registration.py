"""Tests for the registration of the LGS WFS lenslet arrays on the pupil.

Pins the conventions documented on :class:`pyTomoAO.lgsWfsParameters`:

- ``wfsLensletsOffset`` is a fraction of ``DSupport`` (the padded lenslet support), so one
  subaperture is ``1 / validLLMapSupport.shape[0]``; the sample points move by
  ``-offset * DSupport``. The property docstring used to say "subapertures" and the user
  guide "a fraction of the pupil"; both CPU and GPU kernels have always used ``DSupport``.
- ``wfsLensletsRotation`` turns the grid counter-clockwise about the pupil centre, before
  the offset is applied.
"""

import numpy as np
import pytest

from pyTomoAO import example_config, tomographicReconstructor
from pyTomoAO import tomographyUtilsCPU as cpu

SAMPLING = 13  # odd, so the pupil centre is a grid point
DSUPPORT = 9.6


class TestOffsetUnitsAndSign:
    @pytest.mark.parametrize("n_subap", [1.0, -2.5, 0.23])
    def test_offset_is_a_fraction_of_DSupport(self, n_subap):
        """An offset of k / support_size moves the points by exactly -k subapertures."""
        support = 24  # nLenslet + 4 for a 20x20 lenslet map
        d = DSUPPORT / support
        x0, y0 = cpu._create_guide_star_grid(SAMPLING, DSUPPORT, 0.0, 0.0, 0.0)
        x1, y1 = cpu._create_guide_star_grid(
            SAMPLING, DSUPPORT, 0.0, n_subap / support, -2 * n_subap / support
        )
        np.testing.assert_allclose(x1 - x0, -n_subap * d, rtol=0, atol=1e-12)
        np.testing.assert_allclose(y1 - y0, 2 * n_subap * d, rtol=0, atol=1e-12)

    def test_keck_config_offsets_are_0p23_subapertures(self):
        """The bundled Keck configuration encodes 0.23 subap as 0.23 / (nLenslet + 4)."""
        rec = tomographicReconstructor(example_config("keck"), force_cpu=True)
        w = rec.lgsWfsParams
        in_subap = np.abs(w.wfsLensletsOffset) * w.validLLMapSupport.shape[0]
        np.testing.assert_allclose(in_subap, 0.23, rtol=1e-12)

    def test_str_reports_the_offset_unit(self):
        rec = tomographicReconstructor(example_config("keck"), force_cpu=True)
        text = str(rec.lgsWfsParams)
        assert "fraction of DSupport" in text
        assert "0.23" in text  # the subaperture equivalent


class TestRotationCentreAndOrder:
    def test_rotation_is_about_the_pupil_centre(self):
        x, y = cpu._create_guide_star_grid(SAMPLING, DSUPPORT, 0.7, 0.0, 0.0)
        c = SAMPLING // 2
        assert abs(x[c, c]) < 1e-15
        assert abs(y[c, c]) < 1e-15

    def test_rotation_is_counter_clockwise(self):
        """The point on +x goes to +y for a +pi/2 rotation."""
        x, y = cpu._create_guide_star_grid(SAMPLING, DSUPPORT, np.pi / 2, 0.0, 0.0)
        c = SAMPLING // 2
        # Nominal (row c, last column) is at (+DSUPPORT/2, 0).
        np.testing.assert_allclose([x[c, -1], y[c, -1]], [0.0, DSUPPORT / 2], atol=1e-12)

    def test_offset_is_applied_after_rotation_in_the_pupil_frame(self):
        """The shift is not rotated: rotating a shifted grid would move the centre."""
        theta, ox, oy = 0.9, 0.05, -0.02
        x, y = cpu._create_guide_star_grid(SAMPLING, DSUPPORT, theta, ox, oy)
        c = SAMPLING // 2
        np.testing.assert_allclose(
            [x[c, c], y[c, c]], [-ox * DSUPPORT, -oy * DSUPPORT], rtol=0, atol=1e-14
        )


class TestGpuModuleParity:
    """The GPU module's grid code, run on NumPy, must match the CPU code."""

    @pytest.mark.parametrize(
        "args",
        [(0.0, 0.0, 0.0), (0.31, 0.02, -0.01), (-1.2, -0.05, 0.03)],
    )
    def test_guide_star_grid_matches_cpu(self, gpu_kernels_on_numpy, args):
        xc, yc = cpu._create_guide_star_grid(SAMPLING, DSUPPORT, *args)
        xg, yg = gpu_kernels_on_numpy._create_guide_star_grid(SAMPLING, DSUPPORT, *args)
        np.testing.assert_allclose(xg, xc, rtol=0, atol=1e-13)
        np.testing.assert_allclose(yg, yc, rtol=0, atol=1e-13)
