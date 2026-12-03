"""Tests for the registration of the LGS WFS lenslet arrays on the pupil.

Pins the conventions documented on :class:`pyTomoAO.lgsWfsParameters`:

- ``wfsLensletsOffset`` is a fraction of ``DSupport`` (the padded lenslet support), so one
  subaperture is ``1 / validLLMapSupport.shape[0]``; the sample points move by
  ``-offset * DSupport``. The property docstring used to say "subapertures" and the user
  guide "a fraction of the pupil"; both CPU and GPU kernels have always used ``DSupport``.
- ``wfsLensletsRotation`` turns the grid counter-clockwise about the pupil centre, before
  the offset is applied.
- ``wfsLensletsMagnification`` scales the grid (positions and subaperture size) about the
  pupil centre in the lenslet frame, before the rotation; 1 leaves results bit-identical.
"""

import numpy as np
import pytest

from pyTomoAO import example_config, tomographicReconstructor
from pyTomoAO import tomographyUtilsCPU as cpu
from pyTomoAO.lgsWfsParametersClass import lgsWfsParameters
from tests.conftest import annular_map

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


# ---------------------------------------------------------------------------------------
# wfsLensletsMagnification
# ---------------------------------------------------------------------------------------


class _Asterism:
    def __init__(self, nLGS):
        self.nLGS = nLGS


def _wfs_config(**extra):
    config = {
        "D": 8.0,
        "nLenslet": 3,
        "nPx": 8,
        "fieldStopSize": 4.0,
        "validLLMap": [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
    }
    config.update(extra)
    return {"lgs_wfs_parameters": config}


class TestMagnificationParameter:
    def test_defaults_to_ones(self):
        params = lgsWfsParameters(_wfs_config(), _Asterism(3))
        np.testing.assert_array_equal(params.wfsLensletsMagnification, np.ones((2, 3)))

    def test_per_wfs_values_are_isotropic(self):
        params = lgsWfsParameters(
            _wfs_config(wfsLensletsMagnification=[1.0, 1.02, 0.99]), _Asterism(3)
        )
        np.testing.assert_array_equal(
            params.wfsLensletsMagnification, [[1.0, 1.02, 0.99], [1.0, 1.02, 0.99]]
        )

    def test_anamorphic_values(self):
        value = [[1.0, 1.01, 1.02], [0.98, 1.0, 1.03]]
        params = lgsWfsParameters(_wfs_config(wfsLensletsMagnification=value), _Asterism(3))
        np.testing.assert_array_equal(params.wfsLensletsMagnification, value)

    @pytest.mark.parametrize(
        ("value", "match"),
        [
            ([1.0, 1.0], "length"),
            ([[1.0, 1.0, 1.0]], "shape"),
            ([[[1.0]]], "1D"),
            ([1.0, 0.0, 1.0], "positive"),
            ([1.0, -1.0, 1.0], "positive"),
            ([1.0, np.nan, 1.0], "finite"),
            (["a", "b", "c"], "numeric"),
        ],
    )
    def test_rejects_invalid_values(self, value, match):
        with pytest.raises(ValueError, match=match):
            lgsWfsParameters(_wfs_config(wfsLensletsMagnification=value), _Asterism(3))

    def test_nLGS_resize_pads_with_ones(self):
        params = lgsWfsParameters(
            _wfs_config(wfsLensletsMagnification=[1.1, 1.2, 1.3]), _Asterism(3)
        )
        params.nLGS = 5
        np.testing.assert_array_equal(
            params.wfsLensletsMagnification, [[1.1, 1.2, 1.3, 1.0, 1.0]] * 2
        )
        params.nLGS = 2
        np.testing.assert_array_equal(params.wfsLensletsMagnification, [[1.1, 1.2]] * 2)

    def test_str_shows_magnification(self):
        params = lgsWfsParameters(
            _wfs_config(wfsLensletsMagnification=[1.0, 1.25, 1.0]), _Asterism(3)
        )
        assert "Magnification" in str(params)
        assert "1.25" in str(params)

    def test_read_from_yaml(self, make_small_config, write_config):
        config = make_small_config(nLGS=2, wfs={"wfsLensletsMagnification": [1.01, 0.97]})
        rec = tomographicReconstructor(write_config(config), force_cpu=True)
        np.testing.assert_array_equal(
            rec.lgsWfsParams.wfsLensletsMagnification, [[1.01, 0.97], [1.01, 0.97]]
        )


def _legacy_create_guide_star_grid(sampling, D, rotation_angle, offset_x, offset_y, **_):
    """Verbatim copy of the grid function before magnification existed (pyTomoAO 2.1.0)."""
    x, y = np.meshgrid(np.linspace(-1, 1, sampling) * D / 2, np.linspace(-1, 1, sampling) * D / 2)
    x, y = cpu._rotateWFS(x.flatten(), y.flatten(), rotation_angle)
    x = x - offset_x * D
    y = y - offset_y * D
    return x.reshape(sampling, sampling), y.reshape(sampling, sampling)


class TestMagnificationDefaultIsBitIdentical:
    """Magnification 1 must reproduce the pre-magnification results exactly."""

    def test_reconstructor_unchanged(self, make_small_config, write_config, monkeypatch):
        # Non-zero rotation and offset, so the comparison is not between trivial grids.
        config = make_small_config(
            wfs={
                "wfsLensletsRotation": [0.01, -0.02, 0.03, 0.0],
                "wfsLensletsOffset": [[0.004, -0.01, 0.0, 0.002], [0.0, 0.003, -0.006, 0.01]],
            }
        )
        path = write_config(config)

        rec = tomographicReconstructor(path, force_cpu=True)
        new = rec.build_reconstructor()

        monkeypatch.setattr(cpu, "_create_guide_star_grid", _legacy_create_guide_star_grid)
        legacy_rec = tomographicReconstructor(path, force_cpu=True)
        legacy = legacy_rec.build_reconstructor()

        assert np.array_equal(rec.Cxx, legacy_rec.Cxx)
        assert np.array_equal(rec.Cox, legacy_rec.Cox)
        assert np.array_equal(new, legacy)


class TestMagnificationGeometry:
    @pytest.mark.parametrize(
        ("theta", "mx", "my"), [(0.0, 1.05, 1.05), (0.0, 1.07, 0.96), (0.4, 1.03, 0.98)]
    )
    def test_slopes_of_a_tilt(self, theta, mx, my):
        """Scale, then rotate: a tilt g gives slopes d * M R^T g on the magnified lenslets."""
        valid = annular_map(8, 0.5, 0.12)
        support = np.pad(valid, 2)
        Gamma, grid_mask = cpu._sparseGradientMatrixAmplitudeWeighted(support, None, 2)
        d = DSUPPORT / support.shape[0]

        x, y = cpu._create_guide_star_grid(
            grid_mask.shape[0], DSUPPORT, theta, 0.01, -0.02, magnification_x=mx, magnification_y=my
        )
        g = np.array([0.37, -0.81])  # phase gradient in the pupil frame [rad/m]
        phase = g[0] * x[grid_mask] + g[1] * y[grid_mask]
        slopes = Gamma @ phase
        n = slopes.size // 2

        c, s = np.cos(theta), np.sin(theta)
        expected_x = d * mx * (c * g[0] + s * g[1])
        expected_y = d * my * (-s * g[0] + c * g[1])
        np.testing.assert_allclose(slopes[:n], expected_x, rtol=1e-12)
        np.testing.assert_allclose(slopes[n:], expected_y, rtol=1e-12)

    @pytest.mark.parametrize("m", [0.9, 1.25])
    def test_covariance_scales_with_r0_and_L0(self, m, make_small_config, write_config):
        """For on-axis guide stars every distance scales by m, so the von Karman covariance
        with magnification m equals the unmagnified one with r0/m and L0/m."""
        config = make_small_config(nLGS=2, radiusAst=0.0, nLayer=2)
        rec = tomographicReconstructor(write_config(config), force_cpu=True)
        _, grid_mask = cpu._sparseGradientMatrixAmplitudeWeighted(
            rec.lgsWfsParams.validLLMapSupport, None, 2
        )
        args = (rec.tomoParams, rec.lgsWfsParams, rec.atmParams, rec.lgsAsterismParams)

        rec.lgsWfsParams.wfsLensletsMagnification = [m, m]
        magnified = cpu._auto_correlation(*args, grid_mask)

        rec.lgsWfsParams.wfsLensletsMagnification = None
        rec.atmParams.r0_zenith = rec.atmParams.r0_zenith / m
        rec.atmParams.L0 = rec.atmParams.L0 / m
        rescaled = cpu._auto_correlation(*args, grid_mask)

        np.testing.assert_allclose(magnified, rescaled, rtol=1e-10)

    def test_magnification_only_moves_the_wfs_it_belongs_to(self, make_small_config, write_config):
        config = make_small_config(nLGS=3, nLayer=1)
        rec = tomographicReconstructor(write_config(config), force_cpu=True)
        _, grid_mask = cpu._sparseGradientMatrixAmplitudeWeighted(
            rec.lgsWfsParams.validLLMapSupport, None, 2
        )
        args = (rec.tomoParams, rec.lgsWfsParams, rec.atmParams, rec.lgsAsterismParams, grid_mask)
        n = int(grid_mask.sum())

        base = cpu._auto_correlation(*args)
        rec.lgsWfsParams.wfsLensletsMagnification = [1.0, 1.04, 1.0]
        changed = cpu._auto_correlation(*args)

        blocks = [slice(0, n), slice(n, 2 * n), slice(2 * n, 3 * n)]
        for i in range(3):
            for j in range(3):
                same = np.array_equal(changed[blocks[i], blocks[j]], base[blocks[i], blocks[j]])
                assert same == (1 not in (i, j)), f"block ({i}, {j})"


class TestQuarterTurnOfASymmetricPupil:
    """With a pupil symmetric under 90-degree rotations, turning the lenslets by +pi/2 only
    relabels the measurements: s_rot(q) = R^T s(R q), i.e. x_rot = y and y_rot = -x at the
    rotated subaperture. The MMSE reconstructor must then satisfy R_rot @ T = R_0."""

    @staticmethod
    def _rotation_operator(valid):
        n_side = valid.shape[0]
        index = np.full(valid.shape, -1)
        index.T[valid.T] = np.arange(valid.sum())  # column-major, as the gradient operator
        n = int(valid.sum())
        T = np.zeros((2 * n, 2 * n))
        for i, j in zip(*np.nonzero(valid), strict=True):
            k, k_rot = index[i, j], index[j, n_side - 1 - i]  # R (x, y) = (-y, x)
            T[k, n + k_rot] = 1.0  # x slope of the rotated sensor is the y slope
            T[n + k, k_rot] = -1.0  # y slope of the rotated sensor is minus the x slope
        return T

    def test_reconstructor_transforms_as_a_relabelling(self, make_small_config, write_config):
        config = make_small_config(nLGS=1, radiusAst=0.0, nLayer=2)
        rec0 = tomographicReconstructor(write_config(config), force_cpu=True)
        R0 = rec0.build_reconstructor(alpha=1.0)

        config["lgs_wfs_parameters"]["wfsLensletsRotation"] = [np.pi / 2]
        rec90 = tomographicReconstructor(write_config(config), force_cpu=True)
        R90 = rec90.build_reconstructor(alpha=1.0)

        T = self._rotation_operator(rec0.lgsWfsParams.validLLMap)
        assert not np.allclose(R90, R0), "the test would be vacuous"
        np.testing.assert_allclose(R90 @ T, R0, rtol=0, atol=1e-9 * np.abs(R0).max())


class TestMagnificationOnTheGpuModule:
    """The GPU module's kernels, run on NumPy, must match the CPU kernels with registration."""

    def test_correlations_and_reconstructor_match_cpu(
        self, gpu_kernels_on_numpy, make_small_config, write_config
    ):
        config = make_small_config(
            nLGS=3,
            wfs={
                "wfsLensletsRotation": [0.02, -0.5, 1.1],
                "wfsLensletsOffset": [[0.01, -0.02, 0.0], [0.0, 0.015, -0.01]],
                "wfsLensletsMagnification": [[1.0, 1.04, 0.97], [1.0, 0.99, 1.06]],
            },
        )
        rec = tomographicReconstructor(write_config(config), force_cpu=True)
        params = (rec.tomoParams, rec.lgsWfsParams, rec.atmParams, rec.lgsAsterismParams)

        cpu_out = cpu._build_reconstructor_model(*params, alpha=1.0)
        gpu_out = gpu_kernels_on_numpy._build_reconstructor_model(
            *params, use_float32=False, alpha=1.0
        )
        names = ("reconstructor", "Gamma", "gridMask", "Cxx", "Cox", "CnZ", "RecStatSA")
        for name, on_cpu, on_gpu in zip(names, cpu_out, gpu_out, strict=True):
            expected = on_cpu.toarray() if hasattr(on_cpu, "toarray") else np.asarray(on_cpu)
            np.testing.assert_allclose(
                np.asarray(on_gpu),
                expected,
                rtol=1e-9,
                atol=1e-12 * np.abs(expected).max(),
                err_msg=name,
            )
