"""Tests for the model interaction matrix and its registration sensitivities."""

import numpy as np
import pytest

from pyTomoAO import registration, tomographicReconstructor
from pyTomoAO import tomographyUtilsCPU as cpu
from pyTomoAO.dm_fitting import fitting

STRETCH = 1.03
SIGMA1, SIGMA2, W1, W2 = 1.0, 1.7, 2.0, -1.0


@pytest.fixture
def rec(make_small_config, write_config):
    """Three off-axis LGS, 8x8 lenslets, 9x9 actuators: a 25x25 reconstruction grid."""
    config = make_small_config(nLGS=3, radiusAst=10.0, nLayer=1)
    return tomographicReconstructor(write_config(config), force_cpu=True)


def _geometry(rec):
    Gamma, grid_mask = cpu._sparseGradientMatrixAmplitudeWeighted(
        rec.lgsWfsParams.validLLMapSupport, None, 2
    )
    n = grid_mask.shape[0]
    return Gamma, grid_mask, (n - 1) / 2, (n - 1) / rec.lgsWfsParams.DSupport


def _influence_gradients(px, py, ax, ay):
    """IF(px - ax, py - ay) and its derivatives with respect to the point position."""
    dx = px[:, None] - ax[None, :]
    dy = py[:, None] - ay[None, :]
    r2 = dx**2 + dy**2
    g1 = W1 * np.exp(-r2 / (2 * SIGMA1**2)) / (2 * np.pi * SIGMA1**2)
    g2 = W2 * np.exp(-r2 / (2 * SIGMA2**2)) / (2 * np.pi * SIGMA2**2)
    k = -(g1 / SIGMA1**2 + g2 / SIGMA2**2)
    return k * dx, k * dy


def _analytic_sensitivity(rec, name, index):
    """dD/dp from the chain rule, for one registration parameter at zero registration."""
    Gamma, grid_mask, c, to_px = _geometry(rec)
    positions = fitting(rec.dmParams).actuator_positions(
        resolution=grid_mask.shape[0], stretch_factor=STRETCH
    )
    ay, ax = (np.array(v) for v in zip(*positions, strict=True))
    support = rec.dmParams.validActuatorsSupport.shape[0]
    pitch = STRETCH * (grid_mask.shape[0] - 1) / (support - 1)

    blocks = []
    for k in range(rec.nLGS):
        x, y = registration.wfs_sample_coordinates(rec.lgsWfsParams, grid_mask, k)
        px, py = c + x * to_px, c + y * to_px
        gx, gy = _influence_gradients(px, py, ax, ay)
        u, v = (px - c)[:, None], (py - c)[:, None]  # point, relative to the centre
        a, b = (ax - c)[None, :], (ay - c)[None, :]  # actuator, relative to the centre
        zero = np.zeros_like(gx)
        if name.startswith("wfs"):
            mine = index is None or (index if np.ndim(index) == 0 else index[-1]) == k
        if name == "dmShift":
            d = -gx * pitch if index == 0 else -gy * pitch
        elif name == "dmRotation":
            d = -(gx * -b + gy * a)
        elif name == "dmMagnification":
            d = -(gx * a + gy * b)
        elif not mine:
            d = zero
        elif name == "wfsLensletsOffset":
            d = -(grid_mask.shape[0] - 1) * (gx if index[0] == 0 else gy)
        elif name == "wfsLensletsRotation":
            d = gx * -v + gy * u
        elif name == "wfsLensletsMagnification":
            axis = index[0]
            d = gx * u if axis == 0 else gy * v if axis == 1 else gx * u + gy * v
        blocks.append(Gamma @ d)
    return np.vstack(blocks)


class TestModelInteractionMatrix:
    def test_matches_the_gradient_of_the_fitted_modes(self, rec):
        """Perfect registration: D is Gamma applied to the fitting's influence functions."""
        rec.build_reconstructor()
        rec.assemble_reconstructor_and_fitting(nChannels=rec.nLGS)
        D = rec.model_interaction_matrix()
        expected = rec.Gamma @ np.vstack([rec.modes] * rec.nLGS)
        assert D.shape == (rec.nLGS * 2 * rec.lgsWfsParams.nValidSubap, rec.modes.shape[1])
        np.testing.assert_allclose(D, expected, rtol=0, atol=1e-12 * np.abs(D).max())

    def test_reconstructor_wrapper_matches_the_module(self, rec):
        D = registration.model_interaction_matrix(
            rec.lgsWfsParams, rec.dmParams, rec.lgsAsterismParams
        )
        assert np.array_equal(rec.model_interaction_matrix(), D)

    def test_block_diagonal_layout(self, rec):
        stacked = rec.model_interaction_matrix()
        blocked = rec.model_interaction_matrix(block_diagonal=True)
        n_rows, n_act = stacked.shape[0] // rec.nLGS, stacked.shape[1]
        assert blocked.shape == (stacked.shape[0], rec.nLGS * n_act)
        for k in range(rec.nLGS):
            rows = slice(k * n_rows, (k + 1) * n_rows)
            np.testing.assert_array_equal(blocked[rows, k * n_act : (k + 1) * n_act], stacked[rows])
            assert not np.any(np.delete(blocked[rows], np.s_[k * n_act : (k + 1) * n_act], 1))

    def test_registration_moves_the_matrix(self, rec):
        D0 = rec.model_interaction_matrix()
        rec.dmParams.dmShift = [0.2, 0.0]
        assert not np.allclose(rec.model_interaction_matrix(), D0)

    def test_conjugate_altitude_equals_a_magnified_offset_wfs(self, rec):
        """At altitude h the LGS footprint is p (1 - h/H) + theta h: the same as a WFS
        magnified by 1 - h/H and offset by -theta h / DSupport, with the DM in the pupil."""
        h = 600.0
        rec.dmParams.dmHeights = [h]
        at_altitude = rec.model_interaction_matrix()

        rec.dmParams.dmHeights = [0.0]
        m = 1 - h / rec.lgsAsterismParams.LGSheight
        theta = rec.lgsAsterismParams.directionVectorLGS[:2]
        rec.lgsWfsParams.wfsLensletsMagnification = [m] * rec.nLGS
        rec.lgsWfsParams.wfsLensletsOffset = -theta * h / rec.lgsWfsParams.DSupport
        equivalent = rec.model_interaction_matrix()

        assert np.any(theta != 0), "off-axis guide stars are needed for the shift"
        np.testing.assert_allclose(
            at_altitude, equivalent, rtol=0, atol=1e-12 * np.abs(equivalent).max()
        )


SENSITIVITY_CASES = [
    "dmShift[0]",
    "dmShift[1]",
    "dmRotation",
    "dmMagnification",
    "wfsLensletsOffset[0, 1]",
    "wfsLensletsOffset[1, 2]",
    "wfsLensletsRotation[2]",
    "wfsLensletsMagnification[:, 0]",
    "wfsLensletsMagnification[1, 1]",
]


class TestSensitivities:
    @pytest.mark.parametrize("spec", SENSITIVITY_CASES)
    def test_finite_differences_match_the_chain_rule(self, rec, spec):
        name, index = registration.parse_parameter(spec)
        S = rec.interaction_matrix_sensitivities([spec])[0]
        if name == "wfsLensletsMagnification" and index[0] == slice(None):
            index = (2, index[1])  # both axes, see _analytic_sensitivity
        expected = _analytic_sensitivity(rec, name, index)
        assert np.abs(expected).max() > 0
        np.testing.assert_allclose(S, expected, rtol=0, atol=1e-6 * np.abs(expected).max())

    def test_linear_prediction_of_a_small_misregistration(self, rec):
        """D(p + dp) - D(p) = S dp + O(dp^2): the relative error of the linear prediction
        is small and shrinks in proportion to dp."""
        specs = ["dmShift[0]", "dmShift[1]", "dmRotation", "wfsLensletsRotation[1]"]
        D0 = rec.model_interaction_matrix()
        S = rec.interaction_matrix_sensitivities(specs)

        def relative_error(dp):
            rec.dmParams.dmShift = dp[:2]
            rec.dmParams.dmRotation = float(dp[2])
            rec.lgsWfsParams.wfsLensletsRotation = [0.0, dp[3], 0.0]
            change = rec.model_interaction_matrix() - D0
            predicted = np.tensordot(dp, S, axes=1)
            return np.linalg.norm(change - predicted) / np.linalg.norm(change)

        dp = np.array([3e-3, -2e-3, 2e-4, -1.5e-4])
        small, smaller = relative_error(dp), relative_error(dp / 10)
        assert small < 1e-2
        assert smaller / small == pytest.approx(0.1, rel=0.05)

    def test_one_gauss_newton_step_recovers_the_registration(self, rec):
        """The intended use: fit the registration of a 'measured' interaction matrix."""
        specs = ["dmShift[0]", "dmShift[1]", "dmRotation", "wfsLensletsOffset[0, 0]"]
        truth = np.array([0.05, -0.04, 3e-3, 4e-3])
        rec.dmParams.dmShift = truth[:2]
        rec.dmParams.dmRotation = float(truth[2])
        rec.lgsWfsParams.wfsLensletsOffset = [[truth[3], 0.0, 0.0], [0.0, 0.0, 0.0]]
        measured = rec.model_interaction_matrix()

        rec.dmParams.dmShift = None
        rec.dmParams.dmRotation = None
        rec.lgsWfsParams.wfsLensletsOffset = None
        D0 = rec.model_interaction_matrix()
        J = rec.interaction_matrix_sensitivities(specs).reshape(len(specs), -1).T
        estimate = np.linalg.lstsq(J, (measured - D0).ravel(), rcond=None)[0]
        np.testing.assert_allclose(estimate, truth, rtol=0.05)

    def test_parameters_are_restored(self, rec):
        rec.dmParams.dmShift = [0.1, 0.2]
        rec.lgsWfsParams.wfsLensletsMagnification = [[1.01, 1.0, 1.0], [1.0, 0.99, 1.0]]
        before = (
            rec.dmParams.dmShift.copy(),
            rec.dmParams.dmRotation,
            rec.lgsWfsParams.wfsLensletsMagnification.copy(),
        )
        rec.interaction_matrix_sensitivities(
            ["dmShift[1]", "dmRotation", "wfsLensletsMagnification[:, 1]"]
        )
        np.testing.assert_array_equal(rec.dmParams.dmShift, before[0])
        assert rec.dmParams.dmRotation == before[1]
        np.testing.assert_array_equal(rec.lgsWfsParams.wfsLensletsMagnification, before[2])

    def test_parameters_are_restored_after_an_error(self, rec):
        rotation = rec.lgsWfsParams.wfsLensletsRotation.copy()
        with pytest.raises(IndexError):
            rec.interaction_matrix_sensitivities(["wfsLensletsRotation[99]"])
        np.testing.assert_array_equal(rec.lgsWfsParams.wfsLensletsRotation, rotation)

    def test_steps(self, rec):
        specs = ["dmShift[0]", "dmRotation"]
        default = rec.interaction_matrix_sensitivities(specs)
        scalar = rec.interaction_matrix_sensitivities(specs, steps=1e-4)
        listed = rec.interaction_matrix_sensitivities(specs, steps=[1e-3, 1e-4])
        by_name = rec.interaction_matrix_sensitivities(specs, steps={"dmShift": 1e-3})
        for other in (scalar, listed, by_name):
            np.testing.assert_allclose(other, default, rtol=0, atol=1e-5 * np.abs(default).max())
        with pytest.raises(ValueError, match="steps"):
            rec.interaction_matrix_sensitivities(specs, steps=[1e-3])
        with pytest.raises(ValueError, match="positive"):
            rec.interaction_matrix_sensitivities(specs, steps=0.0)


class TestParseParameter:
    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            ("dmRotation", ("dmRotation", None)),
            ("dmShift[1]", ("dmShift", 1)),
            ("wfsLensletsOffset[0, 3]", ("wfsLensletsOffset", (0, 3))),
            ("wfsLensletsMagnification[:,2]", ("wfsLensletsMagnification", (slice(None), 2))),
            (("dmShift", 0), ("dmShift", 0)),
        ],
    )
    def test_forms(self, spec, expected):
        assert registration.parse_parameter(spec) == expected

    @pytest.mark.parametrize("spec", ["dmTilt", "dmShift[", "dmShift[0,]", "dm Shift"])
    def test_rejects(self, spec):
        with pytest.raises(ValueError):
            registration.parse_parameter(spec)

    def test_scalar_parameter_takes_no_index(self, rec):
        with pytest.raises(ValueError, match="scalar"):
            rec.interaction_matrix_sensitivities(["dmRotation[0]"])
