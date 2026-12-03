"""Tests for the DM registration and explicit actuator layouts in the fitting step.

Conventions (see :class:`pyTomoAO.dmParameters`): each nominal actuator position is scaled
by ``dmMagnification``, rotated counter-clockwise by ``dmRotation`` about the pupil centre,
then shifted by ``dmShift`` actuator pitches; a positive shift moves the actuators towards
``+x`` (columns) / ``+y`` (rows). Explicit ``actuatorCoordinates`` are metres in the frame
of ``tomographicReconstructor.grid_coordinates``.
"""

import numpy as np
import pytest

from pyTomoAO import tomographicReconstructor
from pyTomoAO.dm_fitting import fitting
from pyTomoAO.dmParametersClass import dmParameters

RESOLUTION = 25
STRETCH = 1.03
GRID_DIAMETER = 4.8  # metres spanned by the RESOLUTION grid, end point to end point


def _square_map(n=9):
    """A 9x9 actuator map with the corners cut: symmetric under quarter turns."""
    valid = np.ones((n, n), dtype=int)
    for i, j in [(0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1)]:
        valid[i, j] = 0
    return valid


def _dm_config(**extra):
    config = {
        "dmHeights": [0.0],
        "dmPitch": [0.5],
        "dmCrossCoupling": 0.15,
        "nActuators": [9],
        "validActuators": _square_map().tolist(),
    }
    config.update(extra)
    return {"dm_parameters": config}


def _dm(**extra):
    return dmParameters(_dm_config(**extra))


def _modes(dm, **kwargs):
    kwargs.setdefault("gridDiameter", GRID_DIAMETER)
    return fitting(dm).set_influence_function(
        resolution=RESOLUTION, sigma1=1.0, sigma2=1.7, stretch_factor=STRETCH, **kwargs
    )


def _positions(dm, **kwargs):
    kwargs.setdefault("gridDiameter", GRID_DIAMETER)
    yx = fitting(dm).actuator_positions(resolution=RESOLUTION, stretch_factor=STRETCH, **kwargs)
    y, x = (np.array(v) for v in zip(*yx, strict=True))
    return x, y


def _square_pitch_px():
    support = _square_map().shape[0] + 4
    return STRETCH * (RESOLUTION - 1) / (support - 1)


def _legacy_modes(dm, resolution, sigma1, sigma2, stretch_factor):
    """The influence functions as computed before registration existed (pyTomoAO 2.1.0)."""
    fit = fitting(dm)
    coords = fit.map_actuators_to_new_grid(
        fit.extract_actuator_coordinates(dm.validActuatorsSupport),
        dm.validActuatorsSupport.shape,
        new_shape=(resolution, resolution),
        stretch_factor=stretch_factor,
    )
    modes = np.zeros((resolution**2, dm.validActuators.sum()))
    for i in range(dm.validActuators.sum()):
        modes[:, i] = fit.create_influence_grid(
            (resolution, resolution), coords[i], 2, -1, sigma1, sigma2
        ).flatten()
    return modes


class TestParameters:
    def test_defaults(self):
        dm = _dm()
        np.testing.assert_array_equal(dm.dmShift, [0.0, 0.0])
        assert dm.dmRotation == 0.0
        np.testing.assert_array_equal(dm.dmMagnification, [1.0, 1.0])
        assert dm.actuatorCoordinates is None
        assert not dm.hasRegistration
        assert dm.nActuatorsFitted == _square_map().sum()

    def test_values_from_config(self):
        dm = _dm(dmShift=[0.1, -0.2], dmRotation=0.01, dmMagnification=[1.01, 0.99])
        np.testing.assert_array_equal(dm.dmShift, [0.1, -0.2])
        assert dm.dmRotation == 0.01
        np.testing.assert_array_equal(dm.dmMagnification, [1.01, 0.99])
        assert dm.hasRegistration

    def test_scalar_magnification_is_isotropic(self):
        np.testing.assert_array_equal(_dm(dmMagnification=1.02).dmMagnification, [1.02, 1.02])

    @pytest.mark.parametrize(
        ("key", "value", "error"),
        [
            ("dmShift", [0.1], ValueError),
            ("dmShift", [0.1, np.inf], ValueError),
            ("dmRotation", "0.1", TypeError),
            ("dmRotation", True, TypeError),
            ("dmRotation", np.nan, ValueError),
            ("dmMagnification", 0.0, ValueError),
            ("dmMagnification", [1.0, 1.0, 1.0], ValueError),
            ("actuatorCoordinates", [1.0, 2.0], ValueError),
            ("actuatorCoordinates", [[1.0], [2.0], [3.0]], ValueError),
            ("actuatorCoordinates", [[1.0, np.nan], [2.0, 0.0]], ValueError),
        ],
    )
    def test_rejects_invalid_values(self, key, value, error):
        with pytest.raises(error):
            _dm(**{key: value})

    def test_explicit_coordinates(self):
        dm = _dm(actuatorCoordinates=[[0.0, 1.0, -1.0], [0.0, 0.5, 0.5]])
        assert dm.actuatorCoordinates.shape == (2, 3)
        assert dm.nActuatorsFitted == 3
        assert "explicit coordinates (3 actuators)" in str(dm)

    def test_str_shows_registration(self):
        text = str(_dm(dmShift=[0.25, 0.0], dmRotation=np.deg2rad(2.0)))
        assert "Registration" in text
        assert "0.25" in text
        assert "2.0000 deg" in text


class TestDefaultIsBitIdentical:
    def test_modes_match_the_legacy_implementation(self):
        dm = _dm()
        new = _modes(dm, gridDiameter=None)
        legacy = _legacy_modes(dm, RESOLUTION, 1.0, 1.7, STRETCH)
        assert np.array_equal(new, legacy)

    def test_fitting_matrix_through_the_reconstructor(self, make_small_config, write_config):
        rec = tomographicReconstructor(write_config(make_small_config(nLGS=2)), force_cpu=True)
        FR = rec.assemble_reconstructor_and_fitting(nChannels=2)
        legacy = _legacy_modes(rec.dmParams, rec.gridMask.shape[0], 1.0, 1.7, 1.03)
        assert np.array_equal(rec.fit.modes, legacy)
        expected = -np.linalg.pinv(legacy[rec.gridMask.flatten(), :]) @ rec.swap_xy_blocks(
            rec.reconstructor, rec.lgsWfsParams.nValidSubap, 2
        )
        assert np.array_equal(FR, expected * 1.65e7)


class TestSquareGridRegistration:
    def test_shift_moves_every_actuator_by_whole_pitches(self):
        x0, y0 = _positions(_dm())
        x1, y1 = _positions(_dm(dmShift=[1.0, -2.0]))
        pitch = _square_pitch_px()
        np.testing.assert_allclose(x1 - x0, pitch, rtol=0, atol=1e-12)
        np.testing.assert_allclose(y1 - y0, -2 * pitch, rtol=0, atol=1e-12)

    def test_one_pitch_shift_puts_an_actuator_on_its_neighbour(self):
        """The fitted influence function of actuator i becomes that of its right neighbour."""
        dm = _dm()
        nominal = _modes(dm)
        shifted = _modes(_dm(dmShift=[1.0, 0.0]))
        rows, cols = np.nonzero(dm.validActuators)
        index = {(r, c): k for k, (r, c) in enumerate(zip(rows, cols, strict=True))}
        pairs = [(k, index[(r, c + 1)]) for (r, c), k in index.items() if (r, c + 1) in index]
        assert len(pairs) > 20
        for k, right in pairs:
            np.testing.assert_allclose(shifted[:, k], nominal[:, right], rtol=0, atol=1e-12)

    def test_fractional_shift_moves_the_centroid(self):
        """Double-Gaussian influence functions integrate to w1 + w2 = 1, so the centroid of a
        central actuator's influence function moves by the shift."""
        dm = _dm()
        x0, y0 = _positions(dm)
        c = (RESOLUTION - 1) / 2
        centre = int(np.flatnonzero((x0 == c) & (y0 == c))[0])
        yy, xx = np.mgrid[0:RESOLUTION, 0:RESOLUTION]

        def centroid(modes):
            m = modes[:, centre].reshape(RESOLUTION, RESOLUTION)
            return (m * xx).sum() / m.sum(), (m * yy).sum() / m.sum()

        cx0, cy0 = centroid(_modes(dm))
        cx1, cy1 = centroid(_modes(_dm(dmShift=[0.3, -0.45])))
        pitch = _square_pitch_px()
        assert cx1 - cx0 == pytest.approx(0.3 * pitch, abs=1e-6)
        assert cy1 - cy0 == pytest.approx(-0.45 * pitch, abs=1e-6)

    def test_quarter_turn_permutes_a_symmetric_grid(self):
        """A +pi/2 rotation sends the actuator at (x, y) to (-y, x): on a map symmetric under
        quarter turns the fitted influence functions are a permutation of the nominal ones."""
        dm = _dm()
        x0, y0 = _positions(dm)
        c = (RESOLUTION - 1) / 2
        target = np.column_stack([c - (y0 - c), c + (x0 - c)])
        source = np.column_stack([x0, y0])
        perm = np.array([np.argmin(np.hypot(*(source - t).T)) for t in target])
        assert sorted(perm) == list(range(len(perm))), "rotated grid is not the same grid"
        assert np.any(perm != np.arange(len(perm)))

        nominal = _modes(dm)
        rotated = _modes(_dm(dmRotation=np.pi / 2))
        np.testing.assert_allclose(rotated, nominal[:, perm], rtol=0, atol=1e-12)

    @pytest.mark.parametrize(("theta", "mag", "shift"), [(0.3, [1.05, 0.97], [0.4, -0.2])])
    def test_order_is_scale_rotate_shift(self, theta, mag, shift):
        x0, y0 = _positions(_dm())
        x1, y1 = _positions(_dm(dmRotation=theta, dmMagnification=mag, dmShift=shift))
        c = (RESOLUTION - 1) / 2
        u, v = (x0 - c) * mag[0], (y0 - c) * mag[1]
        pitch = _square_pitch_px()
        expected_x = c + u * np.cos(theta) - v * np.sin(theta) + shift[0] * pitch
        expected_y = c + u * np.sin(theta) + v * np.cos(theta) + shift[1] * pitch
        np.testing.assert_allclose(x1, expected_x, rtol=0, atol=1e-12)
        np.testing.assert_allclose(y1, expected_y, rtol=0, atol=1e-12)


def _square_grid_in_metres():
    """The default square-grid actuator positions, expressed in pupil metres."""
    x, y = _positions(_dm())
    c = (RESOLUTION - 1) / 2
    to_metres = GRID_DIAMETER / (2 * c)
    return np.vstack([(x - c) * to_metres, (y - c) * to_metres])


class TestExplicitCoordinates:
    def test_square_grid_coordinates_reproduce_the_square_grid(self):
        coordinates = _square_grid_in_metres()
        square = _modes(_dm())
        explicit = _modes(_dm(actuatorCoordinates=coordinates.tolist()))
        np.testing.assert_allclose(explicit, square, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            np.linalg.pinv(explicit), np.linalg.pinv(square), rtol=0, atol=1e-9
        )

    def test_registration_agrees_with_the_square_grid(self):
        """With dmPitch equal to the square grid's placed pitch, the same registration gives
        the same influence functions on both layouts."""
        coordinates = _square_grid_in_metres()
        pitch_m = _square_pitch_px() * GRID_DIAMETER / (RESOLUTION - 1)
        registration = {"dmShift": [0.3, -0.7], "dmRotation": 0.2, "dmMagnification": 1.04}
        square = _modes(_dm(**registration))
        explicit = _modes(
            _dm(actuatorCoordinates=coordinates.tolist(), dmPitch=[pitch_m], **registration)
        )
        np.testing.assert_allclose(explicit, square, rtol=0, atol=1e-12)

    def test_grid_diameter_is_required(self):
        with pytest.raises(ValueError, match="gridDiameter"):
            _modes(_dm(actuatorCoordinates=[[0.0], [0.0]]), gridDiameter=None)


def _ring_layout(n_rings=3, pitch=0.5, first=6):
    """A synthetic ring layout: a central actuator and rings of 6, 12, 18... actuators."""
    x, y = [0.0], [0.0]
    for k in range(1, n_rings + 1):
        phi = np.arange(first * k) * 2 * np.pi / (first * k) + 0.1 * k
        x.extend(k * pitch * np.cos(phi))
        y.extend(k * pitch * np.sin(phi))
    return np.array([x, y])


class TestRingLayoutThroughTheReconstructor:
    @pytest.fixture
    def rec(self, make_small_config, write_config):
        rings = _ring_layout()
        config = make_small_config(nLGS=2, dm={"actuatorCoordinates": rings.tolist()})
        return tomographicReconstructor(write_config(config), force_cpu=True)

    def test_fitting_has_one_column_per_actuator(self, rec):
        FR = rec.assemble_reconstructor_and_fitting(nChannels=2)
        n_act = _ring_layout().shape[1]
        assert rec.dmParams.nActuatorsFitted == n_act
        assert rec.fit.modes.shape[1] == n_act
        assert FR.shape == (n_act, 2 * 2 * rec.lgsWfsParams.nValidSubap)
        assert np.all(np.isfinite(FR))

    def test_ring_influence_functions_peak_at_the_actuators(self, rec):
        rec.assemble_reconstructor_and_fitting(nChannels=2)
        modes = fitting(rec.dmParams).set_influence_function(
            resolution=rec.gridMask.shape[0], gridDiameter=rec.lgsWfsParams.DSupport
        )
        n = rec.gridMask.shape[0]
        x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
        half = rec.lgsWfsParams.DSupport / 2
        rings = _ring_layout()
        step = 2 * half / (n - 1)
        for k in range(rings.shape[1]):
            peak = np.argmax(modes[:, k])
            assert abs(x.flat[peak] * half - rings[0, k]) <= step / 2 + 1e-12
            assert abs(y.flat[peak] * half - rings[1, k]) <= step / 2 + 1e-12

    def test_visualize_commands_draws_the_layout(self, rec):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        rec.assemble_reconstructor_and_fitting(nChannels=2)
        fig = rec.visualize_commands(np.ones(rec.FR.shape[1]))
        assert len(fig.axes) >= 2


def test_influence_widths_are_forwarded(make_small_config, write_config):
    rec = tomographicReconstructor(write_config(make_small_config(nLGS=1)), force_cpu=True)
    rec.assemble_reconstructor_and_fitting(nChannels=1, sigma1=1.5, sigma2=2.4)
    expected = fitting(rec.dmParams).set_influence_function(
        resolution=rec.gridMask.shape[0], sigma1=1.5, sigma2=2.4
    )
    assert np.array_equal(rec.fit.modes, expected)
