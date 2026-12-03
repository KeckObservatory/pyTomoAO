"""Partly illuminated subapertures in the model interaction matrix (pyTomoAO.registration)."""

import numpy as np
import pytest

from pyTomoAO import registration as reg
from pyTomoAO.reconstructor import tomographicReconstructor
from pyTomoAO.tomographyUtilsCPU import _sparseGradientMatrixAmplitudeWeighted


@pytest.fixture
def small_rec(make_small_config, write_config):
    """Three LGS on a small annular lenslet map."""
    return tomographicReconstructor(write_config(make_small_config(nLGS=3)), force_cpu=True)


def _ones(x, y):
    return np.ones(np.shape(x))


class TestPupilAmplitudeMap:
    def test_bilinear_and_outside(self):
        a = np.arange(12.0).reshape(3, 4)  # rows: y, columns: x
        m = reg.PupilAmplitudeMap(a, 0.5, origin=(1.0, -2.0))
        assert m(1.0, -2.0) == 0.0 + a[0, 0]
        assert np.isclose(m(1.25, -2.0), 0.5)  # halfway between columns 0 and 1
        assert np.isclose(m(1.0, -1.75), 2.0)  # halfway between rows 0 and 1
        assert m(10.0, 10.0) == 0.0 and m(-10.0, 0.0) == 0.0

    def test_centred_default_origin(self):
        m = reg.PupilAmplitudeMap(np.ones((5, 5)), 1.0)
        assert m(0.0, 0.0) == 1.0 and m(2.0, -2.0) == 1.0 and m(3.0, 0.0) == 0.0

    def test_validation(self):
        with pytest.raises(ValueError):
            reg.PupilAmplitudeMap(np.ones(4), 1.0)
        with pytest.raises(ValueError):
            reg.PupilAmplitudeMap(np.ones((2, 2)), 0.0)


class TestWeightedGradient:
    def test_uniform_weights_are_gamma(self, small_rec):
        w = small_rec.lgsWfsParams
        G0, m0 = _sparseGradientMatrixAmplitudeWeighted(w.validLLMapSupport)
        G1, m1, illum = reg.amplitude_weighted_gradient(w, 0)
        assert np.array_equal(m0, m1)
        assert np.array_equal(G0.toarray(), G1.toarray())
        assert np.all(illum == 1)

    @pytest.mark.parametrize("k", [2, 3, 4])
    def test_linear_phase_any_illumination(self, small_rec, k):
        """A weighted mean of a constant gradient is that gradient, in every lit subaperture."""
        w = small_rec.lgsWfsParams
        w.wfsLensletsRotation = [0.0, 0.3, 0.0]
        G, mask, illum = reg.amplitude_weighted_gradient(
            w, 1, pupilAmplitude=reg.annular_pupil(w.D, 0.3 * w.D), overSampling=k
        )
        x, y = reg.wfs_sample_coordinates(w, mask, 1)  # registered points (pupil frame)
        n = illum.size
        d = w.DSupport / w.validLLMapSupport.shape[0]
        s = G @ (0.7 * x - 0.2 * y)
        lit = illum > 0
        # The lenslet grid of WFS 1 is rotated by 0.3 rad: the tilt is measured in its own axes.
        c, sn = np.cos(0.3), np.sin(0.3)
        gx, gy = 0.7 * c - 0.2 * sn, -0.7 * sn - 0.2 * c
        np.testing.assert_allclose(s[:n][lit], d * gx, rtol=1e-12)
        np.testing.assert_allclose(s[n:][lit], d * gy, rtol=1e-12)
        assert np.all(s[:n][~lit] == 0)

    def test_half_lit_subaperture_quadratic_phase(self, small_rec):
        """phi = x^2: the slope of a subaperture lit on its left half is d * 2 * x_centroid."""
        w = small_rec.lgsWfsParams
        G, mask, illum = reg.amplitude_weighted_gradient(w, 0, overSampling=2)
        nL = w.validLLMapSupport.shape[0]
        d = w.DSupport / nL
        cols = np.nonzero(w.validLLMapSupport.T)[0]
        rows = np.nonzero(w.validLLMapSupport.T)[1]
        j = 0  # first valid subaperture; light only the left half of its column
        x_left = -w.DSupport / 2 + cols[j] * d

        def pupil(x, y):
            return ((x < x_left + d / 2) | (x > x_left + d)).astype(float)

        G, mask, illum = reg.amplitude_weighted_gradient(
            w, 0, pupilAmplitude=pupil, overSampling=2, samples=8
        )
        assert np.isclose(illum[j], 0.5)
        x, _ = reg.wfs_sample_coordinates(w, mask, 0)
        s = G @ (x**2)
        np.testing.assert_allclose(s[j], d * 2 * (x_left + d / 4), rtol=1e-12)
        assert rows.size == illum.size

    def test_min_illumination_and_valid_mask(self, small_rec):
        w = small_rec.lgsWfsParams
        pup = reg.annular_pupil(0.8 * w.D, 0.0)
        G, _, illum = reg.amplitude_weighted_gradient(w, 0, pupilAmplitude=pup, minIllumination=0.5)
        n = illum.size
        dim = illum < 0.5
        assert dim.any() and not dim.all()
        rows_nnz = np.abs(G).sum(1).A1
        assert np.all(rows_nnz[:n][dim] == 0) and np.all(rows_nnz[n:][dim] == 0)
        assert np.all(rows_nnz[:n][~dim] > 0)
        mask = np.ones(n, bool)
        mask[3] = False
        G2, _, _ = reg.amplitude_weighted_gradient(w, 0, validMask=mask)
        assert np.abs(G2[[3, n + 3]]).sum() == 0 and np.abs(G2[[2, n + 2]]).sum() > 0


class TestIllumination:
    def test_full_pupil_is_one(self, small_rec):
        il = reg.subaperture_illumination(small_rec.lgsWfsParams, _ones)
        assert il.shape == (3, int(small_rec.lgsWfsParams.validLLMapSupport.sum()))
        assert np.all(il == 1)

    def test_half_plane_edge(self, small_rec):
        w = small_rec.lgsWfsParams
        nL = w.validLLMapSupport.shape[0]
        d = w.DSupport / nL
        cols = np.nonzero(w.validLLMapSupport.T)[0]
        x_left = -w.DSupport / 2 + cols * d
        edge = x_left[0] + 0.3 * d
        il = reg.subaperture_illumination(w, lambda x, y: (x < edge).astype(float), samples=10)
        expected = np.clip((edge - x_left) / d, 0, 1)
        np.testing.assert_allclose(il[0], expected, atol=1e-12)

    def test_wfs_shift_equals_opposite_pupil_shift(self, small_rec):
        w = small_rec.lgsWfsParams
        pup = reg.annular_pupil(0.9 * w.D, 0.3 * w.D)
        off = 0.37 / w.validLLMapSupport.shape[0]  # 0.37 subaperture
        w.wfsLensletsOffset = [[off, 0.0, 0.0], [0.0, 0.0, 0.0]]
        il = reg.subaperture_illumination(w, pup)
        w.wfsLensletsOffset = [[0.0] * 3, [0.0] * 3]
        dx = off * w.DSupport  # the lenslets moved by -dx: as if the pupil moved by +dx
        il_ref = reg.subaperture_illumination(w, lambda x, y: pup(x - dx, y))
        np.testing.assert_allclose(il[0], il_ref[0], atol=1e-12)
        assert not np.allclose(il[0], il[1])

    def test_reconstructor_wrapper(self, small_rec):
        pup = reg.annular_pupil(small_rec.lgsWfsParams.D, 0.2)
        np.testing.assert_array_equal(
            small_rec.subaperture_illumination(pup),
            reg.subaperture_illumination(small_rec.lgsWfsParams, pup),
        )


class TestModelInteractionMatrixWithPupil:
    def test_default_unchanged_and_uniform_pupil(self, small_rec):
        r = small_rec
        args = (r.lgsWfsParams, r.dmParams, r.lgsAsterismParams)
        D0 = reg.model_interaction_matrix(*args)
        D1 = reg.model_interaction_matrix(*args, pupilAmplitude=_ones)
        np.testing.assert_allclose(D1, D0, rtol=0, atol=1e-14 * np.abs(D0).max())
        assert np.array_equal(D0, r.model_interaction_matrix())

    def test_oversampling_keeps_influence_size(self, small_rec):
        """Denser sampling refines the slopes; it does not shrink the influence functions."""
        r = small_rec
        args = (r.lgsWfsParams, r.dmParams, r.lgsAsterismParams)
        D2 = reg.model_interaction_matrix(*args)
        D4 = reg.model_interaction_matrix(*args, overSampling=4)
        assert np.linalg.norm(D4 - D2) < 0.1 * np.linalg.norm(D2)

    def test_edge_rows_change_and_valid_sets(self, small_rec):
        r = small_rec
        args = (r.lgsWfsParams, r.dmParams, r.lgsAsterismParams)
        pup = reg.annular_pupil(0.85 * r.lgsWfsParams.D, 0.0)
        il = reg.subaperture_illumination(r.lgsWfsParams, pup)
        D0 = reg.model_interaction_matrix(*args)
        Dp = reg.model_interaction_matrix(*args, pupilAmplitude=pup)
        n = il.shape[1]
        rows = np.abs(Dp - D0).sum(1).reshape(3, 2, n)
        full = il > 1 - 1e-12
        assert np.all(rows[:, 0][full] < 1e-12 * np.abs(D0).max())
        assert np.all(rows[:, 0][(il < 0.9) & (il > 0)] > 0)
        valid = np.ones((3, n), bool)
        valid[1, 5] = False
        Dv = reg.model_interaction_matrix(*args, validSubapertures=valid)
        blk = Dv.reshape(3, 2, n, -1)
        assert not np.any(blk[1, :, 5]) and np.any(blk[0, :, 5])
        with pytest.raises(ValueError, match="validSubapertures"):
            reg.model_interaction_matrix(*args, validSubapertures=valid[:2])

    def test_sensitivity_sees_the_pupil_edge(self, small_rec):
        """With a pupil, moving a WFS changes which part of its edge subapertures is lit."""
        r = small_rec
        pup = reg.annular_pupil(0.85 * r.lgsWfsParams.D, 0.0)
        p = ["wfsLensletsOffset[0, 1]"]
        S0 = r.interaction_matrix_sensitivities(p)[0]
        Sp = r.interaction_matrix_sensitivities(p, pupilAmplitude=pup)[0]
        assert np.linalg.norm(Sp - S0) > 0.01 * np.linalg.norm(S0)
        # Central differences with two step sizes agree (smooth in the parameter).
        Sp2 = r.interaction_matrix_sensitivities(p, steps=2e-5, pupilAmplitude=pup)[0]
        assert np.linalg.norm(Sp2 - Sp) < 0.02 * np.linalg.norm(Sp)
