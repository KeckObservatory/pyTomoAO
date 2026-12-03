"""Tests for ``build_reconstructor(filterLgsTipTilt=True)``: a reconstructor blind to LGS tilt."""

import numpy as np
import pytest

from pyTomoAO import tomographyUtilsCPU as cpu
from pyTomoAO.reconstructor import tomographicReconstructor


def _rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b)))


class TestTipTiltVectors:
    def test_layout(self):
        T = cpu._lgs_tip_tilt_vectors(12, 2)  # 2 sensors x (3 x slopes + 3 y slopes)
        assert T.shape == (12, 4)
        expected = np.zeros((12, 4))
        expected[0:3, 0] = expected[3:6, 1] = expected[6:9, 2] = expected[9:12, 3] = 1
        assert np.array_equal(T, expected)

    @pytest.mark.parametrize(("n", "g"), [(10, 3), (12, 0), (6, 2)])
    def test_rejects_bad_sizes(self, n, g):
        with pytest.raises(ValueError):
            cpu._lgs_tip_tilt_vectors(n, g)


@pytest.fixture(scope="module")
def small_rec(tmp_path_factory, make_small_config):
    """Path to a small synthetic three-LGS configuration."""
    import yaml

    path = tmp_path_factory.mktemp("ttf") / "small.yaml"
    path.write_text(yaml.safe_dump(make_small_config(nLGS=3)))
    return str(path)


def _build(path, **kwargs):
    rec = tomographicReconstructor(path, force_cpu=True)
    rec.build_reconstructor(**kwargs)
    return rec


class TestFilterLgsTipTilt:
    def test_default_unchanged(self, small_rec):
        a = _build(small_rec, alpha=0.5)
        b = _build(small_rec, alpha=0.5, filterLgsTipTilt=False)
        assert np.array_equal(a.RecStatSA, b.RecStatSA)
        assert np.array_equal(a.reconstructor, b.reconstructor)

    @pytest.mark.parametrize("kwargs", [{"alpha": 0.5}, {"noiseCovariance": 0.3}])
    def test_annihilates_each_lgs_tilt(self, small_rec, kwargs):
        rec = _build(small_rec, filterLgsTipTilt=True, **kwargs)
        ref = _build(small_rec, **kwargs)
        T = cpu._lgs_tip_tilt_vectors(rec.Gamma.shape[0], 3)
        scale = np.linalg.norm(rec.RecStatSA) * np.sqrt(rec.Gamma.shape[0])
        assert np.linalg.norm(rec.RecStatSA @ T) < 1e-12 * scale
        assert np.linalg.norm(rec.reconstructor @ T) < 1e-12 * np.linalg.norm(
            rec.reconstructor
        ) * np.sqrt(rec.Gamma.shape[0])
        # The unfiltered reconstructor does respond to LGS tilt, so the test is not vacuous.
        assert np.linalg.norm(ref.RecStatSA @ T) > 1e-3 * np.linalg.norm(ref.RecStatSA)
        # CnZ is the noise alone.
        assert np.array_equal(rec.CnZ, ref.CnZ)

    def test_is_the_large_beta_limit(self, small_rec):
        """Adding beta T T^T to the noise covariance converges to the filter as 1/beta."""
        sigma2 = 0.3
        filt = _build(small_rec, noiseCovariance=sigma2, filterLgsTipTilt=True)
        n = filt.Gamma.shape[0]
        T = cpu._lgs_tip_tilt_vectors(n, 3)
        css = float(np.mean(np.diag(filt.Gamma @ filt.Cxx @ filt.Gamma.T)))
        errors = []
        for factor in (1e2, 1e4):
            Cn = sigma2 * np.eye(n) + factor * css * (T @ T.T)
            errors.append(_rel(_build(small_rec, noiseCovariance=Cn).RecStatSA, filt.RecStatSA))
        assert errors[1] < errors[0] / 50
        assert errors[1] < 1e-3

    def test_tilt_added_to_slopes_changes_nothing(self, small_rec):
        rec = _build(small_rec, alpha=0.5, filterLgsTipTilt=True)
        n = rec.Gamma.shape[0]
        rng = np.random.default_rng(3)
        s = rng.standard_normal(n)
        tilt = cpu._lgs_tip_tilt_vectors(n, 3) @ rng.standard_normal(6) * 10
        np.testing.assert_allclose(
            rec.RecStatSA @ (s + tilt),
            rec.RecStatSA @ s,
            atol=1e-10 * np.abs(rec.RecStatSA @ s).max(),
        )

    def test_im_based_rejects_filter(self, small_rec):
        rec = tomographicReconstructor(small_rec, force_cpu=True)
        with pytest.raises(ValueError, match="model-based"):
            rec.build_reconstructor(IM=np.eye(4), filterLgsTipTilt=True)

    def test_gpu_module_matches_cpu(self, small_rec, gpu_kernels_on_numpy):
        rec = tomographicReconstructor(small_rec, force_cpu=True)
        params = (rec.tomoParams, rec.lgsWfsParams, rec.atmParams, rec.lgsAsterismParams)
        on_cpu = cpu._build_reconstructor_model(*params, noiseCovariance=0.3, filterLgsTipTilt=True)
        on_gpu = gpu_kernels_on_numpy._build_reconstructor_model(
            *params, use_float32=False, noiseCovariance=0.3, filterLgsTipTilt=True
        )
        for name, i in (("reconstructor", 0), ("CnZ", 5), ("RecStatSA", 6)):
            expected = np.asarray(on_cpu[i])
            np.testing.assert_allclose(
                np.asarray(on_gpu[i]),
                expected,
                rtol=1e-8,
                atol=1e-11 * np.abs(expected).max(),
                err_msg=name,
            )
