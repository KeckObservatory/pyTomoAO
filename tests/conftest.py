"""Shared fixtures.

Keeps tests independent of the working directory: paths are resolved from this file rather
than assumed relative to the repository root, so `pytest tests/...` works from anywhere.
"""

import contextlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from pyTomoAO import example_config
from pyTomoAO import tomographyUtilsCPU as cpu

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Absolute path to the repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def kapa_config() -> str:
    """Four-LGS KAPA configuration (20x20 lenslets, 21x21 actuators, 7 layers)."""
    return example_config("kapa")


@pytest.fixture(scope="session")
def revolt_config() -> str:
    """Single-LGS REVOLT configuration. Small enough for fast round trips."""
    return example_config("revolt")


def annular_map(n, outer=0.5, inner=0.0):
    """``n x n`` boolean map of an annulus, symmetric under 90-degree rotations and flips.

    Radii are fractions of the map width, measured from the map centre to the cell centres.
    """
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - c, yy - c) / n
    return (r <= outer) & (r >= inner)


def small_config_dict(
    nLGS=4, radiusAst=10.0, nLenslet=8, nActuators=9, nLayer=2, D=4.0, wfs=None, dm=None
):
    """A small, fully synthetic configuration: fast to build and symmetric by construction.

    The lenslet and actuator maps are annuli (symmetric under 90-degree rotations), the
    pupil is ``D`` metres across, and ``wfs``/``dm`` update the WFS and DM sections.
    """
    altitudes = [0.0, 8.0, 2.0, 12.0][:nLayer]
    fractions = [1.0 / nLayer] * nLayer
    config = {
        "lgs_wfs_parameters": {
            "D": D,
            "nLenslet": nLenslet,
            "nPx": 8,
            "fieldStopSize": 4,
            "validLLMap": annular_map(nLenslet, 0.5, 0.12).astype(int).tolist(),
            "wfsLensletsRotation": [0.0] * nLGS,
            "wfsLensletsOffset": [[0.0] * nLGS, [0.0] * nLGS],
        },
        "dm_parameters": {
            "dmHeights": [0.0],
            "dmPitch": [D / (nActuators - 1)],
            "dmCrossCoupling": 0.15,
            "nActuators": [nActuators],
            "validActuators": annular_map(nActuators, 0.52, 0.0).astype(int).tolist(),
        },
        "atmosphere_parameters": {
            "nLayer": nLayer,
            "zenithAngleInDeg": 0.0,
            "altitude": altitudes,
            "L0": 25.0,
            "r0": 0.16,
            "fractionnalR0": fractions,
            "wavelength": 5.0e-7,
            "windDirection": [0.0] * nLayer,
            "windSpeed": [10.0] * nLayer,
        },
        "lgs_asterism": {
            "radiusAst": radiusAst,
            "LGSwavelength": 5.89e-7,
            "baseLGSHeight": 90000.0,
            "nLGS": nLGS,
        },
        "tomography_parameters": {"fovOptimization": 0, "nFitSrc": 1},
    }
    config["lgs_wfs_parameters"].update(wfs or {})
    config["dm_parameters"].update(dm or {})
    return config


@pytest.fixture(scope="session")
def make_small_config():
    """The :func:`small_config_dict` factory, for tests that need a synthetic geometry."""
    return small_config_dict


@pytest.fixture
def write_config(tmp_path):
    """Write a configuration dict to a YAML file under ``tmp_path`` and return its path."""
    counter = iter(range(1_000_000))

    def _write(config):
        path = tmp_path / f"config_{next(counter)}.yaml"
        path.write_text(yaml.safe_dump(config))
        return str(path)

    return _write


class _NumpyMemoryPool:
    """Stand-in for CuPy's memory pools: nothing to free on the host."""

    def malloc(self, size):
        return None

    def free_all_blocks(self):
        return None


def _numpy_backed_cupy():
    """A ``cupy`` module stand-in that forwards every array call to NumPy.

    Only what ``tomographyUtilsGPU`` touches outside its CUDA kernels is provided: the
    kernel constructors return ``None`` (the Bessel kernel is swapped for the CPU one by
    the fixture below), and the stream/memory-pool calls are no-ops.
    """
    shim = types.ModuleType("cupy")
    shim.__getattr__ = lambda name: getattr(np, name)
    shim.ElementwiseKernel = lambda *args, **kwargs: None
    shim.RawKernel = lambda *args, **kwargs: None
    shim.asnumpy = np.asarray
    shim.linalg = np.linalg
    shim.get_default_memory_pool = _NumpyMemoryPool
    shim.cuda = types.SimpleNamespace(
        set_pinned_memory_allocator=lambda allocator: None,
        PinnedMemoryPool=_NumpyMemoryPool,
        Stream=contextlib.nullcontext,
    )
    return shim


@pytest.fixture(scope="session")
def gpu_kernels_on_numpy():
    """``pyTomoAO.tomographyUtilsGPU`` loaded against a NumPy stand-in for CuPy.

    This runs the GPU module's Python-level code -- grid construction, registration,
    masking, block assembly, the reconstructor algebra -- on the host, in float64, so it can
    be compared with the CPU kernels on machines without CUDA. It does **not** exercise the
    CUDA Bessel kernels (replaced by the CPU one) or CuPy's own semantics; the tests that do
    are skipped without a device.

    The module is loaded under a private name, and ``sys.modules["cupy"]`` is restored
    straight away, so the backend probe and the real ``pyTomoAO.tomographyUtilsGPU`` are
    unaffected.
    """
    path = REPO_ROOT / "pyTomoAO" / "tomographyUtilsGPU.py"
    spec = importlib.util.spec_from_file_location("_pyTomoAO_gpu_on_numpy", path)
    module = importlib.util.module_from_spec(spec)
    saved = sys.modules.get("cupy")
    sys.modules["cupy"] = _numpy_backed_cupy()
    try:
        spec.loader.exec_module(module)
    finally:
        if saved is None:
            del sys.modules["cupy"]
        else:
            sys.modules["cupy"] = saved
    module._kv56 = lambda z, use_float32=False: cpu._kv56_real(np.real(z).astype(np.float64))
    return module
