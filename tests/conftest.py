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
