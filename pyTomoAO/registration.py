"""
Model interaction matrix and its sensitivity to the registration parameters.

The synthetic interaction matrix ``D`` maps DM commands to the slopes of every LGS WFS,
built from the same geometry the reconstructor uses: each WFS's phase sample points come
from :func:`pyTomoAO.tomographyUtilsCPU._create_guide_star_grid` (so its
``wfsLensletsRotation``, ``wfsLensletsOffset`` and ``wfsLensletsMagnification`` apply),
the slopes from the gradient operator
:func:`~pyTomoAO.tomographyUtilsCPU._sparseGradientMatrixAmplitudeWeighted`, and the
influence functions from :class:`pyTomoAO.dm_fitting.fitting` (so ``dmShift``,
``dmRotation``, ``dmMagnification`` and ``actuatorCoordinates`` apply). Measuring the
registration on sky, SPRINT-style, means fitting a measured ``D`` with this model through
its finite-difference sensitivities :func:`interaction_matrix_sensitivities`.

Conventions
-----------
- Rows: slopes in the gradient operator's order -- per WFS, all x slopes then all y
  slopes, valid subapertures enumerated column-major -- and WFS blocks in LGS order. This
  is the row order of the model reconstructor's ``Gamma`` (``rec.Gamma``), i.e. of the
  columns of ``rec.reconstructor``.
- Columns: actuators in the fitting's order (``fit.actuator_positions()``), i.e. the
  command vector of ``FR``.
- Units: the gradient operator's -- phase difference across one subaperture -- per unit
  command, with the influence functions of :meth:`~pyTomoAO.dm_fitting.fitting.
  set_influence_function` (double Gaussian, peak about 0.26 with the default widths).
  ``D`` is therefore consistent with the fitting matrix, ``D = Gamma @ modes`` for a
  perfectly registered system, but a measured interaction matrix differs from it by the
  optical gain and the slope and command units: fit a gain, or normalise both.
- The DM is seen by each LGS at its conjugation altitude ``dmHeights[0]``, with the cone
  compression ``1 - h / H`` and the off-axis shift ``theta * h`` used for turbulent layers.
"""

import logging
import re

import numpy as np
from scipy.linalg import block_diag

from pyTomoAO.dm_fitting import fitting
from pyTomoAO.tomographyUtilsCPU import (
    _calculate_scaled_shifted_coords,
    _create_guide_star_grid,
    _sparseGradientMatrixAmplitudeWeighted,
    _wfs_magnification,
)

# Module logger; see the note in pyTomoAO/reconstructor.py.
logger = logging.getLogger(__name__)

#: Registration parameters understood by :func:`interaction_matrix_sensitivities`: the
#: parameter object that owns each one, and its default finite-difference half-step. The
#: steps move the points by about 1e-4 to 1e-3 grid pixels on grids of up to ~130 pixels
#: (STRATA's 60x60 lenslets): small against the influence-function width (~1 pixel), so the
#: O(step^2) truncation error is ~1e-7 relative, and large against rounding.
REGISTRATION_PARAMETERS = {
    "wfsLensletsRotation": ("lgsWfsParams", 1e-5),  # rad
    "wfsLensletsOffset": ("lgsWfsParams", 5e-6),  # fraction of DSupport
    "wfsLensletsMagnification": ("lgsWfsParams", 1e-5),
    "dmShift": ("dmParams", 2e-4),  # actuator pitches
    "dmRotation": ("dmParams", 1e-5),  # rad
    "dmMagnification": ("dmParams", 1e-5),
}

_SPEC = re.compile(r"^\s*(\w+)\s*(?:\[([^\]]*)\])?\s*$")


def wfs_sample_coordinates(lgsWfsParams, gridMask, iGs):
    """Pupil positions [m] of one WFS's phase sample points, with its registration applied.

    Parameters
    ----------
    lgsWfsParams : lgsWfsParameters
        WFS geometry; ``DSupport`` and the WFS's rotation, offset and magnification are used.
    gridMask : numpy.ndarray
        Boolean reconstruction-grid mask from the gradient operator.
    iGs : int
        Index of the WFS.

    Returns
    -------
    x, y : numpy.ndarray
        Positions of the ``True`` points of ``gridMask``, in its row-major order (the order
        of the gradient operator's columns), in the frame of
        :meth:`~pyTomoAO.reconstructor.tomographicReconstructor.grid_coordinates`.
    """
    magnification = _wfs_magnification(lgsWfsParams, lgsWfsParams.nLGS)
    x, y = _create_guide_star_grid(
        gridMask.shape[0],
        lgsWfsParams.DSupport,
        lgsWfsParams.wfsLensletsRotation[iGs],
        lgsWfsParams.wfsLensletsOffset[0, iGs],
        lgsWfsParams.wfsLensletsOffset[1, iGs],
        magnification_x=float(magnification[0, iGs]),
        magnification_y=float(magnification[1, iGs]),
    )
    return x[gridMask], y[gridMask]


def model_interaction_matrix(
    lgsWfsParams,
    dmParams,
    lgsAsterismParams,
    stretch_factor=1.03,
    sigma1=0.5 * 2,
    sigma2=0.85 * 2,
    w1=2,
    w2=-1,
    block_diagonal=False,
    fit=None,
):
    """Synthetic interaction matrix: DM commands to the slopes of every LGS WFS.

    Parameters
    ----------
    lgsWfsParams : lgsWfsParameters
        WFS geometry and registration.
    dmParams : dmParameters
        DM geometry and registration (or explicit ``actuatorCoordinates``).
    lgsAsterismParams : lgsAsterismParameters
        Guide-star directions and range, for a DM conjugated away from the pupil.
    stretch_factor, sigma1, sigma2, w1, w2 : float, optional
        Influence-function model, as in
        :meth:`~pyTomoAO.reconstructor.tomographicReconstructor.
        assemble_reconstructor_and_fitting` (same defaults). Use the values the fitting
        matrix was built with, so that ``D`` and ``FR`` describe the same DM.
    block_diagonal : bool, optional
        Return ``block_diag(D_1, ..., D_nLGS)`` instead of the stacked matrix: one copy of
        the actuators per WFS, the layout ``build_reconstructor(IM=...)`` expects. Only
        meaningful for the square-grid layout, whose actuator order is that of
        ``validActuators``.
    fit : fitting, optional
        A :class:`~pyTomoAO.dm_fitting.fitting` object to reuse rather than construct one
        per call (as :func:`interaction_matrix_sensitivities` does). The actuators are
        always placed from ``dmParams``.

    Returns
    -------
    numpy.ndarray
        ``(nLGS * 2 * nValidSubap, nAct)``, or ``(nLGS * 2 * nValidSubap, nLGS * nAct)``
        with ``block_diagonal``. See the module notes for the row/column order and units.
    """
    Gamma, gridMask = _sparseGradientMatrixAmplitudeWeighted(
        lgsWfsParams.validLLMapSupport, amplMask=None, overSampling=2
    )
    resolution = gridMask.shape[0]
    gridDiameter = lgsWfsParams.DSupport
    centre = (resolution - 1) / 2
    to_pixels = 2 * centre / gridDiameter

    if fit is None:
        fit = fitting(dmParams)
    positions = fit.actuator_positions(
        dmParams, resolution, stretch_factor=stretch_factor, gridDiameter=gridDiameter
    )
    act_y, act_x = (np.asarray(v, dtype=float) for v in zip(*positions, strict=True))

    dm_height = float(np.atleast_1d(dmParams.dmHeights)[0])
    directions = lgsAsterismParams.directionVectorLGS
    blocks = []
    for iGs in range(lgsAsterismParams.nLGS):
        x, y = wfs_sample_coordinates(lgsWfsParams, gridMask, iGs)
        if dm_height != 0:
            # Footprint of the LGS beam on a DM conjugated at dm_height.
            z = _calculate_scaled_shifted_coords(
                x, y, directions, iGs, [dm_height], 0, lgsAsterismParams.LGSheight
            )
            x, y = z.real, z.imag
        px = centre + x * to_pixels
        py = centre + y * to_pixels
        influence = fit.double_gaussian_influence(
            px[:, None], py[:, None], act_x[None, :], act_y[None, :], w1, w2, sigma1, sigma2
        )
        blocks.append(Gamma @ influence)

    logger.debug(
        "Model interaction matrix: %d WFS x %d slopes, %d actuators",
        len(blocks),
        blocks[0].shape[0],
        act_x.size,
    )
    if block_diagonal:
        return block_diag(*blocks)
    return np.vstack(blocks)


def parse_parameter(spec):
    """Split a registration parameter specification into ``(name, index)``.

    Parameters
    ----------
    spec : str or tuple
        ``"name"`` (the whole parameter: every WFS together, or both axes), or
        ``"name[i]"``, ``"name[i, j]"``, ``"name[:, j]"`` with NumPy indexing into the
        parameter's array; or a ``(name, index)`` tuple. Examples:
        ``"wfsLensletsRotation[2]"`` (WFS 2), ``"wfsLensletsOffset[0, 1]"`` (x offset of
        WFS 1), ``"wfsLensletsMagnification[:, 1]"`` (isotropic magnification of WFS 1),
        ``"dmShift[1]"`` (y shift), ``"dmRotation"``, ``"dmMagnification"`` (isotropic).

    Returns
    -------
    tuple
        ``(name, index)``, ``index`` being ``None`` for the whole parameter.

    Raises
    ------
    ValueError
        For an unknown name or a malformed specification.
    """
    if isinstance(spec, tuple):
        name, index = spec
    else:
        match = _SPEC.match(str(spec))
        if match is None:
            raise ValueError(f"Malformed parameter specification {spec!r}")
        name, text = match.groups()
        index = None
        if text is not None:
            tokens = [t.strip() for t in text.split(",")]
            if not all(tokens):
                raise ValueError(f"Malformed index in {spec!r}")
            index = tuple(slice(None) if t == ":" else int(t) for t in tokens)
            if len(index) == 1:
                index = index[0]
    if name not in REGISTRATION_PARAMETERS:
        raise ValueError(
            f"Unknown registration parameter {name!r}; expected one of "
            f"{sorted(REGISTRATION_PARAMETERS)}"
        )
    return name, index


def _perturbed(owner, name, index, delta):
    """Return the parameter value with ``delta`` added at ``index`` (a new array)."""
    value = np.array(getattr(owner, name), dtype=float)
    if value.ndim == 0:
        # Scalar parameters (dmRotation) are validated as plain numbers.
        if index is not None:
            raise ValueError(f"{name} is a scalar and takes no index")
        return float(value) + delta
    if index is None:
        return value + delta
    value[index] += delta
    return value


def interaction_matrix_sensitivities(
    lgsWfsParams, dmParams, lgsAsterismParams, parameters, steps=None, **kwargs
):
    """Central finite-difference derivatives of the model interaction matrix.

    Parameters
    ----------
    lgsWfsParams, dmParams, lgsAsterismParams : object
        As for :func:`model_interaction_matrix`. They are perturbed in place one parameter
        at a time and restored, also on error.
    parameters : sequence of str or tuple
        Registration parameters, in the forms accepted by :func:`parse_parameter`.
    steps : float, sequence or dict, optional
        Finite-difference half-steps, in the parameter's own units: one value for all, one
        per parameter, or a dict by parameter name. Defaults to
        :data:`REGISTRATION_PARAMETERS`.
    **kwargs
        Passed to :func:`model_interaction_matrix` (influence-function model,
        ``block_diagonal``).

    Returns
    -------
    numpy.ndarray
        ``S`` with ``S[k] = dD / dp_k``, shape ``(len(parameters),) + D.shape``, in units of
        ``D`` per unit of the parameter (per radian, per fraction of ``DSupport``, per
        pitch, per unit magnification).

    Notes
    -----
    For a measured interaction matrix ``D_meas`` close to the model ``D0``, the
    registration update solves ``vec(D_meas - D0) ~ J dp`` with
    ``J = S.reshape(len(parameters), -1).T``, e.g. with ``numpy.linalg.lstsq``; iterate
    (rebuilding ``D0`` and ``S`` at the new parameters) until it converges.
    """
    parsed = [parse_parameter(p) for p in parameters]
    owners = {"lgsWfsParams": lgsWfsParams, "dmParams": dmParams}

    if steps is None:
        steps = [REGISTRATION_PARAMETERS[name][1] for name, _ in parsed]
    elif isinstance(steps, dict):
        steps = [steps.get(name, REGISTRATION_PARAMETERS[name][1]) for name, _ in parsed]
    elif np.ndim(steps) == 0:
        steps = [float(steps)] * len(parsed)
    if len(steps) != len(parsed):
        raise ValueError(f"{len(steps)} steps given for {len(parsed)} parameters")

    kwargs.setdefault("fit", fitting(dmParams))

    def build():
        return model_interaction_matrix(lgsWfsParams, dmParams, lgsAsterismParams, **kwargs)

    sensitivities = []
    for (name, index), step in zip(parsed, steps, strict=True):
        if not step > 0:
            raise ValueError(f"Finite-difference step for {name} must be positive")
        owner = owners[REGISTRATION_PARAMETERS[name][0]]
        original = np.array(getattr(owner, name), dtype=float)
        original = original if original.ndim else float(original)
        try:
            setattr(owner, name, _perturbed(owner, name, index, step))
            plus = build()
            setattr(owner, name, original)
            setattr(owner, name, _perturbed(owner, name, index, -step))
            minus = build()
        finally:
            setattr(owner, name, original)
        sensitivities.append((plus - minus) / (2 * step))
        logger.debug("Sensitivity to %s[%s] computed with step %g", name, index, step)
    return np.stack(sensitivities)
