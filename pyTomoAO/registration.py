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

Partly illuminated subapertures (opt-in)
----------------------------------------
By default every valid subaperture is treated as fully lit and its slope is the gradient
stencil of ``Gamma``. Given the pupil amplitude (``pupilAmplitude``, a callable ``A(x, y)`` in
the pupil frame, e.g. :class:`PupilAmplitudeMap` or :func:`annular_pupil`),
:func:`model_interaction_matrix` instead uses, for every WFS, the amplitude-weighted mean
gradient over each subaperture (:func:`amplitude_weighted_gradient`), with the pupil seen
through that WFS's registered lenslet grid: shifting, rotating or magnifying a WFS moves the
pupil edge across its subapertures, and the sensitivities include that.
:func:`subaperture_illumination` gives the illuminated fraction of every subaperture of every
WFS (for flux-dependent noise weights, or to choose per-WFS valid sets, which
``validSubapertures`` / ``minIllumination`` then apply as zero rows).
"""

import logging
import re

import numpy as np
import scipy.sparse as sp
from scipy.linalg import block_diag

from pyTomoAO.dm_fitting import fitting
from pyTomoAO.tomographyUtilsCPU import (
    _calculate_scaled_shifted_coords,
    _create_guide_star_grid,
    _rotateWFS,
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


class PupilAmplitudeMap:
    """Pupil amplitude sampled on a regular grid, callable as ``A(x, y)`` in the pupil frame.

    Parameters
    ----------
    amplitude : array_like
        ``(ny, nx)`` map, rows along ``y`` (increasing), columns along ``x``, as displayed with
        ``origin="lower"``.
    pixelScale : float
        Sampling of the map [m].
    origin : (float, float), optional
        Pupil coordinates [m] of the centre of pixel ``[0, 0]``. Default: the map is centred on
        the pupil centre.

    Notes
    -----
    Bilinear interpolation; zero outside the map.
    """

    def __init__(self, amplitude, pixelScale, origin=None):
        a = np.asarray(amplitude, dtype=float)
        if a.ndim != 2:
            raise ValueError("amplitude must be a 2-D map")
        if not pixelScale > 0:
            raise ValueError("pixelScale must be positive")
        ny, nx = a.shape
        h = float(pixelScale)
        if origin is None:
            origin = (-(nx - 1) / 2 * h, -(ny - 1) / 2 * h)
        # One pixel of zeros around the map makes the outside zero and the edges uniform.
        self._a = np.pad(a, 1)
        self._x0, self._y0 = float(origin[0]) - h, float(origin[1]) - h
        self.pixelScale = h

    def __call__(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        ny, nx = self._a.shape
        fx = (x - self._x0) / self.pixelScale
        fy = (y - self._y0) / self.pixelScale
        i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx - i0, fy - j0
        inside = (i0 >= 0) & (j0 >= 0) & (i0 < nx - 1) & (j0 < ny - 1)
        i0, j0 = np.where(inside, i0, 0), np.where(inside, j0, 0)
        a = self._a
        v = (
            a[j0, i0] * (1 - tx) * (1 - ty)
            + a[j0, i0 + 1] * tx * (1 - ty)
            + a[j0 + 1, i0] * (1 - tx) * ty
            + a[j0 + 1, i0 + 1] * tx * ty
        )
        return np.where(inside, v, 0.0)


def annular_pupil(D, obstruction=0.0):
    """Hard-edged annular pupil ``A(x, y)``: 1 for ``obstruction/2 <= r <= D/2``, else 0."""

    def amplitude(x, y):
        r = np.hypot(x, y)
        return ((r <= D / 2) & (r >= obstruction / 2)).astype(float)

    return amplitude


def _registered(lgsWfsParams, iGs, x, y):
    """Pupil coordinates of lenslet-frame points of WFS ``iGs``: scale, rotate, then shift.

    Same transformation as :func:`pyTomoAO.tomographyUtilsCPU._create_guide_star_grid`.
    """
    magnification = _wfs_magnification(lgsWfsParams, lgsWfsParams.nLGS)
    x = x * float(magnification[0, iGs])
    y = y * float(magnification[1, iGs])
    x, y = _rotateWFS(x, y, lgsWfsParams.wfsLensletsRotation[iGs])
    D = lgsWfsParams.DSupport
    return x - lgsWfsParams.wfsLensletsOffset[0, iGs] * D, y - lgsWfsParams.wfsLensletsOffset[
        1, iGs
    ] * D


def _valid_subapertures(lgsWfsParams):
    """Row and column, in the padded support map, of each valid subaperture, column-major."""
    support = np.asarray(lgsWfsParams.validLLMapSupport, dtype=bool)
    cols, rows = np.nonzero(support.T)
    return support.shape[0], rows, cols


def subaperture_illumination(lgsWfsParams, pupilAmplitude, samples=8):
    """Illuminated fraction of every valid subaperture of every WFS.

    Parameters
    ----------
    lgsWfsParams : lgsWfsParameters
        Lenslet geometry and registration (offset, rotation, magnification).
    pupilAmplitude : callable
        ``A(x, y)`` in the pupil frame [m], e.g. :class:`PupilAmplitudeMap`.
    samples : int, optional
        Samples per subaperture side (default 8); the fraction is the mean of ``A`` over the
        ``samples**2`` cell centres of the registered subaperture.

    Returns
    -------
    numpy.ndarray
        ``(nLGS, nValidSubap)``, subapertures column-major as the rows of ``Gamma``. For a
        binary pupil, the illuminated area over the subaperture area; proportional to the
        flux each subaperture receives.
    """
    nL, rows, cols = _valid_subapertures(lgsWfsParams)
    D = lgsWfsParams.DSupport
    d = D / nL
    u = (np.arange(samples) + 0.5) / samples
    xl = -D / 2 + (cols[:, None, None] + u[None, None, :]) * d
    yl = -D / 2 + (rows[:, None, None] + u[None, :, None]) * d
    xl, yl = np.broadcast_arrays(xl, yl)
    out = np.empty((lgsWfsParams.nLGS, rows.size))
    for iGs in range(lgsWfsParams.nLGS):
        xp, yp = _registered(lgsWfsParams, iGs, xl, yl)
        out[iGs] = np.asarray(pupilAmplitude(xp, yp), dtype=float).mean(axis=(1, 2))
    return out


def amplitude_weighted_gradient(
    lgsWfsParams,
    iGs,
    pupilAmplitude=None,
    overSampling=2,
    samples=4,
    minIllumination=0.0,
    validMask=None,
):
    """Gradient operator of one WFS with amplitude-weighted slopes for partly lit subapertures.

    Each subaperture is split into ``overSampling**2`` cells of the oversampled grid. A cell's
    gradient is the Fried difference of its four corners and its weight the mean pupil
    amplitude over ``samples**2`` points of the cell, seen through the WFS's registered
    lenslet grid. A subaperture's slope is the weighted mean of its cells' gradients, in
    ``Gamma``'s units (phase difference across a subaperture). With uniform weights and
    ``overSampling=2`` this is exactly ``Gamma``'s 3 x 3 trapezoid stencil.

    Parameters
    ----------
    lgsWfsParams : lgsWfsParameters
        Lenslet geometry and registration.
    iGs : int
        WFS index.
    pupilAmplitude : callable, optional
        ``A(x, y)`` in the pupil frame; ``None`` for uniform weights.
    overSampling : int, optional
        Grid points per subaperture side minus one (default 2, ``Gamma``'s grid).
    samples : int, optional
        Amplitude samples per cell side (default 4).
    minIllumination : float, optional
        Subapertures whose illuminated fraction is below this give zero rows (default 0:
        only unlit ones).
    validMask : array_like of bool, optional
        ``(nValidSubap,)``: per-WFS valid set; ``False`` gives zero rows.

    Returns
    -------
    Gamma : scipy.sparse.csr_matrix
        ``(2 * nValidSubap, gridMask.sum())``, X rows then Y rows, subapertures column-major,
        columns = ``gridMask`` points in row-major order.
    gridMask : numpy.ndarray
        ``(n, n)`` with ``n = overSampling * nSupport + 1``: corners of the valid subapertures.
    illumination : numpy.ndarray
        ``(nValidSubap,)`` mean amplitude over each subaperture.
    """
    k = int(overSampling)
    if k < 1:
        raise ValueError("overSampling must be a positive integer")
    nL, rows, cols = _valid_subapertures(lgsWfsParams)
    nv = rows.size
    D = lgsWfsParams.DSupport
    nMap = k * nL + 1
    a, b = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    R = k * rows[:, None, None] + a[None]  # cell row (y) index, (nv, k, k)
    Cc = k * cols[:, None, None] + b[None]  # cell column (x) index
    if pupilAmplitude is None:
        w = np.ones(R.shape)
    else:
        h = D / (nMap - 1)
        u = (np.arange(samples) + 0.5) / samples
        xl = -D / 2 + (Cc[..., None, None] + u[None, None, None, None, :]) * h
        yl = -D / 2 + (R[..., None, None] + u[None, None, None, :, None]) * h
        xl, yl = np.broadcast_arrays(xl, yl)
        xp, yp = _registered(lgsWfsParams, iGs, xl, yl)
        w = np.asarray(pupilAmplitude(xp, yp), dtype=float).mean(axis=(-2, -1))
    illumination = w.mean(axis=(1, 2))
    wsum = w.sum(axis=(1, 2))
    keep = (wsum > 0) & (illumination >= minIllumination)
    if validMask is not None:
        keep &= np.asarray(validMask, dtype=bool)
    wn = np.where(keep[:, None, None], w / np.where(wsum > 0, wsum, 1)[:, None, None], 0.0) * (
        k / 2
    )

    def p(r, c):
        return (r * nMap + c).ravel()

    s = np.repeat(np.arange(nv), k * k)
    wv = wn.ravel()
    tl, tr, bl, br = p(R, Cc), p(R, Cc + 1), p(R + 1, Cc), p(R + 1, Cc + 1)
    row_x = np.tile(s, 4)
    col_x = np.concatenate([tr, br, tl, bl])
    val_x = np.concatenate([wv, wv, -wv, -wv])
    col_y = np.concatenate([bl, br, tl, tr])
    G = sp.coo_matrix(
        (
            np.concatenate([val_x, val_x]),
            (np.concatenate([row_x, row_x + nv]), np.concatenate([col_x, col_y])),
        ),
        shape=(2 * nv, nMap * nMap),
    ).tocsr()
    gridMask = np.zeros((nMap, nMap), dtype=bool)
    rr = k * rows[:, None, None] + np.arange(k + 1)[None, :, None]
    cc = k * cols[:, None, None] + np.arange(k + 1)[None, None, :]
    gridMask[np.broadcast_arrays(rr, cc)] = True
    return G[:, gridMask.ravel()], gridMask, illumination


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
    pupilAmplitude=None,
    overSampling=2,
    illuminationSamples=4,
    minIllumination=0.0,
    validSubapertures=None,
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
    pupilAmplitude : callable, optional
        ``A(x, y)`` in the pupil frame (e.g. :class:`PupilAmplitudeMap`). Given, each WFS's
        slopes are the amplitude-weighted mean gradients over its registered subapertures
        (:func:`amplitude_weighted_gradient`), so partly lit edge subapertures and their
        change under the WFS registration are modelled. Default: every valid subaperture
        fully lit (``Gamma``).
    overSampling : int, optional
        Grid points per subaperture side minus one for the weighted operator (default 2,
        ``Gamma``'s grid; 4 resolves the illuminated part of a subaperture better). The
        influence functions keep their physical size whatever the sampling.
    illuminationSamples : int, optional
        Amplitude samples per cell side (default 4).
    minIllumination : float, optional
        Zero rows for subapertures lit below this fraction, per WFS (default 0).
    validSubapertures : array_like of bool, optional
        ``(nLGS, nValidSubap)`` per-WFS valid sets; ``False`` gives zero rows, so the row
        layout stays that of ``Gamma``. ``validLLMap`` can then be the union of the sets.

    Returns
    -------
    numpy.ndarray
        ``(nLGS * 2 * nValidSubap, nAct)``, or ``(nLGS * 2 * nValidSubap, nLGS * nAct)``
        with ``block_diagonal``. See the module notes for the row/column order and units.
        With none of the last five arguments set, the result is unchanged from earlier
        releases.
    """
    weighted = (
        pupilAmplitude is not None
        or validSubapertures is not None
        or int(overSampling) != 2
        or minIllumination > 0
    )
    if validSubapertures is not None:
        validSubapertures = np.asarray(validSubapertures, dtype=bool)
        nv = int(np.count_nonzero(lgsWfsParams.validLLMapSupport))
        if validSubapertures.shape != (lgsAsterismParams.nLGS, nv):
            raise ValueError(
                f"validSubapertures must be (nLGS, nValidSubap) = ({lgsAsterismParams.nLGS}, "
                f"{nv}), got {validSubapertures.shape}"
            )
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
        if weighted:
            G_i, mask_i, _ = amplitude_weighted_gradient(
                lgsWfsParams,
                iGs,
                pupilAmplitude=pupilAmplitude,
                overSampling=overSampling,
                samples=illuminationSamples,
                minIllumination=minIllumination,
                validMask=None if validSubapertures is None else validSubapertures[iGs],
            )
            x, y = wfs_sample_coordinates(lgsWfsParams, mask_i, iGs)
        else:
            G_i = Gamma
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
        blocks.append(G_i @ influence)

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
