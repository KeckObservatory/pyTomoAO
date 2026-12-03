# Registration

The model-based reconstructor assumes it knows where every lenslet and every actuator sits on
the pupil. pyTomoAO describes the misregistration of each LGS WFS and of the DM with a few
parameters, uses them when it builds the reconstructor and the fitting step, and can produce
the synthetic interaction matrix those parameters imply — together with its derivatives, so
that the parameters can be measured on sky by fitting a measured interaction matrix
(SPRINT-style) and the reconstructor rebuilt with them.

## Coordinates

Everything is expressed in the frame of
{py:meth}`~pyTomoAO.reconstructor.tomographicReconstructor.grid_coordinates`: metres on the
pupil, origin at the pupil centre (the centre of the padded lenslet support), `x` along the
columns of the maps and `y` along their rows. Rotations are counter-clockwise in this frame,
i.e. as displayed with `origin="lower"`: `x' = x cos θ − y sin θ`, `y' = x sin θ + y cos θ`.

## Parameters

| Key | Section | Shape | Unit | Meaning |
| --- | --- | --- | --- | --- |
| `wfsLensletsMagnification` | `lgs_wfs_parameters` | `nLGS` or 2 × `nLGS` | — | scale of the lenslet grid on the pupil (positions and subaperture size) |
| `wfsLensletsRotation` | `lgs_wfs_parameters` | `nLGS` | rad | counter-clockwise rotation of the lenslet grid |
| `wfsLensletsOffset` | `lgs_wfs_parameters` | 2 × `nLGS` | fraction of `DSupport` | lenslet grid moves by `−offset × DSupport` |
| `dmMagnification` | `dm_parameters` | scalar or 2 | — | scale of the actuator positions |
| `dmRotation` | `dm_parameters` | scalar | rad | counter-clockwise rotation of the actuators |
| `dmShift` | `dm_parameters` | 2 | actuator pitches | actuators move by `+shift × pitch` |
| `actuatorCoordinates` | `dm_parameters` | 2 × `nAct` | m | explicit actuator layout instead of the square grid |

Both the WFS and the DM registration are applied in the same order — **scale** (along the
sensor's or mirror's own axes), **rotate** (about the pupil centre), then **shift** (in the
pupil frame):

$$
\mathbf{p}_\mathrm{WFS} = R(\theta_k)\, M_k\, \mathbf{p} - \mathbf{o}_k\, D_\mathrm{Support},
\qquad
\mathbf{a}_\mathrm{DM} = R(\theta)\, M\, \mathbf{a} + p\, \mathbf{s}.
$$

Note the opposite signs of the two shifts: a positive `wfsLensletsOffset` moves the lenslets
towards −x/−y (it was defined as the pupil's position on the lenslets), a positive `dmShift`
moves the actuators towards +x/+y. `wfsLensletsOffset` is a fraction of `DSupport`, the
padded lenslet support `D (nLenslet + 4) / nLenslet`, so one subaperture is
`1 / (nLenslet + 4)`. The DM pitch is the spacing of the square grid as placed on the
reconstruction grid (including the fitting's `stretch_factor`), or `dmPitch[0]` for an
explicit layout.

A WFS magnification scales the subapertures with their positions: the gradient stencil
spans the magnified subaperture. Slopes stay in the gradient operator's units (phase
difference across a subaperture), which is what a Shack–Hartmann measures in pixels; see
the note in {doc}`configuration` if your slopes are on-sky angles.

With every parameter at its default the reconstructor, the influence functions and `FR` are
bit-identical to those of earlier releases.

## Building a reconstructor with a registration

Set the parameters in the YAML file, or on the parameter objects before building:

```python
import numpy as np
from pyTomoAO import tomographicReconstructor

rec = tomographicReconstructor("strata.yaml")
rec.lgsWfsParams.wfsLensletsRotation = np.deg2rad([0.10, -0.05, 0.02, 0.0])
rec.lgsWfsParams.wfsLensletsOffset = [[0.002, 0, 0, -0.001], [0, 0.001, 0, 0]]
rec.lgsWfsParams.wfsLensletsMagnification = [1.0, 1.003, 0.998, 1.0]
rec.dmParams.dmShift = [0.12, -0.05]  # pitches
rec.dmParams.dmRotation = np.deg2rad(0.3)
rec.dmParams.dmMagnification = 1.002

rec.build_reconstructor()  # WFS registration enters Cxx and Cox
FR = rec.assemble_reconstructor_and_fitting()  # DM registration enters the fitting
```

## The model interaction matrix

{py:meth}`~pyTomoAO.reconstructor.tomographicReconstructor.model_interaction_matrix` returns
the synthetic interaction matrix `D` of the current geometry, registration included:

```python
D = rec.model_interaction_matrix()  # (nLGS * 2 * nValidSubap, nAct)
```

- Rows are the slopes in the reconstructor's order — per WFS all x then all y slopes, valid
  subapertures column-major, WFS blocks in LGS order — i.e. the rows of `rec.Gamma`.
- Columns are the actuators in the order of `FR`'s rows.
- Each WFS sees the DM at its conjugation altitude `dmHeights[0]`, with the cone
  compression and off-axis shift used for turbulent layers (none at altitude 0).
- The influence functions are those of the fitting step: pass the same `stretch_factor`,
  `sigma1` and `sigma2` as to `assemble_reconstructor_and_fitting` if you changed them.
  With a perfect registration, `D` equals `Gamma` applied to the fitted influence functions.
- Units: phase difference across a subaperture per unit command, for the fitting's
  normalised influence functions. A measured interaction matrix differs by the optical gain
  and the slope/command units; fit a gain or normalise both before comparing.
- `block_diagonal=True` returns one copy of the actuators per WFS, the layout
  `build_reconstructor(IM=...)` expects.

## Partly illuminated subapertures

By default the model treats every valid subaperture as fully lit and takes its slope from
`Gamma`'s 3 × 3 stencil. Edge subapertures, and those crossed by a central obscuration or
spiders, are not: their slope is the amplitude-weighted mean gradient over the lit part, and
which part is lit moves when the WFS is shifted, rotated or magnified on the pupil. That is
where a shift or a rotation shows most, so a fit that uses them needs the pupil. (The
`amplMask` of the gradient operator does not help here: it is an all-or-nothing gate per
lenslet.)

Pass the pupil amplitude to opt in:

```python
from pyTomoAO.registration import PupilAmplitudeMap

pupil = PupilAmplitudeMap(amplitude, pixelScale)    # (ny, nx) map, rows along y, metres
illum = rec.subaperture_illumination(pupil)         # (nLGS, nValidSubap), lit fraction
valid = illum >= 0.3                                 # per-WFS valid sets, e.g. the RTC's cut
D = rec.model_interaction_matrix(pupilAmplitude=pupil, overSampling=4,
                                 validSubapertures=valid)
S = rec.interaction_matrix_sensitivities(params, pupilAmplitude=pupil, overSampling=4,
                                         validSubapertures=valid)
```

- `pupilAmplitude` is any callable `A(x, y)` in the pupil frame (metres). `PupilAmplitudeMap`
  interpolates a sampled map bilinearly (zero outside); `annular_pupil(D, obstruction)` is a
  hard-edged annulus for tests.
- Each subaperture is split into `overSampling²` cells of the oversampled grid. A cell's
  gradient is the difference across its four corners, its weight the mean amplitude over
  `illuminationSamples²` points of the cell seen through the WFS's registered lenslet grid,
  and the slope is the weighted mean, in `Gamma`'s units. With a uniform pupil and
  `overSampling=2` this is `Gamma` exactly. `overSampling=4` resolves the lit part of a
  subaperture better; the influence functions keep their physical size.
- The sensitivities see the pupil edge move: a WFS shift changes both where the phase is
  sampled and how its edge subapertures are weighted.
- `subaperture_illumination` (also `pyTomoAO.registration.subaperture_illumination`) is the lit
  fraction of each subaperture of each WFS: proportional to its flux, so photon-noise
  variances scale as its inverse when weighting a fit.
- `validSubapertures` (per-WFS boolean sets) and `minIllumination` give zero rows for
  subapertures that a WFS does not use, keeping `Gamma`'s row layout; `validLLMap` can be the
  union of the sets. Simulators and RTCs often drop subapertures below an illumination
  threshold per sensor (MAOS: `powfs.saat`), and a misregistered WFS crosses it.
- Without these arguments the model interaction matrix is unchanged.

## Sensitivities and a registration fit

{py:meth}`~pyTomoAO.reconstructor.tomographicReconstructor.interaction_matrix_sensitivities`
returns central finite-difference derivatives `dD/dp` for a list of parameters, named as in
the configuration with an optional NumPy index:

```python
params = [
    "dmShift[0]", "dmShift[1]", "dmRotation", "dmMagnification",
    "wfsLensletsRotation[1]",          # WFS 1
    "wfsLensletsOffset[0, 2]",         # x offset of WFS 2
    "wfsLensletsMagnification[:, 3]",  # isotropic magnification of WFS 3
]
S = rec.interaction_matrix_sensitivities(params)  # (len(params),) + D.shape
```

The parameter objects are perturbed one parameter at a time and restored. Default steps
move the points by ~1e-4–1e-3 grid pixels; override them with `steps=` (one value, one per
parameter, or a dict by name). A Gauss–Newton fit of a measured interaction matrix then
reads:

```python
for _ in range(5):
    D0 = rec.model_interaction_matrix()
    S = rec.interaction_matrix_sensitivities(params)
    J = S.reshape(len(params), -1).T
    dp = np.linalg.lstsq(J, (D_measured - D0).ravel(), rcond=None)[0]
    # ... add dp to the parameters (see pyTomoAO.registration.parse_parameter), stop
    # when it is small, then rebuild the reconstructor and FR.
```

The functions behind these methods live in {py:mod}`pyTomoAO.registration` and take the
parameter objects directly.
