# Receiver wavefront-sensor model

## Source and coordinate contract

The integration consumes `ChannelResult.field`, `x_m` and the center wavelength,
or one completed Studio export. Broadband exports must provide
`final_center_amplitude.npy`; spectral RMS amplitude is never paired with a
single-wavelength phase. An ensemble mean phase is not a coherent realization.
Source metadata, seed and settings are retained in comparison exports.

All numerical axes are in metres and arrays use `[y, x]`. Hardware settings carry
units in their field names. Propagation includes the physical receiver wavefront
curvature; neither telescope scaling nor scoring removes that curvature.

## Receiver telescope

For positive transverse magnification `M = sensor length / receiver length`,

`U_sensor(x, y) = U_receiver(x/M, y/M) / M`.

The factor `1/M` preserves integrated power for an ideal unclipped two-dimensional
relay. The implementation interpolates the complex real and imaginary parts,
uses zero outside the receiver simulation window, and applies a circular objective
stop. Interpolation and finite pupil resolution introduce numerical loss; native
aperture power and sampled power are reported separately. No implicit refocus,
beam recentering, phase correction or loss renormalization is applied.

Both sensors share the same geometrically scaled complex pupil and the same MLA
pitch, MLA focal length and detector dimensions. The computational pupil span is
the physical detector width `camera_pixels × pixel_pitch`. Its objective stop is
circular; the detector is square. The fit helper contains 99.5% of the original
on-axis receiver power inside a chosen fraction of the smallest of:

- circular objective diameter;
- physical detector width;
- plenoptic pupil-image window `MLA pitch × objective focal / MLA focal`.

The last condition ensures the reimaged pupil can fit within one plenoptic lenslet.
This conservative common geometry makes the comparison fair; it does not independently
maximize each sensor's aperture. Magnification and maximum are visible/editable.

## Plenoptic sensor

The existing `plenoptic_studio.optics.OpticalModel` inverse and coherent propagator
are reused. The adapter replaces synthetic Zernike input generation with the
actual complex receiver field, and uses an explicit detector size without silently
changing the camera extent. The original vendored package is unmodified.

Geometry follows the upstream model: pupil — `f_o` — objective — `f_o + f_l` — MLA
— `f_l` — detector. A matrix Fourier transform maps the pupil through the objective;
Fresnel transfer functions propagate to the physical MLA and then the detector.
The lenslet mask is a periodic array of ideal quadratic phases. Pixel flux uses
midpoint area quadrature. The propagation FFT has a finite periodic window.

The inverse fits the detector intensity with 20 nonpiston Zernike coefficients,
using the calibrated input amplitude, known hardware and wavelength. Starting
points are derived from the detector (centroids and predefined zero/defocus seeds).
No truth phase or generating coefficients enter reconstruction. The integrated
inverse does not fit vortex charge. Turbulent singularities remain a model limitation.

Upstream reference: C. Wu, J. Ko and C. C. Davis, *Determining the phase and
amplitude distortion of a wavefront using a plenoptic sensor*, JOSA A 32, 964–978 (2015),
[DOI: 10.1364/JOSAA.32.000964](https://doi.org/10.1364/JOSAA.32.000964).
Consult the upstream repository for its detailed optical derivation and validation.

## Shack–Hartmann sensor

The same MLA is placed directly in the pupil. Each lenslet produces a local
Fraunhofer spot sampled at physical detector pixel centers. Reference-subtracted
intensity centroids measure local slopes. For an infinite detector window the
usual conversion is:

`d(phi)/dx = (2π / wavelength) × centroid_shift_x / f_MLA`, and likewise for y.

The reference is computed from the calibrated pupil amplitude with zero phase.
For the finite detector cells used here, the model computes an analytic 2 × 2
centroid-response matrix from known infinitesimal x/y phase ramps on that same
amplitude calibration. Solving this matrix against the measured centroid shift
corrects the small-signal gain and x/y coupling introduced by truncated focal
spots. The generating phase is never supplied to this calibration. A cell is
excluded if its weakest response is below 5% of the ideal response or the
response condition number exceeds 100. Per-cell gain singular values are exported.

Calibrated slopes are fitted to intensity-weighted, lenslet-averaged Zernike
gradients using weighted least squares. Gradients are evaluated on the polynomial
basis before applying aperture masks, avoiding artificial edge derivatives.

Incomplete edge cells, insufficiently sampled cells, very weak cells and spots
with excessive rim energy are excluded. Rank, condition number, valid lenslet
count, measured pupil power and slope residual are reported. The gain correction
is linearized at zero phase; strong slopes and phase variation within a lenslet
can still cause nonlinear centroid bias. Diffraction tails in neighboring cells and coherent
interference between lenslets are not included; strong spot overlap requires
a more complete camera model or experimental calibration.

## Phase and RMS evaluation

The mask uses native receiver intensity above 0.1% of its peak and the shared
transmitted aperture/window. Reconstructed modal coefficients are evaluated
directly on this **original receiver grid**, using the telescope coordinate mapping.
This retains unresolved high-order error that would be hidden by comparing only
downsampled sensor maps. Plots show the sampled sensor grid and are labeled accordingly.

For conventional RMS, the wrapped reference is unwrapped over a connected masked
graph and all available neighbor edges are checked for consistency. If the support
is disconnected or contains nonzero loop residues, conventional RMS and OPD RMS are
unavailable. A graph-consistent unwrap does not prove the original simulation was
Nyquist sampled; near-π phase steps are separately flagged.

The residual removes one mean piston only. Phase RMS is the square root of the
equal-area mean squared residual, in radians. OPD RMS in nm is
`phase_RMS × wavelength / (2π) × 10^9`. No sign, amplitude, tilt or defocus fitting
is applied. Wrapped RMS uses the circular-mean global piston and principal-value
phase differences; it is a distinct metric and can conceal integer-wave errors.
Power transmission and native support coverage must accompany either RMS.

## Automated design scope

The GUI tests up to 19 candidates, starting with the current hardware at the
manual **Fit beam** scale (80% nominal fill). It then tests six variants at
128 pupil samples per side: current optics, 1.5× objective focal length, 0.75×
MLA focal length, 1.25× MLA pitch, 0.5× MLA focal length, and the combined 1.25×
pitch / 0.5× focal length. Each variant uses 70%, 80% and 90% nominal beam fill.
Duplicate configurations are removed (18 candidates if the initial pupil grid
is already 128). Each candidate uses common hardware and scale for both sensors.
The telescope scale is bounded by the user-entered maximum. Camera pixel pitch,
detector size and reconstruction budget remain as entered. The default inverse
budget is 75 evaluations. The best eligible mean RMS cannot exceed the baseline's
score when that baseline is eligible; individual sensors may trade performance.

The objective is the arithmetic mean of the two conventional native-grid phase
RMS values. Evaluation uses simulated ground truth; reconstruction itself remains
measurement-based. Candidates require at least 99% native illuminated support,
98% transmitted power, full observable modal rank, inverse condition below 1e8,
convergence (or a numerical exact image fit), at least 90% SH measured pupil power,
and no detector power overcount above 5%. Additional gates reject resampling
power changes above 5%, more than 0.1% of native phase edges above 0.8π, aliased
objective Fourier sampling, and more than 1% detector power in the outer five
pixels. These are diagnostic thresholds, not a proof of numerical convergence.
All candidates, hardware, RMS values, sampling diagnostics and rejection reasons
remain inspectable. If none qualify, current controls and previous results remain.

This is a bounded design experiment for one realization, not a global optimizer.
Use independent turbulence seeds, multiple wavelengths/noise levels and sampling
convergence studies before choosing real hardware. Current images are noiseless;
photon/read noise, detector saturation, aberrated lenses and alignment tolerances
are not simulated.

The 1 km / 25.4 mm beam benchmark uses five logarithmically spaced strengths from
`Cn2=1e-15` to `1e-13 m^(-2/3)` and three seeds at 1550 nm. The beam diameter is
the launch Gaussian 1/e² intensity diameter, with flat launch phase; it expands
by diffraction along the channel. Continuous phase RMS is unavailable when
the illuminated phase graph contains residues or disconnected components.
Wrapped RMS is still reported separately and must not be interpreted as a
successful continuous wavefront reconstruction. The 20-mode model and finite
sensor windows limit strong-turbulence recovery. See the benchmark report for
measured failures as well as successful cases.

## Files and attribution

- `wfs_core.py`: source loading, geometry, metrics, design search and export.
- `wfs_models.py`: arbitrary-pupil plenoptic adapter and Shack–Hartmann model.
- `wavefront_gui.py`, `wfs_dialog.py`: original GUI extension and sensor dialog.
- `wavefront_demo.py`: reproducible phase-screen experiment without GUI.
- `tests/`: physical scaling, inverse/metric integrity, loading, optimization and export checks.

The phase-screen repository is CC0. The vendored plenoptic package is MIT;
its copyright and license are retained in `third_party/PLENOPTIC_LICENSE`.
See `UPSTREAM_SOURCES.json` for exact source revisions.
