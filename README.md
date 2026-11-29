# Phase-Screen Wavefront Studio

**A Python desktop simulator for atmospheric laser propagation, plenoptic wavefront
sensing, and Shack–Hartmann reconstruction.** Propagate a complex beam through
randomized phase screens, relay the distorted receiver field through an ideal
geometric telescope, and compare both reconstructed wavefronts with ground truth.

The project extends [Phase-Screen-Code](https://github.com/WuUMD2018/Phase-Screen-Code)
and reuses the coherent optical model from
[Plenoptic-Sensor-in-Python](https://github.com/WuUMD2018/Plenoptic-Sensor-in-Python).
Original propagation modules and Git history are preserved. Source revisions and
licenses are recorded in [UPSTREAM_SOURCES.json](UPSTREAM_SOURCES.json).

[Install and launch](#install-and-launch-the-integrated-gui) ·
[1 km / 1 inch example](#set-up-a-1-km-path-with-a-1-inch-beam) ·
[Sensor workflow](#sample-and-reconstruct-the-receiver-wavefront) ·
[Model assumptions](docs/SENSOR_MODELS.md) ·
[Static documentation source](docs/index.html)

## Install and launch the integrated GUI

Use **Python 3.10 or newer with Tkinter**. Internet access is needed for the initial
dependency installation. No account, external service, GPU, or browser is required
to run the desktop simulator after installation.

Download and extract the repository ZIP, or clone it:

```bash
git clone https://github.com/WuUMD2018/Phase-Screen-Wavefront-Studio.git
cd Phase-Screen-Wavefront-Studio
```

### Windows

Double-click [run_wavefront_studio.bat](run_wavefront_studio.bat). The launcher
creates `.venv`, installs missing numerical dependencies, and opens the integrated
GUI. To perform those steps explicitly from PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-wfs.txt
.\.venv\Scripts\python.exe wavefront_gui.py
```

### macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-wfs.txt
.venv/bin/python wavefront_gui.py
```

Run `python -m tkinter` (or `python3 -m tkinter`) to check Tk availability. If the
module is missing, install the Tk component for your Python distribution. The
integrated application uses **Tk**, NumPy, SciPy, Matplotlib, Pillow, and threadpoolctl.
PySide6 is needed only to launch the preserved upstream `plenoptic_studio` Qt app.

Launch **`wavefront_gui.py`** for the integrated simulator. The original `gui.py`
still opens the propagation-only interface and does not have the sensor button.

## Set up a 1 km path with a 1 inch beam

The beam-size control is the **initial 1/e² intensity diameter**, in centimetres.
One inch is **25.4 mm = 2.54 cm**; its Gaussian waist radius is **0.0127 m**.
Do not enter 2.54 as a radius in the propagation API.

| Main GUI control | Value | Slider |
| --- | --- | --- |
| Center wavelength (nm) | `1550` | Direct entry |
| Maximum FWHM (nm) | `0` | Zero selects monochromatic propagation |
| Propagation distance (m) | `1000` | `100%` |
| Input beam diameter (cm) | `2.54` | `100%` |
| Phase screens (count) | `10` | `100%` |
| Cn² (m⁻²ᐟ³) | `1e-15` initially | `100%`; select **Cn²** input |
| Beam grid (samples per side) | `256` | `100%` |
| Realizations (count) | `1` | `100%` |
| Turbulence mode | **Normal** | Do not apply Advanced settings |

Normal mode uses the isotropic modified-atmosphere spectrum with exponent 11/3,
inner scale **10 mm**, and outer scale **30 m** (30,000 mm). If Advanced settings
are active, open **Advanced…** and choose **Apply Normal Setting**.

Click **Simulate**, wait for completion, and inspect **Details** before sampling
a sensor. Repeat the experiment with Cn² set to `1e-15`, approximately `3.162e-15`,
`1e-14`, approximately `3.162e-14`, and `1e-13 m^(-2/3)`, keeping its slider at
100%. These are the five logarithmically spaced strengths used by the benchmark;
its script uses the unrounded values.

The integrated GUI inherits the original simulator's default values; the table
above is an explicit example to enter. Interactive realizations use fresh random
seeds, so these entries match the physical and numerical setup without reproducing
the benchmark's exact fields. Use the headless benchmark with recorded seeds
42, 43, and 44 for a reproducible comparison.

<!-- BENCHMARK_RESULTS_START -->
### Measured turbulence sweep

The completed sweep contains **15 cases**: five strengths × seeds **42, 43, 44**,
using the 1 km / 1 inch setup, a 256 × 256 propagation grid, ten screens, and
75 inverse evaluations. PL = plenoptic; SH = Shack–Hartmann. Values are medians
of available continuous phase RMS on the native receiver grid, with piston removed.

| Cn² (m⁻²ᐟ³) | Manual PL / SH RMS (rad) | Auto PL / SH RMS (rad) | Continuous reference | Manual eligible | Auto eligible |
| --- | --- | --- | --- | --- | --- |
| 1e-15 | 0.086 / 0.274 | 0.079 / 0.127 | 3/3 | 3/3 | 3/3 |
| 3.16e-15 | 0.176 / 0.293 | 0.159 / 0.201 | 3/3 | 3/3 | 3/3 |
| 1e-14 | 1.429 / 0.558 | 1.405 / 0.521 | 2/3 | 2/3 | 2/3 |
| 3.16e-14 | 3.090 / 4.056 | 3.282 / 0.885 | 2/3 | 0/3 | 2/3 |
| 1e-13 | — / — | — / — | 0/3 | 0/3 | 0/3 |

A dash means **unavailable**, not zero error. Read the medians with their counts:
manual estimates can have a continuous reference while failing the joint quality
gates; automatic medians include only eligible designs. The populations can differ.
The automatic search found an eligible design in **10 of 15** cases. At
`Cn² = 1e-13 m^(-2/3)`, all three continuous references were unavailable and all
three searches rejected their candidates.

The search variants refine the pupil from 96 to 128 samples, so improvements
combine hardware changes and numerical sampling. Results do not establish reliable
reconstruction throughout strong turbulence or a universal hardware design.

![Phase RMS across five turbulence strengths, with seed ranges, missing continuous scores, and eligible design counts](docs/assets/phase_rms_sweep.png)

Read the [full benchmark report](docs/TURBULENCE_BENCHMARK.md) for zero-turbulence
controls, grid/screen sensitivity, and the mixed results of applying a frozen
design to other seeds. Inspect the [compact numerical summary](sensor_validation/turbulence_1km/summary.json)
or download the [complete benchmark data ZIP](sensor_validation/turbulence_1km/benchmark_data.zip)
for settings, source fingerprints, every candidate, and retained warnings.

<!-- BENCHMARK_RESULTS_END -->

## Sample and reconstruct the receiver wavefront

1. Click **Sample with wavefront sensor…** in the receiver-results footer. The
   dialog captures the currently selected completed realization. The source label
   identifies it; even when the main display is on **Average**, sensing uses an
   actual realization, not an averaged complex field.
2. Select **Plenoptic** or **Shack–Hartmann**. Configure the shared hardware using
   the controls below. The objective focal length affects the plenoptic geometry;
   Shack–Hartmann places the shared MLA directly in the pupil.
3. Click **Fit beam to shared window**, or enter a **Maximum magnification M** and
   move the **1–100%** slider. `M = sensor length / receiver length`, so `M < 1`
   compresses the beam. Both sensors receive the same scaled complex field.
4. Set the optimizer budget, then click **Sample selected sensor** or **Compare
   both sensors**. The worker runs in the background; **Cancel** stops it between
   numerical operations. Scroll the left controls on smaller screens.
5. Select a sensor row or radio button to inspect its detector image, ground-truth
   phase, piston-aligned reconstruction, and residual. Read the RMS table together
   with **Diagnostics / assumptions**, especially power capture and support coverage.
6. Use **Automated design** to compare up to 19 hardware/scale candidates, including
   the current hardware at the manual 80% beam fit. The best
   eligible candidate is applied to the controls. Inspect every score and rejection
   reason in **Automated design candidates**. If all candidates are rejected,
   the existing settings and any previous completed result are retained.
7. Click **Export comparison…** to save settings, diagnostics, arrays, and plots
   in a ZIP. Exported data retain the configuration used for acquisition, even if
   controls have since been edited.

| Sensor control | Initial value | Meaning |
| --- | --- | --- |
| Objective / pupil diameter | `1.2 mm` | Shared circular entrance stop |
| Objective focal length | `80 mm` | Plenoptic objective |
| MLA pitch | `150 µm` | Shared lenslet spacing |
| MLA focal length | `5 mm` | Shared lenslet focal length |
| Camera pixel pitch | `5 µm` | Physical detector sampling |
| Camera samples per side | `256` | Even integer from 64 to 384 |
| Pupil samples per side | `96` | Even integer from 32 to 128 |
| Optimizer evaluations | `75` | Integer from 1 to 100; increase if the inverse does not converge |

The fit helper uses 99.5% of on-axis receiver power and initially targets 80% of
the smallest common observable diameter. It considers the objective aperture,
detector width, and plenoptic pupil-image window. Geometric fitting does not certify
adequate diffraction sampling or successful reconstruction.

## Read the RMS results

Both inverses use detector measurements and a **calibrated pupil-amplitude prior**;
neither receives ground-truth phase or generating phase coefficients. Both fit 20
nonpiston Zernike modes. Arbitrary turbulence is propagated without projecting the
input into those modes, so unresolved high-order distortion contributes to error.

| Reported quantity | Interpretation |
| --- | --- |
| RMS (rad) | Equal-area phase error on the **original receiver grid**, over the common illuminated and transmitted support; only piston is removed |
| Wrapped RMS (rad) | Circular piston-aligned principal-value error; a separate metric that can conceal integer-wave errors |
| OPD RMS (nm) | `phase RMS × wavelength / (2π)`, converted to nanometres |
| Coverage / captured power | How much native illuminated support / optical power the sensor geometry retains |

The phase maps show the sampled sensor grid; the numerical RMS is evaluated on the
native receiver grid. Tilt and defocus remain in the error. An unavailable unwrapped
RMS is displayed as a dash: disconnected illumination, vortices, or inconsistent
phase loops prevent a unique continuous reference in this model.
The reference includes deterministic Gaussian diffraction curvature as well as
atmospheric distortion, so the comparison measures the full receiver wavefront.

This is a noiseless, ideal-lens simulation. Plenoptic propagation uses coherent
scalar paraxial diffraction. Shack–Hartmann uses independent lenslet focal spots
and finite detector cells; inter-lenslet interference and cross-cell leakage are
not included. Automated design scores simulated ground truth for one realization,
subject to coverage, sampling, convergence, and observability checks. It reports
the **best eligible tested configuration**, not a global optimum or an experimental
hardware recommendation. Read [the sensor model notes](docs/SENSOR_MODELS.md) before
interpreting strong-turbulence results. Large RMS, nonconvergence, and a missing
continuous-phase reference are meaningful possible outcomes under strong turbulence;
retain the warnings and rejected candidates instead of presenting an unreliable score
as a successful reconstruction.

## Reproducible headless experiment

With the project environment activated, or with its Python executable substituted
for `python`, run:

```bash
python wavefront_demo.py --output results/demo --seed 42 --distance 1000 --beam-diameter-mm 25.4 --wavelength-nm 1550 --screens 10 --max-nfev 75
python wavefront_demo.py --output results/design --seed 42 --design --max-nfev 75
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

The command propagates an actual seeded field through the original engine, samples
both sensors, and writes `receiver.npz`, `metrics.json`, and `comparison.zip`. Check
`python wavefront_demo.py --help` for supported physical parameters. The command-line
defaults are 1 km, a 25.4 mm 1/e² intensity diameter, 1550 nm, ten screens, Cn²
`1e-15 m^(-2/3)`, a 256 × 256 propagation grid, seed 42, and 75 inverse evaluations.
The main GUI's inherited defaults are separate.
[requirements-tested.txt](requirements-tested.txt) records the tested environment;
[requirements-wfs.txt](requirements-wfs.txt) specifies supported dependency ranges.

## Troubleshooting

- **No sensor button:** launch `wavefront_gui.py`, not the original `gui.py`.
- **Sensor button disabled:** finish a phase-screen simulation first.
- **Tk import error:** install the Tk component matching your Python interpreter.
- **No feasible automatic design:** inspect the candidate rejection reasons; check
  telescope maximum, aperture, sampling, measured pupil coverage, and inverse
  convergence. Increasing the evaluation budget alone cannot fix missing data.
- **A dash instead of phase RMS:** inspect the unwrapping explanation in diagnostics.
  A wrapped RMS value is not a substitute for a unique continuous-phase RMS.
- **Long calculation:** start with one propagation realization and a moderate grid;
  the automated design evaluates both sensors for multiple candidates.

## Public documentation and search metadata

[docs/index.html](docs/index.html) is an accessible, responsive, static documentation
page. It needs no JavaScript or build step. It includes semantic headings, crawlable
links, a canonical URL, social metadata, and `SoftwareSourceCode` JSON-LD.

The expected Pages address is
[wuumd2018.github.io/Phase-Screen-Wavefront-Studio](https://wuumd2018.github.io/Phase-Screen-Wavefront-Studio/)
**after GitHub Pages is enabled for `main` → `/docs`**. Adding these files does not
activate hosting or guarantee indexing. See [docs/SEO.md](docs/SEO.md) for publishing,
local preview, metadata maintenance, and Search Console verification.

---

## Original Wavefront Studio

Wavefront Studio is a Python desktop app and simulation library for laser
propagation through atmospheric turbulence. Generate randomized phase screens,
propagate monochromatic or broadband Gaussian beams through multiple screens,
and inspect or export the receiver fields from an ensemble of independent runs.
The transverse simulation window grows with the beam along the path.

[![Wavefront Studio in Average mode, with receiver amplitude and phase next to the simulation settings](docs/wavefront-studio-demo.jpg)](docs/wavefront-studio-demo.mp4)

[Watch the GUI demo (MP4)](docs/wavefront-studio-demo.mp4). The recording uses
window captures from a completed Advanced-mode run and shows the receiver
cycling through **Single** realizations and switching to **Average**. The
settings were a 2,000 m path, a 6 cm input beam, 12 screens, a
1,024 × 1,024 grid, 15 realizations, Cn² of 1 × 10⁻¹⁴ m⁻²⁄³, and a
1,550 nm center wavelength with 10 nm FWHM.

### Original propagation-only quick start

Use Python 3.10 or newer with Tkinter. From the repository directory, run:

```bash
python -m pip install -r requirements.txt
python gui.py
```

Set the propagation distance, beam diameter, phase-screen count, turbulence
strength, grid size, and number of realizations, then click **Simulate**. The
default run uses 10 km, a 6 cm beam, 12 phase screens, Cn² of 1 × 10⁻¹⁶ m⁻²⁄³,
a 512 × 512 grid, six realizations, a 1,550 nm center wavelength, and 10 nm FWHM.

| Control | How it works |
| --- | --- |
| Maximum values and sliders | Edit a maximum, then select 1–100% of it. Screen and realization counts are integers. The grid uses an even number of samples per side, at least 8. |
| Input beam diameter | Enter the initial 1/e² intensity diameter in cm. |
| Center wavelength and FWHM | Enter the center directly in nm and set the Gaussian bandwidth with the FWHM slider. Set maximum FWHM to zero for monochromatic propagation. |
| **Cn²** or **Fried r₀** | Select one editable turbulence input. The inactive field shows its equivalent using the current propagation distance and center wavelength. |
| **Single** or **Average** | Single cycles through receiver realizations every 0.3 s. Average displays the RMS receiver amplitude and circular mean phase across realizations. |
| **Details** | Review sampling diagnostics from the run. |

The amplitude colorbar uses **√P**, where P is local intensity on a
unit-launch-power scale. For broadband runs, P sums the wavelength-weighted
intensities. Average takes the square root of their mean across realizations.
The phase panel uses wrapped phase at the center wavelength and masks pixels
with weak reference signal. Use the colorbar values when comparing views,
since each amplitude image has its own display range.

## Advanced turbulence and validation

The default **Normal** setting uses an isotropic modified atmospheric
spectrum with Kolmogorov exponent 11/3, a 10 mm inner scale, and a 30,000 mm
outer scale. Open **Advanced…** to set a positive exponent α so the
inertial-range PSD scales as f⁻ᵅ. Set the maximum α and adjust its slider
within 3 < α < 4. The inner and outer scales are entered in mm, with the
inner scale smaller than the outer scale. Major and minor axis factors each
range from 0.5 to 2, with major ≥ minor. Turning off an axis factor sets it to 1.

Click **Validate** to generate 30 independent phase screens on the
final slab's grid at the center wavelength. The window displays the first
three unwrapped phase maps with a common colorbar.

![First three anisotropic phase-screen realizations, shown on a common phase scale in radians](advanced_preview/advanced_phase_screens.png)

The directional log–log PSD compares measured and model spectra on the same
FFT modes and fits the major and minor axes over their resolved inertial
ranges. Each panel lists the inner and outer roll-off frequencies in cycles/m.
**Enlarge PSD** opens the plot at a larger size. **Details** includes the full
sampled spectrum and identifies cutoffs beyond the grid's frequency range.

![Directional PSD plots with measured points, theoretical curves, fitted slopes, and cutoff frequencies](advanced_preview/advanced_phase_spectrum.png)

The dialog flags deviations from the model, insufficient fit coverage, or
out-of-band cutoffs. Use **Apply Advanced Setting** to run with the selected
spectrum or **Apply Normal Setting** to restore the default model.

The supplied [GUI validation report](gui_validation/advanced_gui_validation.json)
records 30 independent broadband realizations in each mode, button and input
checks, and both download archives. The
[directional PSD report](advanced_preview/advanced_validation.json) includes
fit bands, cutoff frequencies, and ensemble uncertainties.

## Download results

**Download data** saves a ZIP archive of NumPy arrays and a `manifest.json`
with settings, random seeds, wavelength samples, weights, and file descriptions.

| Path in the ZIP | Contents |
| --- | --- |
| `coordinates/` | Screen and receiver x/y coordinate matrices and screen z positions, in metres |
| `realization_NNNN/phase_screens_rad.npy` | Unwrapped screen phase at the center wavelength, indexed by screen, y, x |
| `realization_NNNN/after_screen_amplitude.npy` and `after_screen_phase_rad.npy` | Amplitude and center-wavelength phase immediately after each screen, indexed by screen, y, x |
| `realization_NNNN/final_amplitude.npy` and `final_phase_rad.npy` | Receiver amplitude and center-wavelength phase, indexed by y, x |
| `average/` | RMS receiver amplitude and circular mean phase over the ensemble |

Broadband exports also include `after_screen_center_amplitude.npy` and
`final_center_amplitude.npy` per realization. Combine center amplitude and
phase as `amplitude * np.exp(1j * phase)` to reconstruct the complex field at
the center wavelength. With zero FWHM, the standard amplitude arrays already
give the center amplitude. Coordinate arrays are float64, and field and
phase exports are float32.

**Download images** saves the receiver amplitude and phase PNGs for every
realization and the average in a separate ZIP. The app stages simulation arrays
on disk, so large ensembles and grids increase working storage. Save the ZIPs
before starting a new run or closing the app.

## Command-line examples

Run the 10 km example, which starts with a 3 cm waist radius and uses 40
independent midpoint screens on a 512 × 512 grid:

```bash
python demo.py
```

The default output directory is `results/`. It contains receiver and vacuum
fields, coordinates, saved diagnostics, and figures. Add `--save-screens` to
export every phase screen as an NPZ with its physical pitch and z position.
For example output, see the [phase screen](example_run/phase_screen.png),
[radial PSD](example_run/phase_spectrum.png), and
[channel summary](example_run/summary.json).

![Amplitude and wrapped phase at 20%, 50%, and 100% of the 10 km example path](example_run/beam_snapshots.png)

Use `--observation-distance 1000000` to compare Fraunhofer and Fresnel
observations 1,000 km beyond the receiver. The comparison uses the same
observation grid and saves both fields in `observation.npz`.

```bash
python validate.py
python validate_models.py
python validate_turbulence_modes.py --realizations 30
```

The demo and figure-producing validation commands plot by default. Use
`--plot False` or `--no-plot` to disable plotting. Their Python entry points
also accept `plot=False`. To regenerate figures from a saved run, use
`python plot_results.py --input results`.

## Python API

Generate one phase screen and propagate a broadband beam:

```python
import numpy as np

from phase_screens import Spectrum, randomized_phase_screen
from propagation import ChannelConfig, propagate_channel
from spectrum_band import gaussian_wavelengths

spectrum = Spectrum(cn2=1e-16, inner_scale=0.01, outer_scale=30.0)
phase_rad = randomized_phase_screen(
    n=512, dx=1e-3, wavelength=1550e-9, thickness=250.0,
    spectrum=spectrum, subharmonics=4, rng=np.random.default_rng(7),
)

config = ChannelConfig(
    wavelength=1550e-9, length=10_000, n_screens=40, n=512,
    waist=0.03, spectrum=spectrum, seed=7,
)
band = gaussian_wavelengths(wavelength_nm=1550, fwhm_nm=10)
result = propagate_channel(config, spectral_band=band)

receiver_intensity = result.intensity
receiver_center_field = result.field
```

Distances, wavelengths, and waist radii in the channel and screen APIs use
metres. The wavelength-band builder takes nanometres. Omit `spectral_band`
for a monochromatic run. Pass `snapshot_fractions=(0.2, 0.5, 1.0)` to obtain
complex snapshots at those path fractions as `(z_m, dx_m, field)` tuples.

| Module | Role |
| --- | --- |
| [gui.py](gui.py), [advanced_gui.py](advanced_gui.py) | Desktop controls, receiver display, and directional validation |
| [phase_screens.py](phase_screens.py), [advanced_turbulence.py](advanced_turbulence.py) | Randomized screens, spectra, subharmonics, and turbulence settings |
| [propagation.py](propagation.py), [spectrum_band.py](spectrum_band.py) | Scaled Fresnel steps, Fraunhofer observation, and Gaussian spectral sampling |
| [studio.py](studio.py), [studio_io.py](studio_io.py) | Parallel realizations, ensemble reduction, and downloads |

## Numerical method and scope

The phase-screen synthesis follows the shifted FFT lattice in Paulson, Wu, and
Davis. Each screen draws a shared random offset in each frequency direction
within one spectral cell. A spatial phase ramp restores that displacement
after the inverse FFT. Subharmonics sample the lowest-frequency cells.
The `CW comments:` annotations connect these steps and the propagation routines to
the manuscript. [Preprint](https://arxiv.org/abs/1905.07074v2)

Propagation uses a half Fresnel step, phase
modulation by `exp(1j * phi)`, and another half step for each slab. Each
slab receives a fresh screen on its physical grid. The scaled Fresnel FFT
handles the evolving physical window. Fraunhofer diffraction is available
for a downstream far-field observation, with a same-grid Fresnel comparison
to quantify the approximation. [Schmidt, *Numerical Simulation of Optical Wave Propagation with Examples in MATLAB*](https://doi.org/10.1117/3.866274)

Within each realization, all wavelengths share an optical-path screen.
The phase scales inversely with wavelength and each wavelength has a
separate Fresnel kernel. The default broadband quadrature uses nine
Gauss–Hermite samples of optical power per unit wavelength. Very broad
bands use 25 Gauss–Legendre samples over the positive-wavelength part of
the Gaussian. A common grid sizes the window using the longest sampled
wavelength. This is a spectrally integrated intensity model for scalar
paraxial optics with negligible refractive-index dispersion. A
time-resolved pulse requires a spectral-phase model.

<details>
<summary>Implementation choices and sampling checks</summary>

- The screen coefficient variance uses the spectral cell area, as in Eq. (4)
  of the preprint. The subharmonic amplitude scales as `3**(-p)` at level p,
  and the final draw covers the entire remaining central cell. The optional
  short-lag variance correction integrates outside the shifted FFT cells and
  uses the variance difference for its directional term.
  [Paulson dissertation, §2.7](https://doi.org/10.13016/081l-xgc6)
- Normal mode implements the modified atmospheric spectrum in Eqs. (9)–(10).
  Advanced mode combines finite scale cutoffs with the anisotropic spectrum
  in Eqs. (21)–(23). Its directional cutoff frequencies are
  `1/(mu*L0)` and `3.3/(2*pi*mu*l0)` in cycles/m. The GUI's Fried parameter
  is a uniform-path, plane-wave Kolmogorov equivalent evaluated at the center
  wavelength.
- Ensemble runs use independent random streams and up to four worker
  processes, limited by available cores, memory, and realizations. Samples
  are independent atmosphere draws. The playback interval is a display
  cadence.
- The screen method retains low-frequency tilt. FFT propagation still
  requires enough field of view and spatial resolution to control aliasing
  and boundary losses. Refine resolution, window width, screen spacing, and
  ensemble size for research calculations. Compare model and measured PSD
  over frequencies resolved by the grid. A wider window reaches lower
  spatial frequencies, while a finer pixel pitch reaches higher ones.
  [Schmidt, low-frequency sampling](https://schmidtwaveopticsbook.org/chapter9/subharmonicScreens.html)
- The [propagation checks](validation_results.json) compare analytic Gaussian
  beams, direct Fresnel integration, and a 400-screen Monte Carlo structure
  function. Additional results cover [other spectral models](model_validation_results.json),
  [broadband integration](spectral_validation.json), and
  [Normal and Advanced Monte Carlo tests](turbulence_modes_validation.json).
  Screen structure-function agreement verifies second-order phase statistics.
  Beam scintillation requires a separate check.
  [Schmidt, scintillation validation](https://schmidtwaveopticsbook.org/chapter9/verifyScintillation.html)

</details>

## Citation

If you use this work in research, cite Daniel A. Paulson, Chensheng Wu, and
Christopher C. Davis, “Randomized spectral sampling for efficient simulation
of laser propagation through optical turbulence,” *J. Opt. Soc. Am. B*
**36**, 3249–3262 (2019).
[DOI 10.1364/JOSAB.36.003249](https://doi.org/10.1364/JOSAB.36.003249)

Related references include Lane, Glindemann, and Dainty’s Kolmogorov subharmonic
method and Frehlich’s study of low spatial frequencies in split-step beam
propagation. [Lane et al.](https://doi.org/10.1088/0959-7174/2/3/003) ·
[Frehlich](https://doi.org/10.1364/AO.39.000393)

## License

See [LICENSE](LICENSE) for the original phase-screen code's CC0 1.0 Universal terms.
The vendored plenoptic package retains its [MIT license](third_party/PLENOPTIC_LICENSE).
The [source manifest](UPSTREAM_SOURCES.json) records both upstream revisions.
