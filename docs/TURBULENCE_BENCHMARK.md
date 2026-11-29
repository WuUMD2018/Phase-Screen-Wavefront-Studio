# 1 km / 1 inch turbulence benchmark

This test improves the bounded automatic search and measures its limits. It does
**not** establish reliable reconstruction throughout the strongest turbulence.
The continuous phase reference is unavailable in some realizations, and the
20-mode detector inverse can have substantial error even when it converges.

## Reproducible configuration

- Gaussian launch diameter: **25.4 mm**, measured at 1/e² intensity; waist radius
  **12.7 mm**, flat launch phase (collimated at the transmitter).
- Wavelength **1550 nm**, monochromatic; propagation **1000 m**.
- Five logarithmic Cn² values from **1e-15 to 1e-13 m^(-2/3)**; seeds **42, 43, 44**.
- Main sweep: **256 × 256** propagation grid, **10** phase screens, **75** inverse
  evaluations. Default spectrum and scaled-window schedule are retained in the data.
- Manual sensors: 1.2 mm stop, 80 mm objective focal length, 150 µm MLA pitch,
  5 mm MLA focal length, 5 µm detector pitch, 256 camera pixels, 96 pupil samples.
- Automatic design: up to **19** shared configurations, including the manual fit;
  the new variants use 128 pupil samples. Gains combine hardware changes and finer
  numerical sampling. The objective is the mean native-grid RMS of both sensors.
- Recorded run environment: Python 3.13.2, NumPy 2.5.5, SciPy 1.18.1,
  Matplotlib 3.11.2 on Windows 11; packaging environment is recorded separately.

The finite Gaussian beam expands by diffraction. Plane-wave r₀ and Rytov values
are strength references, not measurements of the finite beam's scintillation.

## Measured phase errors

Values below are medians of **available** continuous native-grid phase RMS, with
only piston removed. PL = plenoptic; SH = Shack–Hartmann. The automatic median
uses only feasible designs, which can be a different population from the manual
median. A dash means unavailable, never zero error. Manual estimates can still
fail convergence or observability gates; full diagnostics and manual gate counts
are retained in the summary and archive.

| Cn² (m⁻²ᐟ³) | Plane-wave Rytov reference | Manual PL / SH RMS (rad) | Auto PL / SH RMS (rad) | Continuous reference | Feasible auto |
| --- | --- | --- | --- | --- | --- |
| 1e-15 | 0.020 | 0.086 / 0.274 | 0.079 / 0.127 | 3/3 | 3/3 |
| 3.16e-15 | 0.063 | 0.176 / 0.293 | 0.159 / 0.201 | 3/3 | 3/3 |
| 1e-14 | 0.199 | 1.429 / 0.558 | 1.405 / 0.521 | 2/3 | 2/3 |
| 3.16e-14 | 0.630 | 3.090 / 4.056 | 3.282 / 0.885 | 2/3 | 2/3 |
| 1e-13 | 1.991 | — / — | — / — | 0/3 | 0/3 |

![Phase RMS across the five strengths, showing seed ranges and unavailable results](assets/phase_rms_sweep.png)

The search includes the manual fit, rejects invalid measurements, and selects the
minimum eligible combined score. An individual sensor may worsen while the mean
improves. Candidate tables preserve every score and rejection reason. The inverse
uses detector images and calibrated amplitude; ground truth scores designs only.
The plotted truth-only 20-mode fit is a diagnostic lower bound and never initializes
either inverse. A gap above that floor can arise from image-domain fitting,
weak observability, model mismatch and nonlinear ambiguities, not only modal truncation.

## Independent seeds and numerical sensitivity

`wavefront_transfer_validation.py` freezes the hardware and fill selected on seed
42 at each strength, then evaluates seeds 43 and 44 without retuning from their
truth. The telescope still follows the same measured-amplitude beam-fit rule.
These seeds are held out from that configuration selection, but were inspected
during development; this is not an untouched statistical validation dataset.
Results are mixed: some held-out cases improve, others worsen or fail. Thus a
per-realization optimum is not a universal hardware recommendation. See
`transfer_validation.json` in the data archive for paired measurements and gates.

Of 8 evaluated held-out cases, 6 frozen designs pass all gates. There are 5 pairs where both manual and frozen designs pass; 3 improve the combined RMS. Ineligible pairs are excluded.

Eleven extra cases test zero turbulence and grid/screen-count sensitivity.
In the zero-turbulence control, plenoptic RMS changes from 0.003669 rad at N=256 to 0.001051 rad at N=512; SH changes from 0.288663 to 0.286852 rad. This residual comes from
the sensor/centroid model under diffraction-induced curvature, not atmospheric
turbulence. The finite-window gain calibration corrects small-slope response;
it does not remove all nonlinear finite-spot bias.

At Cn²=1e-14 and seed 42, manual PL/SH errors are 2.370/0.749 rad (N=256, 10 screens); 0.835/0.481 rad (N=512, 10 screens); 1.780/1.291 rad (N=512, 20 screens).
Changing grid or screen count changes the sampled random fields. These runs
expose sensitivity; they do not prove statistical convergence. Strongest cases
retain unavailable continuous RMS across all tested discretizations.

![Grid and screen sensitivity including zero-turbulence controls](assets/grid_screen_sensitivity.png)

## Reproduce and inspect the evidence

Run from the repository root with its environment activated:

```bash
python wavefront_benchmark.py --design --grid 256 --screens 10 --max-nfev 75 --output sensor_validation/turbulence_1km
python wavefront_sensitivity.py --max-nfev 75 --output sensor_validation/turbulence_1km
python wavefront_transfer_validation.py --help
python wavefront_report.py
```

The recorded main sweep took about 23 minutes in total; individual cases took 30–220 seconds on this machine. Runtime varies with hardware and convergence. Read the transfer script's
options to select its input/output paths. Each run records full parameters,
source-file SHA-256 fingerprints, warnings, candidate gates and metrics.
`--resume` accepts only matching settings and source fingerprints.

- [Compact numerical summary](../sensor_validation/turbulence_1km/summary.json)
- [Complete benchmark data ZIP](../sensor_validation/turbulence_1km/benchmark_data.zip)
- [Sensor model and eligibility criteria](SENSOR_MODELS.md)

The archive includes the full main results, checkpoints, sensitivity and held-out
reports, plus the exact benchmark script executed for this run. Large expanded JSON files remain local and are excluded from Git; the ZIP
and compact summary are tracked. Reports record the pre-change Git parent plus
the exact numerical source hashes used during execution. A later benchmark-script
patch tightens resume provenance checking, improves plot labels, and aligns the
CLI default with the tested 75-evaluation budget; optical calculation files were
unchanged throughout the recorded sweeps. No noise, saturation, alignment errors
or experimental detector calibration is included.

The archived run hashes cover the original Windows working-file bytes (CRLF).
The compact summary also includes LF-normalized numerical source hashes for
comparison with GitHub's source files and checkouts on other operating systems.
