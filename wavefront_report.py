"""Package a completed benchmark without discarding failed or unavailable results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
from importlib.metadata import version
import shutil
import zipfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sensor_validation/turbulence_1km"))
    args = parser.parse_args()
    folder = args.input
    report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    sensitivity = json.loads((folder / "sensitivity.json").read_text(encoding="utf-8"))
    transfer = json.loads((folder / "transfer_validation.json").read_text(encoding="utf-8"))
    assert len(report["cases"]) == len(report["settings"]["seeds"])*len(report["settings"]["cn2"])
    assert not report["code_changed_during_run"] and not sensitivity["code_changed_during_run"]
    assert transfer["complete"] and not transfer["code_changed_during_run"]
    expected = {"grid": 256, "screens": 10, "max_nfev": 75, "design": True,
                "seeds": [42, 43, 44], "cn2": np.logspace(-15, -13, 5).tolist()}
    if report["settings"] != expected:
        raise ValueError("This report template describes the documented 15-case default experiment; use its exact settings.")
    for name, digest in report["code_fingerprints"].items():
        if name != "wavefront_benchmark.py":
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, f"Numerical source changed: {name}"
    for case in report["cases"]:
        assert case["code_fingerprints"] == report["code_fingerprints"]
        candidates = case["automatic"]["candidates"]
        assert len(candidates) == 19
        eligible = [candidate["score"] for candidate in candidates if candidate["eligible"]]
        if case["automatic"]["status"] == "complete":
            score = case["automatic"]["metadata"]["design_search"]["best_score_rad"]
            assert eligible and np.isclose(score, min(eligible), rtol=1e-12, atol=1e-12)
        else:
            assert not eligible
    sensors = ("plenoptic", "shack_hartmann")
    strengths = sorted({case["cn2"] for case in report["cases"]})
    rows = []
    for cn2 in strengths:
        cases = [case for case in report["cases"] if case["cn2"] == cn2]
        row = {"cn2": cn2, "realizations": len(cases),
               "plane_wave_rytov_variance": cases[0]["reference_scales"]["plane_wave_rytov_variance"],
               "plane_wave_fried_r0_m": cases[0]["reference_scales"]["plane_wave_fried_r0_m"],
               "automatic_eligible_count": sum(case["automatic"]["status"] == "complete" for case in cases),
               "manual_passes_design_gates_count": sum(bool(case["automatic"].get("candidates", [{}])[0].get("eligible")) for case in cases)}
        for mode in ("manual", "automatic"):
            for sensor in sensors:
                values = []
                for case in cases:
                    record = case[mode].get(sensor, {}) if mode == "manual" else case[mode]
                    value = record.get("sensors", {}).get(sensor, {}).get("metrics", {}).get("rms_rad")
                    if value is not None:
                        values.append(value)
                row[f"{mode}_{sensor}_rms_rad_median"] = float(np.median(values)) if values else None
                row[f"{mode}_{sensor}_continuous_count"] = len(values)
        improvements = []
        for case in cases:
            automatic = case["automatic"]
            if automatic["status"] != "complete":
                continue
            baseline = automatic["candidates"][0]
            if baseline["eligible"]:
                best = automatic["metadata"]["design_search"]["best_score_rad"]
                improvements.append(100*(baseline["score"]-best)/baseline["score"])
        row["paired_eligible_mean_score_improvement_percent"] = improvements
        rows.append(row)
    archive = folder / "benchmark_data.zip"
    files = [folder/name for name in ("results.json", "sensitivity.json", "transfer_validation.json")]
    script_snapshot = folder / "benchmark_script_executed.py"
    executed_hash = report["code_fingerprints"]["wavefront_benchmark.py"]
    if not script_snapshot.exists() or hashlib.sha256(script_snapshot.read_bytes()).hexdigest() != executed_hash:
        current_script = Path("wavefront_benchmark.py").read_bytes()
        if hashlib.sha256(current_script).hexdigest() != executed_hash:
            raise ValueError("The executed benchmark script is unavailable; preserve its exact source before packaging.")
        script_snapshot.write_bytes(current_script)
    files.append(script_snapshot)
    files += sorted((folder / "cases").glob("*.json"))
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as output:
        for path in files:
            output.write(path, str(path.relative_to(folder)).replace("\\", "/"))
    with zipfile.ZipFile(archive) as check:
        assert check.testzip() is None
        assert json.loads(check.read("results.json")) == report
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   **{name: version(name) for name in ("numpy", "scipy", "matplotlib")}}
    transfer_rows = [item for case in transfer["cases"] for item in case.get("heldout", [])]
    summary = {"settings": report["settings"], "source_revision_before_changes": report["code_revision"],
               "numerical_source_fingerprints": {name: value for name, value in report["code_fingerprints"].items()
                                                 if name != "wavefront_benchmark.py"},
               "numerical_source_sha256_lf": {name: hashlib.sha256(Path(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                               for name in report["code_fingerprints"] if name != "wavefront_benchmark.py"},
               "packaging_environment": environment,
               "transfer": {"evaluated_heldout_cases": len(transfer_rows),
                            "paired_valid_count": sum(item["paired_valid"] for item in transfer_rows),
                            "improved_count": sum(item["improved"] is True for item in transfer_rows),
                            "frozen_design_valid_count": sum(item["frozen_design"]["eligible"] for item in transfer_rows)},
               "main_case_count": len(report["cases"]), "sensitivity_case_count": len(sensitivity["cases"]),
               "main_case_elapsed_seconds_sum": sum(case["elapsed_s"] for case in report["cases"]),
               "rows": rows, "archive": archive.name,
               "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
               "interpretation": "Per-realization bounded search; manual errors are estimates, not certified valid fits. "
               "Medians omit unavailable continuous RMS and must be read with their counts. No global optimum, "
               "strong-turbulence recovery, ensemble convergence or hardware accuracy is established."}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    assets = Path("docs/assets")
    assets.mkdir(parents=True, exist_ok=True)
    for name in ("phase_rms_sweep.png", "grid_screen_sensitivity.png"):
        shutil.copy2(folder/name, assets/name)
    fmt = lambda value: "—" if value is None else f"{value:.3f}"
    table = ["| Cn² (m⁻²ᐟ³) | Plane-wave Rytov reference | Manual PL / SH RMS (rad) | Auto PL / SH RMS (rad) | Continuous reference | Feasible auto |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        table.append(f"| {row['cn2']:.3g} | {row['plane_wave_rytov_variance']:.3f} | "
                     f"{fmt(row['manual_plenoptic_rms_rad_median'])} / {fmt(row['manual_shack_hartmann_rms_rad_median'])} | "
                     f"{fmt(row['automatic_plenoptic_rms_rad_median'])} / {fmt(row['automatic_shack_hartmann_rms_rad_median'])} | "
                     f"{row['manual_plenoptic_continuous_count']}/{row['realizations']} | "
                     f"{row['automatic_eligible_count']}/{row['realizations']} |")
    def measured(cn2, grid, screens, sensor):
        case = next(case for case in sensitivity["cases"]
                    if case["cn2"] == cn2 and case["grid"] == grid and case["screens"] == screens)
        return case["manual"][sensor]["sensors"][sensor]["metrics"]["rms_rad"]

    zero_summary = (f"In the zero-turbulence control, plenoptic RMS changes from "
                    f"{measured(0., 256, 10, 'plenoptic'):.6f} rad at N=256 to "
                    f"{measured(0., 512, 10, 'plenoptic'):.6f} rad at N=512; SH changes from "
                    f"{measured(0., 256, 10, 'shack_hartmann'):.6f} to "
                    f"{measured(0., 512, 10, 'shack_hartmann'):.6f} rad.")
    sensitivity_summary = "At Cn²=1e-14 and seed 42, manual PL/SH errors are " + "; ".join(
        f"{fmt(measured(1e-14, grid, screens, 'plenoptic'))}/"
        f"{fmt(measured(1e-14, grid, screens, 'shack_hartmann'))} rad (N={grid}, {screens} screens)"
        for grid, screens in ((256, 10), (512, 10), (512, 20))) + "."
    text = """# 1 km / 1 inch turbulence benchmark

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

""" + "\n".join(table) + """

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

__TRANSFER_SUMMARY__

Eleven extra cases test zero turbulence and grid/screen-count sensitivity.
__ZERO_SUMMARY__ This residual comes from
the sensor/centroid model under diffraction-induced curvature, not atmospheric
turbulence. The finite-window gain calibration corrects small-slope response;
it does not remove all nonlinear finite-spot bias.

__SENSITIVITY_SUMMARY__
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

__RUNTIME_SUMMARY__ Runtime varies with hardware and convergence. Read the transfer script's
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
"""
    counts = summary["transfer"]
    transfer_summary = (f"Of {counts['evaluated_heldout_cases']} evaluated held-out cases, "
                        f"{counts['frozen_design_valid_count']} frozen designs pass all gates. "
                        f"There are {counts['paired_valid_count']} pairs where both manual and frozen designs pass; "
                        f"{counts['improved_count']} improve the combined RMS. Ineligible pairs are excluded.")
    text = text.replace("__ZERO_SUMMARY__", zero_summary).replace("__SENSITIVITY_SUMMARY__", sensitivity_summary)
    text = text.replace("__TRANSFER_SUMMARY__", transfer_summary)
    durations = [case["elapsed_s"] for case in report["cases"]]
    text = text.replace("__RUNTIME_SUMMARY__",
                        f"The recorded main sweep took about {sum(durations)/60:.0f} minutes in total; "
                        f"individual cases took {min(durations):.0f}–{max(durations):.0f} seconds on this machine.")
    Path("docs/TURBULENCE_BENCHMARK.md").write_text(text, encoding="utf-8")
    print(json.dumps({"main_cases": len(report["cases"]), "archive_bytes": archive.stat().st_size,
                      "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
