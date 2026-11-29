"""Seeded 1 km, 25.4 mm input-beam turbulence sweep for both wavefront sensors.

Example: python wavefront_benchmark.py --design --output sensor_validation/turbulence_1km
The input is a Gaussian with a 25.4 mm 1/e^2 intensity diameter and flat phase
at z=0.  Diffraction and turbulence subsequently evolve its amplitude and phase.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter
import subprocess

import numpy as np
import wfs_models  # Freeze the numerical model imported for this process before fingerprinting.

from phase_screens import Spectrum
from propagation import ChannelConfig, propagate_channel
from plenoptic_studio.optics import MODES, zernike
from wfs_core import (Hardware, ReceiverField, auto_design, compare_sensors,
                      phase_metrics, suggested_magnification, unwrap_masked)


SENSORS = ("plenoptic", "shack_hartmann")
THEORY_SOURCES = {
    "fried_parameter": "https://doi.org/10.1051/0004-6361/201219901",
    "plane_wave_rytov": "https://www.nature.com/articles/s42005-022-00814-5",
}


def reference_scales(cn2, wavelength_m=1550e-9, distance_m=1000.0,
                     input_diameter_m=0.0254):
    """Uniform-path Kolmogorov plane-wave reference scales, not beam fit results."""
    if (not np.isfinite(cn2) or cn2 < 0 or not all(np.isfinite(v) and v > 0 for v in
               (wavelength_m, distance_m, input_diameter_m))):
        raise ValueError("Cn2 must be nonnegative; reference wavelength and lengths must be positive and finite.")
    k = 2 * np.pi / wavelength_m
    waist = input_diameter_m / 2
    rayleigh = np.pi * waist**2 / wavelength_m
    return {
        "plane_wave_fried_r0_m": float((0.423 * k*k * cn2 * distance_m)**(-3/5)) if cn2 > 0 else None,
        "fried_parameter_unbounded": cn2 == 0,
        "plane_wave_rytov_variance": float(1.23 * cn2 * k**(7/6) * distance_m**(11/6)),
        "vacuum_rayleigh_range_m": float(rayleigh),
        "vacuum_receiver_1e2_diameter_m": float(input_diameter_m*np.sqrt(1+(distance_m/rayleigh)**2)),
        "definitions": {
            "fried": "r0 = [0.423 k^2 Cn2 L]^(-3/5), uniform-path plane-wave Kolmogorov equivalent",
            "rytov": "sigma_R^2 = 1.23 Cn2 k^(7/6) L^(11/6), plane-wave strength reference; not measured finite-Gaussian-beam scintillation",
            "beam": "25.4 mm is the input Gaussian 1/e^2 intensity diameter; flat input phase, finite diffraction divergence",
        },
        "sources": THEORY_SOURCES,
    }


def _revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parent).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def code_fingerprints():
    root = Path(__file__).resolve().parent
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
            ("wavefront_benchmark.py", "wfs_core.py", "wfs_models.py", "propagation.py", "phase_screens.py",
             "plenoptic_studio/optics.py")}


def _safe_json(value):
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _safe_json(value.tolist())
    if isinstance(value, np.generic):
        return _safe_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe_json(value), indent=2, allow_nan=False), encoding="utf-8")


def load_resume_case(path, settings, fingerprints):
    """Never mix settings or source versions within a resumed scientific sweep."""
    case = json.loads(Path(path).read_text(encoding="utf-8"))
    if case.get("settings") != settings:
        raise ValueError("Resume settings differ from the recorded case; use a new output directory.")
    if case.get("code_fingerprints") != fingerprints:
        raise ValueError("Resume source fingerprints differ from the recorded case; use a new output directory.")
    return case


def truth_modal_floor(receiver, mask, hardware, magnification):
    """Evaluation-only 20-mode representability floor; never an inverse prior."""
    phase, reason = unwrap_masked(np.angle(receiver.field), mask)
    if phase is None:
        return {"rms_rad": None, "reason": reason,
                "purpose": "ground-truth representability diagnostic only; not supplied to either inverse"}
    coord = receiver.axis_m*magnification/(hardware.window_m/2)
    x, y = np.meshgrid(coord, coord)
    matrix = np.column_stack([zernike(mode.n, mode.m, x, y)[mask] for mode in MODES])
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, phase[mask], rcond=1e-10)
    residual = matrix@coefficients-phase[mask]
    return {"rms_rad": float(np.sqrt(np.mean(residual**2))), "rank_with_piston": int(rank),
            "purpose": "ground-truth representability diagnostic only; not supplied to either inverse"}


def comparison_record(comparison, receiver):
    baseline = phase_metrics(np.angle(receiver.field), np.zeros(receiver.field.shape),
                             comparison.native_mask, receiver.wavelength_m)
    return {
        "status": "complete", "hardware": asdict(comparison.hardware),
        "magnification": comparison.magnification,
        "uncorrected_on_comparison_support": baseline,
        "truth_20_mode_fit_floor": truth_modal_floor(receiver, comparison.native_mask,
                                                     comparison.hardware, comparison.magnification),
        "metadata": comparison.metadata, "warnings": comparison.warnings,
        "sensors": {sensor: {"metrics": result.metrics, "diagnostics": result.diagnostics,
                              "warnings": result.warnings}
                    for sensor, result in comparison.results.items()},
    }


def run_case(cn2, seed, *, grid=256, screens=10, max_nfev=75,
             design=False, hardware=None, progress=print):
    """One reproducible field; failed sensor/design results remain explicit."""
    started = perf_counter()
    hardware = Hardware() if hardware is None else hardware
    config = ChannelConfig(wavelength=1550e-9, length=1000.0, waist=0.0254/2,
                           n=grid, n_screens=screens, seed=seed,
                           spectrum=Spectrum(cn2=cn2))
    propagated = propagate_channel(config, emit_warnings=False)
    receiver = ReceiverField(propagated.field, propagated.x_m, config.wavelength,
                             f"1 km / 25.4 mm / Cn2={cn2:.5g} / seed={seed}",
                             {"source_parameters": asdict(config), "source_warnings": propagated.warnings})
    intensity = np.abs(receiver.field)**2
    illuminated = intensity > .001*intensity.max()
    baseline = phase_metrics(np.angle(receiver.field), np.zeros(intensity.shape),
                             illuminated, receiver.wavelength_m)
    magnification = suggested_magnification(receiver, hardware)
    case = {
        "cn2": float(cn2), "seed": int(seed), "grid": int(grid), "screens": int(screens),
        "channel": asdict(config), "reference_scales": reference_scales(cn2),
        "uncorrected_full_illuminated_support": baseline,
        "propagation_warnings": list(propagated.warnings),
        "manual_hardware": asdict(hardware), "manual_magnification": magnification,
        "manual": {}, "automatic": {"status": "not_requested"},
    }
    for sensor in SENSORS:
        try:
            result = compare_sensors(receiver, hardware, magnification, max_nfev=max_nfev,
                                     sensor_types=(sensor,))
            case["manual"][sensor] = comparison_record(result, receiver)
            metrics = result.results[sensor].metrics
            progress(f"Cn2={cn2:.3g} seed={seed} N={grid} screens={screens} {sensor}: "
                     f"RMS={metrics['rms_rad']} wrapped={metrics['wrapped_rms_rad']:.4g}")
        except (ValueError, np.linalg.LinAlgError) as exc:
            case["manual"][sensor] = {"status": "failed", "error": str(exc)}
            progress(f"Cn2={cn2:.3g} seed={seed} {sensor}: FAILED {exc}")
    if design:
        try:
            result = auto_design(receiver, hardware, magnification*4, max_nfev=max_nfev)
            case["automatic"] = comparison_record(result.best, receiver)
            case["automatic"]["candidates"] = result.candidates
            progress(f"Cn2={cn2:.3g} seed={seed}: automatic design COMPLETE")
        except (ValueError, np.linalg.LinAlgError) as exc:
            case["automatic"] = {"status": "failed", "error": str(exc),
                                 "candidates": getattr(exc, "candidates", [])}
            progress(f"Cn2={cn2:.3g} seed={seed}: automatic design FAILED {exc}")
    case["elapsed_s"] = perf_counter()-started
    return case


def summarize(cases):
    rows = []
    for cn2 in sorted({case["cn2"] for case in cases}):
        same = [case for case in cases if case["cn2"] == cn2]
        for mode in ("manual", "automatic"):
            for sensor in SENSORS:
                estimates = []
                for case in same:
                    record = case[mode].get(sensor, {}) if mode == "manual" else case[mode]
                    if record.get("status") == "complete" and sensor in record.get("sensors", {}):
                        estimates.append(record["sensors"][sensor]["metrics"])
                rms = [row["rms_rad"] for row in estimates if row["rms_rad"] is not None]
                wrapped = [row["wrapped_rms_rad"] for row in estimates]
                rows.append({
                    "cn2": cn2, "mode": mode, "sensor": sensor, "realizations": len(same),
                    "complete_count": len(estimates), "continuous_rms_count": len(rms),
                    "rms_rad_median": float(np.median(rms)) if rms else None,
                    "rms_rad_min": float(min(rms)) if rms else None,
                    "rms_rad_max": float(max(rms)) if rms else None,
                    "wrapped_rms_rad_median": float(np.median(wrapped)) if wrapped else None,
                    "wrapped_rms_rad_min": float(min(wrapped)) if wrapped else None,
                    "wrapped_rms_rad_max": float(max(wrapped)) if wrapped else None,
                })
    return rows


def plot_summary(report, path):
    """Static scientific plot with missing/failed conventional RMS kept missing."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(12, 8.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    styles = {"plenoptic": ("#2266aa", "o"), "shack_hartmann": ("#ce6a19", "s")}
    rows = report["summary"]
    for column, mode in enumerate(("manual", "automatic")):
        for sensor in SENSORS:
            color, marker = styles[sensor]
            subset = [row for row in rows if row["mode"] == mode and row["sensor"] == sensor]
            x = np.array([row["cn2"] for row in subset])
            for row_index, prefix in enumerate(("rms_rad", "wrapped_rms_rad")):
                y = np.array([np.nan if row[prefix+"_median"] is None else row[prefix+"_median"] for row in subset])
                low = np.array([np.nan if row[prefix+"_min"] is None else row[prefix+"_min"] for row in subset])
                high = np.array([np.nan if row[prefix+"_max"] is None else row[prefix+"_max"] for row in subset])
                ax = axes[row_index, column]
                ax.plot(x, y, marker=marker, color=color, label=sensor.replace("_", " "))
                ax.fill_between(x, low, high, color=color, alpha=.12)
                positive = x[x > 0]
                if len(positive):
                    ax.set_xscale("log")
                    ax.set_xlim(float(positive.min())*.8, float(positive.max())*1.25)
                ax.grid(True, alpha=.25)
                ax.set_xlabel(r"$C_n^2$ [m$^{-2/3}$]")
                ax.set_ylabel("Piston-removed RMS [rad]" if row_index == 0 else "Circular phase RMS [rad]")
                ax.set_title(("Manual geometry" if mode == "manual" else "Automated shared geometry")+
                             (" · continuous phase" if row_index == 0 else " · wrapped phase"))
                ax.legend(fontsize=8)
                if row_index == 0:
                    for xi, yi, entry in zip(x, y, subset):
                        if np.isfinite(yi):
                            ax.annotate(f"{entry['continuous_rms_count']}/{entry['realizations']}",
                                        (xi, yi), xytext=(5, 8 if sensor == "plenoptic" else 25),
                                        textcoords="offset points", fontsize=7, color=color)
        baseline_x, baseline_y = [], []
        for cn2 in sorted({case["cn2"] for case in report["cases"]}):
            values = [case["uncorrected_full_illuminated_support"]["rms_rad"] for case in report["cases"]
                      if case["cn2"] == cn2 and case["uncorrected_full_illuminated_support"]["rms_rad"] is not None]
            baseline_x.append(cn2)
            baseline_y.append(float(np.median(values)) if values else np.nan)
        axes[0,column].plot(baseline_x, baseline_y, ":", color="0.3", label="Uncorrected full support")
        floor_y = []
        for cn2 in baseline_x:
            values = []
            for case in report["cases"]:
                if case["cn2"] != cn2:
                    continue
                record = case[mode].get("plenoptic", {}) if mode == "manual" else case[mode]
                floor = record.get("truth_20_mode_fit_floor", {}).get("rms_rad")
                if floor is not None:
                    values.append(floor)
            floor_y.append(float(np.median(values)) if values else np.nan)
        axes[0,column].plot(baseline_x, floor_y, "--", color="0.45", label="20-mode truth fit floor")
        axes[0,column].legend(fontsize=8)
    fig.suptitle("1 km propagation · 25.4 mm input Gaussian diameter · 1550 nm\n"
                 "Medians; shaded seed ranges; labels = available continuous RMS / realizations", fontsize=13)
    fig.supxlabel("Manual curves include estimates with imperfect convergence or rank; inspect validity diagnostics.\n"
                  "Missing curves mean unavailable/failed results, not zero. Hardware noise is not modeled.", fontsize=9)
    fig.savefig(path, dpi=170)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("sensor_validation/turbulence_1km"))
    parser.add_argument("--cn2", type=float, nargs="+", default=np.logspace(-15, -13, 5).tolist())
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--grid", type=int, default=256)
    parser.add_argument("--screens", type=int, default=10)
    parser.add_argument("--max-nfev", type=int, default=75)
    parser.add_argument("--design", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {"grid": args.grid, "screens": args.screens, "max_nfev": args.max_nfev,
                "design": args.design, "seeds": args.seeds, "cn2": args.cn2}
    fingerprints = code_fingerprints()
    cases = []
    for cn2 in args.cn2:
        for seed in args.seeds:
            filename = f"cn2_{cn2:.8e}_seed_{seed}_n_{args.grid}_screens_{args.screens}.json"
            path = args.output / "cases" / filename
            if args.resume and path.exists():
                case = load_resume_case(path, settings, fingerprints)
            else:
                case = run_case(cn2, seed, grid=args.grid, screens=args.screens,
                                max_nfev=args.max_nfev, design=args.design,
                                progress=lambda message: print(message, flush=True))
                case["settings"] = settings
                case["code_fingerprints"] = fingerprints
                write_json(path, case)
            cases.append(case)
            report = {"format_version": 1, "code_revision": _revision(), "settings": settings,
                      "code_fingerprints": fingerprints,
                      "code_changed_during_run": fingerprints != code_fingerprints(),
                      "interpretation": "Seeded simulation validation; not experimental accuracy or a statistical confidence interval. "
                      "Changing grid/screens changes the random phase-screen discretization; sensitivity runs are not identical physical realizations.",
                      "cases": cases, "summary": summarize(cases)}
            write_json(args.output / "results.json", report)
    plot_summary(report, args.output / "phase_rms_sweep.png")
    print(f"Saved {len(cases)} cases to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
