"""Grid/screen sensitivity and zero-turbulence controls for wavefront_benchmark.

Run after or alongside wavefront_benchmark.py. The random-screen discretization
changes with grid and screen count: these are sensitivity cases, not paired
samples of exactly the same physical turbulence realization.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from wavefront_benchmark import SENSORS, code_fingerprints, run_case, write_json


def plot_sensitivity(cases, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(12, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    for ax, strength in zip(axes.ravel(), (0.0, 1e-15, 1e-14, 1e-13)):
        selected = sorted([case for case in cases if case["cn2"] == strength],
                          key=lambda case: (case["grid"], case["screens"]))
        labels = [f"N={case['grid']}\n{case['screens']} screens" for case in selected]
        for sensor, color, marker in zip(SENSORS, ("#2266aa", "#ce6a19"), ("o", "s")):
            continuous, circular = [], []
            for case in selected:
                record = case["manual"].get(sensor, {})
                metric = record.get("sensors", {}).get(sensor, {}).get("metrics", {})
                continuous.append(metric.get("rms_rad", np.nan))
                circular.append(metric.get("wrapped_rms_rad", np.nan))
            ax.plot(labels, continuous, marker=marker, color=color,
                    label=sensor.replace("_", " ")+" continuous")
            ax.plot(labels, circular, marker=marker, color=color, linestyle="--", alpha=.65,
                    label=sensor.replace("_", " ")+" circular")
        ax.set_title("Zero-turbulence diffraction control" if strength == 0 else f"Cn² = {strength:.0e} m⁻²ᐟ³")
        ax.set_ylabel("Phase RMS [rad]")
        ax.grid(True, alpha=.25)
        ax.legend(fontsize=7)
    fig.suptitle("1 km / 25.4 mm / 1550 nm · seed 42 · manual hardware\n"
                 "Grid and screen-count sensitivity; missing continuous RMS remains missing", fontsize=13)
    fig.supxlabel("Changing discretization changes the random phase screens. These samples do not establish statistical convergence.", fontsize=9)
    fig.savefig(path, dpi=170)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("sensor_validation/turbulence_1km"))
    parser.add_argument("--max-nfev", type=int, default=75)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = []
    fingerprints = code_fingerprints()
    fingerprints["wavefront_sensitivity.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    settings = [(0.0, 256, 10), (0.0, 512, 10)]
    settings += [(cn2, grid, screens) for cn2 in (1e-15, 1e-14, 1e-13)
                 for grid, screens in ((256, 10), (512, 10), (512, 20))]
    for cn2, grid, screens in settings:
        case = run_case(cn2, 42, grid=grid, screens=screens, max_nfev=args.max_nfev,
                        design=False, progress=lambda message: print(message, flush=True))
        case["code_fingerprints"] = fingerprints
        cases.append(case)
        report = {"format_version": 1, "code_fingerprints": fingerprints,
                  "code_changed_during_run": any(value != code_fingerprints().get(name)
                                                  for name,value in fingerprints.items()
                                                  if name != "wavefront_sensitivity.py"),
                  "seed": 42, "max_nfev": args.max_nfev, "cases": cases,
                  "interpretation": "Manual hardware sensitivity at one seed. Grid/screens alter the sampled random fields, "
                  "so these are not identical physical realizations and do not prove ensemble convergence."}
        write_json(args.output / "sensitivity.json", report)
    plot_sensitivity(cases, args.output / "grid_screen_sensitivity.png")
    print(f"Saved {len(cases)} sensitivity cases", flush=True)


if __name__ == "__main__":
    main()
