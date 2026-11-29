"""Reproducible headless phase-screen -> two sensors -> native-grid RMS demo."""
from dataclasses import asdict
import argparse
import json
from pathlib import Path

import numpy as np

from phase_screens import Spectrum
from propagation import ChannelConfig, propagate_channel
from wfs_core import (Hardware, ReceiverField, auto_design, compare_sensors,
                      export_comparison, suggested_magnification)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/wavefront-demo"))
    parser.add_argument("--grid", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distance", type=float, default=1000)
    parser.add_argument("--cn2", type=float, default=1e-15)
    parser.add_argument("--beam-diameter-mm", type=float, default=25.4,
                        help="Input Gaussian 1/e^2 intensity diameter; flat launch phase")
    parser.add_argument("--wavelength-nm", type=float, default=1550)
    parser.add_argument("--screens", type=int, default=10)
    parser.add_argument("--max-nfev", type=int, default=75)
    parser.add_argument("--design", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    channel = ChannelConfig(wavelength=args.wavelength_nm*1e-9, length=args.distance,
                            waist=args.beam_diameter_mm*1e-3/2, n=args.grid,
                            n_screens=args.screens, spectrum=Spectrum(cn2=args.cn2), seed=args.seed)
    print("Propagating one seeded atmospheric realization…", flush=True)
    propagated = propagate_channel(channel, emit_warnings=False)
    receiver = ReceiverField(propagated.field, propagated.x_m, channel.wavelength,
                             f"Turbulent receiver, seed {args.seed}",
                             {"source_parameters": asdict(channel), "source_warnings": list(propagated.warnings)})
    np.savez_compressed(args.output / "receiver.npz", field=receiver.field,
                        axis_m=receiver.axis_m, wavelength_m=receiver.wavelength_m)
    hardware = Hardware()
    magnification = suggested_magnification(receiver, hardware)
    progress = lambda message: print(message, flush=True)
    if args.design:
        design = auto_design(receiver, hardware, magnification*4,
                             max_nfev=args.max_nfev, progress=progress)
        result = design.best
    else:
        result = compare_sensors(receiver, hardware, magnification,
                                 max_nfev=args.max_nfev, progress=progress)
    export_comparison(result, args.output / "comparison.zip")
    report = {"hardware": asdict(result.hardware), "magnification": result.magnification,
              "metadata": result.metadata, "warnings": result.warnings,
              "sensors": {name: {"metrics": sensor.metrics, "diagnostics": sensor.diagnostics,
                                  "warnings": sensor.warnings} for name,sensor in result.results.items()}}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for name, sensor in result.results.items():
        print(f"{name}: {json.dumps(sensor.metrics)}", flush=True)
    print(f"Saved {args.output.resolve() / 'comparison.zip'}", flush=True)


if __name__ == "__main__":
    main()
