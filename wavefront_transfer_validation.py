"""Test a sensor design selected on seed 42 on held-out turbulence seeds.

Example: python wavefront_transfer_validation.py --wait-seconds 3600

Physical hardware and the beam-fill target are selected only on the training
realization. Held-out magnification uses the same predetermined amplitude-only
beam-fit rule and maximum constraint as the design benchmark. No ground-truth
phase is used to select hardware, beam fill, or magnification on held-out seeds.
This is a small paired simulation check, not a statistical generalization proof.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import monotonic, sleep, perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from phase_screens import Spectrum
from propagation import ChannelConfig, propagate_channel
from wfs_core import Hardware, ReceiverField, compare_sensors, suggested_magnification
from wavefront_benchmark import (
    SENSORS, _revision, code_fingerprints, comparison_record, write_json,
)


def select_training_candidate(case):
    """Recover the actually selected candidate, including its beam-fill rule."""
    automatic = case.get("automatic", {})
    if automatic.get("status") != "complete":
        return None
    candidates = automatic.get("candidates", automatic.get("metadata", {}).get("design_search", {}).get("candidates", []))
    matches = [row for row in candidates if row.get("eligible") and
               row.get("hardware") == automatic.get("hardware") and
               np.isclose(row.get("magnification", -1), automatic.get("magnification", -2),
                          rtol=1e-10, atol=1e-15)]
    if not matches:
        raise ValueError("Completed training design has no matching eligible hardware/magnification candidate.")
    selected = min(matches, key=lambda row: (row["score"], row["candidate"]))
    return {key: selected[key] for key in
            ("candidate", "label", "hardware", "fill_target", "magnification", "score")}


def validity_failures(record):
    """Apply the benchmark's sampling and observability gates without ranking.

    This mirrors the frozen design eligibility checks so a held-out result with
    small reported RMS cannot be called successful while its sensor is invalid.
    """
    if record.get("status") != "complete":
        return [record.get("error", "comparison failed")]
    metadata = record["metadata"]
    captured = metadata["captured_power_fraction"]
    failures = []
    if metadata["support_coverage"] < .99 or captured < .98:
        failures.append("aperture/window cropping")
    if abs(metadata.get("sampled_power_fraction", captured)-captured) > .05*captured:
        failures.append("pupil resampling changes optical power by more than 5%")
    if metadata.get("near_nyquist_edge_fraction", 0) > .001:
        failures.append("native phase approaches Nyquist")
    for sensor, estimate in record["sensors"].items():
        rms = estimate["metrics"]["rms_rad"]
        diag = estimate["diagnostics"]
        if rms is None or not np.isfinite(rms):
            failures.append(f"{sensor}: no finite continuous phase reference")
        if not diag.get("reconstruction_valid", True) or diag.get("modal_rank", 20) < 20:
            failures.append(f"{sensor}: insufficient modal observability")
        if any(not np.isfinite(diag.get(key, 0)) or diag.get(key, 0) > 1e8
               for key in ("modal_condition", "jacobian_condition")):
            failures.append(f"{sensor}: ill-conditioned inverse")
        if not diag.get("optimizer_success", True) and diag.get("image_fit_error", 1) > 1e-6:
            failures.append(f"{sensor}: inverse did not converge")
        if diag.get("measured_pupil_power_fraction", 1) < .9:
            failures.append(f"{sensor}: fewer than 90% of pupil power measured")
        if diag.get("camera_power_fraction", 1) > 1.05:
            failures.append(f"{sensor}: detector sampling overcounts optical power")
        if diag.get("camera_edge_energy_fraction", 0) > .01:
            failures.append(f"{sensor}: more than 1% detector signal reaches outer five pixels")
        if diag.get("camera_extent_m", 0)/2 > diag.get("objective_nyquist_halfwidth_m", np.inf):
            failures.append(f"{sensor}: objective Fourier sampling is aliased")
    return failures


def _evaluate(receiver, hardware, magnification, max_nfev):
    # Separate sensor calls preserve one sensor's result if the other fails.
    sensors, metadata, warnings, errors = {}, None, [], []
    for sensor in SENSORS:
        try:
            comparison = compare_sensors(receiver, hardware, magnification,
                                         max_nfev=max_nfev, sensor_types=(sensor,))
            record = comparison_record(comparison, receiver)
            metadata = record["metadata"]
            warnings = record["warnings"]
            sensors.update(record["sensors"])
        except (ValueError, np.linalg.LinAlgError) as exc:
            errors.append(f"{sensor}: {exc}")
            sensors[sensor] = {"status": "failed", "error": str(exc)}
    record = {"status": "failed" if errors else "complete",
              "hardware": asdict(hardware), "magnification": float(magnification),
              "metadata": metadata, "warnings": warnings, "sensors": sensors}
    if errors:
        record["error"] = "; ".join(errors)
    record["validity_failures"] = validity_failures(record)
    record["eligible"] = not record["validity_failures"]
    values = [entry.get("metrics", {}).get("rms_rad") for entry in sensors.values()]
    record["mean_continuous_rms_rad"] = (float(np.mean(values)) if
        len(values) == len(SENSORS) and all(value is not None and np.isfinite(value) for value in values) else None)
    record["mean_valid_continuous_rms_rad"] = record["mean_continuous_rms_rad"] if record["eligible"] else None
    return record


def validate_transfer(case, heldout_seeds, *, max_nfev=75, progress=print):
    selected = select_training_candidate(case)
    result = {"cn2": case["cn2"], "training_seed": case["seed"],
              "training_design_status": case.get("automatic", {}).get("status"),
              "training_code_fingerprints": case.get("code_fingerprints"),
              "selected_candidate": selected, "heldout": []}
    if selected is None:
        result.update(status="not_tested_no_feasible_training_design",
                      reason=case.get("automatic", {}).get("error", "No selected training design"))
        return result
    hardware = Hardware(**selected["hardware"])
    manual_hardware = Hardware(**case["manual_hardware"])
    for seed in heldout_seeds:
        if seed == case["seed"]:
            raise ValueError("Training seed cannot be reused as a held-out seed.")
        started = perf_counter()
        channel = dict(case["channel"])
        channel["spectrum"] = Spectrum(**channel["spectrum"])
        channel["seed"] = int(seed)
        config = ChannelConfig(**channel)
        propagated = propagate_channel(config, emit_warnings=False)
        receiver = ReceiverField(propagated.field, propagated.x_m, config.wavelength,
                                 f"Held-out seed {seed}; design trained on seed {case['seed']}",
                                 {"source_parameters": asdict(config), "source_warnings": propagated.warnings})
        manual_scale = suggested_magnification(receiver, manual_hardware)
        maximum_scale = manual_scale*4
        requested_scale = suggested_magnification(receiver, hardware, selected["fill_target"])
        scale = min(maximum_scale, requested_scale)
        manual = _evaluate(receiver, manual_hardware, manual_scale, max_nfev)
        transfer = _evaluate(receiver, hardware, scale, max_nfev)
        paired = manual["eligible"] and transfer["eligible"]
        improvement = (manual["mean_valid_continuous_rms_rad"]-transfer["mean_valid_continuous_rms_rad"]
                       if paired else None)
        item = {"seed": int(seed), "channel": asdict(config),
                "maximum_magnification": maximum_scale,
                "requested_magnification": requested_scale,
                "magnification_was_capped": requested_scale > maximum_scale,
                "manual": manual, "frozen_design": transfer,
                "paired_valid": paired, "paired_improvement_rad": improvement,
                "improved": bool(improvement > 0) if paired else None,
                "elapsed_s": perf_counter()-started}
        result["heldout"].append(item)
        progress(f"Transfer Cn2={case['cn2']:.3g}, train={case['seed']}, held-out={seed}: "
                 f"manual={manual['mean_continuous_rms_rad']} frozen={transfer['mean_continuous_rms_rad']} "
                 f"paired_valid={paired}")
    result["status"] = "complete"
    result["summary"] = {
        "heldout_realizations": len(result["heldout"]),
        "frozen_design_valid_count": sum(item["frozen_design"]["eligible"] for item in result["heldout"]),
        "paired_valid_count": sum(item["paired_valid"] for item in result["heldout"]),
        "improved_count_among_paired_valid": sum(item["improved"] is True for item in result["heldout"]),
        "mean_paired_improvement_rad": (float(np.mean([item["paired_improvement_rad"] for item in result["heldout"]
                                                       if item["paired_valid"]]))
                                         if any(item["paired_valid"] for item in result["heldout"]) else None),
    }
    return result


def _load_training_case(directory, cn2, seed):
    # Case checkpoints are written before results.json is refreshed. A partially
    # written JSON is retried on the next poll instead of being treated as data.
    candidates = sorted((directory/"cases").glob(f"cn2_{cn2:.8e}_seed_{seed}_n_*_screens_*.json"))
    if len(candidates) > 1:
        raise ValueError("Multiple grids/screen counts found for a training case; use a dedicated benchmark directory.")
    if candidates:
        try:
            return json.loads(candidates[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    try:
        report = json.loads((directory/"results.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    matches = [case for case in report.get("cases", []) if case["seed"] == seed and
               np.isclose(case["cn2"], cn2, rtol=1e-8, atol=0)]
    return matches[0] if matches else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("sensor_validation/turbulence_1km"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--heldout-seeds", type=int, nargs="+", default=[43, 44])
    parser.add_argument("--cn2", type=float, nargs="+", default=np.logspace(-15, -13, 5).tolist())
    parser.add_argument("--max-nfev", type=int, default=75)
    parser.add_argument("--wait-seconds", type=float, default=0)
    args = parser.parse_args()
    if args.training_seed in args.heldout_seeds or len(set(args.heldout_seeds)) != len(args.heldout_seeds):
        raise ValueError("Held-out seeds must be unique and different from the training seed.")
    destination = args.output or args.source/"transfer_validation.json"
    fingerprints = code_fingerprints()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = {"format_version": 1, "code_revision": _revision(),
              "code_fingerprints": fingerprints, "script_sha256": script_hash,
              "settings": {"training_seed": args.training_seed, "heldout_seeds": args.heldout_seeds,
                           "cn2": args.cn2, "max_nfev": args.max_nfev},
              "protocol": "Select hardware and beam-fill target using seed42 only. Freeze both; fit telescope scale from held-out intensity using that fill target, capped at4x the held-out manual fit. No held-out truth-based design search.",
              "interpretation": "Two held-out seeds per tested Cn2. Results are paired simulation evidence, not a generalization guarantee. Failed or ineligible results are never counted as improvement. Conventional RMS comparisons can use slightly different transmitted masks, each required to cover>=99% of illuminated support.",
              "cases": []}
    deadline = monotonic()+max(args.wait_seconds, 0)
    pending = list(args.cn2)
    with threadpool_limits(limits=1):
        while pending:
            progressed = False
            for cn2 in list(pending):
                case = _load_training_case(args.source, cn2, args.training_seed)
                if case is None:
                    continue
                if case.get("code_fingerprints") != fingerprints:
                    raise ValueError("Training benchmark source differs from the currently loaded code; rerun using the same frozen sources.")
                row = validate_transfer(case, args.heldout_seeds, max_nfev=args.max_nfev,
                                        progress=lambda message: print(message, flush=True))
                report["cases"].append(row)
                report["cases"].sort(key=lambda entry: entry["cn2"])
                pending.remove(cn2)
                report["pending_cn2"] = pending.copy()
                report["complete"] = not pending
                report["code_changed_during_run"] = fingerprints != code_fingerprints()
                write_json(destination, report)
                progressed = True
            if not pending or monotonic() >= deadline:
                break
            if not progressed:
                sleep(min(5, max(0, deadline-monotonic())))
    report.update(pending_cn2=pending, complete=not pending,
                  code_changed_during_run=fingerprints != code_fingerprints())
    write_json(destination, report)
    print(f"Saved transfer validation to {destination.resolve()}; complete={not pending}", flush=True)


if __name__ == "__main__":
    main()
