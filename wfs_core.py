"""Receiver telescope, image-based sensor comparison and bounded design search.

SI units are used except in Hardware, whose field names carry their units.
The inverse receives calibrated pupil amplitude, never the generating phase.
Ground truth is used only by evaluation and the explicitly supervised design search.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field as dataclass_field
import io
import json
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np
from scipy import ndimage
from threadpoolctl import threadpool_limits

from plenoptic_studio.optics import CancelledError, MODES, zernike


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")
    return float(value)


def _cancel(cancel):
    if cancel is not None and cancel():
        raise CancelledError("Wavefront sensor operation cancelled.")


@dataclass(frozen=True)
class Hardware:
    objective_diameter_mm: float = 1.2
    objective_focal_mm: float = 80.0
    mla_pitch_um: float = 150.0
    mla_focal_mm: float = 5.0
    pixel_um: float = 5.0
    camera_pixels: int = 256
    pupil_resolution: int = 96

    def __post_init__(self):
        for name in ("objective_diameter_mm", "objective_focal_mm", "mla_pitch_um", "mla_focal_mm", "pixel_um"):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        for name, low, high in (("camera_pixels", 64, 384), ("pupil_resolution", 32, 128)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value % 2 or not low <= value <= high:
                raise ValueError(f"{name} must be an even integer between {low} and {high}.")
            object.__setattr__(self, name, int(value))
        if self.mla_pitch_um / self.pixel_um < 4:
            raise ValueError("At least four detector pixels per lenslet pitch are required.")
        if self.window_m / (self.mla_pitch_um * 1e-6) < 3:
            raise ValueError("The detector must cover at least three lenslet pitches.")

    @property
    def window_m(self):
        return self.camera_pixels * self.pixel_um * 1e-6

    @property
    def observable_diameter_m(self):
        # Pupil image must also fit in a plenoptic lenslet: b/a * D <= pitch.
        return min(self.window_m, self.objective_diameter_mm * 1e-3,
                   self.mla_pitch_um * 1e-6 * self.objective_focal_mm / self.mla_focal_mm)


@dataclass(frozen=True)
class ReceiverField:
    field: np.ndarray
    axis_m: np.ndarray
    wavelength_m: float
    label: str = "Receiver field"
    metadata: dict = dataclass_field(default_factory=dict)

    def __post_init__(self):
        wave = np.asarray(self.field, dtype=np.complex128).copy()
        axis = np.asarray(self.axis_m, dtype=float).copy()
        if wave.ndim != 2 or wave.shape[0] != wave.shape[1] or wave.shape[0] < 8:
            raise ValueError("Receiver field must be a square array with at least eight samples per side.")
        if axis.shape != (wave.shape[0],) or not np.isfinite(axis).all():
            raise ValueError("Receiver coordinate axis must match the field.")
        steps = np.diff(axis)
        if np.any(steps <= 0) or not np.allclose(steps, steps[0], rtol=1e-6, atol=1e-15):
            raise ValueError("Receiver coordinate axis must be uniformly increasing.")
        if not np.isfinite(wave).all() or np.sum(abs(wave)**2) <= 0:
            raise ValueError("Receiver field must be finite and contain nonzero optical power.")
        object.__setattr__(self, "wavelength_m", _positive(self.wavelength_m, "wavelength_m"))
        wave.setflags(write=False)
        axis.setflags(write=False)
        object.__setattr__(self, "field", wave)
        object.__setattr__(self, "axis_m", axis)
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass
class PreparedPupil:
    field: np.ndarray
    axis_m: np.ndarray
    mask: np.ndarray
    native_mask: np.ndarray
    magnification: float
    metadata: dict
    warnings: list[str]


@dataclass
class SensorResult:
    sensor: str
    image: np.ndarray
    camera_axis_m: np.ndarray
    reconstructed_phase: np.ndarray
    residual_phase: np.ndarray
    metrics: dict
    warnings: list[str]
    diagnostics: dict
    coefficients: np.ndarray


@dataclass
class Comparison:
    hardware: Hardware
    magnification: float
    axis_m: np.ndarray
    truth_phase: np.ndarray
    mask: np.ndarray
    results: dict[str, SensorResult]
    warnings: list[str]
    metadata: dict
    native_axis_m: np.ndarray | None = None
    native_truth_phase: np.ndarray | None = None
    native_mask: np.ndarray | None = None


@dataclass
class DesignResult:
    best: Comparison
    candidates: list[dict]


def load_receiver(work_dir, index=0):
    """Read one coherent center-wavelength realization from a Studio v3 run."""
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index < 0:
        raise ValueError("Realization index must be a nonnegative integer.")
    work_dir = Path(work_dir)
    manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    params = manifest.get("parameters", {})
    if "iterations" in params and index >= params["iterations"]:
        raise ValueError("Requested realization is outside this simulation.")
    folder = work_dir / f"realization_{index + 1:04d}"
    amplitude_path = folder / "final_center_amplitude.npy"
    if not amplitude_path.exists():
        if params.get("fwhm_nm", manifest.get("wavelength_spectrum", {}).get("fwhm_nm", 0)) > 0:
            raise ValueError("Broadband output requires final_center_amplitude.npy; spectral RMS amplitude is not a coherent field.")
        amplitude_path = folder / "final_amplitude.npy"
    amplitude = np.load(amplitude_path, allow_pickle=False)
    phase = np.load(folder / "final_phase_rad.npy", allow_pickle=False)
    if amplitude.shape != phase.shape or not np.isfinite(amplitude).all() or np.any(amplitude < 0):
        raise ValueError("Receiver amplitude and phase arrays are inconsistent.")
    x = np.load(work_dir / "coordinates" / "final_x_m.npy", allow_pickle=False)
    y = np.load(work_dir / "coordinates" / "final_y_m.npy", allow_pickle=False)
    if (x.shape != amplitude.shape or y.shape != amplitude.shape or
            not np.allclose(x, x[0, :][None, :], rtol=1e-7, atol=1e-14) or
            not np.allclose(y, y[:, 0][:, None], rtol=1e-7, atol=1e-14) or
            not np.allclose(x[0, :], y[:, 0], rtol=1e-7, atol=1e-14)):
        raise ValueError("Receiver x/y coordinates must describe the same square uniform grid.")
    wavelength = manifest.get("wavelength_m", params.get("wavelength_nm", 1550.0) * 1e-9)
    return ReceiverField(amplitude * np.exp(1j * phase), x[0], wavelength,
                         f"Realization {index + 1}",
                         {"source": str(work_dir), "realization": int(index + 1),
                          "source_bandwidth_nm": params.get("fwhm_nm", 0),
                          "source_parameters": params, "base_seed": manifest.get("base_seed"),
                          "source_warnings": manifest.get("warnings", [])})


def suggested_magnification(receiver, hardware, fill=0.8):
    """Fit the on-axis radius containing 99.5% of receiver power to the window."""
    if not np.isfinite(fill) or not 0 < fill <= 1:
        raise ValueError("Beam fill must be in (0, 1].")
    x, y = np.meshgrid(receiver.axis_m, receiver.axis_m)
    radius = np.hypot(x, y).ravel()
    weight = (abs(receiver.field)**2).ravel()
    order = np.argsort(radius)
    i = np.searchsorted(np.cumsum(weight[order]), .995 * weight.sum())
    r = max(radius[order[min(i, len(order)-1)]], np.diff(receiver.axis_m)[0])
    return float(fill * hardware.observable_diameter_m / (2*r))


def prepare_pupil(receiver, hardware, magnification):
    """Ideal telescope U_s(x,y)=U_r(x/M,y/M)/M; no refocus or phase removal."""
    m = _positive(magnification, "Telescope magnification")
    n = hardware.pupil_resolution
    axis = (np.arange(n) - (n-1)/2) * hardware.window_m/n
    sx, sy = np.meshgrid(axis, axis)
    step = receiver.axis_m[1] - receiver.axis_m[0]
    coords = np.array([(sy/m - receiver.axis_m[0])/step, (sx/m - receiver.axis_m[0])/step])
    # Interpolating the wrapped phase would create false discontinuities at +/-pi.
    wave = (ndimage.map_coordinates(receiver.field.real, coords, order=1, mode="constant", cval=0) +
            1j*ndimage.map_coordinates(receiver.field.imag, coords, order=1, mode="constant", cval=0))/m
    aperture = sx*sx + sy*sy <= (hardware.objective_diameter_mm*1e-3/2)**2
    wave *= aperture
    intensity = abs(wave)**2
    if intensity.max() <= 0 or np.count_nonzero(intensity > .001*intensity.max()) < 32:
        raise ValueError("Too little illuminated pupil is sampled; increase magnification or adjust aperture/window.")
    mask = aperture & (intensity > .001*intensity.max())
    nx, ny = np.meshgrid(receiver.axis_m*m, receiver.axis_m*m)
    native_aperture = ((nx*nx + ny*ny <= (hardware.objective_diameter_mm*1e-3/2)**2) &
                       (abs(nx) <= hardware.window_m/2) & (abs(ny) <= hardware.window_m/2))
    native_intensity = abs(receiver.field)**2
    native_illuminated = native_intensity > .001*native_intensity.max()
    native_mask = native_aperture & native_illuminated
    if np.count_nonzero(native_mask) < 32:
        raise ValueError("Fewer than 32 illuminated native receiver samples fit the sensor aperture.")
    source_power = native_intensity.sum()*step**2
    captured = float(native_intensity[native_aperture].sum()/native_intensity.sum())
    coverage = float(np.count_nonzero(native_mask)/np.count_nonzero(native_illuminated))
    sampled_power = float(intensity.sum()*(hardware.window_m/n)**2/source_power)
    warnings = []
    if captured < .99:
        warnings.append(f"Telescope/aperture transmits {captured:.1%} of native receiver power; clipped phase is excluded from the comparison.")
    if coverage < .99:
        warnings.append(f"Native illuminated support coverage is {coverage:.1%}; inspect cropping before interpreting RMS.")
    if abs(sampled_power-captured) > .05*captured:
        warnings.append("Complex-field resampling changes integrated power by more than 5%; increase pupil resolution and verify convergence.")
    if hardware.mla_pitch_um*1e-6/(hardware.window_m/n) < 6:
        warnings.append("Fewer than six pupil samples per lenslet; Shack–Hartmann subaperture diffraction may be inaccurate.")
    native_phase = np.angle(receiver.field)
    high_steps, edges = 0, 0
    for ax in (0, 1):
        pair = (np.take(native_mask, range(native_mask.shape[ax]-1), axis=ax) &
                np.take(native_mask, range(1,native_mask.shape[ax]), axis=ax))
        jumps = abs(np.angle(np.exp(1j*np.diff(native_phase, axis=ax))))
        high_steps += np.count_nonzero((jumps > .8*np.pi) & pair)
        edges += np.count_nonzero(pair)
    if high_steps:
        warnings.append(f"{high_steps/max(edges,1):.2%} of illuminated native phase edges exceed 0.8π; phase aliasing cannot be ruled out.")
    return PreparedPupil(wave, axis, mask, native_mask, m,
                         {"captured_power_fraction": captured, "support_coverage": coverage,
                          "sampled_power_fraction": sampled_power,
                          "pupil_step_m": hardware.window_m/n, "source_step_m": float(step),
                          "near_nyquist_edge_fraction": high_steps/max(edges,1),
                          "observable_diameter_m": hardware.observable_diameter_m,
                          "telescope_model": "U_sensor(x,y) = U_receiver(x/M,y/M)/M; ideal geometric relay"}, warnings)


def unwrap_masked(phase, mask):
    """Unwrap a connected masked phase graph and verify every available edge.

    A nonzero loop residue or disconnected support has no unique continuous
    phase surface under this model, so conventional RMS is reported unavailable.
    """
    phase, mask = np.asarray(phase, float), np.asarray(mask, bool)
    if phase.shape != mask.shape or phase.ndim != 2 or not np.isfinite(phase[mask]).all() or not mask.any():
        raise ValueError("Phase and nonempty finite mask must be matching 2D arrays.")
    labels, count = ndimage.label(mask)
    if count != 1:
        return None, "Illuminated support is disconnected; relative component pistons are unobservable."
    # Breadth-first spanning tree. Verification below prevents accepting a branch-cut-dependent result.
    from collections import deque
    start = tuple(np.argwhere(mask)[0])
    result = np.full(phase.shape, np.nan)
    result[start] = phase[start]
    queue = deque([start])
    rows, cols = phase.shape
    while queue:
        r, c = queue.popleft()
        for rr, cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
            if 0 <= rr < rows and 0 <= cc < cols and mask[rr,cc] and np.isnan(result[rr,cc]):
                result[rr,cc] = result[r,c] + np.angle(np.exp(1j*(phase[rr,cc]-phase[r,c])))
                queue.append((rr,cc))
    for axis in (0,1):
        pair = (np.take(mask, range(mask.shape[axis]-1), axis=axis) &
                np.take(mask, range(1,mask.shape[axis]), axis=axis))
        mismatch = np.diff(result, axis=axis) - np.angle(np.exp(1j*np.diff(phase, axis=axis)))
        if np.any(abs(mismatch[pair]) > 1e-5):
            return None, "Phase contains loop residues (vortices/undersampling); a unique continuous phase RMS is unavailable."
    result[mask] -= result[mask].mean()
    return result, ""


def phase_metrics(truth, reconstruction, mask, wavelength_m):
    """Equal-area RMS, removing only piston. Truth may be wrapped; reconstruction is continuous."""
    truth, reconstruction, mask = np.asarray(truth,float), np.asarray(reconstruction,float), np.asarray(mask,bool)
    if truth.shape != reconstruction.shape or truth.shape != mask.shape or not np.isfinite(reconstruction[mask]).all():
        raise ValueError("Truth, reconstruction and mask must match and be finite on the pupil.")
    _positive(wavelength_m, "wavelength_m")
    unwrapped, reason = unwrap_masked(truth, mask)
    difference = reconstruction[mask] - truth[mask]
    circular_piston = np.angle(np.mean(np.exp(1j*difference)))
    wrapped = np.angle(np.exp(1j*(difference-circular_piston)))
    rms = None
    if unwrapped is not None:
        error = reconstruction[mask] - unwrapped[mask]
        error -= error.mean()
        rms = float(np.sqrt(np.mean(error**2)))
    return {"rms_rad": rms, "wrapped_rms_rad": float(np.sqrt(np.mean(wrapped**2))),
            "opd_rms_nm": None if rms is None else rms*wavelength_m/(2*np.pi)*1e9,
            "coverage": float(mask.mean()), "evaluated_samples": int(mask.sum()),
            "unwrapped_rms_available": rms is not None, "unwrapped_rms_reason": reason,
            "piston_only": True, "phase_metric_weighting": "uniform area; threshold intensity > 0.001 peak"}


def _native_reconstruction(coefficients, receiver, hardware, magnification):
    coord = receiver.axis_m * magnification / (hardware.window_m/2)
    xx, yy = np.meshgrid(coord, coord)
    return sum(float(c)*zernike(mode.n, mode.m, xx, yy) for c, mode in zip(coefficients, MODES))


def compare_sensors(receiver, hardware, magnification, max_nfev=25,
                    sensor_types=("plenoptic", "shack_hartmann"), progress=None, cancel=None):
    from wfs_models import sample_plenoptic, sample_shack_hartmann
    sensor_types = tuple(dict.fromkeys(sensor_types))
    if not sensor_types or any(s not in ("plenoptic", "shack_hartmann") for s in sensor_types):
        raise ValueError("Select plenoptic and/or shack_hartmann.")
    if isinstance(max_nfev,bool) or not isinstance(max_nfev,(int,np.integer)) or not 1 <= max_nfev <= 100:
        raise ValueError("Inverse iterations must be an integer in [1, 100].")
    _cancel(cancel)
    started = perf_counter()
    pupil = prepare_pupil(receiver, hardware, magnification)
    wrapped_truth = np.angle(pupil.field)
    truth, reason = unwrap_masked(wrapped_truth, pupil.mask)
    if truth is None:
        truth = wrapped_truth.copy()
    results = {}
    warnings = list(pupil.warnings)
    if reason:
        warnings.append(reason)
    functions = {"plenoptic": sample_plenoptic, "shack_hartmann": sample_shack_hartmann}
    with threadpool_limits(limits=1, user_api="blas"):
        for sensor in sensor_types:
            _cancel(cancel)
            if progress:
                progress(f"Sampling {sensor.replace('_',' ')}…")
            data = functions[sensor](pupil.field, pupil.axis_m, receiver.wavelength_m, hardware,
                                    max_nfev=max_nfev, progress=progress, cancel=cancel)
            coeff = np.asarray(data["coefficients"])
            native = _native_reconstruction(coeff, receiver, hardware, magnification)
            metrics = phase_metrics(np.angle(receiver.field), native, pupil.native_mask, receiver.wavelength_m)
            metrics.update(coverage=pupil.metadata["support_coverage"],
                           captured_power_fraction=pupil.metadata["captured_power_fraction"],
                           evaluation_grid="original receiver grid, before telescope resampling")
            reconstructed = np.asarray(data["reconstructed_phase"]).copy()
            if reason:
                delta = reconstructed - wrapped_truth
                piston = np.angle(np.mean(np.exp(1j*delta[pupil.mask])))
                residual = np.angle(np.exp(1j*(delta-piston)))
            else:
                delta = reconstructed - truth
                residual = delta - np.mean(delta[pupil.mask])
            residual[~pupil.mask] = np.nan
            sensor_warnings = list(data.get("warnings", []))
            if metrics["unwrapped_rms_reason"]:
                sensor_warnings.append(metrics["unwrapped_rms_reason"])
            results[sensor] = SensorResult(sensor, data["image"], data["camera_axis_m"], reconstructed,
                                           residual, metrics, sensor_warnings, data.get("diagnostics", {}), coeff)
    metadata = {**pupil.metadata, "receiver_label": receiver.label, "receiver": receiver.metadata,
                "wavelength_m": receiver.wavelength_m, "elapsed_s": perf_counter()-started,
                "display_phase": "wrapped" if reason else "continuous",
                "model": "central-wavelength scalar paraxial; noiseless ideal lenses; calibrated pupil amplitude; 20 nonpiston Zernike modes",
                "metric_note": "Native receiver grid; piston only. No tilt/defocus removal or truth-based phase initialization.",
                "max_nfev": int(max_nfev)}
    return Comparison(hardware, float(magnification), pupil.axis_m, truth, pupil.mask, results,
                      warnings, metadata, receiver.axis_m.copy(), np.angle(receiver.field), pupil.native_mask)


def _design_candidates(hardware):
    """Include the manual fit, then a bounded search with finer pupil sampling."""
    candidates = [(hardware, .80, "current hardware / manual beam fit")]
    variants = [({}, "refined pupil"),
                ({"objective_focal_mm": hardware.objective_focal_mm*1.5}, "longer objective"),
                ({"mla_focal_mm": hardware.mla_focal_mm*.75}, "shorter MLA"),
                ({"mla_pitch_um": hardware.mla_pitch_um*1.25}, "larger lenslets"),
                ({"mla_focal_mm": hardware.mla_focal_mm*.5}, "short MLA"),
                ({"mla_pitch_um": hardware.mla_pitch_um*1.25,
                  "mla_focal_mm": hardware.mla_focal_mm*.5}, "larger lenslets / short MLA")]
    seen = {(tuple(asdict(hardware).values()), .80)}
    for changes, label in variants:
        values = {**asdict(hardware), "pupil_resolution": 128, **changes}
        for fill in (.70, .80, .90):
            key = (tuple(values.values()), fill)
            if key not in seen:
                seen.add(key)
                candidates.append((values, fill, label))
    return candidates


def auto_design(receiver, hardware, max_magnification, max_nfev=75, progress=None, cancel=None):
    """Best of up to 19 explicitly bounded shared-hardware designs on this realization.

    Minimize mean *native unwrapped phase RMS* across both sensors, requiring
    >=99% illuminated support and >=98% power. Truth scores the design, never the inverse.
    """
    maximum = _positive(max_magnification, "Maximum telescope magnification")
    if isinstance(max_nfev, bool) or not isinstance(max_nfev, (int, np.integer)) or not 1 <= max_nfev <= 100:
        raise ValueError("Inverse iterations must be an integer in [1, 100].")
    variants = _design_candidates(hardware)
    candidates, best, best_score = [], None, float("inf")
    for values, fill, label in variants:
        _cancel(cancel)
        row = {"candidate": len(candidates)+1,
               "hardware": asdict(values) if isinstance(values, Hardware) else values,
               "magnification": None, "fill_target": fill, "label": label,
               "eligible": False, "score": None, "status": "pending"}
        try:
            hw = values if isinstance(values, Hardware) else Hardware(**values)
        except ValueError as exc:
            row["status"] = f"rejected: invalid hardware: {exc}"
            candidates.append(row)
            continue
        m = min(maximum, suggested_magnification(receiver, hw, fill))
        row["magnification"] = m
        if progress:
            progress(f"Design {row['candidate']}/{len(variants)}: {label}, beam fill {fill:.0%}…")
        try:
            _cancel(cancel)
            result = compare_sensors(receiver, hw, m, max_nfev, progress=progress, cancel=cancel)
            row["metrics"] = {s: r.metrics for s,r in result.results.items()}
            row["diagnostics"] = {s: r.diagnostics for s,r in result.results.items()}
            row["sampling"] = {key: result.metadata.get(key) for key in
                               ("support_coverage", "captured_power_fraction", "sampled_power_fraction",
                                "near_nyquist_edge_fraction", "pupil_step_m")}
            row["warnings"] = result.warnings + [w for r in result.results.values() for w in r.warnings]
            rms = [r.metrics["rms_rad"] for r in result.results.values()]
            failures = []
            captured = result.metadata["captured_power_fraction"]
            if result.metadata["support_coverage"] < .99 or captured < .98:
                failures.append("aperture/window cropping")
            if any(v is None or not np.isfinite(v) for v in rms):
                failures.append("no finite continuous phase reference")
            if abs(result.metadata.get("sampled_power_fraction", captured)-captured) > .05*captured:
                failures.append("pupil resampling changes optical power by more than 5%")
            if result.metadata.get("near_nyquist_edge_fraction", 0) > .001:
                failures.append("native phase approaches Nyquist; increase propagation grid")
            for sensor, estimate in result.results.items():
                diag = estimate.diagnostics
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
                    failures.append(f"{sensor}: more than 1% detector signal reaches the outer five pixels")
                if diag.get("camera_extent_m", 0)/2 > diag.get("objective_nyquist_halfwidth_m", np.inf):
                    failures.append(f"{sensor}: objective Fourier sampling is aliased")
            if failures:
                row["status"] = "rejected: " + "; ".join(failures)
            else:
                score = float(np.mean(rms))
                row.update(eligible=True, score=score, status="evaluated")
                if score < best_score:
                    best, best_score = result, score
        except CancelledError:
            raise
        except (ValueError, np.linalg.LinAlgError) as exc:
            row["status"] = f"rejected: {exc}"
        candidates.append(row)
    if best is None:
        error = ValueError(f"No feasible design among {len(candidates)} candidates. Inspect phase topology, sampling, coverage and convergence in the candidate diagnostics. Current settings are retained.")
        error.candidates = candidates
        raise error
    best.metadata["design_search"] = {"objective": "mean unwrapped native-grid RMS (radians) of both sensors",
                                     "scope": "up to 19 shared-hardware candidates including the manual beam fit, one frozen receiver realization; not a global optimum or an out-of-sample guarantee",
                                     "minimum_support_coverage": .99, "minimum_captured_power": .98,
                                     "maximum_resampling_power_change": .05,
                                     "baseline_included": True, "candidate_count": len(candidates),
                                     "supervised_truth_scoring": True, "best_score_rad": best_score,
                                     "candidates": candidates}
    return DesignResult(best, candidates)


def export_comparison(comparison, path):
    """Portable ZIP: full numeric results, JSON provenance/settings and PNG comparison."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"axis_m": comparison.axis_m, "truth_phase": comparison.truth_phase, "mask": comparison.mask,
              "native_axis_m": comparison.native_axis_m, "native_truth_phase": comparison.native_truth_phase,
              "native_mask": comparison.native_mask}
    report = {"format_version": 1, "hardware": asdict(comparison.hardware),
              "magnification": comparison.magnification, "metadata": comparison.metadata,
              "warnings": comparison.warnings, "sensors": {}}
    figure = Figure(figsize=(13, 3.7*len(comparison.results)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(comparison.results), 4, squeeze=False)
    for row, (name, result) in enumerate(comparison.results.items()):
        for key in ("image", "camera_axis_m", "reconstructed_phase", "residual_phase", "coefficients"):
            arrays[f"{name}_{key}"] = getattr(result, key)
        report["sensors"][name] = {"metrics": result.metrics, "warnings": result.warnings, "diagnostics": result.diagnostics}
        truth = np.where(comparison.mask, comparison.truth_phase, np.nan)
        rec = np.where(comparison.mask, result.reconstructed_phase, np.nan)
        rec -= np.nanmean(rec)
        common = np.nanmax(abs(truth)) or 1
        for col, (data, title) in enumerate(((result.image, f"{name}: detector"), (truth, "Sampled truth [rad]"),
                                            (rec, "Reconstruction [rad]"), (result.residual_phase, "Residual [rad]"))):
            opts = {"cmap": "magma"} if col == 0 else {"cmap": "RdBu_r"}
            if col in (1,2):
                opts.update(vmin=-common, vmax=common)
            im = axes[row,col].imshow(data, origin="lower", **opts)
            axes[row,col].set_title(title, fontsize=10)
            axes[row,col].set_xticks([])
            axes[row,col].set_yticks([])
            figure.colorbar(im, ax=axes[row,col], shrink=.8)
    figure.suptitle("Wavefront sensor comparison — RMS evaluated on the original receiver grid")
    data_buffer, image_buffer = io.BytesIO(), io.BytesIO()
    np.savez_compressed(data_buffer, **{k:v for k,v in arrays.items() if v is not None})
    figure.savefig(image_buffer, format="png", dpi=140)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("comparison.json", json.dumps(report, indent=2, allow_nan=False))
        archive.writestr("arrays.npz", data_buffer.getvalue())
        archive.writestr("comparison.png", image_buffer.getvalue())
    return path
