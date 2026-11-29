"""Detector-based wavefront sensing of an arbitrary, calibrated complex pupil.

The plenoptic propagation and nonlinear inverse are adapted from the vendored
``plenoptic_studio.optics`` module. Neither inverse receives the generating
phase: the pupil amplitude is an explicitly assumed calibration measurement.
The Shack--Hartmann model assumes independent lenslet focal spots (no coherent
inter-lenslet interference), sampled on the requested finite detector pixels.
All lengths at this module's public boundary are in metres except hardware
settings, whose units are part of their names.
"""
from __future__ import annotations

import numpy as np
from scipy import fft
from threadpoolctl import threadpool_limits

from plenoptic_studio.optics import (
    MODES, CancelledError, OpticalModel, Parameters, validate_parameters, zernike,
)


def _cancelled(cancel):
    if cancel is not None and cancel():
        raise CancelledError("Wavefront sensing cancelled.")


def _validate(field, axis_m, wavelength_m, hardware, max_nfev):
    field = np.asarray(field, dtype=complex)
    axis = np.asarray(axis_m, dtype=float)
    if field.ndim != 2 or field.shape[0] != field.shape[1] or field.shape[0] < 8:
        raise ValueError("The sampled pupil must be a square complex field of at least 8 pixels per axis.")
    if axis.shape != (field.shape[0],) or not np.all(np.isfinite(axis)):
        raise ValueError("The pupil coordinate axis must match the square field.")
    if not np.all(np.isfinite(field)) or np.sum(np.abs(field)**2) <= 0:
        raise ValueError("The pupil field must be finite and contain nonzero power.")
    step = float(axis[1] - axis[0])
    if step <= 0 or not np.allclose(np.diff(axis), step, rtol=1e-8, atol=step*1e-8):
        raise ValueError("The pupil coordinates must increase with uniform spacing.")
    if not np.allclose(axis, -axis[::-1], rtol=1e-8, atol=step*1e-7):
        raise ValueError("The sensor requires a pupil axis centered symmetrically about zero.")
    if not np.isfinite(wavelength_m) or wavelength_m <= 0:
        raise ValueError("Wavelength must be positive and finite.")
    pixels = hardware.camera_pixels
    if isinstance(pixels, bool) or int(pixels) != pixels or not 64 <= pixels <= 384 or pixels % 2:
        raise ValueError("Camera pixels must be an even integer from 64 to 384.")
    if isinstance(max_nfev, bool) or int(max_nfev) != max_nfev or max_nfev < 1:
        raise ValueError("The reconstruction iteration budget must be a positive integer.")
    p = Parameters(
        objective_diameter_mm=float(hardware.objective_diameter_mm),
        objective_focal_mm=float(hardware.objective_focal_mm),
        mla_pitch_um=float(hardware.mla_pitch_um),
        mla_focal_mm=float(hardware.mla_focal_mm),
        pixel_um=float(hardware.pixel_um),
        beam_diameter_mm=step*len(axis)*1e3,
        wavelength_nm=float(wavelength_m)*1e9,
        bandwidth_nm=0.0,
        phase_ptp_rad=0.0,
    )
    warnings = validate_parameters(p)
    return field, axis, step, p, warnings


class _CalibratedPlenopticModel(OpticalModel):
    """Upstream image inverse, with an exact supplied pupil and detector grid.

    This initializer follows upstream's physical Fourier/Fresnel expressions
    rather than its automatic seven-pitch detector sizing and 384-pixel cap.
    The upstream source is preserved unchanged for provenance.
    """

    def __init__(self, amplitude, axis_m, p, camera_pixels):
        self.p = p
        self.warnings = validate_parameters(p)
        self.axis = np.asarray(axis_m, dtype=float)*1e3
        self.pupil_resolution = len(self.axis)
        xp, yp = np.meshgrid(np.asarray(axis_m), np.asarray(axis_m))
        radius = p.objective_diameter_mm*0.5e-3
        self.mask = (xp*xp+yp*yp <= radius*radius) & (amplitude > 0)
        self.intensity = np.asarray(amplitude, dtype=float)**2*self.mask
        if np.count_nonzero(self.mask) < 16:
            raise ValueError("At least 16 illuminated pupil samples are required for reconstruction.")
        basis_radius = p.beam_diameter_mm*0.5e-3
        self.basis = np.stack([zernike(mode.n, mode.m, xp/basis_radius, yp/basis_radius) for mode in MODES])
        self.basis[:, ~self.mask] = 0
        self.theta = np.arctan2(yp, xp)
        self.vortex_center = (xp == 0) & (yp == 0)
        self.dx = p.pixel_um*1e-6
        self.pitch = p.mla_pitch_um*1e-6
        self.n = int(camera_pixels)
        self.camera_axis = (np.arange(self.n)-(self.n-1)/2)*self.dx
        xx, yy = np.meshgrid(self.camera_axis, self.camera_axis)
        self.cell_x = self.pitch*np.floor(xx/self.pitch+0.5)
        self.cell_y = self.pitch*np.floor(yy/self.pitch+0.5)
        local_r2 = (xx-self.cell_x)**2+(yy-self.cell_y)**2
        frequency = fft.fftfreq(self.n, self.dx)
        frequency_squared = frequency[:, None]**2+frequency[None, :]**2
        self.a = p.objective_focal_mm*1e-3
        self.b = p.mla_focal_mm*1e-3
        wavelength = p.wavelength_nm*1e-9
        self.wavelengths = np.array([wavelength])
        self.spectral_weights = np.array([1.0])
        pupil_step = float(axis_m[1]-axis_m[0])
        self.objective_nyquist_halfwidth = wavelength*self.a/(2*pupil_step)
        if self.n*self.dx/2 > self.objective_nyquist_halfwidth:
            self.warnings.append("Objective Fourier sampling is aliased: camera half-width exceeds lambda*f_objective/(2*pupil_step). Increase pupil resolution or decrease camera extent.")
        mat = np.exp(-2j*np.pi*np.outer(self.camera_axis, axis_m)/(wavelength*self.a))
        mat *= pupil_step/np.sqrt(wavelength*self.a)
        transfer = np.exp(-1j*np.pi*wavelength*self.b*frequency_squared)
        lens = np.exp(-1j*np.pi*local_r2/(wavelength*self.b))
        self.transforms = [(mat, transfer, lens, 1.0)]
        self._reference_images = {}

    def forward_field(self, field, cancel=None):
        """Propagate the full complex field without a modal truth projection."""
        _cancelled(cancel)
        mat, transfer, lens, _ = self.transforms[0]
        focus = mat @ (np.asarray(field)*self.mask) @ mat.T
        mla = self._propagate(focus, transfer)
        detector = self._propagate(mla*lens, transfer)
        raw = np.abs(detector)**2
        energy = float(raw.sum())
        if not np.isfinite(energy) or energy <= 1e-30:
            raise ValueError("No finite plenoptic detector signal; adjust the optical geometry.")
        return raw/energy, energy*self.dx**2


def _edge_fraction(image, width=2):
    interior = float(image[width:-width, width:-width].sum())
    return float(max(0.0, 1-interior/max(float(image.sum()), 1e-30)))


def sample_plenoptic(field, axis_m, wavelength_m, hardware, *, max_nfev=25,
                     progress=None, cancel=None):
    """Coherent plenoptic detector and image-only, 20-mode nonlinear inversion."""
    field, axis, step, p, _ = _validate(field, axis_m, wavelength_m, hardware, max_nfev)
    _cancelled(cancel)
    model = _CalibratedPlenopticModel(np.abs(field), axis, p, hardware.camera_pixels)
    if progress:
        progress("Plenoptic: propagating the receiver field through objective and MLA")
    with threadpool_limits(limits=1):
        image, camera_power = model.forward_field(field, cancel)
        phase, coefficients, info = model.reconstruct(
            image, progress=progress, cancel=cancel, max_nfev=int(max_nfev), charge_candidates=(0,))
    warnings = list(model.warnings)
    edge = _edge_fraction(image, 5)
    power_fraction = camera_power/(float(np.sum(np.abs(field*model.mask)**2))*step*step)
    if edge > 0.01:
        warnings.append(f"Plenoptic camera outer five pixels contain {100*edge:.2f}% of signal; inspect clipping and periodic propagation.")
    if power_fraction > 1.05:
        warnings.append("Plenoptic sampled detector power exceeds incident power by more than 5%; Fourier sampling is not converged.")
    if not info["optimizer_success"]:
        warnings.append("Plenoptic inverse reached its iteration budget or failed to converge; the current estimate is shown.")
    if info["image_fit_error"] > 0.05:
        warnings.append("Plenoptic image-fit residual is significant; high-order phase and local minima can limit the 20-mode estimate.")
    if info["jacobian_condition"] > 1e8:
        warnings.append("Plenoptic modal Jacobian is poorly conditioned; some modes are weakly observable.")
    info.update({
        "sensor": "plenoptic", "reconstruction_modes": 20,
        "amplitude_prior": "Calibrated incident pupil amplitude; generating phase is not supplied to inverse",
        "camera_pixels": int(model.n), "camera_extent_m": float(model.n*model.dx),
        "camera_edge_energy_fraction": edge, "camera_power_fraction": float(power_fraction),
        "objective_nyquist_halfwidth_m": float(model.objective_nyquist_halfwidth),
        "reconstruction_valid": bool(np.all(np.isfinite(phase))),
        "model": "Monochromatic scalar paraxial objective Fourier transform, Fresnel to MLA, ideal lenslets, Fresnel to camera; midpoint pixel sampling",
    })
    return {"image": image, "camera_axis_m": model.camera_axis.copy(),
            "reconstructed_phase": phase, "coefficients": coefficients,
            "warnings": list(dict.fromkeys(warnings)), "diagnostics": info}


def _basis_and_gradients(axis, radius):
    x, y = np.meshgrid(axis/radius, axis/radius)
    h = 1e-5
    basis, gx, gy = [], [], []
    for mode in MODES:
        basis.append(zernike(mode.n, mode.m, x, y))
        # Evaluate the polynomial off the aperture to avoid false edge slopes
        # introduced by differentiating a zeroed pupil basis.
        gx.append((zernike(mode.n, mode.m, x+h, y)-zernike(mode.n, mode.m, x-h, y))/(2*h*radius))
        gy.append((zernike(mode.n, mode.m, x, y+h)-zernike(mode.n, mode.m, x, y-h))/(2*h*radius))
    return np.asarray(basis), np.asarray(gx), np.asarray(gy)


def sample_shack_hartmann(field, axis_m, wavelength_m, hardware, *, max_nfev=25,
                          progress=None, cancel=None):
    """MLA focal spots, measured centroids, and weighted modal slope fitting.

    Each square lenslet's Fraunhofer spot is sampled in its own detector cell.
    Neighboring-cell leakage/interference is not included. Low-flux, clipped,
    poorly sampled and strongly truncated spot measurements are excluded.
    """
    field, axis, step, p, validation_warnings = _validate(field, axis_m, wavelength_m, hardware, max_nfev)
    _cancelled(cancel)
    # Objective focal length is irrelevant to direct pupil-plane SH sampling.
    warnings = [w for w in validation_warnings if "F-number warning" not in w and "objective clips" not in w]
    pitch = p.mla_pitch_um*1e-6
    focal = p.mla_focal_mm*1e-3
    pixel = p.pixel_um*1e-6
    n = int(hardware.camera_pixels)
    camera_axis = (np.arange(n)-(n-1)/2)*pixel
    xp, yp = np.meshgrid(axis, axis)
    aperture = (xp*xp+yp*yp <= (p.objective_diameter_mm*0.5e-3)**2)
    field = field*aperture
    intensity = np.abs(field)**2
    if intensity.sum() <= 0:
        raise ValueError("The objective aperture transmits no Shack-Hartmann field.")
    basis, basis_x, basis_y = _basis_and_gradients(axis, p.beam_diameter_mm*0.5e-3)
    pupil_cell = np.floor(axis/pitch+0.5).astype(int)
    detector_cell = np.floor(camera_axis/pitch+0.5).astype(int)
    image = np.zeros((n, n))
    measurements = []
    candidate_flux = []
    total_pupil_flux = float(intensity.sum())
    sampling_bad = 0
    lenslet_records = []
    cells = np.unique(pupil_cell)
    for iy in cells:
        sy = np.flatnonzero(pupil_cell == iy)
        ty = np.flatnonzero(detector_cell == iy)
        for ix in cells:
            _cancelled(cancel)
            sx = np.flatnonzero(pupil_cell == ix)
            tx = np.flatnonzero(detector_cell == ix)
            subfield = field[np.ix_(sy, sx)]
            subintensity = intensity[np.ix_(sy, sx)]
            flux = float(subintensity.sum())
            if flux <= total_pupil_flux*1e-9:
                continue
            candidate_flux.append(flux)
            if len(tx) < 4 or len(ty) < 4 or len(sx) < 4 or len(sy) < 4:
                sampling_bad += 1
                continue
            cx, cy = ix*pitch, iy*pitch
            lx, ly = axis[sx]-cx, axis[sy]-cy
            ux, uy = camera_axis[tx]-cx, camera_axis[ty]-cy
            mx = np.exp(-2j*np.pi*np.outer(ux, lx)/(wavelength_m*focal))
            my = np.exp(-2j*np.pi*np.outer(uy, ly)/(wavelength_m*focal))
            scale = step*step/(wavelength_m*focal)
            spot = np.abs((my @ subfield @ mx.T)*scale)**2
            # Calibrate the finite detector's centroid response with known
            # infinitesimal x/y phase ramps on the independently measured
            # amplitude. This corrects the otherwise implicit infinite-spot
            # assumption of k*centroid/f without using the unknown phase.
            amplitude = np.abs(subfield)
            reference_field = (my @ amplitude @ mx.T)*scale
            reference = np.abs(reference_field)**2
            image[np.ix_(ty, tx)] = spot
            signal = float(spot.sum())
            ref_signal = float(reference.sum())
            if signal <= 1e-30 or ref_signal <= 1e-30:
                continue
            dx = float(np.sum(spot*ux[None, :])/signal-np.sum(reference*ux[None, :])/ref_signal)
            dy = float(np.sum(spot*uy[:, None])/signal-np.sum(reference*uy[:, None])/ref_signal)
            centroid_reference = np.array([np.sum(reference*ux[None, :]),
                                           np.sum(reference*uy[:, None])])/ref_signal
            calibration = np.empty((2, 2))
            for j, ramp in enumerate((lx[None, :], ly[:, None])):
                derivative_field = (my @ (1j*ramp*amplitude) @ mx.T)*scale
                derivative_intensity = 2*np.real(derivative_field*np.conjugate(reference_field))
                moments = np.array([np.sum(derivative_intensity*ux[None, :]),
                                    np.sum(derivative_intensity*uy[:, None])])
                calibration[:, j] = (moments-centroid_reference*derivative_intensity.sum())/ref_signal
            calibration_singular = np.linalg.svd(calibration, compute_uv=False)
            ideal_response = wavelength_m*focal/(2*np.pi)
            calibration_valid = (calibration_singular[-1] > 0.05*ideal_response and
                                 calibration_singular[0]/calibration_singular[-1] < 100)
            measured_gradient = (np.linalg.solve(calibration, np.array([dx, dy]))
                                 if calibration_valid else np.zeros(2))
            edge = _edge_fraction(spot, 1)
            # Require complete lenslet and detector cells; partial pupil
            # illumination within the circular aperture is allowed and calibrated.
            # Cell edges can fall between sample centers, so completeness is
            # determined by the full array boundary rather than integer counts.
            pupil_complete = (cx-pitch/2 >= axis[0]-step/2-1e-12 and
                              cx+pitch/2 <= axis[-1]+step/2+1e-12 and
                              cy-pitch/2 >= axis[0]-step/2-1e-12 and
                              cy+pitch/2 <= axis[-1]+step/2+1e-12)
            detector_complete = (cx-pitch/2 >= camera_axis[0]-pixel/2-1e-12 and
                                 cx+pitch/2 <= camera_axis[-1]+pixel/2+1e-12 and
                                 cy-pitch/2 >= camera_axis[0]-pixel/2-1e-12 and
                                 cy+pitch/2 <= camera_axis[-1]+pixel/2+1e-12)
            usable = pupil_complete and detector_complete and edge < 0.15 and calibration_valid
            average_x = np.sum(basis_x[1:, sy[:, None], sx]*subintensity[None], axis=(1, 2))/flux
            average_y = np.sum(basis_y[1:, sy[:, None], sx]*subintensity[None], axis=(1, 2))/flux
            measurements.append((average_x, average_y, *measured_gradient, flux, usable))
            lenslet_records.append({"x_m": float(cx), "y_m": float(cy),
                                    "flux_fraction": flux/total_pupil_flux,
                                    "edge_fraction": edge, "usable": bool(usable),
                                    "centroid_gain_min": float(calibration_singular[-1]/ideal_response),
                                    "centroid_gain_max": float(calibration_singular[0]/ideal_response)})
    _cancelled(cancel)
    if not measurements or image.sum() <= 0:
        raise ValueError("No usable Shack-Hartmann spots; increase pupil/camera sampling or adjust MLA geometry.")
    flux_limit = max(candidate_flux)*0.005
    rows, slopes, weights = [], [], []
    valid_flux = 0.0
    count = 0
    for gx, gy, measured_x, measured_y, flux, usable in measurements:
        if not usable or flux < flux_limit:
            continue
        rows.extend((gx, gy))
        slopes.extend((measured_x, measured_y))
        weights.extend((np.sqrt(flux), np.sqrt(flux)))
        valid_flux += flux
        count += 1
    if not rows:
        raise ValueError("All Shack-Hartmann spots are clipped, too faint or undersampled; enlarge the camera or adjust telescope/MLA geometry.")
    if progress:
        progress(f"Shack-Hartmann: fitting 20 modes from {count} measured spot centroids")
    weights = np.asarray(weights)/max(weights)
    matrix = np.asarray(rows)*weights[:, None]
    target = np.asarray(slopes)*weights
    coefficients, _, rank, singular = np.linalg.lstsq(matrix, target, rcond=1e-7)
    phase = np.einsum("k,kij->ij", coefficients, basis[1:])
    mask = aperture & (intensity > 0)
    phase[mask] -= phase[mask].mean()
    phase[~mask] = 0
    condition = float(singular[0]/max(singular[-1], 1e-30))
    if rank < 20:
        warnings.append(f"Shack-Hartmann measures only {rank}/20 independent phase modes; the minimum-norm estimate is underdetermined.")
    if condition > 1e8:
        warnings.append("Shack-Hartmann slope inversion is poorly conditioned.")
    if sampling_bad:
        warnings.append(f"{sampling_bad} illuminated lenslets had fewer than four pupil or camera samples per axis and were excluded.")
    if count < len(measurements):
        warnings.append(f"{len(measurements)-count} lenslets were excluded because of edge clipping, spot truncation, weak centroid response or low signal.")
    if pitch/step < 8:
        warnings.append("Fewer than eight pupil samples span an MLA pitch; refine the pupil grid for quantitative SH diffraction.")
    capture = float(image.sum()*pixel*pixel/(total_pupil_flux*step*step))
    if capture > 1.05:
        warnings.append("SH sampled detector power exceeds incident power by more than 5%; pupil/detector sampling is not converged.")
    image /= image.sum()
    diagnostics = {
        "sensor": "shack_hartmann", "reconstruction_modes": 20,
        "reconstruction_valid": bool(rank == 20), "modal_rank": int(rank),
        "modal_condition": condition, "valid_lenslets": count,
        "illuminated_lenslets": len(candidate_flux),
        "measured_pupil_power_fraction": float(valid_flux/total_pupil_flux),
        "camera_power_fraction": capture,
        "slope_residual_rad_per_m": float(np.sqrt(np.mean((matrix @ coefficients-target)**2))),
        "camera_pixels": n, "camera_extent_m": float(n*pixel),
        "camera_edge_energy_fraction": _edge_fraction(image, 5),
        "lenslets": lenslet_records,
        "amplitude_prior": "Calibrated incident pupil amplitude used for flat reference centroids, finite-window centroid-response calibration and modal gradient weights",
        "centroid_calibration": "Analytic small-signal x/y phase-ramp response at zero phase, using amplitude calibration and finite detector pixels; nonlinear spot truncation can still bias strong slopes",
        "model": "Independent lenslet Fraunhofer focal spots; finite midpoint detector pixels; calibrated reference-subtracted centroids; 20 Zernike modes; inter-lenslet interference and cross-cell leakage neglected",
    }
    return {"image": image, "camera_axis_m": camera_axis,
            "reconstructed_phase": phase, "coefficients": np.r_[0.0, coefficients],
            "warnings": list(dict.fromkeys(warnings)), "diagnostics": diagnostics}
