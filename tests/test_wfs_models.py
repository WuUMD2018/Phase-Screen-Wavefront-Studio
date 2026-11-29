"""Detector-level checks with analytical wavefronts independent of turbulence."""
from dataclasses import dataclass
import unittest
from unittest.mock import patch

import numpy as np

from plenoptic_studio.optics import CancelledError
from wfs_models import (
    _CalibratedPlenopticModel, _validate,
    sample_plenoptic, sample_shack_hartmann,
)


@dataclass
class Hardware:
    objective_diameter_mm: float = 1.2
    objective_focal_mm: float = 80
    mla_pitch_um: float = 150
    mla_focal_mm: float = 5
    pixel_um: float = 5
    camera_pixels: int = 256
    pupil_resolution: int = 96


def pupil(n=96):
    axis = (np.arange(n)-(n-1)/2)*1.2e-3/n
    x, y = np.meshgrid(axis, axis)
    radius = np.hypot(x, y)
    mask = radius <= 0.6e-3
    amplitude = np.exp(-(radius/0.48e-3)**2)*mask
    return axis, x, y, amplitude, mask


class ShackHartmannTests(unittest.TestCase):
    def test_flat_reference_returns_zero_phase_with_full_rank(self):
        axis, _, _, amplitude, mask = pupil()
        result = sample_shack_hartmann(amplitude.astype(complex), axis, 633e-9, Hardware())
        self.assertEqual(result["image"].shape, (256, 256))
        self.assertAlmostEqual(result["image"].sum(), 1.0, places=12)
        self.assertEqual(result["diagnostics"]["modal_rank"], 20)
        self.assertLess(np.max(np.abs(result["reconstructed_phase"][mask])), 1e-9)

    def test_tilt_is_inferred_from_displaced_spots(self):
        axis, x, y, amplitude, mask = pupil()
        truth = 0.12*x/0.6e-3-0.08*y/0.6e-3
        result = sample_shack_hartmann(amplitude*np.exp(1j*truth), axis, 633e-9, Hardware())
        error = result["reconstructed_phase"][mask]-truth[mask]
        error -= error.mean()
        self.assertLess(np.sqrt(np.mean(error**2)), 0.02)
        self.assertGreater(result["coefficients"][1], 0)
        self.assertLess(result["coefficients"][2], 0)

    def test_defocus_has_correct_sign_and_small_absolute_error(self):
        axis, x, y, amplitude, mask = pupil()
        truth = 0.1*(2*(x*x+y*y)/(0.6e-3)**2-1)
        result = sample_shack_hartmann(amplitude*np.exp(1j*truth), axis, 633e-9, Hardware())
        error = result["reconstructed_phase"][mask]-truth[mask]
        error -= error.mean()
        self.assertLess(np.sqrt(np.mean(error**2)), 0.02)
        self.assertGreater(result["coefficients"][3], 0)


class PlenopticTests(unittest.TestCase):
    def test_exact_camera_shape_and_full_field_piston_invariance(self):
        axis, x, _, amplitude, _ = pupil(48)
        hw = Hardware(camera_pixels=128, pupil_resolution=48)
        _, _, _, p, _ = _validate(amplitude, axis, 633e-9, hw, 10)
        model = _CalibratedPlenopticModel(amplitude, axis, p, hw.camera_pixels)
        field = amplitude*np.exp(1j*0.2*np.sin(19*x/0.6e-3))
        image, _ = model.forward_field(field)
        shifted, _ = model.forward_field(field*np.exp(2.3j))
        flat, _ = model.forward_field(amplitude)
        self.assertEqual(image.shape, (128, 128))
        np.testing.assert_allclose(image, shifted, atol=1e-16)
        self.assertGreater(np.linalg.norm(image-flat), 1e-5)

    def test_image_only_small_defocus_reconstruction(self):
        axis, x, y, amplitude, mask = pupil(48)
        truth = 0.12*np.sqrt(3)*(2*(x*x+y*y)/(0.6e-3)**2-1)
        result = sample_plenoptic(amplitude*np.exp(1j*truth), axis, 633e-9,
                                  Hardware(pupil_resolution=48), max_nfev=12)
        error = result["reconstructed_phase"][mask]-truth[mask]
        error -= error.mean()
        self.assertLess(np.sqrt(np.mean(error**2)), 0.01)
        self.assertLess(result["diagnostics"]["image_fit_error"], 0.005)

    def test_cancellation_and_invalid_grid(self):
        axis, _, _, amplitude, _ = pupil(48)
        for function in (sample_plenoptic, sample_shack_hartmann):
            with self.assertRaises(CancelledError):
                function(amplitude, axis, 633e-9, Hardware(), cancel=lambda: True)
            with self.assertRaises(ValueError):
                function(amplitude, axis+1e-3, 633e-9, Hardware())

    def test_reconstruction_is_independent_of_hidden_generating_phase(self):
        axis, x, _, amplitude, _ = pupil(32)
        hw = Hardware(camera_pixels=128, pupil_resolution=32)
        _, _, _, p, _ = _validate(amplitude, axis, 633e-9, hw, 2)
        calibration_model = _CalibratedPlenopticModel(amplitude, axis, p, hw.camera_pixels)
        fixed_measurement = calibration_model.forward_field(amplitude)
        # Holding the measured image and amplitude calibration fixed must make
        # the inverse invariant to a hidden, contradictory generating phase.
        with patch.object(_CalibratedPlenopticModel, "forward_field", return_value=fixed_measurement):
            first = sample_plenoptic(amplitude, axis, 633e-9, hw, max_nfev=2)
            second = sample_plenoptic(amplitude*np.exp(1j*7*x/0.6e-3), axis,
                                     633e-9, hw, max_nfev=2)
        np.testing.assert_allclose(first["coefficients"], second["coefficients"], atol=1e-11)
        np.testing.assert_allclose(first["reconstructed_phase"], second["reconstructed_phase"], atol=1e-11)


if __name__ == "__main__":
    unittest.main()
