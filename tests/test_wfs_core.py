"""Physical-coordinate, phase-metric, and validity regression tests."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from wfs_core import Hardware, ReceiverField, phase_metrics, prepare_pupil, suggested_magnification
import wfs_core
from plenoptic_studio.optics import CancelledError


def receiver_fixture(n=128, dx=1e-4):
    axis = (np.arange(n) - (n - 1) / 2) * dx
    x, y = np.meshgrid(axis, axis)
    field = np.exp(-(x * x + y * y) / 0.0015**2) * np.exp(1j * (100 * x - 80 * y))
    return ReceiverField(field, axis, 1.55e-6, "analytic receiver")


def test_telescope_geometric_scaling_preserves_power_when_unclipped():
    receiver = receiver_fixture()
    pupil = prepare_pupil(receiver, Hardware(), 0.1)
    original_power = np.sum(np.abs(receiver.field) ** 2) * np.diff(receiver.axis_m)[0] ** 2
    sensor_power = np.sum(np.abs(pupil.field) ** 2) * np.diff(pupil.axis_m)[0] ** 2
    # Linear complex interpolation has a small, explicit finite-grid error.
    assert sensor_power == pytest.approx(original_power, rel=0.01)


def test_telescope_applies_inverse_magnification_to_field_amplitude():
    receiver = receiver_fixture(n=128)
    receiver = replace(receiver, field=np.ones_like(receiver.field))
    magnification = 0.2
    pupil = prepare_pupil(receiver, Hardware(), magnification)
    illuminated = np.abs(pupil.field) > 0
    np.testing.assert_allclose(np.abs(pupil.field[illuminated]), 1 / magnification, atol=1e-12)
    np.testing.assert_array_equal(pupil.field[~illuminated], 0)


def test_complex_interpolation_does_not_average_wrapped_phase_across_pi():
    receiver = receiver_fixture(n=128)
    xx, _ = np.meshgrid(receiver.axis_m, receiver.axis_m)
    phase = np.pi + 150 * xx
    receiver = replace(receiver, field=np.exp(1j * phase))
    magnification = 0.2
    pupil = prepare_pupil(receiver, Hardware(), magnification)
    x_sensor, _ = np.meshgrid(pupil.axis_m, pupil.axis_m)
    expected = np.exp(1j * (np.pi + 150 * x_sensor / magnification)) / magnification
    support = np.abs(pupil.field) > 0
    np.testing.assert_allclose(pupil.field[support], expected[support], atol=2e-4)


def test_telescope_respects_fixed_circular_objective_stop():
    receiver = receiver_fixture()
    hardware = replace(Hardware(), objective_diameter_mm=0.6)
    pupil = prepare_pupil(receiver, hardware, 0.1)
    x, y = np.meshgrid(pupil.axis_m, pupil.axis_m)
    outside = x * x + y * y > (0.5 * hardware.objective_diameter_mm * 1e-3) ** 2
    assert np.count_nonzero(outside) > 0
    np.testing.assert_array_equal(pupil.field[outside], 0)


@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan])
def test_invalid_magnification_is_rejected(value):
    with pytest.raises(ValueError):
        prepare_pupil(receiver_fixture(), Hardware(), value)


@pytest.mark.parametrize("field,axis,wavelength", [
    (np.ones((16, 15)), np.arange(16), 1.55e-6),
    (np.ones((16, 16)), np.zeros(16), 1.55e-6),
    (np.ones((16, 16)), np.arange(16), 0),
    (np.full((16, 16), np.nan), np.arange(16), 1.55e-6),
])
def test_invalid_receiver_fields_are_rejected(field, axis, wavelength):
    with pytest.raises(ValueError):
        ReceiverField(field, axis, wavelength)


@pytest.mark.parametrize("change", [
    {"pixel_um": 0}, {"mla_focal_mm": -1}, {"objective_diameter_mm": np.inf},
    {"camera_pixels": 65}, {"camera_pixels": True}, {"pupil_resolution": 31},
])
def test_invalid_hardware_is_rejected(change):
    with pytest.raises(ValueError):
        replace(Hardware(), **change)


def test_suggested_magnification_is_positive_and_shrinks_with_beam_size():
    first = receiver_fixture()
    second = replace(first, axis_m=first.axis_m * 2)
    a = suggested_magnification(first, Hardware())
    b = suggested_magnification(second, Hardware())
    assert np.isfinite(a) and a > 0
    assert b == pytest.approx(a / 2)


def phase_fixture():
    axis = np.linspace(-1, 1, 32)
    x, y = np.meshgrid(axis, axis)
    mask = x * x + y * y < 0.9**2
    phase = 0.5 * x - 0.3 * y + 0.15 * (x * x + y * y)
    return phase, mask


def test_metrics_remove_only_unobservable_piston():
    phase, mask = phase_fixture()
    metrics = phase_metrics(phase, phase + 47.2, mask, 1.55e-6)
    assert metrics["rms_rad"] < 1e-10
    assert metrics["wrapped_rms_rad"] < 1e-10
    assert metrics["opd_rms_nm"] < 1e-7


def test_metrics_preserve_tilt_and_phase_scale_error():
    phase, mask = phase_fixture()
    metrics = phase_metrics(phase, np.zeros_like(phase), mask, 1.55e-6)
    expected = np.std(phase[mask])
    assert metrics["rms_rad"] == pytest.approx(expected, rel=1e-10)
    assert metrics["opd_rms_nm"] == pytest.approx(expected * 1.55e3 / (2 * np.pi))
    half = phase_metrics(phase, 0.5 * phase + 3, mask, 1.55e-6)
    assert half["rms_rad"] == pytest.approx(0.5 * expected, rel=1e-10)


def test_wrapped_metric_is_invariant_to_phase_sheet_and_global_piston():
    phase, mask = phase_fixture()
    sheets = 2 * np.pi * (np.indices(phase.shape)[0] % 3)
    metrics = phase_metrics(phase, phase + sheets + 0.8, mask, 1.55e-6)
    assert metrics["wrapped_rms_rad"] < 1e-10


def test_vortex_has_no_unambiguous_unwrapped_rms():
    axis = (np.arange(48) - 23.5) / 24
    x, y = np.meshgrid(axis, axis)
    radius = np.hypot(x, y)
    mask = (radius < 0.9) & (radius > 0.15)
    phase = np.arctan2(y, x)
    metrics = phase_metrics(phase, np.zeros_like(phase), mask, 1.55e-6)
    assert metrics["rms_rad"] is None
    assert np.isfinite(metrics["wrapped_rms_rad"])


def test_disconnected_support_has_no_global_unwrapped_rms():
    phase, mask = phase_fixture()
    mask[:, 15:17] = False
    metrics = phase_metrics(phase, np.zeros_like(phase), mask, 1.55e-6)
    assert metrics["rms_rad"] is None
    assert np.isfinite(metrics["wrapped_rms_rad"])


@pytest.mark.parametrize("where,key,value", [
    ("metadata", "support_coverage", 0.98),
    ("metadata", "captured_power_fraction", 0.97),
    ("metadata", "sampled_power_fraction", 0.8),
    ("metadata", "near_nyquist_edge_fraction", 0.01),
    ("shack_hartmann", "modal_rank", 12),
    ("shack_hartmann", "measured_pupil_power_fraction", 0.1),
    ("shack_hartmann", "reconstruction_valid", False),
    ("shack_hartmann", "modal_condition", 1e12),
    ("plenoptic", "optimizer_success", False),
    ("plenoptic", "jacobian_condition", 1e12),
    ("plenoptic", "jacobian_condition", float("inf")),
    ("plenoptic", "objective_nyquist_halfwidth_m", -1),
    ("plenoptic", "camera_edge_energy_fraction", .02),
])
def test_design_does_not_choose_low_rms_from_invalid_or_cropped_measurements(monkeypatch, where, key, value):
    calls = []

    def measured_comparison(receiver, hardware, magnification, *args, **kwargs):
        first = not calls
        metadata = {"support_coverage": 1.0, "captured_power_fraction": 1.0}
        sensors = {
            "plenoptic": SimpleNamespace(
                metrics={"rms_rad": 0.0 if first else 0.3}, warnings=[],
                diagnostics={"optimizer_success": True, "jacobian_condition": 2.0,
                             "reconstruction_valid": True}),
            "shack_hartmann": SimpleNamespace(
                metrics={"rms_rad": 0.0 if first else 0.3}, warnings=[],
                diagnostics={"modal_rank": 20, "modal_condition": 2.0,
                             "measured_pupil_power_fraction": 1.0, "reconstruction_valid": True}),
        }
        if first:
            if where == "metadata":
                metadata[key] = value
            else:
                sensors[where].diagnostics[key] = value
        result = SimpleNamespace(metadata=metadata, results=sensors, warnings=[],
                                 hardware=hardware, magnification=magnification)
        calls.append(result)
        return result

    monkeypatch.setattr(wfs_core, "compare_sensors", measured_comparison)
    result = wfs_core.auto_design(receiver_fixture(), Hardware(), 1.0)
    assert len(result.candidates) == 19
    assert not result.candidates[0]["eligible"]
    assert result.best is not calls[0]
    assert result.best.metadata["design_search"]["best_score_rad"] == pytest.approx(0.3)


def test_design_reports_all_rejected_candidates(monkeypatch):
    def failed_comparison(*args, **kwargs):
        raise ValueError("No sampled sensor signal")

    monkeypatch.setattr(wfs_core, "compare_sensors", failed_comparison)
    with pytest.raises(ValueError) as caught:
        wfs_core.auto_design(receiver_fixture(), Hardware(), 1.0)
    assert len(caught.value.candidates) == 19
    assert all(not row["eligible"] for row in caught.value.candidates)


def test_design_skips_out_of_bounds_variant_without_aborting_other_candidates(monkeypatch):
    # Base camera spans 3.2 pitches; the +25% pitch candidate spans only 2.56.
    hardware = Hardware(camera_pixels=64, pixel_um=5, mla_pitch_um=100)

    def comparison(*args, **kwargs):
        return SimpleNamespace(
            metadata={"support_coverage": 1.0, "captured_power_fraction": 1.0},
            warnings=[], results={
                "plenoptic": SimpleNamespace(metrics={"rms_rad": 0.3}, warnings=[],
                    diagnostics={"optimizer_success": True, "jacobian_condition": 2,
                                 "reconstruction_valid": True}),
                "shack_hartmann": SimpleNamespace(metrics={"rms_rad": 0.3}, warnings=[],
                    diagnostics={"modal_rank": 20, "modal_condition": 2,
                                 "measured_pupil_power_fraction": 1.0, "reconstruction_valid": True}),
            })

    monkeypatch.setattr(wfs_core, "compare_sensors", comparison)
    result = wfs_core.auto_design(receiver_fixture(), hardware, 1.0)
    assert any(row["eligible"] for row in result.candidates)
    assert result.best.metadata["design_search"]["best_score_rad"] == pytest.approx(0.3)


def test_design_includes_manual_fit_and_deduplicates_fine_pupil_candidates():
    hardware = Hardware()
    variants = wfs_core._design_candidates(hardware)
    assert variants[0][:2] == (hardware, .8)
    assert len(variants) == 19
    assert all(values["pupil_resolution"] == 128 for values, _, _ in variants[1:])
    assert len(wfs_core._design_candidates(Hardware(pupil_resolution=128))) == 18


def test_design_retains_manual_fit_when_other_candidates_have_higher_mean_error(monkeypatch):
    def comparison(receiver, hardware, magnification, *args, **kwargs):
        score = .1 if hardware.pupil_resolution == 96 else .3
        return SimpleNamespace(metadata={"support_coverage": 1., "captured_power_fraction": 1.},
            hardware=hardware, magnification=magnification, warnings=[],
            results={name: SimpleNamespace(metrics={"rms_rad": score}, warnings=[],
                     diagnostics={"reconstruction_valid": True})
                     for name in ("plenoptic", "shack_hartmann")})
    monkeypatch.setattr(wfs_core, "compare_sensors", comparison)
    result = wfs_core.auto_design(receiver_fixture(), Hardware(), 1.)
    assert result.best.hardware.pupil_resolution == 96
    assert result.best.metadata["design_search"]["best_score_rad"] == pytest.approx(.1)


@pytest.mark.parametrize("budget", [0, 101, True, 1.5])
def test_design_validates_budget_before_search(budget):
    with pytest.raises(ValueError, match="Inverse iterations"):
        wfs_core.auto_design(receiver_fixture(), Hardware(), 1., max_nfev=budget)


@pytest.mark.parametrize("operation", ["compare", "design"])
def test_cancelled_operations_stop_before_sensor_work(monkeypatch, operation):
    def unexpected_work(*args, **kwargs):
        pytest.fail("Sensor forward model ran after cancellation")

    monkeypatch.setattr(wfs_core, "prepare_pupil", unexpected_work)
    with pytest.raises(CancelledError):
        if operation == "compare":
            wfs_core.compare_sensors(receiver_fixture(), Hardware(), 0.1, cancel=lambda: True)
        else:
            wfs_core.auto_design(receiver_fixture(), Hardware(), 1.0, cancel=lambda: True)
