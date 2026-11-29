"""Receiver loading must preserve one coherent phase-screen realization."""
import json
import io
import zipfile

import numpy as np
import pytest

from wfs_core import (Hardware, ReceiverField, compare_sensors, export_comparison,
                      load_receiver, phase_metrics, suggested_magnification)


def write_export(directory, *, broadband, central=True, index=0):
    """Minimal genuine Studio v3 file layout, with distinguishable amplitudes."""
    directory.mkdir(exist_ok=True)
    coordinates = directory / "coordinates"
    coordinates.mkdir(exist_ok=True)
    n = 32
    axis = (np.arange(n) - n // 2) * 0.001
    x, y = np.meshgrid(axis, axis)
    np.save(coordinates / "final_x_m.npy", x)
    np.save(coordinates / "final_y_m.npy", y)
    realization = directory / f"realization_{index + 1:04d}"
    realization.mkdir()
    amplitude = np.exp(-(x * x + y * y) / 0.009**2)
    phase = 0.8 * x / 0.016 + 0.2 * y / 0.016
    np.save(realization / "final_amplitude.npy", amplitude * (3 if broadband else 1))
    np.save(realization / "final_phase_rad.npy", phase)
    if broadband and central:
        np.save(realization / "final_center_amplitude.npy", amplitude)
    manifest = {
        "format_version": 3,
        "wavelength_m": 1.55e-6,
        "parameters": {"wavelength_nm": 1550.0, "fwhm_nm": 20 if broadband else 0},
        "base_seed": 123,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return axis, amplitude * np.exp(1j * phase)


def test_load_monochromatic_realization_preserves_complex_field(tmp_path):
    axis, expected = write_export(tmp_path, broadband=False)
    receiver = load_receiver(tmp_path, 0)
    np.testing.assert_allclose(receiver.field, expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(receiver.axis_m, axis)
    assert receiver.wavelength_m == pytest.approx(1.55e-6)


def test_broadband_uses_central_amplitude_not_spectral_rms(tmp_path):
    axis, expected = write_export(tmp_path, broadband=True)
    receiver = load_receiver(tmp_path, 0)
    np.testing.assert_allclose(receiver.field, expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(receiver.axis_m, axis)


def test_broadband_without_central_amplitude_is_rejected(tmp_path):
    write_export(tmp_path, broadband=True, central=False)
    with pytest.raises((ValueError, FileNotFoundError), match="(?i)center|central|coherent"):
        load_receiver(tmp_path, 0)


def test_realization_selection_does_not_use_ensemble_average(tmp_path):
    _, expected = write_export(tmp_path, broadband=False, index=2)
    average = tmp_path / "average"
    average.mkdir()
    np.save(average / "final_amplitude.npy", np.zeros_like(expected.real))
    np.save(average / "final_phase_rad.npy", np.zeros_like(expected.real))
    receiver = load_receiver(tmp_path, 2)
    np.testing.assert_allclose(receiver.field, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("index", [-1, 1.5, True])
def test_invalid_realization_index_rejected(tmp_path, index):
    write_export(tmp_path, broadband=False)
    with pytest.raises((ValueError, TypeError)):
        load_receiver(tmp_path, index)


def test_inconsistent_coordinate_axes_rejected(tmp_path):
    write_export(tmp_path, broadband=False)
    path = tmp_path / "coordinates" / "final_y_m.npy"
    np.save(path, np.load(path) * 2)
    with pytest.raises(ValueError, match="(?i)axis|axes|coordinate|grid"):
        load_receiver(tmp_path, 0)


def test_phase_screen_receiver_to_both_detectors_and_portable_export(tmp_path):
    """Exercise actual upstream propagation, not a hand-built modal truth."""
    from phase_screens import Spectrum
    from propagation import ChannelConfig, propagate_channel

    config = ChannelConfig(wavelength=633e-9, length=30, waist=0.003,
                           n=96, n_screens=2, margin=4,
                           spectrum=Spectrum(cn2=1e-13), seed=71)
    channel = propagate_channel(config, emit_warnings=False)
    receiver = ReceiverField(channel.field, channel.x_m, config.wavelength,
                             "deterministic phase-screen receiver")
    hardware = Hardware(camera_pixels=128, pixel_um=10, pupil_resolution=96)
    magnification = suggested_magnification(receiver, hardware)
    comparison = compare_sensors(receiver, hardware, magnification, max_nfev=20)
    assert set(comparison.results) == {"plenoptic", "shack_hartmann"}
    assert comparison.metadata["captured_power_fraction"] > 0.98
    assert comparison.native_axis_m.shape == channel.x_m.shape
    baseline = phase_metrics(np.angle(channel.field), np.zeros_like(channel.field.real),
                             comparison.native_mask, config.wavelength)["rms_rad"]
    assert baseline > 0.5
    for result in comparison.results.values():
        assert result.image.shape == (128, 128)
        assert np.isfinite(result.image).all() and np.all(result.image >= 0)
        assert result.image.sum() == pytest.approx(1)
        assert result.metrics["rms_rad"] is not None
        assert np.isfinite(result.metrics["rms_rad"])
        assert result.metrics["rms_rad"] < 0.15 * baseline
        assert result.metrics["evaluation_grid"] == "original receiver grid, before telescope resampling"
        assert result.coefficients.shape == (21,)

    destination = export_comparison(comparison, tmp_path / "receiver-comparison.zip")
    with zipfile.ZipFile(destination) as archive:
        assert set(archive.namelist()) == {"comparison.json", "arrays.npz", "comparison.png"}
        report = json.loads(archive.read("comparison.json"))
        assert set(report["sensors"]) == {"plenoptic", "shack_hartmann"}
        assert report["metadata"]["wavelength_m"] == pytest.approx(633e-9)
        assert archive.read("comparison.png").startswith(b"\x89PNG")
        with np.load(io.BytesIO(archive.read("arrays.npz")), allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["native_axis_m"], channel.x_m)
            assert arrays["plenoptic_image"].shape == (128, 128)
            assert arrays["shack_hartmann_image"].shape == (128, 128)
