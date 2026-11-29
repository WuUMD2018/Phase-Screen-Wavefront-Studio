"""Benchmark reporting must distinguish missing, failed and measured errors."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from wavefront_benchmark import (load_resume_case, plot_summary, reference_scales,
                                summarize, truth_modal_floor, write_json)
from wfs_core import Hardware, ReceiverField
import wavefront_benchmark


def test_reference_scales_follow_plane_wave_uniform_path_power_laws():
    low = reference_scales(1e-15)
    high = reference_scales(1e-13)
    assert high["plane_wave_fried_r0_m"] / low["plane_wave_fried_r0_m"] == pytest.approx(100**(-3/5))
    assert high["plane_wave_rytov_variance"] / low["plane_wave_rytov_variance"] == pytest.approx(100)
    # Collimated means flat input phase at the waist, not zero diffraction.
    assert low["vacuum_receiver_1e2_diameter_m"] > 0.0254
    assert "plane-wave" in low["definitions"]["rytov"]
    assert "not measured" in low["definitions"]["rytov"]


def test_zero_turbulence_has_unbounded_fried_scale_and_zero_rytov():
    scales = reference_scales(0)
    assert scales["plane_wave_fried_r0_m"] is None
    assert scales["fried_parameter_unbounded"]
    assert scales["plane_wave_rytov_variance"] == 0


@pytest.mark.parametrize("cn2", [-1e-15, np.nan, np.inf])
def test_reference_scales_reject_invalid_strength(cn2):
    with pytest.raises(ValueError):
        reference_scales(cn2)


def test_summary_does_not_turn_missing_or_failed_phase_rms_into_zero():
    cases = []
    for rms, wrapped in ((0.2, 0.19), (None, 1.1)):
        cases.append({"cn2": 1e-14, "manual": {
            "plenoptic": {"status": "complete", "sensors": {
                "plenoptic": {"metrics": {"rms_rad": rms, "wrapped_rms_rad": wrapped}}}},
            "shack_hartmann": {"status": "failed", "error": "rank deficient"}},
            "automatic": {"status": "failed", "error": "no feasible design"}})
    rows = summarize(cases)
    plenoptic = next(row for row in rows if row["mode"] == "manual" and row["sensor"] == "plenoptic")
    assert plenoptic["complete_count"] == 2
    assert plenoptic["continuous_rms_count"] == 1
    assert plenoptic["rms_rad_median"] == 0.2
    assert plenoptic["wrapped_rms_rad_median"] == pytest.approx((0.19+1.1)/2)
    unavailable = [row for row in rows if row is not plenoptic]
    assert all(row["rms_rad_median"] is None for row in unavailable)
    assert all(row["complete_count"] == 0 for row in unavailable)


def test_json_serialization_marks_nonfinite_values_null(tmp_path):
    output = tmp_path / "report.json"
    write_json(output, {"infinite": np.inf, "nan": np.nan, "array": np.array([1., np.nan]),
                        "integer": np.int64(7)})
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data == {"infinite": None, "nan": None, "array": [1.0, None], "integer": 7}


def test_plot_renders_all_failed_and_missing_results_without_log_axis_error(tmp_path):
    cases = [{"cn2": cn2, "uncorrected_full_illuminated_support": {"rms_rad": None},
              "manual": {}, "automatic": {"status": "failed"}} for cn2 in (1e-15, 1e-13)]
    output = tmp_path / "missing.png"
    plot_summary({"cases": cases, "summary": summarize(cases)}, output)
    assert output.read_bytes().startswith(b"\x89PNG")


def test_truth_modal_floor_is_zero_for_representable_smooth_phase():
    axis = np.linspace(-0.005, .005, 48)
    x, y = np.meshgrid(axis/.005, axis/.005)
    phase = .4*x-.3*y+.2*(x*x+y*y)+.15*x*y
    receiver = ReceiverField(np.exp(1j*phase), axis, 1550e-9)
    floor = truth_modal_floor(receiver, x*x+y*y < .9**2, Hardware(), .1)
    assert floor["rms_rad"] < 1e-12
    assert floor["rank_with_piston"] == 21
    assert "not supplied" in floor["purpose"]


def test_benchmark_uses_requested_one_inch_diameter_and_keeps_sensor_failures(monkeypatch):
    observed = []

    def propagation(config, **kwargs):
        observed.append(config)
        return SimpleNamespace(field=np.ones((32, 32), complex),
                               x_m=(np.arange(32)-16)*.001, warnings=[])

    def failed_sensor(*args, **kwargs):
        raise ValueError("deliberate unusable detector geometry")

    monkeypatch.setattr(wavefront_benchmark, "propagate_channel", propagation)
    monkeypatch.setattr(wavefront_benchmark, "compare_sensors", failed_sensor)
    result = wavefront_benchmark.run_case(1e-14, 43, progress=lambda message: None)
    assert len(observed) == 1
    assert observed[0].waist*2 == pytest.approx(.0254)
    assert observed[0].wavelength == pytest.approx(1550e-9)
    assert observed[0].length == 1000
    assert observed[0].seed == 43
    assert observed[0].n_screens == 10
    assert all(record["status"] == "failed" for record in result["manual"].values())
    assert result["automatic"]["status"] == "not_requested"


def test_resume_requires_matching_settings_and_source_fingerprints(tmp_path):
    path = tmp_path / "case.json"
    settings = {"grid": 256, "max_nfev": 75}
    fingerprints = {"wfs_core.py": "recorded-sha", "wfs_models.py": "model-sha"}
    write_json(path, {"settings": settings, "code_fingerprints": fingerprints, "seed": 42})
    assert load_resume_case(path, settings, fingerprints)["seed"] == 42
    with pytest.raises(ValueError, match="settings differ"):
        load_resume_case(path, {**settings, "grid": 512}, fingerprints)
    with pytest.raises(ValueError, match="source fingerprints differ"):
        load_resume_case(path, settings, {**fingerprints, "wfs_models.py": "changed-sha"})


def test_resume_rejects_legacy_case_without_source_provenance(tmp_path):
    path = tmp_path / "legacy.json"
    write_json(path, {"settings": {"grid": 256}})
    with pytest.raises(ValueError, match="source fingerprints differ"):
        load_resume_case(path, {"grid": 256}, {"wfs_core.py": "known-sha"})
