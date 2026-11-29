# Validation evidence

The current **1 km / 25.4 mm launch diameter / 1550 nm** experiment is in
[`turbulence_1km/`](turbulence_1km/), with a readable
[benchmark report](../docs/TURBULENCE_BENCHMARK.md). Its compact summary and data
archive include failed designs, unavailable continuous RMS, sampling sensitivity,
and transfer of a selected configuration to other seeds. Read the counts and
diagnostics with the phase errors.

The older `manual_metrics.json`, `design_metrics.json`, and `comparison.png` in
this directory document the initial integration example: a **60 mm** launch
diameter, 1 km path, and Cn²=1e-15. They used the earlier eight-candidate search
and precede the finite-window Shack–Hartmann gain correction. They are retained
as historical evidence and do not describe the new one-inch benchmark.

`integration_tests.txt`, `upstream_tests.txt`, and `gui_smoke_results.json` record
the most recent checks. The GUI smoke check covers sensor workers, selection,
export, rejected designs, cancellation and close behavior. Geometry evidence
records the original dialog-layout checks at desktop and smaller window sizes.
