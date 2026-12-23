# Testing

This file is the map of the test suite. The judgement calls (what to assert, when a test is
redundant, how to record a defect) are in the `writing-tests` skill, which is not tracked in the
repository.

## Where things are tested

- **Kernel numerics at the kernel.** The `tests/waveform/test_waveform_fourier_*.py`
  modules and `test_waveform_power_convert.py`/`test_waveform_power_detect.py` prove the
  STFT, window design, resampling, binned power, the cyclic fold and its selectivity, the
  dB conversions and the roundoff models; the `test_waveform_comms_*.py` modules prove the
  frame models, the cyclic-prefix correlator and the 5G NR sync pipeline. Measurement tests
  assert what the measurement adds (spec fields → coordinates, dims, dtype, units, axis order,
  detector and statistic selection, documented edge behavior), not the numerics underneath.
- **Every measurement's dims and dtype come from one registry-driven contract test**: the
  contract cell of `tests/analysis/test_analysis_register.py` builds `CONTRACT_SPECS` and
  asserts `da.dtype == info.dtype` and the full `dims` tuple. A registered measurement is
  either in `CONTRACT_SPECS` or named in `NO_CONTRACT_SPEC` with the reason, and
  `test_contract_specs_span_the_registered_measurements` fails otherwise.
  Per-measurement tests assert what it cannot know: coordinate order, sizes, the frequency
  grid, coordinate dtypes.
- **End-to-end sweeps are covered once**, in `tests/sensor/test_sensor_sweeps.py`: the CLI
  over `tests/sensor/sweeps/synthetic.yaml` and the site sweeps, `check-sweep`, and in-memory
  sweeps over the four synthetic bindings checked against the generators. Sensor signal-path
  properties (origin/delay, level, band placement, stage semantics) live in
  `test_sensor_compute_corrections.py` on `acquire_corrected`, not at the sweep level.
- **The noise-line and histogram-limit helpers of `striqt.figures`** are tested in
  `tests/figures/` against the synthetic 3-capture datasets of `figures_datasets.py`
  (`make_dataset`, `predicted_levels_dBm`, `occupied_bins`), with the expected levels and
  bin supports from the dataset construction; the one plotting test runs headless through
  `MPLBACKEND=agg`, set in the root conftest before any third-party import. The same block
  sets `STRIQT_CACHE_DIR` to a directory of the session (removed at exit) and sets
  `MPLCONFIGDIR` to `platformdirs.user_cache_dir('striqt')/matplotlib` because a sandbox that cannot write
  `~/.matplotlib` rebuilds the matplotlib font cache on every run (12 s per process). The
  block also replaces the `persistent_cache` shelf with an in-memory dict at import time,
  not in a fixture: `site_strategies.py` reads a site YAML at import, which validates the
  sweep and designs windows during collection, before any fixture runs.
- **The type checker's view** of the keyword-unpacking signatures is pinned by
  `tests/test_typing.py` and the probes under `tests/ty_probes/` (see Typing); import-time
  side effects by `tests/test_imports.py`; the docstring prose gate (no personal pronoun
  or "whose", no `striqt.<pkg>.lib` path in a public docstring) and the registry
  docstring checks (sentence-case `long_name`, the `Output:` section, a docstring on
  every coordinate factory) by `tests/test_docstrings.py`, which has no baseline.
- **The documentation site** is gated by `tests/test_cli_help.py` (every console script
  carries a description) and `tests/test_gen_api.py` (`docs/gen_api.py` writes every
  API page that the nav names).
- **The commit hook and its lint** are tested by `tests/test_prose_gate.py`,
  `tests/test_prose_lint.py`, `tests/test_prose_gate_bench.py` (the benchmark
  harness), and `tests/test_prose_quiz.py` (the quiz on the recorded verdicts,
  `tests/prose_quiz.py`). The root conftest collects the 4 modules only under `--prose-gate` or when a
  run names one of them (`pixi run prose-gate-tests`), so the regular suite does not run
  them.
- The downstream project's patterns are reproduced by `tests/sensor/sweeps/src/extensions.py`
  and the `site*` sweep directories; the papers the cyclic-power and sync tests derive their
  expectations from are under `_training_material/papers/` (untracked; locate with a search).

## Profiling scripts and benchmarks

`tests/profiling/` holds the profiling scripts: `cuda_streams.py` (the per-measurement
breakdown of one ADA capture), `pipeline_sync.py` (the sweep pipeline end to end, with a
bit-for-bit comparison across runs), `contiguity.py` (the stage table of record-sized
copies, the resampler, and the per-capture layers), `fft_chunking.py` (the
`MAX_CUPY_FFT_SAMPLES` sweep, run on hardware changes), `bin_power.py` (the binned
power detector against its tolerance model), and `log_scaling.py`. The ADA fixtures
(`CAPTURE`, `ANALYSIS`, `build_setup`, `build_raw`, `oaresample_kws`), the cupy gate
(`select_backend`), and the timing and pool helpers are in `profiling_tools.py`, and
every script imports them from there. The scripts are not tests: pytest collects
`test_*.py` only, and each script runs on its own (`pixi run -e cupy python
tests/profiling/cuda_streams.py`; see the module docstring for the usage and how to read
the output). The basenames share the `tests/` namespace, so a script imports a sibling
by bare name (`from profiling_tools import CAPTURE`) and no name repeats elsewhere under
`tests/`. The scripts pass `ruff check` with the rest of `tests/`. The 4 maintained
scripts, the benchmark modules, and `profiling_tools.py` carry full type hints, and `pixi
run -e test315 ty check` over those files reports nothing. A script that reads or writes
the window shelf runs with its own `STRIQT_CACHE_DIR` beside a test session. Each script
runs end to end on `--backend numpy` (`--duration 0.02 --repeat 1`) as the local check;
the cupy columns are verified on the Jetson.

Stage timing comes from `striqt.analysis.util.stage`, the marker on every library
stage. A script that calls the analysis directly (`cuda_streams.py`) enables
`sa.util.collector` and summarizes the records it drains. A script that runs
`iterate_captures` (`pipeline_sync.py`) reads the per-capture timing records instead,
through `profiling_tools.attach_stage_times_collector`, because the pipeline drains the
collector once per capture.

The benchmark modules `test_profile_measurements.py` (the whole `analysis:` block and
each measurement alone) and `test_profile_signal_path.py` (the stage table and the
channel-power layers of `contiguity.py`) run only under `pytest --benchmark-only
tests/profiling` (`pixi run benchmark`); the root conftest ignores the directory
otherwise, so the regular suite never collects them. The options `--profile-backend
numpy|cupy`, `--profile-duration`, `--profile-repeat`, and `--profile-warmup` mirror the
script flags, and `profiled_benchmark` (root conftest) times each row with
`benchmark.pedantic` under `--profile cprofile|trace|nsys`. Each run saves one
pytest-benchmark JSON under `tests/profiling/results/<host>/<machine-id>/`, which is
committed. The `extra_info` of a benchmark carries the stage totals (`stage_s`), the
CUDA-event time (`device_ms`), the pool peak, and the resident set; `report_extra.py`
prints them, since `pytest-benchmark compare` reads only the stats. `cprofile` dumps one
`.prof` per benchmark under `results/<host>/profiles/cprofile/` from the profiled pass
that pytest-benchmark runs outside the timed rounds; `trace` writes one viztracer JSON per
benchmark under `profiles/trace/` with one event per stage, for Perfetto or Firefox
Profiler (viztracer needs Python 3.10+); `nsys` emits the stages as NVTX ranges inside
cudaProfilerStart/Stop, for `pixi run -e cupy profile-nsys` (`nsys stats --report
nvtx_sum` sums per stage). `pixi run profile-sampling` runs the benchmarks under the
Python 3.15 sampling profiler with gecko output; the profiler must be the parent process,
so it is a task rather than a `--profile` mode. `results/*/profiles/` is ignored by git.
The local check is `pixi run -e test315 pytest --benchmark-only --profile-duration 0.02
--profile-repeat 1 tests/profiling`.

## Shared setup has one owner

The suite is flat and every helper is imported by bare name, so a second definition of the
same thing is invisible until the two drift. Look here before writing setup:

- `tests/conftest.py`: fixtures (`xp`, `cupy_available`, `real_soapy`, `armed_tone_controller`,
  the autouse `restore_logging_state`, and
  `isolated_registries` for a test that binds a sensor, registers a measurement, or
  registers an action runner with the live registries; `isolated_bindings` and
  `isolated_analysis_registry` request that fixture and return the bindings module
  and the analysis registry), the array and scalar
  hypothesis primitives (`float_arrays`, `iq_waveforms`, `scalars`), the sweep-file path
  constants (`SWEEP_DIR`, `SITE_DIR`, `SITE_SPEC`, `FAKE_SOAPY_SPEC`), and
  `gaussian_iq`, the shape-addressed noise primitive of the kernel tests
  (`striqt.analysis.testing.circular_awgn` is the duration-, rate-, and port-addressed
  generator the synthetic sensor sources share).
- `tests/numeric_checks.py`: only assertions and oracles — `assert_close` (the single entry
  point), `assert_within`, `reference_power`, `cross_backend`, `numpy_and_cupy`,
  `elementwise_rtol`, `levels`, `populated`, `blocks` (normalizes a negative axis). No
  waveform builders and no tolerance formulas of its own.
- `tests/waveform/waveform_strategies.py`: the comms builders (`FS`, `phy_5g`, `sync_params`,
  `pss_setup`, `embed_pss_ports`, …) of the `test_waveform_comms_*` modules, and the
  fourier strategies and COLA oracles (`noise_waveforms`, `sample_rates`,
  `cross_backend_sigma`, `cola_sum`, `cola_ripple_rtol`, `assert_cola_at_hop`) shared by
  the `test_waveform_fourier_*` modules.
- `tests/analysis/analysis_strategies.py`: analysis spec factories and constants
  (`POWER_BINS`, `CELL_FS`, `CELL_FRAME`, `capture_of`, `registered_tolerance`) and the `RecordingPreprocessor`/
  `RecordingIQ` doubles that record the preferences of each preprocess call.
- `tests/sensor/sweep_strategies.py`: sensor spec factories and constants (`SOURCE`, the
  function-generator source spec nine modules share; `make_capture`/`make_sweep`/
  `make_sweep_kws` generic builders; `SPG`; the `RecordingPrompt` double; the `QuickAnalyses` group
  with the unregistered `quick_binding`; `air_sweep`, `make_delayed`, and `spectrogram_result`
  for the `air7101b` summary and logging tests).
- `tests/sensor/synthetic_sources.py`: the sensor harness — the four capture presets,
  `preset_capture`, `preset_sweep`, `tone_capture`, `tone_captures`, `tone_sweep`, `fs_sdr`,
  `expected_raw`, `build_acquired_iq`, `acquire_corrected`, `expected_corrected`,
  `run_in_memory`, and the derived sweeps several modules share (`mixed_rate_sweep`,
  `cupy_sweep`, `scale_only`, `TONE_OFFSETS`), and `blocked_hook` with `PacedSource`, the
  hook that holds a burst segment until the burst ends (`LivePacedSource` and
  `LiveStreamSource` set `live_stream = True` for the tests of the drop policy), and
  `backpressure_hook`, the hook that holds analysis until the acquisition queue is full.
- `tests/sensor/soapy_factories.py`: `MCR` and the soapy spec factories; `fake_soapy.py`: the
  fake `SoapySDR` module (`stub_controller`/`receive_buffers` for buffer tests live in
  `test_sensor_sources_buffers.py`).

## Inputs and tolerance models

- Build inputs from `striqt.analysis.testing` (`tone`, `single_tone`, `sawtooth`,
  `dirac_delta`, `circular_awgn`): backend-agnostic, windowable, and the same definitions the
  synthetic sensor sources use, so a two-port generator call reproduces a two-port
  acquisition. They use `numpy.random.RandomState` because that is the API numpy and cupy
  share.
- Tolerances come from the library's own models, which are the contract the suite tests to:
  `striqt.waveform.power_analysis` (`log_conversion_tol`, `bin_power_rtol`, `bin_power_rms`,
  `stat_rtol`, `level_tolerance_dB`, `off_peak_dB_tolerance`, …), `striqt.waveform.fourier`
  (`fft_tolerance_rms`, `peak_factor`, `on_peak_roundoff`, `off_peak_floor_dBc`),
  `striqt.waveform.arrays` (`unit_roundoff`, `accum_rms`, `accum_rtol`, `mean_atol`),
  `striqt.waveform.lib.comms` (`corr_atol`); a measurement's budget is its registered tolerance
  (`registered_tolerance` in `analysis_strategies`, `capture_tolerances`/`sweep_tolerances` in
  `striqt.sensor.lib.compute.tolerance`). Module-level constants inside `striqt.waveform.lib`
  (`ROUNDOFF_SAFETY` and friends) are implementation details: never import them.
- Exact expectations the arithmetic allows: a bin-centered unit tone through a boxcar window
  reads exactly 0.0 dB in one bin; a constant envelope puts exactly 1.0 of a normalized
  histogram in one bin; a unit-amplitude waveform reads exactly 0.0 dBm, since the power
  measurements treat `|iq|**2` as mW.

## Backends and process-global state in tests

The `xp` fixture is the only backend selector: `pytest_generate_tests` parametrizes it from
the `namespaces` marker (default `('numpy', 'cupy')`, widen with
`@pytest.mark.namespaces('numpy', 'cupy', 'dask')`) and `namespace_module` does the skip. Draw
arrays on numpy under `@given` and convert with `as_xp`; take `cupy_available` only when a test
needs both backends at once and compare through `numpy_and_cupy`. Cupy branches do not execute
off the Jetson. Logging adapters, handlers and levels, the persistent shelf cache and
`sys.path` are process-global; the autouse root-conftest fixtures snapshot and restore them,
and a module-scoped fixture that installs a fake module must not share a module with a
function-scoped one that installs the same fake. The hypothesis `striqt` profile suppresses
`function_scoped_fixture` and `differing_executors` (the latter because the hypothesis plugin
does not recognize `pytest_generate_tests` parametrization).

## pytest extensions

`[project.optional-dependencies].test` pins `pytest`, `hypothesis`, `pytest-subtests` (py39
only; the fixture is core in pytest 9), `pytest-lazy-fixtures`, `pytest-cov`,
`coverage[toml]`, `nptdms`; the `profile` extra adds `pytest-benchmark` and `viztracer` for
`tests/profiling`. Do not add `pytest-regressions`, `pytest-cases`, `pytest-check` or
`pytest-mock`: golden files would hide the derivation that makes a tolerance reviewable, and
the other three duplicate `parametrize`, `subtests` and `monkeypatch`.

## The xfail ledger

`tests/xfail-audit.md` is the registry of strict xfails. An entry gives the node id, the
mechanism with file and line, why the test's expectation is the right one, the impact tier,
and the fix with its difficulty; its numbered items are stable identifiers, and a suite-state
paragraph records the `passed/skipped/xfailed` counts of the latest pass. The record of a
fixed item is the commit that removed its marker, and the ledger keeps no entry for it. `reason=` names the
mechanism and stays verbatim once written. A fix turns the xfail into an unexpected pass:
remove the marker and retire the item in the same change, and update the item when a rename
or fold changes a node id it names. A run with any xpass is a failed run.

An item whose code is scheduled for removal has the disposition "not planned": it keeps its
strict xfail and its section, is listed in the ledger's "Not planned" table and section in
place of the priority ranking, and is retired by the commit that removes the code, not by a
fix. Do not fix a not-planned item or propose its fix. The ledger has no not-planned item
at present.

## Verifying a test change

Run both interpreters (pytest and hypothesis versions differ) and pass `tests` explicitly,
because pytest 8 on py39 ignores `[tool.pytest]`:

```sh
pixi run -e test39 ruff format src tests && pixi run -e test39 ruff check src tests
pixi run -e test39 pytest -q -p no:cacheprovider tests -rxX
pixi run -e test315 pytest -q -p no:cacheprovider tests -rxX
grep -rn "mark.xfail" tests --include='*.py' | wc -l   # reconcile with the ledger
pixi run -e test315 ty check src                        # must stay clean
```

`pixi run -e test315t pytest -q -p no:cacheprovider tests -rxX` runs the suite on the
free-threaded interpreter. The run is optional and is not a gate.
Tests marked `free_threaded` skip on a GIL build.

Account for every count delta: `passed` moves only by the arithmetic of folds, `xfailed`
only by markers added or retired, and an equal drop in `passed` and `skipped` is the
fingerprint of an `xp`-parametrized test disappearing. Keep new tests under about 0.3 s by
shrinking the compute; the whole suite runs in about 30 s per interpreter. If `pixi
run` fails on a
network fetch, `--frozen` skips the reinstall; as a last resort
`PYTHONPATH="$PWD/src" ./.pixi/envs/<env>/bin/python -m pytest tests` runs without the
editable install but does not exercise the console entry points.
