# Audit of strict xfails

Every xfail in this repo is `strict=True` and is written against the behavior
the code was *meant* to have, so the list doubles as the known-defect registry
(see AGENTS.md, "Known gaps are recorded as strict xfails"). This document
records, for each open one, why the failing test is believed to describe a real
defect rather than a wrong expectation, and how much it matters to the way the
library is actually used.

Item numbers are stable identifiers in the order the items were found, and the number
of a retired item is not reused. The record of a fixed item is the commit that removed
its marker. Items are listed in priority order, not numeric order.

Every strict xfail becomes an unexpected pass when its defect is fixed and must
have its marker removed in the same change.

## Method

For each xfail I:

1. Re-read the test and the library code it targets, and confirmed the failure
   mechanism named in the xfail `reason` against the source (file:line below).
2. Asked what evidence says the *test's* expectation, rather than the current
   behavior, is the intended one: a docstring, a type annotation, a 3GPP
   clause, the YAML reference in `doc/`, a sibling code path that already does
   it right, or how the sensor pipeline and the site-style sweeps consume it.
3. Traced callers (`grep` over `src/` and `tests/sensor/sweeps/`) to decide
   whether the production path reaches the defect. "Production path" means
   `sensor-sweep` → `read_yaml_spec` → `open_resources` → `iterate_sweep` →
   registry wrapper → `AcquiredIQ.preprocess` → measurement body. The `site*.yaml`
   sweeps and `tests/sensor/sweeps/src/extensions.py` stand in for the downstream
   aggregate-directivity-acquisition (ADA) project, whose environment does not
   install here.
4. Where cheap, reproduced the defect end to end in the `test39` environment
   (noted as "reproduced").

### Confidence

- **High**: mechanism confirmed in source, and the intended behavior is
  documented or forced by a sibling code path.
- **Medium**: mechanism confirmed, but the intended behavior is inferred from
  convention (numpy semantics, an unused parameter, an unreachable branch)
  rather than stated anywhere.

Every xfail reason was found to be accurate.

### Impact

- **A**: produces wrong output or a crash today for the in-tree site sweeps or
  the downstream project's documented usage.
- **B**: reachable from a plausible sweep YAML or from a spec field's default
  value; not exercised by any in-tree sweep.
- **C**: reachable only through the Python API, dead code, or the GPU path with
  an argument nothing passes.
- **D**: cosmetic (message text, class name, log formatting).

### Disposition

- **Planned**: the default. The item is fixed in place, and the fix retires it.
- **Not planned**: the code that holds the defect is scheduled for removal, so
  the defect is not fixed. The item keeps its strict xfail and its section,
  names the code whose removal retires it, and is retired in the commit that
  removes that code and its tests.

Priority is the joint ranking of the planned items: A before B before C before
D, and within a tier High confidence before Medium, then by severity of the
consequence. No Tier A item is open. A not-planned item has no priority.

## Summary table

| # | Defect | Confidence | Impact | Fix |
| --- | --- | --- | --- | --- |
| 6 | `Phy3GPP` cyclic-prefix layout is wrong at 15 kHz and 60 kHz | High | B (spec default) | moderate |
| 65 | `stft(noverlap=0)` is scaled by `1/nfft` relative to the overlapped path | High | B | design |
| 82 | `ZarrIQSource.get_resampler` lets the design pick a rate the file cannot supply | High | C | design |
| 23 | A second extensions directory with the same module name is never imported | High | C | design |
| 92 | `design_oafilter` gives a rect window a hop of 0 samples | High | C | design decision |
| 93 | `design_cola_resampler` rounds the LO offset for the window argument but returns `'hann'` | High | C | small |

## Tier B: reachable from plausible YAML or a spec default

### 6. `Phy3GPP` cyclic-prefix layout is wrong at 15 kHz and 60 kHz

`tests/waveform/test_waveform_comms_phy_3gpp.py::TestPhy3GPP::test_subframe_cp_layout[15kHz]`,
`[60kHz]` (tiles `cp_sizes` over a 1 ms subframe, asserts the TS 38.211 5.3.1
rule directly, and asserts that the slots tile the 10 ms frame); and
`tests/waveform/test_waveform_comms_phy_3gpp.py::TestPhy3GPP::test_lte_and_5g_agree_at_15khz`
(one sample rate, 15.36 MS/s). The
layout table draws the marks from the module's `scs_cp_layout` builder

- **Mechanism.** `comms/phy_3gpp.py:176` adds the extra `16κ` CP samples once per 14
  symbols. TS 38.211 §5.3.1 adds them at `l = 0` and `l = 7·2^μ` of each 1 ms
  subframe: twice per slot at 15 kHz, once per slot at 30 kHz, once every
  other slot at 60 kHz. `contiguous_size` (`comms/core.py:75`) and the slot grid
  `contiguous_size * slot` (`comms/phy_3gpp.py:69`) inherit the error, while
  `frame_size` (`comms/phy_3gpp.py:50`) is computed correctly from the sample rate. The
  library's own `LTE_MIN_CP_SIZES` table (`comms/phy_3gpp.py:133`) has the two long CPs
  per 14 symbols that the 5G path lacks.
- **Why the test is right.** The class docstring says the 5G model equals LTE
  at 15 kHz and cites TS 38.211; the LTE table in the same file disagrees with
  the 5G computation at 15 kHz.
- **Impact.** At 15.36 MS/s the slot grid is short by 8 samples per slot at
  15 kHz (normal CP is 72 samples, so slot 9 of 10 is fully misaligned) and
  long by 4 per slot at 60 kHz (CP is 18, so slots 5 to 39 are misaligned). The
  error resets each frame, so the cyclic autocorrelation is degraded rather
  than destroyed. `Phy3GPP` is built only by `cellular_cyclic_autocorrelation`,
  whose `subcarrier_spacings` default is `(15e3, 30e3, 60e3)`
  (`analysis/specs/structs.py:280`), and `doc/reference-sweep.yaml` lists all
  three. Every in-tree sweep that enables the measurement overrides to 30 kHz
  only, and the site sweeps do not enable it, so the exposure is the default.
- **Fix.** Make `cp_sizes` subframe-aware; the shape of `cp_sizes` and
  `contiguous_size` change, and `_get_3gpp_index_cyclic_prefix` must follow.
  Fixing it will also make `correlate_sync_sequence` raise "same excess CP"
  for Case A at 15 kHz, because symbols 2 and 8 then straddle `l = 7`;
  `pss_params` returns `cp_offsets=[4]*14` where the standard gives
  `[4]*7 + [8]*7`, so that path needs a design decision too. Moderate. A
  related inconsistency not covered by an xfail: `generation='4G'` at 30 or
  60 kHz scales the LTE table and gives 40/36 instead of 44/36.

### 65. `stft(noverlap=0)` is scaled by `1/nfft` relative to the overlapped path

`tests/waveform/test_waveform_fourier_stft.py::TestIstft::test_no_overlap_roundtrip_is_identity`

- **Mechanism.** With `norm=None` the no-overlap path of `stft` applies `w / nfft`
  uncompensated (`lib/fourier/stft.py`), while `_stack_stft_windows` in the same
  module normalizes the same factor away, so the same segment
  differs by `nfft` between the two supported overlaps and
  `istft(stft(x))` returns `x / nfft` for `noverlap=0`.
- **Why the test is right.** The previous test fitted an arbitrary gain by
  least squares and so could not see this. Either overlap should round-trip.
- **Impact.** Measurements use `norm='power'`, which is consistent across
  overlaps; the raw path is exposed through the public `stft`.
- **Fix.** Decide which scale is the contract and apply it on both paths.

## Tier C: Python API only, dead code, or GPU-latent

### 82. `ZarrIQSource.get_resampler` lets the design pick a rate the file cannot supply

`tests/sensor/test_sensor_sources_file.py::test_zarr_resampler_pins_file_rate`

- **Mechanism.** `file.py` `ZarrIQSource.get_resampler` calls
  `design_resampler(capture, file_rate)` without `backend_sample_rate=`, so for
  `sample_rate = FS/2` the design chooses `fs_sdr = FS/2`, `nfft = nfft_out =
  258` as if the SDR decimated, while the file only holds `FS`. TDMS and MAT pin
  `backend_sample_rate`.
- **Why the test is right.** A file has one rate; with it pinned the design is
  `fs_sdr = FS`, `nfft = 516`, `nfft_out = 258`.
- **Impact.** C. Any host-resampled `zarr_iq` capture yields wrong timing and
  frequency.
- **Fix.** The one-line `design_resampler(capture, fs, backend_sample_rate=fs)`
  fixes the design, but `_get_resample_overlap` (`corrections.py:430`) and
  `buffers.get_read_count` (`buffers.py:136`) derive `nfft`/`fs_sdr` from
  `design_resampler(capture, setup.master_clock_rate)` and would then disagree
  with the backend's design. `FileCapture` forbids
  `backend_sample_rate`, yet the overlap machinery has no access to the backend.
  Design decision; the xfail is kept whole so that it records that file
  resampling is broken end to end, not only the design.

### 23. A second extensions directory with the same module name is never imported

`tests/sensor/test_sensor_io.py::test_second_directory_with_the_same_import_name_is_imported`

- **Mechanism.** `sensor/lib/io.py:248` `importlib.import_module` returns the
  cached module; the "did not bind a sensor" warning then fires.
- **Why the test is right.** The behavior is undocumented either way; the
  warning encodes the current heuristic. A real reload would also collide with
  `bind_sensor`'s "already registered" check.
- **Impact.** The CLIs read one spec per process. Notebook and test sessions
  that load two sites are affected.
- **Fix.** Needs a registry replace-or-namespace policy first. Design decision.

### 92. `design_oafilter` gives a rect window a hop of 0 samples

`tests/waveform/test_waveform_fourier_filters.py::TestFilterDesign::test_rect_window_filters_without_overlap`

- **Mechanism.** `fourier/filters.py` `design_oafilter` returns `overlap_scale=1`
  and `noverlap=nfft_out` for `window='rect'` and `window=None`, so the input hop
  `nfft - round(nfft * overlap_scale)` is 0 and the hop check of the axis length
  raises `ZeroDivisionError`.
- **Why the test is right.** A rect window sums to a constant at every hop that
  divides the block, including the whole block (overlap 0), so the overlap-add
  filter is defined for it; the other windows in the same table (`hann` 1/2,
  `blackman` 2/3, `blackmanharris` 4/5) run.
- **Impact.** Python API only as far as the audit established: the in-tree sweeps
  and the resampler defaults select `hann` or `blackman`, and no spec field was
  found that reaches `oafilter` with a rect window.
- **Fix.** Return `overlap_scale=0` for the rect window, so the hop is the whole
  block. Which overlap the filter should use for a rect window is a design
  decision (0 is the COLA minimum; a larger overlap trades time for leakage).

### 93. `design_cola_resampler` rounds the LO offset for the window argument but returns `'hann'`

`tests/waveform/test_waveform_fourier_resamplers.py::TestColaResamplerDesign::test_default_window_design_is_accepted_by_oaresample`

- **Mechanism.** `fourier/resamplers.py` `design_cola_resampler` takes the frames
  per hop from `_COLA_WINDOW_SIZE_DIVISOR[window]`, 1 for the default
  `window=None`, rounds the LO bin count up to a multiple of it, and returns
  `window=window or 'hann'`. `oaresample` reads the frames per hop of the window
  it is given, 2 for `'hann'`, and raises `ValueError` for an odd bin offset. A
  shifted design made with the default window carries an odd `lo_offset` in 68
  of 240 rate, bandwidth, and shift combinations searched at the default
  `min_fft_size`; `design_cola_resampler(122.88e6, 30.72e6, bw=5e6,
  shift='left', min_fft_size=31)` gives 3 bins.
- **Why the test is right.** The `oaresample` docstring requires
  `frequency_shift` to be a multiple of ``fs / down`` times the frames per hop of
  `window`, and the `design_cola_resampler` docstring states that `lo_offset` is
  rounded to a multiple of the frames per hop of the window; a design with a
  `window` and an `lo_offset` that disagree satisfies neither. The same call
  with `window='hann'` rounds to 4 bins and runs.
- **Impact.** Python API only. `design_resampler`
  (`sensor/lib/compute/corrections.py`) passes `window='hann'`, and
  `design_fir_resampler` designs without a shift, so no sweep reaches the path.
  The failure is a `ValueError` before any compute, not wrong samples.
- **Fix.** Round `lo_offset` with the divisor of the returned window, or return
  `window=None` once item 92 lets `oaresample` accept it. Small, once the
  intended default window is decided.

## Observations without an xfail

- **`cellular_resource_power_histogram` sums each subcarrier from 2 DFT bins on one
  side.** With `average_rbs` False, the resource grid sums the DFT bin at a
  subcarrier center with the DFT bin half a subcarrier below it
  (`binned_mean(count=2, fft=True)` in `measurements/spectrum.py`), and the
  lowest subcarrier of an even count is dropped. The output has no frequency
  coordinate, so no label is wrong. `cellular_5g_ssb_spectrogram` sums the
  center DFT bin with half of each adjacent DFT bin (`sw.centered_pair_sum`).
  The guard-band test pins the 9 of 10 bins. Nothing else pinned.

- **`cyclic_sample_lag` does not read `generation`.** The coordinate factory
  (`analysis/measurements/cellular.py`) builds its frame model with the `'4G'`
  default, while the validator and the body pass `spec.generation`. The lag
  count is the FFT size plus the normal cyclic prefix, which is `9 * nfft / 128`
  under both generations wherever the `'5G'` model is defined. The coordinate
  agreed with the data in 267 runs through `as_xarray=True` over 7 sample rates,
  both generations, and 11 `subcarrier_spacings` values. Nothing pinned.

- **`read_iq`'s silent `break` is unreachable today.** `controller.py:501-504`
  drops the tail of the buffer if `received + request > buffer_count`. With the
  virtual sources `buffer_count == output_count` and the loop invariant keeps
  the sum in range, so the branch only fires if `find_trigger_holdoff` returns
  more than the `2*trigger_strobe` padding. Nothing pinned.

- **`find_trigger_holdoff` is not minimal.** When the first strobe edge falls
  short of the minimum holdoff it adds `ceil(min/strobe)*strobe` and can skip
  one extra period (up to `min_holdoff + 2*strobe`). Pinned as current
  behavior in `test_sensor_sources_buffers.py`; alignment within one sample and
  the lower bound are the asserted contract.

- **`isolated_extension_import` does not restore `ss.lib.bindings.registry`.**
  `tests/conftest.py` snapshots `sys.path` and `sys.modules` around an extension
  import but not the binding registry, so a binding registered by one test stays
  registered for the rest of the session. `tests/sensor/site_strategies.py` is
  coupled to that leak: it guards its own registration with
  `if 'site_single_tone' not in ss.lib.bindings.registry`.
