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
consequence. Item 95 is the open Tier A item. A not-planned item has no priority.

## Summary table

| # | Defect | Confidence | Impact | Fix |
| --- | --- | --- | --- | --- |
| 95 | `cellular_5g_ssb_spectrogram` labels each subcarrier a quarter subcarrier low and cuts the band one subcarrier high | Medium | A | design decision |
| 94 | `cellular_5g_sss_correlation` labels 1008 SSS templates with the 3-value PSS coordinate | High | B | design decision |
| 6 | `Phy3GPP` cyclic-prefix layout is wrong at 15 kHz and 60 kHz | High | B (spec default) | moderate |
| 65 | `stft(noverlap=0)` is scaled by `1/nfft` relative to the overlapped path | High | B | design |
| 82 | `ZarrIQSource.get_resampler` lets the design pick a rate the file cannot supply | High | C | design |
| 23 | A second extensions directory with the same module name is never imported | High | C | design |
| 92 | `design_oafilter` gives a rect window a hop of 0 samples | High | C | design decision |
| 93 | `design_cola_resampler` rounds the LO offset for the window argument but returns `'hann'` | High | C | small |
| 97 | The `center_frequency` of a `ZarrIQSource` is not compared with the store | High | C | design decision |

Not planned (see "Not planned: retired with `adjust_captures`"):

| # | Defect | Retired with |
| --- | --- | --- |
| 8 | Required `defaults` remaps are silently omitted on a miss | `sensor/lib/actions/legacy.py` |
| 9 | A remap keyed on an unknown field is pruned, not rejected | `sensor/lib/actions/legacy.py` |
| 16 | Remaps keyed on a fixed numeric alias reject numeric keys | `sensor/lib/actions/legacy.py` |
| 10 | Chained remaps resolve only in declaration order | `sensor/lib/actions/legacy.py` |

## Tier A: wrong output for an in-tree site sweep

### 95. `cellular_5g_ssb_spectrogram` labels each subcarrier a quarter subcarrier low and cuts the band one subcarrier high

`tests/analysis/test_analysis_measurements_cellular.py::TestCellular5GSSBSpectrogram::test_tone_at_a_subcarrier_center_peaks_at_its_frequency`
and
`tests/analysis/test_analysis_measurements_cellular.py::TestCellular5GSSBSpectrogram::test_band_holds_the_subcarriers_about_the_ssb_frequency_offset`

- **Mechanism.** The STFT has one DFT bin per half subcarrier, so a subcarrier
  center is on every second bin. `binned_mean(count=2, fft=True)`
  (`waveform/lib/arrays.py:243`) places the bin at 0 Hz at offset 1 in its block,
  so each block sums the bin at a subcarrier center `k * subcarrier_spacing` with
  the bin half a subcarrier below it (`measurements/spectrum.py:260`). The block
  spans `k * subcarrier_spacing - 3/4 * subcarrier_spacing` to
  `k * subcarrier_spacing + 1/4 * subcarrier_spacing`. The coordinate
  (`measurements/cellular.py:590`) is the mean frequency of the same 2 bins,
  `k * subcarrier_spacing - subcarrier_spacing / 4`, which is the center of the
  summed band and 7.5 kHz below the subcarrier center at 30 kHz spacing. Further,
  the validator requires the STFT size to be a multiple of 28, so the count `M` of
  subcarriers across the capture is even, and `binned_mean` then drops the DFT
  bins at both ends and returns `M - 1` blocks. `truncate_freqs` slices the data
  (`measurements/cellular.py:810`) and the coordinate (`:591`) with the indexes of
  an `M`-bin grid, so both are one subcarrier above the requested band: a band of
  4 subcarriers holds the subcarriers -1 through 2 about `ssb_frequency_offset`,
  where `slice_freqs` selects -2 through 1. Reproduced: a tone at 30 kHz peaks at
  the coordinate 22.5 kHz, and a tone at 15 kHz peaks in the same pixel.
- **Why the test is right.** The coordinate docstring states "baseband frequency
  of each subcarrier", and the measurement docstring states that the band is
  centered at `radio.ssb_frequency_offset`. The body requests the `slice_freqs`
  band of the `M`-bin grid, which for an even count holds one more subcarrier
  below the center than above. Medium confidence: which 2 half-subcarrier bins a
  subcarrier is summed from is a convention, and the code documents none.
- **Impact.** `tests/sensor/sweeps/site/site-cellular-ssb.yaml` and
  `air7101b-cellular.yaml` enable the measurement. Every frequency label is a
  quarter subcarrier low, the power summed for a subcarrier excludes the half
  subcarrier above its center, and a band sized to the 240 subcarriers of an SSB
  (3GPP TS 38.211 §7.4.3.1) is one subcarrier above the requested band. The plain spectrogram has the same arithmetic for
  an even count of bins per `integration_bandwidth`
  (`measurements/spectrum.py:292`), where the coordinate is the center of the
  summed band and the docstring names no subcarrier grid.
- **Fix.** Decide the bins summed for a subcarrier: the 2 bins from the
  subcarrier center up, with the block edges on the `M`-bin grid, or a 3-bin sum
  centered on the subcarrier with half weight on the outer bins. Then label each
  block with its subcarrier center, and slice a binned axis of `M` blocks. Design
  decision.

## Tier B: reachable from plausible YAML or a spec default

### 94. `cellular_5g_sss_correlation` labels 1008 SSS templates with the 3-value PSS coordinate

`tests/analysis/test_analysis_measurements_cellular.py::test_sss_correlation_labels_each_of_the_1008_templates`

- **Mechanism.** `cellular_5g_sss_correlation` is registered with
  `_SSB_CORRELATION_COORDS` (`measurements/cellular.py:147`, `:520`), the list of
  the PSS correlator, in which the first factory is `cellular_cell_id2` with the
  values 0, 1, and 2 (`:83`). `sss_5g_nr` (`waveform/lib/comms/sync_5gnr.py:265`)
  returns 1008 templates, so the body returns an array of shape
  `(port, 1008, block, beam, lag)` and `build_dataarray` raises `ValueError` for
  the 3-value coordinate. The call with `as_xarray=False` returns. Reproduced.
- **Why the test is right.** The SSS has one sequence for each of the 1008
  physical cell IDs, 336 cell ID groups for each of 3 sectors (3GPP TS 38.211
  §7.4.2.3), and the body correlates against all of them. The test asserts only
  the count of labels, not a coordinate name.
- **Impact.** A sweep with `cellular_5g_sss_correlation` in `analysis:` fails at
  the first capture. No in-tree sweep enables the measurement, and the
  registry contract test omits the correlators.
- **Fix.** Decide the coordinate of the template axis: one physical cell ID
  coordinate of 1008 values, or the `cellular_cell_id2` dimension with a second
  dimension for the 336 cell ID groups, which reshapes the output. Design
  decision; the plotter `figures/data_vars.py` reads `cellular_cell_id2` from the
  PSS output only.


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

### 97. The `center_frequency` of a `ZarrIQSource` is not compared with the store

`tests/sensor/test_sensor_sources_file.py::test_zarr_radio_context_has_the_center_frequency_of_the_store`

- **Mechanism.** `ZarrIQSource.radio_context` (`sensor/specs/structs.py`) sets
  the `center_frequency` of the context from the source spec field.
  `ZarrIQSource.arm` (`sensor/lib/sources/file.py`) reads the `center_frequency`
  coordinate of the store into `FileAcquisitionInfo`, and the 2 values are not
  compared. The `center_frequency` of a `CellCapture` bound to the source is
  replaced in the context and in the capture coordinate, and is read only by
  `check_ssb_cases`.
- **Why the test is right.** The coordinate of the store is the frequency of the
  stored IQ, and the class docstring states that the coordinates of the store
  are the radio settings of each acquisition. The test sets the source field to
  twice the store value and asserts that the context and the acquisition info
  agree.
- **Impact.** C. The built-in `zarr_iq` binding has a `FileCapture`, and only
  the measurements registered with `CellularContext` read
  `radio.center_frequency`, so no in-tree sweep reaches the defect. An
  out-of-tree binding of `ZarrIQSource` with a `CellCapture` reaches it, and
  `bind_sensor` accepts that schema. With a store at 1 GHz and a source field of
  3.5 GHz, `cellular_5g_pss_correlation` with `ssb_case='c'` returns 8 candidate
  SSBs, while the `center_frequency` coordinate of the dataset is 1 GHz, where
  case C has 4. With `'auto'` at 30 kHz the source field selects case B or C.
- **Fix.** Design decision: compare the source field with the store coordinate
  when the source arms and raise on a difference, or remove the source field and
  build the context after the store is read. A fix that raises turns the test
  into a `pytest.raises`. The same decision covers the `center_frequency` of a
  `CellCapture` on a file source.

## Not planned: retired with `adjust_captures`

`adjust_captures` and its remaps are to be deprecated and removed in favor of a
static specification structure. The 4 items below are defects of that code and
are not fixed. They are removed from the ledger in the commit that deletes
`sensor/lib/actions/legacy.py` and `tests/sensor/test_sensor_actions_legacy.py`.
Each item was ranked Impact B, and returns to Tier B if the removal is cancelled.

### 8. Required `defaults` remaps are silently omitted on a miss

`tests/sensor/test_sensor_actions_legacy.py::test_adjust_captures_missing_required_default_lookup_raises`

- **Mechanism.** `helpers.py:286`: the `elif required: return msgspec.UNSET`
  and `else: raise KeyError` arms are inverted. A `defaults` remap is its own
  `field_default`, so `required=True` takes the silent arm. The per-port
  lookup path routes through the same two arms, so it has the same gap.
- **Why the test is right.** `CaptureRemap.required` defaults to `True`, the
  `KeyError` text already exists, and the sibling
  `test_adjust_captures_missing_required_source_lookup_raises` shows the
  source-block case raising as intended.
- **Impact.** `sites/global.yaml` `antenna_index` (required, no default) is
  this shape: a port outside `{0, 1}` produces a capture with
  `antenna_index=None` instead of an error.
- **Fix.** Swap the two arms. Trivial.

### 9. A remap keyed on an unknown field is pruned, not rejected

`tests/sensor/test_sensor_actions_legacy.py::test_remap_keyed_on_an_unknown_field_is_rejected[scalar_key]`
and `[tuple_key]`

- **Mechanism.** `sensor/lib/actions/legacy.py` `_convert_label_lookup_keys`:
  `continue` precedes the `raise msgspec.ValidationError(...)` in
  both the scalar and tuple-key branches, so the raise is unreachable.
- **Why the test is right.** The dead error messages show validation was
  intended; an unknown field name in the same table raises a few lines above,
  and the sweep structs are `forbid_unknown_fields=True` everywhere else.
- **Impact.** A typo such as `centre_frequency` deletes the whole remap and the
  coordinate goes missing from the output with no diagnostic.
- **Fix.** Delete the two `continue` lines. Trivial.

### 16. Remaps keyed on a fixed numeric alias reject numeric keys

`tests/sensor/test_sensor_actions_legacy.py::test_remap_keyed_on_a_fixed_numeric_alias_accepts_numeric_keys`

- **Mechanism.** `helpers.py:832` and `:872` set `lookup_types[field] = str`
  after a fixed value or a remap is processed, overriding the real field type
  that `lookup_types` was initialized from. Later keys are converted with
  `msgspec.convert(k, str, strict=False)`, which rejects an int.
- **Why the test is right.** `SwitchInput` is `Annotated[int, ...]` in the
  extensions module; forcing `str` contradicts the schema.
- **Impact.** A site that pins `switch_input: 1` and keys `antenna_index` on
  it fails at decode with an "Expected lookup keys matching the type of capture
  field" error. The in-tree files
  avoid it because `switch_input` is looped, not fixed.
- **Fix.** Delete both assignments. Trivial.

### 10. Chained remaps resolve only in declaration order

`tests/sensor/test_sensor_actions_legacy.py::test_chained_remap_declared_before_its_key_resolves`

- **Mechanism.** `helpers.py:298` iterates the merged fields once with
  `ChainMap(ret, capture)`; a remap keyed on an alias declared later sees the
  capture's raw value and misses silently.
- **Why the test is right.** Nothing documents order dependence for
  `adjust_captures`. The legacy `coord_aliases` prose in
  `doc/reference-sweep.yaml:49` did say "previously defined aliases", so
  Medium confidence: this may have been an accepted constraint that was never
  carried into the new format's documentation.
- **Impact.** `sites/global.yaml` and `sites/radio02.yaml` chain
  `antenna_model` on `antenna_name` on `port`, and work because the files
  happen to be ordered. Reordering a YAML block silently drops coordinates.
- **Fix.** Iterate to a fixpoint or topologically sort by `key`, with cycle
  detection. Moderate.

## Observations without an xfail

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
