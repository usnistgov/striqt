# Waveform numerics

`striqt.waveform` is the numerical layer under the measurement packages. Every
function in the package accepts numpy and cupy arrays and computes in 32-bit
float. Paths below are relative to `src/striqt/waveform/` unless qualified.

## Backend dispatch

- `sw.array_namespace(x)` returns the array module of `x`. A function that must
  branch on backend uses that module rather than a hard-coded `numpy`.
- `sw.is_cupy_array(x)` takes an array, not a namespace. `is_cupy_array(xp)` on a
  module is always False and silently disables the GPU path.
- Each elementwise dB conversion in `lib/power/convert.py` passes one expression
  string to `_evaluate`. numexpr evaluates the expression on numpy, a `cupy.fuse`
  kernel built from the string by `cuda_jit.fused_kernel` evaluates it on cupy, and
  `eval` over the functions of the namespace evaluates it elsewhere (dask, a 0-d cupy
  array). An expression is a module constant, because both compile caches are keyed
  on the string. A conversion passes a second string in `numexpr_expr` where the
  numexpr dialect differs: complex input (numexpr computes `abs` in complex128, so
  the string uses the `re` and `im` views) and `10**x` (which does not trace in
  `cupy.fuse`, and numexpr has no `power`). `_arraylike_with_buffer` allocates
  `out` and widens the input for all 3 paths. The binned power detectors of `lib/power/detect.py`
  dispatch the same way for `mean`, `rms`, `max`, and `peak`: on cupy a
  `ReductionKernel` of `cuda_jit.py` squares and reduces in one pass with no buffer of
  the size of the waveform; on numpy `envtopow` fills that buffer and the reduction
  follows. The two must agree within `bin_power_rtol` plus `bin_power_rms`.
- `comms.correlate_cyclic_shift` evaluates the cyclic-prefix correlation on the
  array API, on numpy and cupy alike: the delayed product is gathered at the symbol
  starts and lags, then summed over the prefix samples, with complex128 accumulation.
- coverage.py excludes the fused bodies through `exclude_also` in the
  `[tool.coverage.report]` table of `pyproject.toml`.
- 2 functions of `lib/arrays.py` take a cupy path that replaces a cupy library
  call, measured on a Tegra X2 with cupy 12.3.0. cupy 12.3.0, 14.2.0, and the
  development branch share the code of both library calls.
  - `binned_mean` computes the mean of blocks along the last axis with the
    `striqt_block_nanmean` kernel in place of `cupy.nanmean`, when the last axis has a
    stride of one element. For the strided view of 149 MB that the spectrogram passes
    (blocks of 24), the kernel takes 17 ms and `cupy.nanmean` takes 47 ms. Blocks along
    another axis go to `nanmean`.
  - `nonnegative_quantile` sorts a float32 array through one 1-D sort of uint64 keys
    (the row in the high word, the float32 bits in the low word), which thrust runs as
    a radix sort. `cupy.quantile` sorts an array of more than 1 dimension by comparison
    of (row, value) pairs (57 ms against 24 ms for a (2, 2799, 277) spectrogram).
    `power_spectral_density` calls it; the input must have no negative and no NaN
    element.
- `lib/tuning.py` holds the settings of the process that change the
  speed or the memory use of the compute and not its results. `configure_cupy` sets the
  cuFFT plan cache size to 0 and disables the pinned-memory pool. `retain_freed_heap`
  sets the glibc allocator to keep freed memory in the heap. `tune_compute` selects
  both for an array backend. `evaluate_by_spec` calls `configure_cupy` for a cupy
  array, and the sensor calls `tune_compute` (see "The host copy of the `iq_waveform`
  result" in `sensor.md`).

## Fourier package

`lib/fourier/` is split by concern. The modules below are listed in dependency order.

- `windows.py`: `get_window` and the disk cache of window designs, the ENBW search
  (`find_window_param_from_enbw`), and the extra scipy-style windows.
- `fft.py`: `fft` and `ifft` with the cupy `out=` path, the exact `fftfreq` grid,
  `slice_freqs`, `truncate_freqs`, `null_lo`, `time_fftshift`, and the roundoff
  model `fft_tolerance_rms`, `on_peak_roundoff`, and `off_peak_floor_dBc`. A cupy
  FFT called with an `out=` buffer runs in groups of at most `MAX_CUPY_FFT_SAMPLES`
  samples, `2**23` by default. `set_max_cupy_fft_chunk` changes the limit, and
  `None` selects one group.
- `stft.py`: `stft` and `istft`, the stacking helpers, `zero_stft_by_freq`, and
  `downsample_stft`.
- `spectrum.py`: `spectrogram`.
- `filters.py`: `design_oafilter` and the COLA divisor table, `design_fir_lpf`,
  `oafilter`, and `oaconvolve`.
- `resamplers.py`: `design_cola_resampler`, `resample`, and `oaresample`.

`lib/fourier/__init__.py` imports only the submodules, so inside `lib` the names are
reached as `fourier.stft.stft`, `fourier.windows.get_window`, and so on. The public
shim is `striqt.waveform.fourier`.

## STFT layout

- `stft(x, axis=a)` returns windows stacked on axis `a` and frequency bins on axis
  `a + 1`.
- The bins are in ascending `fftfreq` order on return. The shift is baked into the
  window through `get_window(..., fftshift=True)`, so no `fftshift` follows the FFT.
- `noverlap` must be 0 or `nperseg // 2`. Other values raise.
- `fftfreq` computes the bin frequencies with `decimal`, so the grid is exact.
- `bin_offset` displaces every DFT bin above the `fftfreq` grid by a fraction of a
  DFT bin. `get_window` multiplies the window by the phase ramp, evaluated over the
  sample index, and `fftfreq`, `slice_freqs`, `truncate_freqs`, and `null_lo` take the
  same argument (0 or 0.5 for the 3 band helpers). `istft`, the resamplers, and the
  filters use the default of 0.
- `validated_spectrogram_sizing` in `striqt.analysis` sets `bin_offset` to 0.5 when
  `integration_bandwidth` is an even count of DFT bins, and to 0 otherwise. A DFT bin
  edge is then at 0 Hz, so `binned_mean(fft=True)` centers each integration block on
  a multiple of `integration_bandwidth`, and `lo_bandstop` and the `analysis_bandwidth`
  trim select an even count of DFT bins. A CW tone at a multiple of
  `frequency_resolution` is then midway between 2 DFT bins.
- Band selections through `_freq_band_edges` (`zero_stft_by_freq`,
  `downsample_stft`) are half-open, `[lo, hi)`, on that grid.
- The `out=` arguments of `istft` and `downsample_stft` are honored through
  `_truncated_buffer`. `_truncated_buffer` returns a view of a contiguous buffer and
  copies only a non-contiguous one.

## Resampling

- `design_cola_resampler` returns a `ResamplerDesign`. The ratio `nfft / nfft_out`
  equals `fs_sdr / fs_target` exactly, and both sizes are even multiples of the COLA
  divisor of the window: the half-band shift that `stft` and `istft` apply is
  self-inverse only on an even block, and an odd block breaks the overlap-add sum.
  `design_oafilter` rejects an odd `nfft` or `nfft_out`. The sizes are `k * p` and
  `k * q` for the reduced ratio `p / q` (`Fraction.limit_denominator` bounded by
  `OLA_MAX_FFT_SIZE`), with `k` the smallest even multiple of the divisor that is
  2·3·5·7-smooth (`_next_smooth_size`; `scipy.fft.next_fast_len` admits 11) and
  that puts `nfft_out` above `min_fft_size`. The smooth multiplier replaces the
  prime-size filter, which the even requirement had made dead.
- The divisor table is `_COLA_WINDOW_SIZE_DIVISOR` in `filters.py`: hann (2),
  blackman (3), blackmanharris (5), and rect (1). `design_oafilter` overlaps the
  blocks by 1/2, 2/3, and 4/5 of a block for the first 3 tapers, and by 0 for rect.
  `design_cola_resampler` selects hann for `window=None`, so the block sizes and the
  LO offset of a design follow the taper that the design returns. The sensor designs
  both paths with hann (`RESAMPLE_COLA_WINDOW` and `OARESAMPLE_COLA_WINDOW` in
  `striqt/sensor/lib/compute/corrections.py`). Each block is a circular convolution,
  so the overlap-add leaks in-band energy out of band at the level the window sets.
  At the ADA block sizes (`chores/tests/evaluate_oaresample_filter.py`) the leakage is
  about -98 dB for hann and -102 dB for blackman, at 2 and 3 STFT frames per hop.
  Hamming was removed from the table: its 0.08 edge pedestal held the floor near
  -56 dB at any block size.
- `oaresample` and `resample` implement the design through STFT overlap-add.
  `oafilter` is the same machinery used as a low-pass. `oaresample` applies the
  analysis low-pass as the block-length `firwin2` response of `_fir_lowpass_fft`,
  with the transition band centered on the cutoff (the band edges of
  `design_fir_lpf`). The response, a `1 / nfft` scale, and the caller's
  `scale` are one multiplier applied while the bins of each block are reordered into
  `fftfreq` order in the head of the frames buffer (`_copy_bins_to_fftfreq_order`), so
  `istft` runs the inverse FFT in place with ``fftshift=False`` and no time-domain
  shift multiply. The `1 / nfft` scale is the `nfft_out / nfft` rate scale times the
  `1 / nfft_out` of the inverse FFT, so `istft` runs with ``norm='forward'`` and cupy
  makes no divide pass over the frames after the inverse FFT (17 ms per capture in 8
  divide kernels on a Tegra X2 with cupy 12.3.0, from the kernel summary of an nsys
  profile). The reorder runs in forward blocks of segments: a block is written
  directly when it ends before its first unread source row, and through an 8 MiB
  scratch otherwise. cupy does not detect overlap between the source and the
  destination of a copy. The peak of `oaresample` is the frames, the cuFFT work
  area, and the output. The overlap-add in `_unstack_stft_windows` has 2 forms. With
  an overlap of half a window, one add writes each hop of the output as the first half
  of one window plus the second half of the window before it (12 ms for the
  resampler frames of a 0.1 s, 2-port capture on a Tegra X2 with cupy 12.3.0, against
  22 ms for the copy and add of the other form). With another overlap, each strided
  group of windows is added into the output span viewed as ``(windows, nfft)`` without
  a copy. A complex-by-real kernel for the window multiply or the gain multiply did
  not shorten either pass (25 ms and 17 ms). On the TX2i these stages are
  memory-bound at about 60 GB/s, so each avoided pass over the stacked frames is a
  measurable fraction of the call.
- `resample` fftshifts in the time domain (`time_fftshift`) so that downsampling
  becomes a slice of the frequency axis.

## Caching

- `lib/util.py` provides `lru_cache`, a wrapper over `functools.lru_cache` that
  records each wrapped function in `_caches`. `clear_caches()` clears every
  recorded cache. `_caches` is a `weakref.WeakSet`, so the cache of a function in an
  unloaded extension module is dropped when the function is collected.
- `lib/util.py` also provides `Registry`, a `dict` with `register` and `unregister`
  for the objects registered in a process. The analysis registry, the sensor
  bindings, the action runners, and the plot functions are named instances.
  `snapshot_registries`, `added_to_registries`, `remove_from_registries`,
  `restore_registries`, and `registry_scope` apply to every named instance, and hold
  one lock with `register` and `unregister`.
- `lib/util.py` also provides `persistent_cache`, a `shelve` file named per Python
  version under `cache_dir()`: `STRIQT_CACHE_DIR` when set, else the platformdirs
  cache directory. `get_window` and `design_fir_lpf` use the shelf so that a design
  survives across processes; `find_window_param_from_enbw` has only an `lru_cache`. Two processes that share the file corrupt it on macOS Python 3.9
  (dbm.ndbm), so concurrent scripts set distinct `STRIQT_CACHE_DIR` values.
- `persistent_cache` sits under `lru_cache` in `windows.py` but is not itself LRU.
  The access order is rebuilt from the shelf keys on every call, so the entry
  evicted past `maxsize` is whichever key the dbm backend iterates first.
- The test suite replaces the shelf with an in-memory dict at import of
  `tests/conftest.py`, not in a fixture, because the strategy modules validate sweeps
  and design windows during collection; the conftest also points `STRIQT_CACHE_DIR`
  at a directory of the session. The macOS dbm backend corrupts under eviction and
  under concurrent writes from 2 processes, and a corrupted shelf fails every later
  `get_window` call on the machine.

## OFDM and cellular

`lib/comms/` holds the OFDM frame models and the 5G NR synchronization.

- `core.py`: `PhyOFDM`, the frame model shared by the standards below.
- `phy_3gpp.py`: `Phy3GPP`, for LTE and 5G NR. The cyclic prefix sizes and start
  indices follow 3GPP TS 38.211 §5.3.1.
- `phy_802_16.py`: `Phy802_16`.
- `cp.py`: `correlate_cyclic_shift`.
- `sequences.py`: `m_sequence`.
- `sync_5gnr.py`: `index_pss_symbols` encodes the SSB cases of 3GPP TS 38.213
  §4.1. `correlate_sync_sequence` returns a grid over (coarse lag, fine lag), with
  the axes named by `COARSE_LAG_DIM` and `FINE_LAG_DIM`.
- `get_5g_ssb_spans` cuts the first `corr_size` samples of each synchronization
  block, with a one-slot margin at each end, and recenters and resamples every port
  and block in one `resample` call. The cellular measurements use it.
- `correlate_sync_spans` is the correlator core: one zero-padded FFT per span, shared
  across cell IDs; template spectra memoized on the identity of the template array
  (`_TemplateSpectra`, registered with `clear_caches`); cell IDs in chunks bounded by
  `max_chunk_bytes`; the FFT size from `_correlation_fft_size`, `next_fast_len` on
  numpy and the next power of 2 on cupy, which cuFFT runs faster than the smooth
  size. The lag windows are copied from the inverse FFT of each chunk straight into
  the result through the slice pairs of `_lag_window_pieces`. The product buffer is
  allocated once at the full chunk shape. `correlate_sync_sequence` cuts the spans
  from a whole-frame record and calls the core.

`Phy3GPP` models one 1 ms subframe: `cp_sizes` and `cp_start_idx` have `14 * 2**mu`
entries from `subframe_cp_sizes`, with the long cyclic prefix at OFDM symbols 0 and
`7 * 2**mu` (3GPP TS 38.211 §5.3.1), and `contiguous_size` is the sample count of
1 ms. `index_cyclic_prefix` takes slot indexes in the radio frame and OFDM symbol
indexes in the slot. The synchronization path removes the excess cyclic prefix
once per half subframe, so the period of `SyncParams.cp_offsets` is `7 * 2**mu`
OFDM symbols. The tests validate the layout at 15, 30, and 60 kHz and the PSS lags
at 15 kHz (Case A) and 30 kHz (Case C).
