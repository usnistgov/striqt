"""budget the roundoff error of a sweep, capture by capture.

The `input_error` of each measurement's tolerance function is the roundoff of the
conditioning stages, set by the FFT sizes used by `AcquiredIQ.preprocess` on a
capture.
"""

from __future__ import annotations as __

import math
from collections.abc import Iterable
from math import isfinite
from typing import TYPE_CHECKING

import striqt.analysis as sa
from striqt.analysis.lib import register as sa_register

from ... import specs
from .. import util
from . import corrections

if TYPE_CHECKING:
    import striqt.waveform as sw
else:
    sw = util.lazy_import('striqt.waveform')


def _next_fast_len(n: int, array_backend: specs.types.ArrayBackend) -> int:
    """return the fast FFT length (in samples) at or above `n` for `array_backend`.

    The scipy rule applies when the cupy rule is not importable.
    """
    try:
        return corrections._get_next_fast_len(n, array_backend)
    except ImportError:
        return corrections._get_next_fast_len(n, 'numpy')


def _oaconvolve_nfft(
    signal_size: int, filter_size: int, array_backend: specs.types.ArrayBackend
) -> int:
    """return the FFT size (in samples) used by `scipy.signal.oaconvolve`.

    The size is that of `scipy.signal._signaltools._calc_oa_lens`, shared by the
    cupyx port: a fast length for `array_backend` that depends on `filter_size`
    alone, capped at the fast length of one transform over the whole convolution of
    a `signal_size`-sample input.
    """
    from scipy.special import lambertw

    overlap = filter_size - 1
    opt_size = -overlap * lambertw(-1 / (2 * math.e * overlap), k=-1).real
    block = _next_fast_len(math.ceil(opt_size), array_backend)
    whole = _next_fast_len(signal_size + overlap, array_backend)
    return min(block, whole)


def _correction_overlaps(
    capture: specs.SensorCapture,
    source: specs.Source,
    analysis: specs.AnalysisGroup | None,
    array_backend: specs.types.ArrayBackend,
) -> tuple[int, int]:
    """return the (leading, trailing) overlap sample counts of the correction stage.

    The counts are those of `corrections.get_correction_overlaps` for `array_backend`
    in place of `source.array_backend`. The numpy rule applies when `array_backend`
    is not importable.
    """
    source = source.replace(array_backend=array_backend)
    try:
        return corrections.get_correction_overlaps(capture, source, analysis)
    except ImportError:
        source = source.replace(array_backend='numpy')
        return corrections.get_correction_overlaps(capture, source, analysis)


def correction_error(
    capture: specs.SensorCapture,
    source: specs.Source,
    analysis: specs.AnalysisGroup | None = None,
    *,
    array_backend: specs.types.ArrayBackend | None = None,
    filtered: bool = True,
) -> float:
    """bound the rms amplitude error of the conditioned IQ of `capture`.

    The bound is set by the FFT sizes of the conditioning, which follow from
    `capture.duration`, the ratio of `source.master_clock_rate` to
    `capture.sample_rate`, whether `capture.analysis_bandwidth` is finite, and the
    alignment overlap of the trigger in `analysis`. A capture that is neither
    resampled nor filtered is bounded by the roundoff of the voltage scaling alone.

    Args:
        capture: the capture with the `duration`, `sample_rate`, and
            `analysis_bandwidth` that set the FFT sizes
        source: the source with the `master_clock_rate` that fixes the resampler
            design, and the default `array_backend`
        analysis: the measurements the sweep runs, with the `signal_trigger` that
            sets the alignment overlap, or None for no trigger
        array_backend: the backend with the FFT roundoff model that applies, or
            None for `source.array_backend`
        filtered: False budgets the waveform before the low-pass

    Returns:
        the rms error relative to the output rms (dimensionless and positive),
        including the `fft_tolerance_rms` safety margin
    """
    if array_backend is None:
        array_backend = source.array_backend
    design = corrections.design_resampler(capture, source.master_clock_rate)
    resampled = corrections.needs_resample(design, capture)
    nffts: list[int] = []

    if resampled and corrections.USE_OARESAMPLE:
        nffts += [design['nfft'], design['nfft_out']]
    elif resampled:
        lead, tail = _correction_overlaps(capture, source, analysis, array_backend)
        n_in = corrections.source_record_size(capture, design) + lead + tail
        n_out = round(n_in * capture.sample_rate / design['fs_sdr'])
        nffts += [n_in, n_out]

    filtered = filtered and isfinite(capture.analysis_bandwidth)
    n_elementwise = 1
    if filtered and resampled and corrections.USE_OARESAMPLE:
        n_elementwise += 1
    elif filtered:
        n_out = round(capture.duration * capture.sample_rate)
        fir_nfft = _oaconvolve_nfft(n_out, corrections.FILTER_SIZE, array_backend)
        nffts += [fir_nfft, fir_nfft]

    return sw.fourier.fft_tolerance_rms(
        'complex64', nffts, n_elementwise=n_elementwise, array_backend=array_backend
    )


def capture_tolerances(
    capture: specs.SensorCapture,
    source: specs.Source,
    analysis: specs.AnalysisGroup,
    *,
    array_backend: specs.types.ArrayBackend | None = None,
) -> dict[str, sa.specs.Tolerance]:
    """budget the roundoff error of each measurement in `analysis` for one capture.

    The `correction_error` of the capture is passed as the `input_error` to the
    tolerance function of each measurement.

    Args:
        array_backend: the backend with the roundoff model that applies, or None for
            `source.array_backend`

    Returns:
        a `Tolerance` keyed by measurement name, for each enabled measurement
        registered with a tolerance function
    """
    if array_backend is None:
        array_backend = source.array_backend
    input_error = correction_error(
        capture, source, analysis, array_backend=array_backend
    )
    return sa_register.group_tolerances(
        capture,
        analysis,
        array_backend=array_backend,
        input_error=input_error,
        radio=source.radio_context(capture),
    )


def sweep_tolerances(
    sweep: specs.Sweep,
) -> list[tuple[specs.SensorCapture, dict[str, sa.specs.Tolerance]]]:
    """budget the roundoff error of each capture planned by `sweep`, in run order.

    The captures are those returned by `specs.sequencing.loop_captures` for
    `sweep`. A leading `Repeat` loop does not multiply the captures.

    Returns:
        ``(capture, tolerances)`` pairs, with `tolerances` as `capture_tolerances`
        returns for the backend of `sweep.source`
    """
    result = []
    for capture in specs.sequencing.loop_captures(sweep):
        result.append((
            capture,
            capture_tolerances(capture, sweep.source, sweep.analysis),
        ))
    return result


def _loosest(bounds: Iterable[sa.specs.ErrorBound]) -> sa.specs.ErrorBound:
    bounds = list(bounds)
    return sa.specs.ErrorBound(
        rms=max(b.rms for b in bounds), peak=max(b.peak for b in bounds)
    )


def worst_case_tolerances(
    entries: list[tuple[specs.SensorCapture, dict[str, sa.specs.Tolerance]]],
) -> dict[str, sa.specs.Tolerance]:
    """return the loosest budget of each analysis product over the captures of a sweep.

    Every field of the result is at least as loose as that field in each entry.
    `rtol` and both bounds of `on_peak` are the maximum over the entries.
    `off_peak_dBc` is no deeper below the peak than in any entry. A None depth, the
    strictest, is replaced by any finite depth. `units` are those of the first
    entry.

    Args:
        entries: ``(capture, tolerances)`` pairs as `sweep_tolerances` returns

    Returns:
        one `Tolerance` per measurement name appearing in any entry
    """
    by_name: dict[str, list[sa.specs.Tolerance]] = {}
    for _, tolerances in entries:
        for name, tol in tolerances.items():
            by_name.setdefault(name, []).append(tol)

    result = {}
    for name, tols in by_name.items():
        depths = [t.off_peak_dBc for t in tols if t.off_peak_dBc is not None]
        result[name] = sa.specs.Tolerance(
            units=tols[0].units,
            rtol=max(t.rtol for t in tols),
            on_peak=_loosest(t.on_peak for t in tols),
            off_peak_dBc=_loosest(depths) if depths else None,
        )
    return result
