from __future__ import annotations as __

import dataclasses
import typing
from fractions import Fraction
from math import ceil
from typing import Any, Literal

import striqt.waveform as sw

from .. import register, specs
from ..lib import util
from ..lib.dataarrays import CAPTURE_DIM
from ..lib.util import np, pd
from . import power, shared, spectrum

if typing.TYPE_CHECKING:
    from typing_extensions import Unpack

    from ..lib.typing import Array, Measurement, ToleranceKws
    from ..specs.structs import _Cellular5GNRSSBCorrelator, _Cellular5GNRSSBSync


# %% 5G NR synchronization block helpers
@util.lru_cache()
def sync_params(
    spec: _Cellular5GNRSSBCorrelator,
    kind: Literal['pss', 'sss'],
    radio: specs.CellularContext,
) -> sw.comms_5gnr.SyncParams:
    """return the `sw.comms_5gnr.SyncParams` built from `spec` for one sync signal.

    Args:
        kind: the sync signal, ``'pss'`` or ``'sss'``
        radio: the context that sets the candidate SSBs through `ssb_case` and
            `center_frequency`
    """
    if kind == 'pss':
        build = sw.comms_5gnr.pss_params
    else:
        build = sw.comms_5gnr.sss_params

    return build(
        sample_rate=spec.sample_rate,
        subcarrier_spacing=spec.subcarrier_spacing,
        discovery_periodicity=spec.discovery_periodicity,
        shared_spectrum=spec.shared_spectrum,
        max_lag_symbols=spec.max_lag_symbols,
        symbol_indexes=radio.ssb_case,
        center_frequency=radio.center_frequency,
    )


def ssb_block_count(
    duration: float,
    spec: specs.Cellular5GNRPSSCorrelator
    | specs.Cellular5GNRSSSCorrelator
    | specs.Cellular5GNRSSBSpectrogram,
) -> int:
    """return the number of sync blocks in `duration` (in s), at least 1.

    The count is the number of `discovery_periodicity` intervals in `duration`,
    rounded to the nearest whole number and capped at `max_block_count`. A
    `max_block_count` of None applies no cap.
    """
    total_blocks = round(duration / spec.discovery_periodicity)
    if spec.max_block_count is None:
        count = total_blocks
    else:
        count = min(spec.max_block_count, total_blocks)

    return max(count, 1)


@register.coordinates(
    dtype='uint16', standard_name=r'Cell sector ID ($N_{ID}^\text{(2)}$)'
)
@specs.helpers.lru_cache_on_converted(specs.Capture)
def cellular_cell_id2(capture: specs.Capture, spec: Any):
    """sector part of the physical cell ID of each sync template, 0 through 2"""
    values = np.array([0, 1, 2], dtype='uint16')
    return values


@register.coordinates(
    dtype='uint16',
    standard_name='SSB beam index',
    radio_context=specs.CellularContext,
)
@specs.helpers.lru_cache_on_converted(specs.Capture)
def cellular_ssb_beam_index(
    capture: specs.Capture, spec: _Cellular5GNRSSBSync, radio: specs.CellularContext
) -> list[int]:
    """index of each candidate sync block in the burst set"""
    # pss_params and sss_params return the same number of symbol indexes
    params = sync_params(spec, 'sss', radio)

    return list(range(len(params.symbol_indexes)))


@register.coordinates(
    dtype='float32',
    standard_name='Time elapsed',
    units='s',
    radio_context=specs.CellularContext,
)
@specs.helpers.lru_cache_on_converted(specs.Capture)
def cellular_ssb_start_time(
    capture: specs.Capture,
    spec: specs.Cellular5GNRPSSCorrelator | specs.Cellular5GNRSSSCorrelator,
    radio: specs.CellularContext,
) -> np.ndarray:
    """start time of each sync block in the capture, in steps of
    `discovery_periodicity`, up to `max_block_count` blocks"""
    count = ssb_block_count(capture.duration, spec)

    return np.arange(count).astype('float32') * spec.discovery_periodicity


@register.coordinates(
    dtype='float32',
    standard_name='Lag',
    units='s',
    radio_context=specs.CellularContext,
)
@specs.helpers.lru_cache_on_converted(specs.Capture)
def cellular_ssb_lag(
    capture: specs.Capture,
    spec: _Cellular5GNRSSBCorrelator,
    radio: specs.CellularContext,
) -> np.ndarray:
    """lag of each correlation sample from the start of the IQ, from `delay` in
    steps of one sample at `sample_rate`, spanning `max_lag_symbols` OFDM symbols or
    the SSB when None"""
    # pss_params and sss_params agree on lag_count
    params = sync_params(spec, 'pss', radio)
    offs = round(spec.sample_rate * spec.delay)
    return np.arange(offs, offs + params.lag_count) / spec.sample_rate


_SSB_SYNC_HOOKS = dataclasses.replace(register.MINIMUM_HOOKS, compressible=False)

_SSB_CORRELATION_COORDS = [
    cellular_cell_id2,
    cellular_ssb_start_time,
    cellular_ssb_beam_index,
    cellular_ssb_lag,
]


@specs.helpers.lru_cache_on_converted(specs.Capture, specs.Cellular5GNRSSSCorrelator)
def validated_5g_ssb_sync_params(
    capture: specs.Capture,
    spec: _Cellular5GNRSSBCorrelator,
    radio: specs.CellularContext,
) -> sw.comms_5gnr.SyncParams:
    """return the SSS `sw.comms_5gnr.SyncParams` built from `spec` and `radio`.

    Raises:
        ValueError: if `radio.ssb_case` selects no candidate SSBs at
            `spec.subcarrier_spacing`, if `radio.ssb_frequency_offset` is not a
            multiple of the reciprocal of `capture.duration`, if
            `sw.fourier.resample_edges` rejects the resampling of `capture` to
            `spec.sample_rate`, or if `sw.comms_5gnr.sync_frame_count` rejects the
            resampled sample count
    """
    try:
        sw.comms_5gnr.index_pss_symbols(
            spec.subcarrier_spacing,
            spec.shared_spectrum,
            radio.ssb_case,
            radio.center_frequency,
        )
    except ValueError as ex:
        raise ValueError(
            f'ssb_case {radio.ssb_case!r} selects no candidate SSBs at '
            f'subcarrier_spacing {spec.subcarrier_spacing}: {ex} '
            f'(shared_spectrum: {spec.shared_spectrum})'
        ) from ex

    params = sync_params(spec, 'sss', radio)

    size_in = shared.capture_sample_count(capture)
    frequency_step = capture.sample_rate / size_in
    if not sw.isroundmod(radio.ssb_frequency_offset, frequency_step):
        raise ValueError(
            'ssb_frequency_offset must be a counting-number multiple of '
            'sample_rate/duration, the frequency step of the resampler '
            f'(ssb_frequency_offset: {radio.ssb_frequency_offset}, '
            f'sample_rate: {capture.sample_rate}, duration: {capture.duration}, '
            f'frequency step: {frequency_step})'
        )

    size_out = round(size_in * spec.sample_rate / capture.sample_rate)
    shift = round(size_in * radio.ssb_frequency_offset / capture.sample_rate)
    try:
        sw.fourier.resample_edges(size_in, size_out, shift)
    except ValueError as ex:
        raise ValueError(
            f'the capture cannot be resampled to the synchronization block: {ex} '
            f'(duration: {capture.duration}, capture sample_rate: '
            f'{capture.sample_rate}, sample_rate: {spec.sample_rate}, '
            f'ssb_frequency_offset: {radio.ssb_frequency_offset}, '
            f'capture samples: {size_in}, block samples: {size_out})'
        ) from ex

    try:
        sw.comms_5gnr.sync_frame_count(size_out, params)
    except ValueError as ex:
        raise ValueError(
            f'duration must hold whole 10 ms frames for the correlator: {ex} '
            f'(duration: {capture.duration}, sample_rate: {spec.sample_rate}, '
            f'subcarrier_spacing: {spec.subcarrier_spacing}, '
            f'ssb_case: {radio.ssb_case!r}, '
            f'max_lag_symbols: {spec.max_lag_symbols})'
        ) from ex

    return params


ssb_iq_cache = register.KwArgCache([CAPTURE_DIM, 'spec', 'kind', 'radio'])


@ssb_iq_cache.apply
def get_5g_ssb_spans(
    iq: Array,
    capture: specs.Capture,
    spec: _Cellular5GNRSSBCorrelator,
    kind: Literal['pss', 'sss'],
    radio: specs.CellularContext,
) -> Array:
    """return the baseband span of each synchronization block of `iq`.

    A span is the first samples of a synchronization block, in the band centered at
    `radio.ssb_frequency_offset` (in Hz from the capture center), shifted to 0 Hz and
    resampled from `capture.sample_rate` to `spec.sample_rate`.

    Inside a `cache_context`, `ssb_iq_cache` returns the stored array to a call with
    the same `iq` object, `capture`, `spec`, `kind`, and `radio`.

    Args:
        iq: shape (port, sample), at `capture.sample_rate`
        kind: the sync signal, ``'pss'`` or ``'sss'``, which sets the span
        radio: the context that sets the center of the SSB band and the candidate
            SSBs

    Returns:
        shape (port, synchronization block, sample) at `spec.sample_rate`, in the
        array namespace of `iq`
    """

    return sw.comms_5gnr.get_5g_ssb_spans(
        iq,
        params=sync_params(spec, kind, radio),
        fs_in=capture.sample_rate,
        frequency_offset=radio.ssb_frequency_offset,
        delay=spec.delay,
    )


def cellular_stft_window_fractions(
    cyclic_prefix: Literal['normal', 'extended'],
) -> tuple[Fraction, Fraction]:
    """return the (fractional_overlap, window_fill) that hop one STFT window per symbol.

    The fractions hold only at a frequency resolution of half the subcarrier spacing,
    where one FFT window spans 2 subcarrier periods and a slot spans 15 subcarrier
    periods (3GPP TS 38.211 §5.3.1).

    Args:
        cyclic_prefix: ``'normal'`` selects the 14-symbol slot and ``'extended'`` the
            12-symbol slot

    Returns:
        2 fractions in (0, 1) that sum to 1: `fractional_overlap`, and `window_fill`
        as the mean share of one window occupied by one OFDM symbol with the cyclic
        prefix of that symbol
    """
    if cyclic_prefix == 'normal':
        return (
            specs.cellular.SYMBOL_FRACTIONAL_OVERLAP,
            specs.cellular.SYMBOL_WINDOW_FILL,
        )
    else:
        return Fraction(3, 8), Fraction(5, 8)


# %% cellular_5g_pss_correlation and cellular_5g_pss_sync
_pss_correlator_cache = register.KwArgCache([CAPTURE_DIM, 'spec', 'radio'])


@_pss_correlator_cache.apply
def correlate_5g_pss(
    iq: Array,
    capture: specs.Capture,
    spec: specs.Cellular5GNRPSSCorrelator,
    radio: specs.CellularContext,
) -> Array:
    xp = sw.array_namespace(iq)

    spans = get_5g_ssb_spans(iq, capture=capture, spec=spec, kind='pss', radio=radio)

    params = sync_params(spec, 'pss', radio)
    pss_seq = sw.comms_5gnr.pss_5g_nr(spec.sample_rate, spec.subcarrier_spacing, xp=xp)

    return sw.comms_5gnr.correlate_sync_spans(spans, pss_seq, params=params)


_pss_sync_cache = register.KwArgCache([CAPTURE_DIM, 'spec', 'radio'])


@_pss_sync_cache.apply
def choose_pss_sync_offsets(
    iq: Array,
    capture: specs.Capture,
    *,
    spec: specs.Cellular5GNPSSSync,
    radio: specs.CellularContext,
) -> Array:
    # R.shape -> (..., port index, cell Nid2, SSB index, symbol start index, IQ sample index)

    corr_spec = specs.Cellular5GNRPSSCorrelator.from_spec(spec).validate()

    r = correlate_5g_pss(iq, capture=capture, spec=corr_spec, radio=radio)
    params = sync_params(spec, 'pss', radio)
    return sw.comms_5gnr.choose_ssb_offset(
        r,
        params,
        max_beams=spec.max_beams,
        per_port=spec.per_port,
        window_fill=spec.window_fill,
    )


@register.hint_keywords(specs.Cellular5GNPSSSync)
@register.signal_trigger(specs.Cellular5GNPSSSync, lag_coord_func=cellular_ssb_lag)
@register.measurement(
    specs.Cellular5GNPSSSync,
    coord_factories=[],
    dtype='float32',
    caches=(_pss_correlator_cache, ssb_iq_cache, _pss_sync_cache),
    standard_name='PSS synchronization delay',
    long_name='Cellular 5G PSS synchronization',
    units='s',
    validate=validated_5g_ssb_sync_params,
    radio_context=specs.CellularContext,
    hooks=_SSB_SYNC_HOOKS,
)
def cellular_5g_pss_sync(
    x: Array, capture: specs.Capture, radio: specs.CellularContext, **kwargs: Any
) -> Measurement:
    """return the start-of-waveform delay (in s) detected from the PSS correlation.

    The input is the IQ before the `analysis_bandwidth` filter and before trigger
    alignment. The value is the lag of the `cellular_5g_pss_correlation` peak plus
    `delay`, rounded to a sample at `sample_rate`. One value is shared across the
    ports when `per_port` is False. A source with ``signal_trigger`` set to this
    measurement aligns the capture by the output.

    Output:
        - Array dtype: {dtype}
        - Dimensions: {dims}
        - Attributes: {attrs}

    Args:
    {args}
    """

    spec = specs.Cellular5GNPSSSync.from_dict(kwargs).validate()
    offs = choose_pss_sync_offsets(x, capture=capture, spec=spec, radio=radio)
    delay = round(spec.delay * spec.sample_rate) / spec.sample_rate
    return delay + offs / spec.sample_rate


@register.hint_keywords(specs.Cellular5GNRPSSCorrelator)
@register.measurement(
    specs.Cellular5GNRPSSCorrelator,
    coord_factories=_SSB_CORRELATION_COORDS,
    dtype='complex64',
    caches=(_pss_correlator_cache, ssb_iq_cache),
    standard_name='PSS cross-covariance',
    long_name='Cellular 5G PSS correlation',
    validate=validated_5g_ssb_sync_params,
    radio_context=specs.CellularContext,
    hooks=_SSB_SYNC_HOOKS,
)
def cellular_5g_pss_correlation(
    x: Array, capture: specs.Capture, radio: specs.CellularContext, **kwargs: Any
) -> Measurement:
    """correlate the IQ at each port against the 5G NR primary synchronization signal.

    The input is the IQ before the `analysis_bandwidth` filter and before trigger
    alignment. The band at `radio.ssb_frequency_offset` is shifted to baseband and
    resampled to `sample_rate`. The resampled band is cross-correlated with the PSS
    template for each cell sector ID (3GPP TS 38.211 §7.4.2.2). Each PSS template
    has unit energy over the 127 PSS subcarriers.

    Output:
        - Array dtype: {dtype}
        - Dimensions: {dims}
        - Coordinates: {coords}
        - Attributes: {attrs}
          * `units`: power units based on acquisition (√mW when calibrated)
          * `noise_bandwidth`: `subcarrier_spacing` (in Hz)

    References:
        3GPP TS 38.211, "NR; Physical channels and modulation," Table 7.4.3.1-1
        and §7.4.2.2. https://www.3gpp.org/DynaReport/38211.htm

        3GPP TS 38.213, "NR; Physical layer procedures for control," §4.1.
        https://www.3gpp.org/DynaReport/38213.htm

    Args:
    {args}
    """

    spec = specs.Cellular5GNRPSSCorrelator.from_dict(kwargs).validate()

    R = correlate_5g_pss(x, capture=capture, spec=spec, radio=radio)

    if spec.max_block_count is not None:
        R = sw.arrays.axis_slice(R, 0, spec.max_block_count, axis=-3)

    metadata = shared.bandwidth_attrs(spec.subcarrier_spacing, sw.units.AMPLITUDE)

    return R, metadata


# %% cellular_5g_sss_correlation and cellular_5g_sss_sync
_sss_correlator_cache = register.KwArgCache([CAPTURE_DIM, 'spec', 'radio'])


@_sss_correlator_cache.apply
def correlate_5g_sss(
    iq: Array,
    capture: specs.Capture,
    spec: specs.Cellular5GNRSSSCorrelator,
    radio: specs.CellularContext,
) -> Array:
    xp = sw.array_namespace(iq)

    spans = get_5g_ssb_spans(iq, capture=capture, spec=spec, kind='sss', radio=radio)

    params = sync_params(spec, 'sss', radio)
    sss_seq = sw.comms_5gnr.sss_5g_nr(spec.sample_rate, spec.subcarrier_spacing, xp=xp)

    return sw.comms_5gnr.correlate_sync_spans(spans, sss_seq, params=params)


_sss_sync_cache = register.KwArgCache([CAPTURE_DIM, 'spec', 'radio'])


@_sss_sync_cache.apply
def choose_sss_sync_offsets(
    iq: Array,
    capture: specs.Capture,
    *,
    spec: specs.Cellular5GNSSSSync,
    radio: specs.CellularContext,
) -> Array:
    # R.shape -> (..., port index, cell Nid2, SSB index, symbol start index, IQ sample index)

    corr_spec = specs.Cellular5GNRSSSCorrelator.from_spec(spec).validate()

    r = correlate_5g_sss(iq, capture=capture, spec=corr_spec, radio=radio)
    params = sync_params(spec, 'sss', radio)
    return sw.comms_5gnr.choose_ssb_offset(
        r,
        params,
        max_beams=spec.max_beams,
        per_port=spec.per_port,
        window_fill=spec.window_fill,
    )


@register.hint_keywords(specs.Cellular5GNSSSSync)
@register.signal_trigger(specs.Cellular5GNSSSSync, lag_coord_func=cellular_ssb_lag)
@register.measurement(
    specs.Cellular5GNSSSSync,
    coord_factories=[],
    dtype='float32',
    caches=(_sss_correlator_cache, ssb_iq_cache, _sss_sync_cache),
    standard_name='SSS synchronization delay',
    long_name='Cellular 5G SSS synchronization',
    units='s',
    validate=validated_5g_ssb_sync_params,
    radio_context=specs.CellularContext,
    hooks=_SSB_SYNC_HOOKS,
)
def cellular_5g_sss_sync(
    x: Array, capture: specs.Capture, radio: specs.CellularContext, **kwargs: Any
) -> Measurement:
    """return the start-of-waveform delay (in s) detected from the SSS correlation.

    The input is the IQ before the `analysis_bandwidth` filter and before trigger
    alignment. The value is the lag of the `cellular_5g_sss_correlation` peak plus
    `delay`, rounded to a sample at `sample_rate`. One value is shared across the
    ports when `per_port` is False. A source with ``signal_trigger`` set to this
    measurement aligns the capture by the output.

    Output:
        - Array dtype: {dtype}
        - Dimensions: {dims}
        - Attributes: {attrs}

    Args:
    {args}
    """

    spec = specs.Cellular5GNSSSSync.from_dict(kwargs).validate()
    offs = choose_sss_sync_offsets(x, capture=capture, spec=spec, radio=radio)
    delay = round(spec.delay * spec.sample_rate) / spec.sample_rate
    return delay + offs / spec.sample_rate


@register.hint_keywords(specs.Cellular5GNRSSSCorrelator)
@register.measurement(
    specs.Cellular5GNRSSSCorrelator,
    coord_factories=_SSB_CORRELATION_COORDS,
    dtype='complex64',
    caches=(_sss_correlator_cache, ssb_iq_cache),
    standard_name='SSS cross-covariance',
    long_name='Cellular 5G SSS correlation',
    validate=validated_5g_ssb_sync_params,
    radio_context=specs.CellularContext,
    hooks=_SSB_SYNC_HOOKS,
)
def cellular_5g_sss_correlation(
    x: Array, capture: specs.Capture, radio: specs.CellularContext, **kwargs: Any
) -> Measurement:
    """correlate the IQ at each port against the 5G NR secondary synchronization signal.

    The input is the IQ before the `analysis_bandwidth` filter and before trigger
    alignment. The band at `radio.ssb_frequency_offset` is shifted to baseband and
    resampled to `sample_rate`. The resampled band is cross-correlated with each SSS
    template (3GPP TS 38.211 §7.4.2.3). Each SSS template has unit energy over the
    127 SSS subcarriers.

    Output:
        - Array dtype: {dtype}
        - Dimensions: {dims}
        - Coordinates: {coords}
        - Attributes: {attrs}
          * `units`: power units based on acquisition (√mW when calibrated)
          * `noise_bandwidth`: `subcarrier_spacing` (in Hz)

    References:
        3GPP TS 38.211, "NR; Physical channels and modulation," Table 7.4.3.1-1
        and §7.4.2.3. https://www.3gpp.org/DynaReport/38211.htm

        3GPP TS 38.213, "NR; Physical layer procedures for control," §4.1.
        https://www.3gpp.org/DynaReport/38213.htm

    Args:
    {args}
    """

    spec = specs.Cellular5GNRSSSCorrelator.from_dict(kwargs).validate()

    R = correlate_5g_sss(x, capture=capture, spec=spec, radio=radio)

    if spec.max_block_count is not None:
        R = sw.arrays.axis_slice(R, 0, spec.max_block_count, axis=-3)

    metadata = shared.bandwidth_attrs(spec.subcarrier_spacing, sw.units.AMPLITUDE)

    return R, metadata


# %% cellular_5g_ssb_spectrogram
@register.coordinates(dtype='uint16', standard_name='Symbols elapsed')
@specs.helpers.lru_cache_on_converted(specs.Capture)
def cellular_ssb_symbol_index(
    capture: specs.Capture, spec: specs.Cellular5GNRSSBSpectrogram
):
    """index of each OFDM symbol in the first 2 ms of the burst set, at
    `subcarrier_spacing`"""
    symbol_count = round(28 * spec.subcarrier_spacing / 15e3)
    return np.arange(symbol_count, dtype='uint16')


@register.coordinates(
    dtype='float64',
    standard_name='SSB baseband frequency',
    units='Hz',
    radio_context=specs.CellularContext,
)
@specs.helpers.lru_cache_on_converted(specs.Capture)
def cellular_ssb_baseband_frequency(
    capture: specs.Capture,
    spec: specs.Cellular5GNRSSBSpectrogram,
    radio: specs.CellularContext,
) -> np.ndarray:
    """baseband frequency of each subcarrier relative to `ssb_frequency_offset`, in
    steps of `subcarrier_spacing` across the `sample_rate` band"""
    nfft = round(2 * capture.sample_rate / spec.subcarrier_spacing)
    bb_freqs = sw.fftfreq(nfft, capture.sample_rate)
    bb_freqs = sw.binned_mean(bb_freqs, count=2, axis=0, fft=True)
    bb_freqs = sw.fourier.truncate_freqs(
        bb_freqs,
        nfft // 2,
        capture.sample_rate,
        spec.sample_rate,
        offset=radio.ssb_frequency_offset,
        axis=0,
    )

    return bb_freqs - radio.ssb_frequency_offset


@register.coordinates(dtype='uint16', standard_name='Capture SSB index')
@specs.helpers.lru_cache_on_converted(specs.Capture)
def cellular_ssb_index(
    capture: specs.Capture, spec: specs.Cellular5GNRSSBSpectrogram
) -> np.ndarray:
    """index of each burst set in the capture, one per `discovery_periodicity`, up
    to `max_block_count` burst sets"""
    count = ssb_block_count(capture.duration, spec)
    return np.arange(count, dtype='uint16')


_SSB_SPECTROGRAM_COORDS = [
    cellular_ssb_index,
    cellular_ssb_symbol_index,
    cellular_ssb_baseband_frequency,
]


@util.lru_cache()
def _ssb_spectrogram_spec(spec: specs.Cellular5GNRSSBSpectrogram) -> specs.Spectrogram:
    """return the STFT spec with one bin per half-subcarrier and one hop per symbol"""
    fractional_overlap, window_fill = cellular_stft_window_fractions('normal')

    return specs.Spectrogram(
        frequency_resolution=spec.subcarrier_spacing / 2,
        fractional_overlap=fractional_overlap,
        window_fill=window_fill,
        window=spec.window,
        lo_bandstop=spec.lo_bandstop,
        integration_bandwidth=spec.subcarrier_spacing,
        trim_stopband=False,
    )


def validated_ssb_spectrogram_sizing(
    capture: specs.Capture,
    spec: specs.Cellular5GNRSSBSpectrogram,
    radio: specs.CellularContext,
) -> spectrum.SpectrogramSizing:
    """return the STFT sizing of the SSB spectrogram computed from `capture`.

    Raises:
        ValueError: if the STFT does not fit the capture (as
            `spectrum.validated_spectrogram_sizing`), if
            `radio.ssb_frequency_offset` is not a multiple of `subcarrier_spacing`,
            if the `sample_rate` band about `radio.ssb_frequency_offset` lies
            outside the capture bandwidth, if `discovery_periodicity` is shorter
            than the burst set, or if the capture ends neither on a discovery period
            nor after a complete burst set
    """
    sizing = spectrum.validated_spectrogram_sizing(capture, _ssb_spectrogram_spec(spec))

    # the frequency axis is binned to one bin per subcarrier before the band is cut
    shared.check_frequency_band(
        'sample_rate',
        round(capture.sample_rate / spec.subcarrier_spacing),
        capture.sample_rate,
        spec.sample_rate,
        offset=radio.ssb_frequency_offset,
        offset_field='ssb_frequency_offset',
    )

    symbol_count = _burst_symbol_count(spec)
    discovery_symbols = _discovery_symbol_count(spec)
    if discovery_symbols < symbol_count:
        raise ValueError(
            f'discovery_periodicity must span the burst set of {symbol_count} symbols '
            f'(discovery_periodicity: {spec.discovery_periodicity}, '
            f'subcarrier_spacing: {spec.subcarrier_spacing})'
        )
    window_count = spectrum.spectrogram_window_count(capture, sizing)
    full_periods, trailing = divmod(window_count, discovery_symbols)
    kept = full_periods * symbol_count + min(trailing, symbol_count)
    if kept == 0 or kept % symbol_count != 0:
        raise ValueError(
            'duration must end on a whole discovery_periodicity or after a complete '
            f'burst set of {symbol_count} symbols '
            f'(duration: {capture.duration}, '
            f'discovery_periodicity: {spec.discovery_periodicity}, '
            f'subcarrier_spacing: {spec.subcarrier_spacing}, '
            f'symbols in capture: {window_count}, '
            f'symbols per discovery period: {discovery_symbols}, '
            f'burst symbols kept: {kept})'
        )

    return sizing


def _ssb_burst_spans(
    capture: specs.Capture,
    spec: specs.Cellular5GNRSSBSpectrogram,
    radio: specs.CellularContext,
) -> tuple[int, int, int]:
    """return ``(block_count, block_size, span_size)`` of the burst-set spans in samples.

    `block_count` is the number of burst sets in the capture, `block_size` the
    samples of one `discovery_periodicity`, and `span_size` the samples that the STFT
    of one burst set reads: the hops of its symbols and the last window.
    """
    sizing = validated_ssb_spectrogram_sizing(capture, spec, radio)
    symbol_count = _burst_symbol_count(spec)
    discovery_symbols = _discovery_symbol_count(spec)
    window_count = spectrum.spectrogram_window_count(capture, sizing)
    full_periods, trailing = divmod(window_count, discovery_symbols)
    block_count = full_periods + (1 if trailing >= symbol_count else 0)
    span_size = (symbol_count - 1) * sizing.hop_size + sizing.nfft
    return block_count, discovery_symbols * sizing.hop_size, span_size


def _burst_symbol_count(spec: specs.Cellular5GNRSSBSpectrogram) -> int:
    """return the OFDM symbol count of the SSB burst set in the first 2 ms of a frame"""
    return round(28 * spec.subcarrier_spacing / 15e3)


def _discovery_symbol_count(spec: specs.Cellular5GNRSSBSpectrogram) -> int:
    # normal cyclic prefix only (14 symbols per slot)
    symbol_period = sw.comms_5gnr.slot_period(spec.subcarrier_spacing) / 14
    discovery_symbols = round(spec.discovery_periodicity / symbol_period)
    if discovery_symbols < 1:
        raise ValueError(
            'discovery_periodicity must span at least one OFDM symbol '
            f'(discovery_periodicity: {spec.discovery_periodicity}, '
            f'symbol_period: {symbol_period})'
        )
    return discovery_symbols


def ssb_spectrogram_tolerance(
    capture: specs.Capture,
    spec: specs.Cellular5GNRSSBSpectrogram,
    **kwargs: Unpack[ToleranceKws],
) -> specs.Tolerance:
    return spectrum.spectrogram_level_tolerance(
        capture, _ssb_spectrogram_spec(spec), dtype='float16', limit_digits=3, **kwargs
    )


@register.hint_keywords(specs.Cellular5GNRSSBSpectrogram)
@register.measurement(
    specs.Cellular5GNRSSBSpectrogram,
    coord_factories=_SSB_SPECTROGRAM_COORDS,
    dtype='float16',
    caches=(spectrum.spectrogram_cache,),
    standard_name='SSB spectrogram',
    long_name='Cellular 5G SSB spectrogram',
    validate=validated_ssb_spectrogram_sizing,
    tolerance=ssb_spectrogram_tolerance,
    radio_context=specs.CellularContext,
    hooks=register.UNFILTERED_HOOKS,
)
def cellular_5g_ssb_spectrogram(
    x: Array, capture: specs.Capture, radio: specs.CellularContext, **kwargs: Any
) -> Measurement:
    """evaluate a spectrogram of each 5G NR SSB burst set by OFDM symbol and subcarrier.

    The input is the IQ before the `analysis_bandwidth` filter and after trigger
    alignment. The STFT hops once per OFDM symbol. Half-subcarrier bins are summed
    pairwise to one bin per subcarrier of `subcarrier_spacing`. Only the symbols of
    the burst set in the first 2 ms of each `discovery_periodicity` are kept (3GPP
    TS 38.213 §4.1). The band of width `sample_rate` is centered at
    `radio.ssb_frequency_offset` (in Hz from the capture center).

    Output:
        - Array dtype: {dtype}
        - Dimensions: {dims}
        - Coordinates: {coords}
        - Attributes: {attrs}
          * `units`: power units based on acquisition (dBm when calibrated)
          * `noise_bandwidth`: `subcarrier_spacing` (in Hz)
          * `resolution_bandwidth`: equivalent noise bandwidth (in Hz) of the nonzero
            samples of `window`
          * `limit_digits`: 3, the decimal places of the rounding

    References:
        3GPP TS 38.213, "NR; Physical layer procedures for control," §4.1.
        https://www.3gpp.org/DynaReport/38213.htm

    Args:
    {args}
    """

    spec = specs.Cellular5GNRSSBSpectrogram.from_dict(kwargs).validate()
    xp = sw.array_namespace(x)

    symbol_count = _burst_symbol_count(spec)
    block_count, block_size, span_size = _ssb_burst_spans(capture, spec, radio)

    # the STFT of one burst set reads the span at the start of each discovery
    # period, so the spans are stacked as rows before the transform
    spans = xp.empty((x.shape[0], block_count, span_size), dtype=x.dtype)
    for block in range(block_count):
        start = block * block_size
        spans[:, block] = x[:, start : start + span_size]
    span_capture = specs.Capture(
        duration=span_size / capture.sample_rate,
        sample_rate=capture.sample_rate,
        analysis_bandwidth=capture.analysis_bandwidth,
    )

    spg, attrs = spectrum.evaluate_spectrogram(
        spans.reshape(-1, span_size),
        capture=span_capture,
        spec=_ssb_spectrogram_spec(spec),
        limit_digits=3,
        dtype='float16',
    )
    assert spg.shape[1] == symbol_count

    nfft = round(capture.sample_rate / spec.subcarrier_spacing)
    spg = sw.fourier.truncate_freqs(
        spg,
        nfft,
        capture.sample_rate,
        spec.sample_rate,
        offset=radio.ssb_frequency_offset,
        axis=2,
    )

    spg = spg.reshape((x.shape[0], block_count, symbol_count, spg.shape[2]))

    return spg, attrs


# %% cellular_cyclic_autocorrelation
class SlotBySymbol(typing.TypedDict):
    d: str
    u: str
    s: str | None


@dataclasses.dataclass(frozen=True, eq=False)
class NormalizedTDDSlotConfig:
    """the TDD slot layout of one 10 ms frame, in lowercase slot and symbol codes."""

    frame_slots: str
    """one of ``'d'``, ``'u'``, or ``'s'`` per slot of the frame"""
    special_symbols: str | None
    """one of ``'d'``, ``'u'``, or ``'f'`` per symbol of an ``'s'`` slot"""
    code_maps: dict[str, dict[str, float]]
    """the weight of each symbol code, keyed by ``'downlink'`` or ``'uplink'`` and
    then by code: 1 for a symbol of that link direction, `nan` otherwise"""
    slot_by_symbol: SlotBySymbol
    """the symbol codes of one slot, keyed by slot type"""
    downlink_slot_indexes: tuple[int, ...]
    uplink_slot_indexes: tuple[int, ...]
    frame_by_symbol: str
    """one symbol code per symbol of the frame; one ``'d'`` per slot when the
    frame has an ``'s'`` slot and `special_symbols` is None"""


@util.lru_cache()
def tdd_config_from_str(
    subcarrier_spacing: float,
    frame_slots: str | None,
    special_symbols: str | None = None,
    *,
    normal_cp=True,
    flex_as=None,
) -> NormalizedTDDSlotConfig:
    """return the normalized TDD slot layout of one 10 ms frame.

    Args:
        subcarrier_spacing: the subcarrier spacing (in Hz) that sets the slot count of
            the frame, 10 slots at 15 kHz
        frame_slots: one ``'d'``, ``'u'``, or ``'s'`` character per slot of the frame,
            in either case, or 1 lowercase character that sets every slot; None
            selects all downlink slots
        special_symbols: one ``'d'``, ``'u'``, or ``'f'`` character per symbol of an
            ``'s'`` slot, in either case; None selects a `frame_by_symbol` of one
            ``'d'`` per slot when `frame_slots` has an ``'s'`` slot
        normal_cp: True selects 14 symbols per ``'d'`` or ``'u'`` slot, False 12
        flex_as: the link direction, ``'d'`` or ``'u'``, with weight 1 at ``'f'``
            symbols; None selects a `nan` weight at ``'f'`` symbols in both directions

    Raises:
        ValueError: if `frame_slots` has a length other than 1 or the slot count of
            the frame, if a 1-character `frame_slots` is not a lowercase ``'d'``,
            ``'u'``, or ``'s'``, if a longer `frame_slots` has a character other than
            those 3 letters in either case, or if `special_symbols` has a character
            other than ``'d'``, ``'u'``, or ``'f'`` in either case
    """

    expect_slot_count = round(10 * subcarrier_spacing / 15e3)

    if flex_as is not None:
        flex_as = flex_as.lower()

    if frame_slots is None:
        frame_slots = expect_slot_count * 'd'
    elif len(frame_slots) == 1:
        frame_slots = expect_slot_count * frame_slots
    elif len(frame_slots) != expect_slot_count:
        raise ValueError(
            f'frame_slots must have length {expect_slot_count} to match the slot count at {round(subcarrier_spacing / 1e3)} kHz '
            f'(frame_slots: {frame_slots}, '
            f'subcarrier_spacing: {subcarrier_spacing})'
        )
    else:
        frame_slots = frame_slots.lower()

    if special_symbols is not None:
        special_symbols = special_symbols.lower()

    if len(frame_slots.strip('dus')) > 0:
        allowed = set('dus')
        raise ValueError(
            f'frame_slots string may only contain {allowed} '
            f'(frame_slots: {frame_slots})'
        )

    if special_symbols is None:
        pass
    elif len(special_symbols.strip('duf')) > 0:
        allowed = set('duf')
        raise ValueError(
            f'special_symbols string may only contain {allowed} '
            f'(special_symbols: {special_symbols})'
        )

    if normal_cp:
        symbols_per_slot = 14
    else:
        symbols_per_slot = 12

    downlink_code_to_value = {
        'd': 1.0,
        'u': float('nan'),
        'f': 1.0 if flex_as == 'd' else float('nan'),
    }
    uplink_code_to_value = {
        'd': float('nan'),
        'u': 1.0,
        'f': 1.0 if flex_as == 'u' else float('nan'),
    }

    code_mapping = {'downlink': downlink_code_to_value, 'uplink': uplink_code_to_value}

    slot_by_symbol = SlotBySymbol(
        d=symbols_per_slot * 'd',
        u=symbols_per_slot * 'u',
        s=special_symbols,
    )

    downlink_slots = [i for i, s in enumerate(frame_slots) if s == 'd']
    uplink_slots = [i for i, s in enumerate(frame_slots) if s == 'u']

    if 's' not in frame_slots or special_symbols is not None:
        frame_by_symbol = ''.join([slot_by_symbol[k] for k in frame_slots])  # ty: ignore[non-literal-typed-dict-key]
    else:
        frame_by_symbol = 'd' * len(frame_slots)

    return NormalizedTDDSlotConfig(
        frame_slots=frame_slots,
        special_symbols=special_symbols,
        code_maps=code_mapping,
        slot_by_symbol=slot_by_symbol,
        uplink_slot_indexes=tuple(uplink_slots),
        downlink_slot_indexes=tuple(downlink_slots),
        frame_by_symbol=frame_by_symbol,
    )


@register.coordinates(dtype='float32', standard_name='Cyclic sample lag', units='s')
@specs.helpers.lru_cache_on_converted(specs.Capture)
def cyclic_sample_lag(
    capture: specs.Capture, spec: specs.CellularCyclicAutocorrelator
) -> pd.Index:
    """lag of each autocorrelation sample, in steps of one sample at the capture
    `sample_rate`, spanning one OFDM symbol with cyclic prefix at the smallest of
    `subcarrier_spacings`"""
    max_len = _get_max_corr_size(capture, subcarrier_spacings=spec.subcarrier_spacings)
    name = cyclic_sample_lag.__name__
    return pd.RangeIndex(0, max_len, name=name) / capture.sample_rate


@register.coordinates(dtype='float32', standard_name='Subcarrier spacing', units='Hz')
@specs.helpers.lru_cache_on_converted(specs.Capture)
def subcarrier_spacing(
    capture: specs.Capture, spec: specs.CellularCyclicAutocorrelator
):
    """subcarrier spacing of each numerology, in the order of `subcarrier_spacings`"""
    if isinstance(spec.subcarrier_spacings, tuple):
        return list(spec.subcarrier_spacings)
    else:
        return [spec.subcarrier_spacings]


@register.coordinates(dtype='str', standard_name='Link direction')
@specs.helpers.lru_cache_on_converted(specs.Capture)
def link_direction(capture: specs.Capture, spec: specs.CellularCyclicAutocorrelator):
    """TDD link direction of the summed slots, ``'downlink'`` then ``'uplink'``"""
    values = np.array(['downlink', 'uplink'], dtype='U8')
    return values, {}


@util.lru_cache()
def _get_phy_mapping(
    channel_bandwidth: float,
    sample_rate: float,
    subcarrier_spacings: float | tuple[float, ...],
    generation: typing.Literal['4G', '5G'] = '4G',
    xp=np,
) -> dict[float, sw.comms_5gnr.Phy3GPP]:
    seq = (
        subcarrier_spacings
        if isinstance(subcarrier_spacings, tuple)
        else [subcarrier_spacings]
    )

    phy = {}

    for scs in seq:
        phy[scs] = sw.comms_5gnr.get_3gpp_phy(
            subcarrier_spacing=scs,
            channel_bandwidth=channel_bandwidth,
            generation=generation,
            sample_rate=sample_rate,
            xp=xp,
        )

    return phy


@specs.helpers.lru_cache_on_converted(specs.Capture)
def _get_max_corr_size(
    capture: specs.Capture,
    *,
    subcarrier_spacings: float | tuple[float, ...],
    generation: typing.Literal['4G', '5G'] = '4G',
):
    phy_scs = _get_phy_mapping(
        capture.analysis_bandwidth,
        capture.sample_rate,
        subcarrier_spacings,
        generation=generation,
    )
    sizes = [np.diff(phy.cp_start_idx).min() for phy in phy_scs.values()]
    return max(sizes)


@typing.overload
def _get_spec_range(field_range: tuple[int, None], name) -> typing.Literal['all']:
    pass


@typing.overload
def _get_spec_range(
    field_range: typing.Union[int, tuple[int, int]], name
) -> tuple[int, ...]:
    pass


@typing.overload
def _get_spec_range(
    field_range: int | tuple[int, int | None], name
) -> tuple[int, ...] | typing.Literal['all']:
    pass


def _get_spec_range(
    field_range: int | tuple[int, int | None], name
) -> tuple[int, ...] | typing.Literal['all']:
    if field_range in ((0,), (None, None), (0, None)):
        return 'all'

    elif not isinstance(field_range, tuple):
        return (field_range,)

    start, stop = field_range

    if stop is None:
        raise TypeError(
            f'{name!r} field [start, stop] indices must have two integers unless start is 0'
        )

    return tuple(range(start, stop))


def _subcarrier_spacing_tuple(
    spec: specs.CellularCyclicAutocorrelator,
) -> tuple[float, ...]:
    if isinstance(spec.subcarrier_spacings, tuple):
        return spec.subcarrier_spacings
    return (spec.subcarrier_spacings,)


def validated_autocorrelation_lag_count(
    capture: specs.Capture,
    spec: specs.CellularCyclicAutocorrelator,
    radio: specs.CellularContext,
) -> int:
    """return the length of the `cyclic_sample_lag` axis.

    The length is the largest, over `subcarrier_spacings`, of the shortest OFDM
    symbol (in samples) at each spacing.

    Raises:
        ValueError: if `radio.frame_slots` has no downlink slot at a spacing in
            `subcarrier_spacings`, if `frame_range` selects every frame, is empty,
            or indexes a 10 ms radio frame outside the capture, or if `symbol_range`
            is empty or indexes outside the ``[-14, 13]`` OFDM symbols of a slot
        TypeError: if `frame_range` or `symbol_range` has a stop of None with a
            start other than 0
    """
    scs = _subcarrier_spacing_tuple(spec)

    for one_scs in scs:
        tdd_config = tdd_config_from_str(
            subcarrier_spacing=one_scs, frame_slots=radio.frame_slots
        )
        if len(tdd_config.downlink_slot_indexes) == 0:
            raise ValueError(
                "frame_slots must include at least one downlink slot 'd' "
                f'(frame_slots: {radio.frame_slots!r}, subcarrier_spacing: {one_scs})'
            )

    frame_range = _get_spec_range(spec.frame_range, 'frame_range')
    if frame_range == 'all' or len(frame_range) == 0:
        raise ValueError(
            'frame_range must select at least one frame '
            f'(frame_range: {spec.frame_range!r})'
        )
    frame_size = round(capture.sample_rate * 10e-3)
    samples = shared.capture_sample_count(capture)
    if min(frame_range) < 0 or (max(frame_range) + 1) * frame_size > samples:
        raise ValueError(
            'frame_range must index whole 10 ms frames inside the capture '
            f'(frame_range: {spec.frame_range!r}, duration: {capture.duration}, '
            f'frames in capture: {samples / frame_size})'
        )

    symbol_range = _get_spec_range(spec.symbol_range, 'symbol_range')
    if symbol_range != 'all':
        symbols_per_slot = sw.comms_5gnr.Phy3GPP.FFT_PER_SLOT
        if len(symbol_range) == 0:
            raise ValueError(
                'symbol_range must select at least one symbol '
                f'(symbol_range: {spec.symbol_range!r})'
            )
        if (
            min(symbol_range) < -symbols_per_slot
            or max(symbol_range) >= symbols_per_slot
        ):
            raise ValueError(
                f'symbol_range must index the {symbols_per_slot} symbols of a slot, '
                f'within [{-symbols_per_slot}, {symbols_per_slot - 1}] '
                f'(symbol_range: {spec.symbol_range!r})'
            )

    return int(
        _get_max_corr_size(capture, subcarrier_spacings=scs, generation=spec.generation)
    )


@util.lru_cache()
def _max_cp_index(
    phy: sw.comms_5gnr.Phy3GPP,
    frames: tuple[int, ...],
    symbols: tuple[int, ...] | Literal['all'],
    slots: tuple[int, ...] | Literal['all'],
) -> int:
    """return the largest sample index of the selected cyclic prefixes of `phy`."""
    cp_inds = phy.index_cyclic_prefix(frames=frames, symbols=symbols, slots=slots)
    return int(cp_inds.max())


@register.hint_keywords(specs.CellularCyclicAutocorrelator)
@register.measurement(
    coord_factories=[link_direction, subcarrier_spacing, cyclic_sample_lag],
    dtype='float32',
    spec_type=specs.CellularCyclicAutocorrelator,
    standard_name='Cyclic autocovariance',
    long_name='Cellular cyclic autocorrelation',
    units=sw.units.POWER,
    validate=validated_autocorrelation_lag_count,
    radio_context=specs.CellularContext,
    hooks=register.UNALIGNED_HOOKS,
)
def cellular_cyclic_autocorrelation(
    x: Array, capture: specs.Capture, radio: specs.CellularContext, **kwargs: Any
) -> Measurement:
    """evaluate the cyclic-prefix autocorrelation of the IQ for each link direction.

    The input is the IQ after the `analysis_bandwidth` filter and before trigger
    alignment. For each spacing in `subcarrier_spacings`, the IQ is correlated with
    a copy of the IQ delayed by one DFT window of that spacing. The downlink slots and the uplink
    slots of `radio.frame_slots` are correlated separately. The output is the
    correlation magnitude. The ``'uplink'`` row is ``nan`` when `radio.frame_slots`
    has no uplink slot.

    Output:
        - Array dtype: {dtype}
        - Dimensions: {dims}
        - Coordinates: {coords}
        - Attributes: {attrs}
          * `frames`: the value of `frame_range`
          * `symbols`: the value of `symbol_range`

    Args:
    {args}
    """

    spec = specs.CellularCyclicAutocorrelator.from_dict(kwargs)

    xp = sw.array_namespace(x)
    scs = _subcarrier_spacing_tuple(spec)

    phy_scs = _get_phy_mapping(
        capture.analysis_bandwidth,
        capture.sample_rate,
        scs,
        generation=spec.generation,
        xp=xp,
    )
    metadata: dict[str, Any] = {}

    metadata['frames'] = spec.frame_range
    metadata['symbols'] = spec.symbol_range

    frame_range = _get_spec_range(spec.frame_range, 'frame_range')
    symbol_range = _get_spec_range(spec.symbol_range, 'symbol_range')

    def corr_for_slots(
        phy: sw.comms_5gnr.Phy3GPP, x: Array, slots: tuple[int, ...]
    ) -> Array:
        cp_inds = phy.index_cyclic_prefix(
            frames=frame_range, symbols=symbol_range, slots=slots
        )
        # the correlation zero-fills reads past the end rather than raising
        max_index = _max_cp_index(phy, frame_range, symbol_range, slots)
        if max_index >= x.shape[-1]:
            raise ValueError(
                f'cyclic prefix index {max_index} lies past the '
                f'{x.shape[-1]} samples of the waveform'
            )
        return sw.comms_5gnr.correlate_cyclic_shift(cp_inds, x, phy.nfft, norm=False)

    max_len = _get_max_corr_size(
        capture, subcarrier_spacings=scs, generation=spec.generation
    )

    result = xp.full((x.shape[0], 2, len(scs), max_len), np.nan, dtype=np.float32)
    for chan in range(x.shape[0]):
        for iscs, phy in enumerate(phy_scs.values()):
            tdd_config = tdd_config_from_str(
                subcarrier_spacing=phy.subcarrier_spacing, frame_slots=radio.frame_slots
            )

            R = corr_for_slots(phy, x[chan], tdd_config.downlink_slot_indexes)
            result[chan][0][iscs][: R.size] = xp.abs(R)

            if len(tdd_config.uplink_slot_indexes) == 0:
                continue

            R = corr_for_slots(phy, x[chan], tdd_config.uplink_slot_indexes)
            result[chan][1][iscs][: R.size] = xp.abs(R)

    return result, metadata


# %% cellular_resource_power_histogram
@register.coordinates(
    dtype='float32',
    standard_name='Cellular resource grid bin power',
    units=sw.units.DB_POWER,
    radio_context=specs.CellularContext,
)
@specs.helpers.lru_cache_on_converted(specs.Capture)
def cellular_resource_power_bin(
    capture: specs.Capture,
    spec: specs.CellularResourcePowerHistogram,
    radio: specs.CellularContext,
) -> tuple[np.ndarray, dict[str, typing.Any]]:
    """center of each power bin, from `power_low` to `power_high` in steps of
    `power_resolution`, with ``-inf`` and ``inf`` catch-all bins at each end

    Returns:
        the bin centers, and attrs with ``'units'``, the ``'noise_bandwidth'`` (in
        Hz) of one bin, and the ``'resolution_bandwidth'`` (in Hz) of the window
    """

    bins = power.make_power_bins(
        power_low=spec.power_low,
        power_high=spec.power_high,
        power_resolution=spec.power_resolution,
    )

    sizing = validated_resource_grid_sizing(capture, spec, radio)
    metadata = shared.bandwidth_attrs(
        sizing.noise_bandwidth,
        sw.units.DB_POWER,
        resolution_bandwidth=sizing.resolution_bandwidth,
    )
    return bins, metadata


def apply_mask(
    spectrogram,
    freqs,
    *,
    channel_bandwidth,
    subcarrier_spacing,
    frame_slots: str,
    special_symbols: typing.Optional[str],
    guard_left=None,
    guard_right=None,
    link_direction=('downlink', 'uplink'),
    flex_as=None,
    normal_cp=True,
    xp=np,
) -> Array:
    """split a spectrogram into TDD link directions, masking the rest with NaN.

    The returned array has one copy of `spectrogram` per link direction, with the
    guard bands and the symbols of the other link directions set to NaN
    (`build_tdd_link_symbol_masks`). `spectrogram` is not modified.

    Args:
        spectrogram: shape (port, symbol, frequency), in linear power, with one STFT
            hop per OFDM symbol
        freqs: ascending baseband frequency (in Hz) of the last axis of `spectrogram`
        channel_bandwidth: total width (in Hz) of the occupied channel about 0 Hz
        subcarrier_spacing: in Hz
        frame_slots: the slot types in one frame, as for `tdd_config_from_str`
        special_symbols: the symbol types of the special slot, as for
            `tdd_config_from_str`
        guard_left: width (in Hz) nulled at the low-frequency channel edge
        guard_right: width (in Hz) nulled at the high-frequency channel edge
        link_direction: ``'downlink'``, ``'uplink'``, or a tuple of these; one entry
            along the link direction axis of the output per element
        flex_as: ``'d'`` or ``'u'``, the link direction that claims flexible
            symbols; None masks flexible symbols from both
        normal_cp: 14 symbols per slot when True, 12 when False

    Returns:
        shape (port, link direction, symbol, frequency)

    Raises:
        ValueError: if `link_direction` contains a value other than ``'downlink'``
            or ``'uplink'``
    """

    if isinstance(link_direction, str):
        link_direction = (link_direction,)

    if (
        len(link_direction)
        - link_direction.count('downlink')
        - link_direction.count('uplink')
        > 0
    ):
        raise ValueError(
            'only "downlink" or "uplink" are valid values for link_direction tuple'
        )

    masks = build_tdd_link_symbol_masks(
        subcarrier_spacing=subcarrier_spacing,
        frame_slots=frame_slots,
        special_symbols=special_symbols,
        link_direction=link_direction,
        count=spectrogram.shape[-2],
        xp=xp,
        flex_as=flex_as,
        normal_cp=normal_cp,
    )

    out = masks[np.newaxis, :, :, np.newaxis] * spectrogram[:, np.newaxis, :, :]

    # the guard bands are nulled in `out` rather than in `spectrogram`, which may be a
    # shared cache entry
    eps = 1e-6
    ilo = xp.searchsorted(freqs, xp.asarray(-channel_bandwidth / 2 + guard_left + eps))
    ihi = xp.searchsorted(freqs, xp.asarray(channel_bandwidth / 2 - guard_right - eps))
    xp.copyto(sw.axis_slice(out, 0, ilo, axis=-1), float('nan'))
    xp.copyto(sw.axis_slice(out, ihi, None, axis=-1), float('nan'))

    return out


@util.lru_cache()
def build_tdd_link_symbol_masks(
    subcarrier_spacing: float,
    frame_slots: str,
    special_symbols: typing.Optional[str] = None,
    *,
    link_direction: tuple[str, ...] = ('downlink', 'uplink'),
    count: int | None = None,
    normal_cp=True,
    flex_as=None,
    xp=np,
) -> Array:
    """build per-symbol masks that keep one TDD link direction and NaN the others.

    Args:
        subcarrier_spacing: in Hz; sets the number of slots per 10 ms frame
        frame_slots: the slot types in one frame as a string of ``'d'``, ``'u'``, and
            ``'s'`` characters, one per slot, or a single character for every slot
        special_symbols: the symbol types of each ``'s'`` slot as a string of
            ``'d'``, ``'u'``, and ``'f'`` characters, as for `tdd_config_from_str`
        link_direction: ``'downlink'`` or ``'uplink'`` for each row of the output
        count: number of symbols along the last axis of the output, tiled and
            truncated from whole frames
        normal_cp: 14 symbols per slot when True, 12 when False
        flex_as: ``'d'`` or ``'u'``, the link direction that claims flexible
            symbols; None masks flexible symbols from both

    Returns:
        float32 array of shape (len(`link_direction`), `count`), with 1 at the
        symbols of the link direction and NaN elsewhere

    Raises:
        ValueError: if `frame_slots` has the wrong length for `subcarrier_spacing`,
            or if either string contains a character outside the alphabet of that
            string
    """

    tdd_config = tdd_config_from_str(
        subcarrier_spacing=subcarrier_spacing,
        frame_slots=frame_slots,
        special_symbols=special_symbols,
        normal_cp=normal_cp,
        flex_as=flex_as,
    )

    out_shape = (len(link_direction), count or 1)
    out = xp.empty(out_shape, dtype='float32')
    for i, direction in enumerate(link_direction):
        single_mask = [
            tdd_config.code_maps[direction][k] for k in tdd_config.frame_by_symbol
        ]

        if count is None:
            frame_count = 1
        else:
            frame_count = ceil(count / len(single_mask))

        mask = (single_mask * frame_count)[:count]
        out[i] = xp.asarray(mask)

    return out


def _get_integration_bandwidth(
    spec: specs.CellularResourcePowerHistogram,
) -> float:
    if spec.average_rbs == 'half':
        return 6 * spec.subcarrier_spacing
    elif spec.average_rbs:
        return 12 * spec.subcarrier_spacing
    else:
        return spec.subcarrier_spacing


@util.lru_cache()
def _resource_grid_spectrogram_spec(
    spec: specs.CellularResourcePowerHistogram,
) -> specs.Spectrogram:
    """return the STFT spec with one bin per half-subcarrier and one hop per symbol"""
    fractional_overlap, window_fill = cellular_stft_window_fractions(spec.cyclic_prefix)

    return specs.Spectrogram(
        window=spec.window,
        frequency_resolution=spec.subcarrier_spacing / 2,
        fractional_overlap=fractional_overlap,
        window_fill=window_fill,
        integration_bandwidth=_get_integration_bandwidth(spec),
        lo_bandstop=spec.lo_bandstop,
    )


@dataclasses.dataclass(frozen=True)
class ResourceGridSizing:
    """the frame layout and STFT sizing of one capture under a resource grid spec."""

    frame_slots: str
    """normalized slot string of one frame"""
    spectrogram: specs.Spectrogram
    """the STFT spec with one hop per OFDM symbol"""
    time_bin_averaging: typing.Optional[int]
    """STFT hops in one slot, or None when `average_slots` is False"""
    noise_bandwidth: float
    """the `noise_bandwidth` (in Hz) of the `spectrum.SpectrogramSizing` computed
    from `spectrogram`"""
    resolution_bandwidth: float
    """the `resolution_bandwidth` (in Hz) of the `spectrum.SpectrogramSizing`
    computed from `spectrogram`"""


def validated_resource_grid_sizing(
    capture: specs.Capture,
    spec: specs.CellularResourcePowerHistogram,
    radio: specs.CellularContext,
) -> ResourceGridSizing:
    """return the frame layout and STFT sizing of `capture` under `spec`.

    Raises:
        ValueError: if `radio.frame_slots` has an ``'s'`` slot without
            `radio.special_symbols`, if either string is malformed (as
            `tdd_config_from_str`), if the STFT does not fit the capture (as
            `spectrum.validated_spectrogram_sizing`), or, with `spec.average_slots`,
            if a slot is not a whole number of STFT hops or the capture is shorter
            than one slot
    """
    if (
        radio.frame_slots is not None
        and 's' in radio.frame_slots.lower()
        and radio.special_symbols is None
    ):
        raise ValueError(
            'specify special_symbols that implement the requested "s" special slot '
            f'(frame_slots: {radio.frame_slots})'
        )

    tdd_config = tdd_config_from_str(
        subcarrier_spacing=spec.subcarrier_spacing,
        frame_slots=radio.frame_slots,
        special_symbols=radio.special_symbols,
    )

    spg_spec = _resource_grid_spectrogram_spec(spec)
    sizing = spectrum.validated_spectrogram_sizing(capture, spg_spec)

    slot_period = sw.comms_5gnr.slot_period(spec.subcarrier_spacing)
    if not spec.average_slots:
        time_bin_averaging = None
    elif sw.isroundmod(slot_period, sizing.hop_period):
        time_bin_averaging = round(slot_period / sizing.hop_period)
        window_count = spectrum.spectrogram_window_count(capture, sizing)
        if time_bin_averaging > window_count:
            raise ValueError(
                'duration must span at least one slot to average across slots '
                f'(duration: {capture.duration}, slot_period: {slot_period}, '
                f'symbols in capture: {window_count})'
            )
    else:
        raise ValueError(
            'a slot must span a counting number of STFT hops to average across slots '
            f'(subcarrier_spacing: {spec.subcarrier_spacing}, '
            f'sample_rate: {capture.sample_rate}, '
            f'slot_period: {slot_period}, '
            f'hop_period: {sizing.hop_period})'
        )

    return ResourceGridSizing(
        frame_slots=tdd_config.frame_slots,
        spectrogram=spg_spec,
        time_bin_averaging=time_bin_averaging,
        noise_bandwidth=sizing.noise_bandwidth,
        resolution_bandwidth=sizing.resolution_bandwidth,
    )


@register.hint_keywords(specs.CellularResourcePowerHistogram)
@register.measurement(
    coord_factories=[link_direction, cellular_resource_power_bin],
    dtype='float32',
    depends=spectrum.spectrogram,
    spec_type=specs.CellularResourcePowerHistogram,
    standard_name='Fraction of resource grid',
    long_name='Cellular resource power histogram',
    validate=validated_resource_grid_sizing,
    radio_context=specs.CellularContext,
    hooks=register.UNFILTERED_HOOKS,
)
def cellular_resource_power_histogram(
    x: Array, capture: specs.Capture, radio: specs.CellularContext, **kwargs: Any
) -> Measurement:
    """evaluate the fraction of resource grid elements in each power histogram interval.

    The input is the IQ before the `analysis_bandwidth` filter and after trigger
    alignment. With `average_slots`, the power is averaged over each slot. The
    fractions of both link directions together sum to 1 on each port. Flexible
    OFDM symbols are excluded from the count. Subcarriers within
    `radio.guard_bandwidth_lower` of the lower channel edge or
    `radio.guard_bandwidth_upper` of the upper channel edge are excluded from the
    count.

    Output:
        - Array dtype: {dtype}
        - Dimensions: {dims}
        - Coordinates: {coords}
        - Attributes: {attrs}
          * `noise_bandwidth`: `subcarrier_spacing` (in Hz), times 6 when `average_rbs`
            is ``'half'`` and times 12 when True
          * `resolution_bandwidth`: equivalent noise bandwidth (in Hz) of the nonzero
            samples of `window`
          * `limit_digits`: None; the fractions are not rounded

    Args:
    {args}
    """
    spec = specs.CellularResourcePowerHistogram.from_dict(kwargs)

    xp = sw.array_namespace(x)

    link_direction = 'downlink', 'uplink'

    sizing = validated_resource_grid_sizing(capture, spec, radio)

    spg, metadata = spectrum.evaluate_spectrogram(
        x, capture, sizing.spectrogram, dtype='float32', dB=False
    )
    metadata = dict(metadata)
    del metadata['units']

    freqs = spectrum.spectrogram_freqs(capture, sizing.spectrogram)
    freqs = xp.asarray(freqs)

    masked_spgs = apply_mask(
        spg,
        freqs,
        subcarrier_spacing=spec.subcarrier_spacing,
        link_direction=link_direction,
        channel_bandwidth=capture.analysis_bandwidth,
        frame_slots=sizing.frame_slots,
        special_symbols=radio.special_symbols,
        guard_left=radio.guard_bandwidth_lower,
        guard_right=radio.guard_bandwidth_upper,
        normal_cp=spec.cyclic_prefix == 'normal',
        xp=xp,
    )

    # masking precedes the slot average. A slot that mixes link directions then
    # averages to nan instead of a blend of the two.
    if sizing.time_bin_averaging is not None:
        masked_spgs = sw.binned_mean(
            masked_spgs, sizing.time_bin_averaging, axis=2, fft=False
        )

    masked_spgs = sw.powtodB(masked_spgs, overwrite_x=True)
    bin_edges = power.make_power_histogram_bin_edges(
        power_low=spec.power_low,
        power_high=spec.power_high,
        power_resolution=spec.power_resolution,
        xp=xp,
    )

    flat_shape = masked_spgs.shape[:2] + (-1,)
    counts, _ = sw.histogram_last_axis(masked_spgs.reshape(flat_shape), bin_edges)

    norm = xp.sum(counts, axis=(1, 2), keepdims=True)
    norm[norm == 0] = 1
    data = counts / norm

    return data, metadata
