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
    from ..specs.structs import _Cellular5GNRSSBBlockCorrelator, _Cellular5GNRSSBSync

    _Cellular5GNRSSBCorrelator = typing.Union[
        _Cellular5GNRSSBBlockCorrelator, _Cellular5GNRSSBSync
    ]


# %% the OFDM symbol grid at a subcarrier spacing
# the OFDM symbol grid of a normal cyclic prefix slot has 14 symbols per slot. At SCS/2
# resolution the STFT windows overlap by 13/28 and the weighting fills 15/28 of each
# window, so one hop is one symbol with its cyclic prefix
SYMBOL_FRACTIONAL_OVERLAP = Fraction(13, 28)
SYMBOL_WINDOW_FILL = Fraction(15, 28)
# an extended cyclic prefix slot has 12 symbols (3GPP TS 38.211 §4.3.2)
EXTENDED_SYMBOL_FRACTIONAL_OVERLAP = Fraction(3, 8)
EXTENDED_SYMBOL_WINDOW_FILL = Fraction(5, 8)
FRAME_PERIOD = 10e-3
SYMBOLS_PER_SLOT = 14


def symbol_period(subcarrier_spacing: float) -> Fraction:
    """return the duration (in s) of one OFDM symbol at `subcarrier_spacing` (Hz).

    The duration is the slot period divided by the 14 symbols of a normal cyclic prefix
    slot (3GPP TS 38.211 §4.3.2).
    """
    slots_per_frame = round(10 * subcarrier_spacing / 15e3)
    return Fraction(1, 100 * slots_per_frame * SYMBOLS_PER_SLOT)


def symbol_stft_fields(
    subcarrier_spacing: float,
    integration_bandwidth: float,
    cyclic_prefix: Literal['normal', 'extended'] = 'normal',
) -> dict[str, Any]:
    """return the `Spectrogram` fields of an STFT with one hop per OFDM symbol.

    Args:
        subcarrier_spacing: the subcarrier spacing (Hz) of the channel
        integration_bandwidth: the bandwidth (Hz) of each output frequency bin
        cyclic_prefix: ``'normal'`` selects the 14-symbol slot and ``'extended'`` the
            12-symbol slot

    Returns:
        a dict with the keys ``'frequency_resolution'`` (Hz, half of
        `subcarrier_spacing`), ``'fractional_overlap'``, ``'window_fill'``, and
        ``'integration_bandwidth'`` (Hz)
    """
    if cyclic_prefix == 'normal':
        fractional_overlap = SYMBOL_FRACTIONAL_OVERLAP
        window_fill = SYMBOL_WINDOW_FILL
    else:
        fractional_overlap = EXTENDED_SYMBOL_FRACTIONAL_OVERLAP
        window_fill = EXTENDED_SYMBOL_WINDOW_FILL
    return {
        'frequency_resolution': subcarrier_spacing / 2,
        'fractional_overlap': fractional_overlap,
        'window_fill': window_fill,
        'integration_bandwidth': integration_bandwidth,
    }


# %% 5G NR synchronization block helpers
def sync_params(
    spec: _Cellular5GNRSSBCorrelator,
    kind: Literal['pss', 'sss'],
    radio: specs.CellularContext,
) -> sw.comms_5gnr.SyncParams:
    """return the `sw.comms_5gnr.SyncParams` built from `spec` for one sync signal.

    Args:
        kind: the sync signal, ``'pss'`` or ``'sss'``
        radio: the context that sets the subcarrier spacing, and the candidate
            SSBs through `ssb_case` and `center_frequency`
    """
    if kind == 'pss':
        build = sw.comms_5gnr.pss_params
    else:
        build = sw.comms_5gnr.sss_params

    return build(
        sample_rate=spec.sample_rate,
        subcarrier_spacing=radio.subcarrier_spacing,
        discovery_periodicity=spec.discovery_periodicity,
        shared_spectrum=spec.shared_spectrum,
        max_lag_symbols=spec.max_lag_symbols,
        symbol_indexes=radio.ssb_case,
        center_frequency=radio.center_frequency,
    )


def ssb_block_count(
    duration: float,
    spec: specs.Cellular5GNRPSSCorrelator | specs.Cellular5GNRSSBSpectrogram,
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
def cellular_cell_id2(capture: specs.Capture, spec: Any):
    """sector part of the physical cell ID of each sync template, 0 through 2"""
    values = np.array([0, 1, 2], dtype='uint16')
    return values


@register.coordinates(
    dtype='uint16',
    standard_name='SSB beam index',
    radio_context=specs.CellularContext,
)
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
def cellular_ssb_start_time(
    capture: specs.Capture,
    spec: specs.Cellular5GNRPSSCorrelator,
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


@specs.helpers.lru_cache_on_converted(specs.Capture, specs.Cellular5GNRPSSCorrelator)
def validated_5g_ssb_sync_params(
    capture: specs.Capture,
    spec: _Cellular5GNRSSBCorrelator,
    radio: specs.CellularContext,
) -> sw.comms_5gnr.SyncParams:
    """return the SSS `sw.comms_5gnr.SyncParams` built from `spec` and `radio`.

    Raises:
        ValueError: if `radio.ssb_case` selects no candidate SSBs at
            `radio.subcarrier_spacing`, if `radio.ssb_frequency_offset` is not a
            multiple of the reciprocal of `capture.duration`, if
            `sw.fourier.resample_edges` rejects the resampling of `capture` to
            `spec.sample_rate`, or if `sw.comms_5gnr.sync_frame_count` rejects the
            resampled sample count
    """
    try:
        sw.comms_5gnr.index_pss_symbols(
            radio.subcarrier_spacing,
            spec.shared_spectrum,
            radio.ssb_case,
            radio.center_frequency,
        )
    except ValueError as ex:
        raise ValueError(
            f'ssb_case {radio.ssb_case!r} selects no candidate SSBs at '
            f'subcarrier_spacing {radio.subcarrier_spacing}: {ex} '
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
            f'subcarrier_spacing: {radio.subcarrier_spacing}, '
            f'ssb_case: {radio.ssb_case!r}, '
            f'max_lag_symbols: {spec.max_lag_symbols})'
        ) from ex

    return params


ssb_iq_cache = register.KwArgCache([CAPTURE_DIM, 'spec', 'radio'])


@ssb_iq_cache.apply
def get_5g_ssb_spans(
    iq: Array,
    capture: specs.Capture,
    spec: _Cellular5GNRSSBCorrelator,
    radio: specs.CellularContext,
) -> Array:
    """return the baseband span of each synchronization block of `iq`.

    A span is the first ``corr_size`` samples of a synchronization block, with the
    ``corr_size`` of the PSS `sw.comms_5gnr.SyncParams`. The band centered at
    `radio.ssb_frequency_offset` (in Hz from the capture center) is shifted to 0 Hz
    and resampled from `capture.sample_rate` to `spec.sample_rate`.

    Inside a `cache_context`, `ssb_iq_cache` returns the stored array to a call with
    the same `iq` object, `capture`, `spec`, and `radio`.

    Args:
        iq: shape (port, sample), at `capture.sample_rate`
        radio: the context that sets the center of the SSB band and the candidate
            SSBs

    Returns:
        shape (port, synchronization block, sample) at `spec.sample_rate`, in the
        array namespace of `iq`
    """

    return sw.comms_5gnr.get_5g_ssb_spans(
        iq,
        params=sync_params(spec, 'pss', radio),
        fs_in=capture.sample_rate,
        frequency_offset=radio.ssb_frequency_offset,
        delay=spec.delay,
    )


# %% 5G NR PSS correlation and sync
_ssb_correlator_cache = register.KwArgCache([CAPTURE_DIM, 'spec', 'radio'])


@_ssb_correlator_cache.apply
def correlate_5g_sync(
    iq: Array,
    capture: specs.Capture,
    spec: specs.Cellular5GNRPSSCorrelator,
    radio: specs.CellularContext,
) -> Array:
    """correlate the synchronization blocks of `iq` with the 3 PSS templates.

    Args:
        iq: shape (port, sample), at `capture.sample_rate`

    Returns:
        shape (port, template, synchronization block, candidate SSB, lag), in the
        array namespace of `iq`
    """
    xp = sw.array_namespace(iq)

    spans = get_5g_ssb_spans(iq, capture=capture, spec=spec, radio=radio)

    params = sync_params(spec, 'pss', radio)
    templates = sw.comms_5gnr.pss_5g_nr(
        spec.sample_rate, radio.subcarrier_spacing, xp=xp
    )

    return sw.comms_5gnr.correlate_sync_spans(spans, templates, params=params)


_ssb_sync_cache = register.KwArgCache([CAPTURE_DIM, 'spec', 'radio'])


@_ssb_sync_cache.apply
def choose_sync_offsets(
    iq: Array,
    capture: specs.Capture,
    *,
    spec: specs.Cellular5GNPSSSync,
    radio: specs.CellularContext,
) -> Array:
    """return the SSB start offset estimated by correlating `iq` with the PSS.

    Args:
        iq: shape (port, IQ sample), at `capture.sample_rate`

    Returns:
        integer offsets (in IQ samples at `spec.sample_rate`) with shape ``(port,)``,
        of length 1 when `spec.per_port` is False; the array namespace follows `iq`
    """
    corr_spec = specs.helpers.convert_spec_cached(spec, specs.Cellular5GNRPSSCorrelator)

    r = correlate_5g_sync(iq, capture=capture, spec=corr_spec, radio=radio)
    params = sync_params(spec, 'pss', radio)
    return sw.comms_5gnr.choose_ssb_offset(
        r,
        params,
        max_beams=spec.max_beams,
        per_port=spec.per_port,
        window_fill=spec.window_fill,
    )


def _sync_delay(
    x: Array,
    capture: specs.Capture,
    spec: specs.Cellular5GNPSSSync,
    radio: specs.CellularContext,
) -> Array:
    offs = choose_sync_offsets(x, capture=capture, spec=spec, radio=radio)
    delay = round(spec.delay * spec.sample_rate) / spec.sample_rate
    return delay + offs / spec.sample_rate


def _sync_correlation(
    x: Array,
    capture: specs.Capture,
    spec: specs.Cellular5GNRPSSCorrelator,
    radio: specs.CellularContext,
) -> tuple[Array, dict[str, Any]]:
    R = correlate_5g_sync(x, capture=capture, spec=spec, radio=radio)

    if spec.max_block_count is not None:
        R = sw.arrays.axis_slice(R, 0, spec.max_block_count, axis=-3)

    metadata = shared.bandwidth_attrs(radio.subcarrier_spacing, sw.units.AMPLITUDE)

    return R, metadata


@register.hint_keywords(specs.Cellular5GNPSSSync)
@register.signal_trigger(specs.Cellular5GNPSSSync, lag_coord_func=cellular_ssb_lag)
@register.measurement(
    specs.Cellular5GNPSSSync,
    coord_factories=[],
    dtype='float32',
    caches=(_ssb_correlator_cache, ssb_iq_cache, _ssb_sync_cache),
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

    spec = specs.Cellular5GNPSSSync.from_dict(kwargs)
    return _sync_delay(x, capture, spec, radio)


@register.hint_keywords(specs.Cellular5GNRPSSCorrelator)
@register.measurement(
    specs.Cellular5GNRPSSCorrelator,
    coord_factories=_SSB_CORRELATION_COORDS,
    dtype='complex64',
    caches=(_ssb_correlator_cache, ssb_iq_cache),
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
          * `noise_bandwidth`: `radio.subcarrier_spacing` (in Hz)

    References:
        3GPP TS 38.211, "NR; Physical channels and modulation," Table 7.4.3.1-1
        and §7.4.2.2. https://www.3gpp.org/DynaReport/38211.htm

        3GPP TS 38.213, "NR; Physical layer procedures for control," §4.1.
        https://www.3gpp.org/DynaReport/38213.htm

    Args:
    {args}
    """

    spec = specs.Cellular5GNRPSSCorrelator.from_dict(kwargs)
    return _sync_correlation(x, capture, spec, radio)


# %% cellular_5g_ssb_spectrogram
@register.coordinates(
    dtype='uint16',
    standard_name='Symbols elapsed',
    radio_context=specs.CellularContext,
)
def cellular_ssb_symbol_index(
    capture: specs.Capture,
    spec: specs.Cellular5GNRSSBSpectrogram,
    radio: specs.CellularContext,
) -> np.ndarray:
    """index of each OFDM symbol in the first 2 ms of the burst set, at
    `radio.subcarrier_spacing`"""
    return np.arange(_burst_symbol_count(radio.subcarrier_spacing), dtype='uint16')


@register.coordinates(
    dtype='float64',
    standard_name='SSB baseband frequency',
    units='Hz',
    radio_context=specs.CellularContext,
)
def cellular_ssb_baseband_frequency(
    capture: specs.Capture,
    spec: specs.Cellular5GNRSSBSpectrogram,
    radio: specs.CellularContext,
) -> np.ndarray:
    """baseband frequency of each subcarrier relative to `ssb_frequency_offset`, in
    steps of `radio.subcarrier_spacing` across the `sample_rate` band"""
    return _ssb_subcarrier_frequencies(
        capture.sample_rate,
        radio.subcarrier_spacing,
        spec.sample_rate,
        radio.ssb_frequency_offset,
    )


@util.lru_cache()
def _ssb_subcarrier_frequencies(
    capture_sample_rate: float,
    subcarrier_spacing: float,
    sample_rate: float,
    ssb_frequency_offset: float,
) -> np.ndarray:
    """return the frequency (in Hz) of each subcarrier in the SSB band.

    Args:
        capture_sample_rate: the sample rate (in S/s) of the capture
        subcarrier_spacing: the step (in Hz) between the frequencies
        sample_rate: the width (in Hz) of the band about `ssb_frequency_offset`
        ssb_frequency_offset: the center (in Hz) of the band, from the capture
            center

    Returns:
        1-D float64 array (in Hz) of whole multiples of `subcarrier_spacing`
        relative to `ssb_frequency_offset`, shared between calls with the same
        arguments
    """
    subcarrier_count = round(capture_sample_rate / subcarrier_spacing)
    bb_freqs = sw.fftfreq(subcarrier_count, capture_sample_rate)
    bb_freqs = sw.fourier.truncate_freqs(
        bb_freqs,
        subcarrier_count,
        capture_sample_rate,
        sample_rate,
        offset=ssb_frequency_offset,
        axis=0,
    )

    return bb_freqs - ssb_frequency_offset


@register.coordinates(dtype='uint16', standard_name='Capture SSB index')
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
def _ssb_spectrogram_spec(
    spec: specs.Cellular5GNRSSBSpectrogram, subcarrier_spacing: float
) -> specs.Spectrogram:
    """return the STFT spec with one bin per half-subcarrier and one hop per symbol"""
    scs = subcarrier_spacing
    return specs.Spectrogram(
        window=spec.window,
        lo_bandstop=spec.lo_bandstop,
        trim_stopband=False,
        **symbol_stft_fields(scs, scs),
    )


@dataclasses.dataclass(frozen=True)
class SSBSpectrogramSizing:
    """the OFDM symbol and IQ sample counts of the burst sets in one capture."""

    symbol_count: int
    """the number of OFDM symbols in one burst set"""
    block_count: int
    """the number of burst sets in the capture"""
    block_size: int
    """the number of IQ samples in one `discovery_periodicity`"""
    span_size: int
    """the number of samples read by the STFT of one burst set"""
    band_start: int
    """the index of the lowest subcarrier in the `sample_rate` band, counted on the
    frequency axis of the STFT"""
    band_count: int
    """the number of subcarriers in the `sample_rate` band"""


def validated_ssb_spectrogram_sizing(
    capture: specs.Capture,
    spec: specs.Cellular5GNRSSBSpectrogram,
    radio: specs.CellularContext,
) -> SSBSpectrogramSizing:
    """return the burst-set and subcarrier-band sizing of the SSB spectrogram for `capture`.

    Raises:
        ValueError: if `spectrum.validated_spectrogram_sizing` rejects the STFT at
            `radio.subcarrier_spacing`, if `radio.ssb_frequency_offset` is not a
            multiple of `radio.subcarrier_spacing`, if the `sample_rate` band about
            `radio.ssb_frequency_offset` extends past ``±capture.sample_rate / 2``
            or includes the subcarrier at ``-capture.sample_rate / 2``, if
            `discovery_periodicity` is shorter than the burst set, or if the capture
            ends neither on a discovery period nor after a complete burst set
    """
    scs = radio.subcarrier_spacing
    stft_spec = _ssb_spectrogram_spec(spec, scs)
    sizing = spectrum.validated_spectrogram_sizing(capture, stft_spec)

    # the frequency axis is binned to one bin per subcarrier before the band is cut
    band_count = shared.check_frequency_band(
        'sample_rate',
        round(capture.sample_rate / scs),
        capture.sample_rate,
        spec.sample_rate,
        offset=radio.ssb_frequency_offset,
        offset_field='ssb_frequency_offset',
    )
    stft_freqs = spectrum.spectrogram_freqs(capture, stft_spec)
    lowest = radio.ssb_frequency_offset - (band_count // 2) * scs
    band_start = round((lowest - stft_freqs[0]) / scs)
    if band_start < 0 or band_start + band_count > stft_freqs.size:
        raise ValueError(
            'sample_rate must select a band of subcarriers between '
            f'{stft_freqs[0]} Hz and {stft_freqs[-1]} Hz '
            f'(sample_rate: {spec.sample_rate}, '
            f'ssb_frequency_offset: {radio.ssb_frequency_offset}, '
            f'subcarrier_spacing: {scs})'
        )

    symbol_count = _burst_symbol_count(scs)
    discovery_symbols = _discovery_symbol_count(spec, scs)
    if discovery_symbols < symbol_count:
        raise ValueError(
            f'discovery_periodicity must span the burst set of {symbol_count} symbols '
            f'(discovery_periodicity: {spec.discovery_periodicity}, '
            f'subcarrier_spacing: {scs})'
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
            f'subcarrier_spacing: {scs}, '
            f'symbols in capture: {window_count}, '
            f'symbols per discovery period: {discovery_symbols}, '
            f'burst symbols kept: {kept})'
        )

    return SSBSpectrogramSizing(
        symbol_count=symbol_count,
        block_count=kept // symbol_count,
        block_size=discovery_symbols * sizing.hop_size,
        span_size=(symbol_count - 1) * sizing.hop_size + sizing.nfft,
        band_start=band_start,
        band_count=band_count,
    )


def _burst_symbol_count(subcarrier_spacing: float) -> int:
    """return the OFDM symbol count of the SSB burst set in the first 2 ms of a frame"""
    return round(Fraction(2, 1000) / symbol_period(subcarrier_spacing))


def _discovery_symbol_count(
    spec: specs.Cellular5GNRSSBSpectrogram, subcarrier_spacing: float
) -> int:
    period = float(symbol_period(subcarrier_spacing))
    discovery_symbols = round(spec.discovery_periodicity / period)
    if discovery_symbols < 1:
        raise ValueError(
            'discovery_periodicity must span at least one OFDM symbol '
            f'(discovery_periodicity: {spec.discovery_periodicity}, '
            f'symbol_period: {period})'
        )
    return discovery_symbols


def ssb_spectrogram_tolerance(
    capture: specs.Capture,
    spec: specs.Cellular5GNRSSBSpectrogram,
    radio: specs.CellularContext,
    **kwargs: Unpack[ToleranceKws],
) -> specs.Tolerance:
    return spectrum.spectrogram_level_tolerance(
        capture,
        _ssb_spectrogram_spec(spec, radio.subcarrier_spacing),
        dtype='float16',
        **kwargs,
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
    """evaluate the spectrogram computed from each 5G NR SSB burst set, by OFDM symbol and subcarrier.

    The input is the IQ before the `analysis_bandwidth` filter and after trigger
    alignment. The STFT hops once per OFDM symbol. Each value is the power summed
    from the 2 DFT bins a quarter of `radio.subcarrier_spacing` below and above the center
    of one subcarrier. Only the OFDM symbols of the burst set in the first 2 ms of each
    `discovery_periodicity` are kept (3GPP TS 38.213 §4.1). The band of width
    `sample_rate` is centered at `radio.ssb_frequency_offset` (in Hz from the
    capture center).

    Output:
        - Array dtype: {dtype}
        - Dimensions: {dims}
        - Coordinates: {coords}
        - Attributes: {attrs}
          * `units`: power units based on acquisition (dBm when calibrated)
          * `noise_bandwidth`: `radio.subcarrier_spacing` (in Hz)
          * `resolution_bandwidth`: equivalent noise bandwidth (in Hz) of the nonzero
            samples of `window`

    References:
        3GPP TS 38.213, "NR; Physical layer procedures for control," §4.1.
        https://www.3gpp.org/DynaReport/38213.htm

    Args:
    {args}
    """

    spec = specs.Cellular5GNRSSBSpectrogram.from_dict(kwargs)
    xp = sw.array_namespace(x)

    sizing = validated_ssb_spectrogram_sizing(capture, spec, radio)
    symbol_count, block_count = sizing.symbol_count, sizing.block_count
    span_size = sizing.span_size

    # the STFT of one burst set reads the span at the start of each discovery
    # period, so the spans are stacked as rows before the transform
    spans = xp.empty((x.shape[0], block_count, span_size), dtype=x.dtype)
    for block in range(block_count):
        start = block * sizing.block_size
        spans[:, block] = x[:, start : start + span_size]
    span_capture = specs.Capture(
        duration=span_size / capture.sample_rate,
        sample_rate=capture.sample_rate,
        analysis_bandwidth=capture.analysis_bandwidth,
    )

    # the linear spectrogram may be an entry of `spectrum.spectrogram_cache`, so the
    # entry is read here and not modified
    spg, stft_attrs = spectrum.evaluate_spectrogram(
        spans.reshape(-1, span_size),
        capture=span_capture,
        spec=_ssb_spectrogram_spec(spec, radio.subcarrier_spacing),
        dB=False,
    )
    assert spg.shape[1] == symbol_count
    spg = spg[:, :, sizing.band_start : sizing.band_start + sizing.band_count]

    spg = sw.powtodB(spg, bounded=True).astype('float16')
    spg = spg.reshape((x.shape[0], block_count, symbol_count, spg.shape[2]))

    attrs = shared.bandwidth_attrs(
        radio.subcarrier_spacing,
        sw.units.DB_POWER,
        resolution_bandwidth=stft_attrs['resolution_bandwidth'],
    )

    return spg, attrs


# %% cellular_cyclic_autocorrelation
@dataclasses.dataclass(frozen=True, eq=False)
class NormalizedTDDSlotConfig:
    """the TDD slot layout of one 10 ms frame, in lowercase slot and symbol codes."""

    frame_slots: str
    """one of ``'d'``, ``'u'``, or ``'s'`` per slot of the frame"""
    special_symbols: str | None
    """one of ``'d'``, ``'u'``, or ``'f'`` per symbol of an ``'s'`` slot"""
    downlink_slot_indexes: tuple[int, ...]
    uplink_slot_indexes: tuple[int, ...]
    frame_by_symbol: str
    """one symbol code per symbol of the frame; one ``'d'`` per slot when the
    frame has an ``'s'`` slot and `special_symbols` is None"""


def _slot_symbols(slot: str, symbols_per_slot: int, special_symbols: str | None) -> str:
    if slot != 's':
        return symbols_per_slot * slot
    if special_symbols is None:
        raise ValueError("an 's' slot requires special_symbols")
    return special_symbols


@util.lru_cache()
def tdd_config_from_str(
    subcarrier_spacing: float,
    frame_slots: str | None,
    special_symbols: str | None = None,
    *,
    normal_cp: bool = True,
) -> NormalizedTDDSlotConfig:
    """return the normalized TDD slot layout of one 10 ms radio frame.

    Args:
        subcarrier_spacing: the subcarrier spacing (in Hz) that sets the slot count of
            the radio frame, 10 slots at 15 kHz
        frame_slots: one ``'d'``, ``'u'``, or ``'s'`` character per slot of the radio
            frame, or 1 character that sets every slot, in upper or lower case; None
            selects all downlink slots
        special_symbols: one ``'d'``, ``'u'``, or ``'f'`` character per OFDM symbol of
            an ``'s'`` slot, in upper or lower case; None selects a `frame_by_symbol`
            of one ``'d'`` per slot when `frame_slots` has an ``'s'`` slot
        normal_cp: True selects 14 OFDM symbols per ``'d'`` or ``'u'`` slot, False 12

    Raises:
        ValueError: if `frame_slots` has a length other than 1 or the slot count of
            the radio frame, if `frame_slots` has a character other than ``'d'``,
            ``'u'``, or ``'s'`` in upper or lower case, or if `special_symbols` has a
            character other than ``'d'``, ``'u'``, or ``'f'`` in upper or lower case
    """

    expect_slot_count = round(10 * subcarrier_spacing / 15e3)

    if frame_slots is None:
        frame_slots = expect_slot_count * 'd'
    elif len(frame_slots) == 1:
        frame_slots = expect_slot_count * frame_slots.lower()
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
        symbols_per_slot = SYMBOLS_PER_SLOT
    else:
        symbols_per_slot = 12

    downlink_slots = [i for i, s in enumerate(frame_slots) if s == 'd']
    uplink_slots = [i for i, s in enumerate(frame_slots) if s == 'u']

    if 's' not in frame_slots or special_symbols is not None:
        frame_by_symbol = ''.join(
            _slot_symbols(k, symbols_per_slot, special_symbols) for k in frame_slots
        )
    else:
        frame_by_symbol = 'd' * len(frame_slots)

    return NormalizedTDDSlotConfig(
        frame_slots=frame_slots,
        special_symbols=special_symbols,
        uplink_slot_indexes=tuple(uplink_slots),
        downlink_slot_indexes=tuple(downlink_slots),
        frame_by_symbol=frame_by_symbol,
    )


@register.coordinates(
    dtype='float32',
    standard_name='Cyclic sample lag',
    units='s',
    radio_context=specs.CellularContext,
)
def cyclic_sample_lag(
    capture: specs.Capture,
    spec: specs.CellularCyclicAutocorrelator,
    radio: specs.CellularContext,
) -> pd.Index:
    """lag of each autocorrelation sample, in steps of one sample at the capture
    `sample_rate`, spanning one OFDM symbol with cyclic prefix at the smallest
    candidate subcarrier spacing"""
    return _cyclic_sample_lags(capture, _subcarrier_spacing_tuple(spec, radio))


@specs.helpers.lru_cache_on_converted(specs.Capture)
def _cyclic_sample_lags(
    capture: specs.Capture, subcarrier_spacings: tuple[float, ...]
) -> pd.Index:
    max_len = _get_max_corr_size(capture, subcarrier_spacings=subcarrier_spacings)
    name = cyclic_sample_lag.__name__
    return pd.RangeIndex(0, max_len, name=name) / capture.sample_rate


@register.coordinates(
    dtype='float32',
    standard_name='Subcarrier spacing',
    units='Hz',
    radio_context=specs.CellularContext,
)
def candidate_subcarrier_spacing(
    capture: specs.Capture,
    spec: specs.CellularCyclicAutocorrelator,
    radio: specs.CellularContext,
) -> list[float]:
    """subcarrier spacing of each autocorrelation, in the order of
    `subcarrier_spacings`, or `radio.subcarrier_spacing` when None"""
    return list(_subcarrier_spacing_tuple(spec, radio))


@register.coordinates(dtype='str', standard_name='Link direction')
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
    spec: specs.CellularCyclicAutocorrelator, radio: specs.CellularContext
) -> tuple[float, ...]:
    if spec.subcarrier_spacings is None:
        return (radio.subcarrier_spacing,)
    if isinstance(spec.subcarrier_spacings, tuple):
        return spec.subcarrier_spacings
    return (spec.subcarrier_spacings,)


def validated_autocorrelation_lag_count(
    capture: specs.Capture,
    spec: specs.CellularCyclicAutocorrelator,
    radio: specs.CellularContext,
) -> int:
    """return the length of the `cyclic_sample_lag` axis.

    The candidate subcarrier spacings are `spec.subcarrier_spacings`, or
    `radio.subcarrier_spacing` when `spec.subcarrier_spacings` is None. The
    shortest OFDM symbol at each candidate has a sample count. The length is the
    maximum of those sample counts.

    Raises:
        ValueError: if `radio.frame_slots` has no downlink slot at a candidate
            subcarrier spacing, if `frame_range` selects every frame, is empty,
            or indexes a 10 ms radio frame outside the capture, or if `symbol_range`
            is empty or indexes outside the ``[-14, 13]`` OFDM symbols of a slot
        TypeError: if `frame_range` or `symbol_range` has a stop of None with a
            start other than 0
    """
    scs = _subcarrier_spacing_tuple(spec, radio)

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
    frame_size = round(capture.sample_rate * FRAME_PERIOD)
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
    coord_factories=[link_direction, candidate_subcarrier_spacing, cyclic_sample_lag],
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
    a copy of the IQ delayed by one DFT window of that spacing. A
    `subcarrier_spacings` of None selects the one spacing `radio.subcarrier_spacing`.
    The downlink slots and the uplink slots of `radio.frame_slots` are correlated
    separately. The output is the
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
    scs = _subcarrier_spacing_tuple(spec, radio)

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
    return _resource_power_bins(capture, spec, radio.subcarrier_spacing)


@specs.helpers.lru_cache_on_converted(specs.Capture)
def _resource_power_bins(
    capture: specs.Capture,
    spec: specs.CellularResourcePowerHistogram,
    subcarrier_spacing: float,
) -> tuple[np.ndarray, dict[str, typing.Any]]:
    bins = power.spec_power_bins(spec)

    sizing = spectrum.validated_spectrogram_sizing(
        capture, _resource_grid_spectrogram_spec(spec, subcarrier_spacing)
    )
    metadata = shared.bandwidth_attrs(
        sizing.noise_bandwidth,
        sw.units.DB_POWER,
        resolution_bandwidth=sizing.resolution_bandwidth,
    )
    return bins, metadata


def apply_mask(
    spectrogram: Array,
    freqs: Array,
    *,
    channel_bandwidth: float,
    tdd_config: NormalizedTDDSlotConfig,
    guard_left: float = 0,
    guard_right: float = 0,
    link_direction: str | tuple[str, ...] = ('downlink', 'uplink'),
) -> Array:
    """return `spectrogram` masked for each entry of `link_direction`.

    `spectrogram` is not modified.

    Args:
        spectrogram: shape (port, OFDM symbol, frequency), in linear power, with one
            STFT hop per OFDM symbol
        freqs: ascending baseband frequency (in Hz) of the last axis of
            `spectrogram`, in the array namespace of `spectrogram`
        channel_bandwidth: total width (in Hz) of the occupied channel about 0 Hz
        tdd_config: the slot layout of one radio frame, from `tdd_config_from_str`
        guard_left: width (in Hz) nulled at the low-frequency channel edge
        guard_right: width (in Hz) nulled at the high-frequency channel edge
        link_direction: ``'downlink'``, ``'uplink'``, or a tuple of these; one entry
            along the link direction axis of the output per element

    Returns:
        float array of shape (port, link direction, OFDM symbol, frequency), in linear
        power, with NaN in the guard bands and at the OFDM symbols of the other link
        directions; the array namespace follows `spectrogram`

    Raises:
        ValueError: if `link_direction` contains a value other than ``'downlink'``
            or ``'uplink'``
    """
    xp = sw.array_namespace(spectrogram)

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

    masks = xp.asarray(
        build_tdd_link_symbol_masks(
            tdd_config, link_direction=link_direction, count=spectrogram.shape[-2]
        )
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


def _link_symbol_code(direction: str) -> str:
    if direction == 'downlink':
        return 'd'
    if direction == 'uplink':
        return 'u'
    raise ValueError(f'unsupported link direction {direction!r}')


@util.lru_cache()
def build_tdd_link_symbol_masks(
    tdd_config: NormalizedTDDSlotConfig,
    *,
    link_direction: tuple[str, ...] = ('downlink', 'uplink'),
    count: int,
) -> np.ndarray:
    """return one mask over OFDM symbols for each TDD link direction.

    Args:
        tdd_config: the slot layout of one radio frame, from `tdd_config_from_str`
        link_direction: ``'downlink'`` or ``'uplink'`` for each row of the output
        count: the length of the last axis of the output, in OFDM symbols

    Returns:
        float32 numpy array of shape (len(`link_direction`), `count`), with 1 at the
        OFDM symbols of the link direction and NaN elsewhere

    Raises:
        ValueError: an entry of `link_direction` is neither ``'downlink'`` nor
            ``'uplink'``
    """
    out_shape = (len(link_direction), count)
    out = np.empty(out_shape, dtype='float32')
    for i, direction in enumerate(link_direction):
        code = _link_symbol_code(direction)
        single_mask = [
            1.0 if k == code else float('nan') for k in tdd_config.frame_by_symbol
        ]

        frame_count = ceil(count / len(single_mask))
        mask = (single_mask * frame_count)[:count]
        out[i] = np.asarray(mask)

    return out


def _get_integration_bandwidth(
    spec: specs.CellularResourcePowerHistogram, subcarrier_spacing: float
) -> float:
    if spec.average_rbs == 'half':
        return 6 * subcarrier_spacing
    elif spec.average_rbs:
        return 12 * subcarrier_spacing
    else:
        return subcarrier_spacing


@util.lru_cache()
def _resource_grid_spectrogram_spec(
    spec: specs.CellularResourcePowerHistogram, subcarrier_spacing: float
) -> specs.Spectrogram:
    """return the STFT spec with one bin per half-subcarrier and one hop per symbol"""
    return specs.Spectrogram(
        window=spec.window,
        lo_bandstop=spec.lo_bandstop,
        **symbol_stft_fields(
            subcarrier_spacing,
            _get_integration_bandwidth(spec, subcarrier_spacing),
            spec.cyclic_prefix,
        ),
    )


@dataclasses.dataclass(frozen=True)
class ResourceGridSizing:
    """the frame layout and STFT sizing of one capture under a resource grid spec."""

    tdd_config: NormalizedTDDSlotConfig
    """the slot layout of one radio frame for the cyclic prefix of the spec"""
    spectrogram: specs.Spectrogram
    """the STFT spec with one hop per OFDM symbol"""
    time_bin_averaging: typing.Optional[int]
    """STFT hops in one slot, or None when `average_slots` is False"""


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
        subcarrier_spacing=radio.subcarrier_spacing,
        frame_slots=radio.frame_slots,
        special_symbols=radio.special_symbols,
        normal_cp=spec.cyclic_prefix == 'normal',
    )

    spg_spec = _resource_grid_spectrogram_spec(spec, radio.subcarrier_spacing)
    sizing = spectrum.validated_spectrogram_sizing(capture, spg_spec)

    slot_period = sw.comms_5gnr.slot_period(radio.subcarrier_spacing)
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
            f'(subcarrier_spacing: {radio.subcarrier_spacing}, '
            f'sample_rate: {capture.sample_rate}, '
            f'slot_period: {slot_period}, '
            f'hop_period: {sizing.hop_period})'
        )

    return ResourceGridSizing(
        tdd_config=tdd_config,
        spectrogram=spg_spec,
        time_bin_averaging=time_bin_averaging,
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
          * `noise_bandwidth`: `radio.subcarrier_spacing` (in Hz), times 6 when `average_rbs`
            is ``'half'`` and times 12 when True
          * `resolution_bandwidth`: equivalent noise bandwidth (in Hz) of the nonzero
            samples of `window`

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
        link_direction=link_direction,
        channel_bandwidth=capture.analysis_bandwidth,
        tdd_config=sizing.tdd_config,
        guard_left=radio.guard_bandwidth_lower,
        guard_right=radio.guard_bandwidth_upper,
    )

    # masking precedes the slot average. A slot that mixes link directions then
    # averages to nan instead of a blend of the two.
    if sizing.time_bin_averaging is not None:
        masked_spgs = sw.binned_mean(
            masked_spgs, sizing.time_bin_averaging, axis=2, fft=False
        )

    masked_spgs = sw.powtodB(masked_spgs, overwrite_x=True)
    bin_edges = power.spec_power_histogram_bin_edges(spec, xp=xp)

    flat_shape = masked_spgs.shape[:2] + (-1,)
    counts, _ = sw.histogram_last_axis(masked_spgs.reshape(flat_shape), bin_edges)

    norm = xp.sum(counts, axis=(1, 2), keepdims=True)
    norm[norm == 0] = 1
    data = counts / norm

    return data, metadata


# %% the general measurements at the subcarrier spacing of a cellular capture
@register.remap(
    specs.CellularSpectrogram,
    base=spectrum.spectrogram,
    radio_context=specs.CellularContext,
)
def cellular_spectrogram(
    spec: specs.CellularSpectrogram, radio: specs.CellularContext
) -> specs.Spectrogram:
    """return the `Spectrogram` spec built from `spec` at `radio.subcarrier_spacing`."""
    scs = radio.subcarrier_spacing
    # a resource block is 12 subcarriers (3GPP TS 38.211 §4.4.4.1)
    return specs.Spectrogram.from_spec(spec, **symbol_stft_fields(scs, 12 * scs))


@register.remap(
    specs.CellularPowerSpectralDensity,
    base=spectrum.power_spectral_density,
    radio_context=specs.CellularContext,
)
def cellular_power_spectral_density(
    spec: specs.CellularPowerSpectralDensity, radio: specs.CellularContext
) -> specs.PowerSpectralDensity:
    """return the `PowerSpectralDensity` spec built from `spec` at `radio.subcarrier_spacing`."""
    scs = radio.subcarrier_spacing
    return specs.PowerSpectralDensity.from_spec(spec, **symbol_stft_fields(scs, scs))


@register.remap(
    specs.CellularCyclicChannelPower,
    base=power.cyclic_channel_power,
    radio_context=specs.CellularContext,
)
def cellular_cyclic_channel_power(
    spec: specs.CellularCyclicChannelPower, radio: specs.CellularContext
) -> specs.CyclicChannelPower:
    """return the `CyclicChannelPower` spec built from `spec` at `radio.subcarrier_spacing`."""
    return specs.CyclicChannelPower.from_spec(
        spec,
        cyclic_period=FRAME_PERIOD,
        detector_period=symbol_period(radio.subcarrier_spacing),
    )


@register.remap(
    specs.CellularChannelPowerTimeSeries,
    base=power.channel_power_time_series,
    radio_context=specs.CellularContext,
)
def cellular_channel_power_time_series(
    spec: specs.CellularChannelPowerTimeSeries, radio: specs.CellularContext
) -> specs.ChannelPowerTimeSeries:
    """return the `ChannelPowerTimeSeries` spec with the field values in `spec`.

    A `detector_period` of None in `spec` selects one OFDM symbol period for a
    subcarrier spacing of `radio.subcarrier_spacing`.
    """
    detector_period = spec.detector_period
    if detector_period is None:
        detector_period = symbol_period(radio.subcarrier_spacing)
    return specs.ChannelPowerTimeSeries.from_spec(spec, detector_period=detector_period)


@register.remap(
    specs.CellularChannelPowerHistogram,
    base=power.channel_power_histogram,
    radio_context=specs.CellularContext,
)
def cellular_channel_power_histogram(
    spec: specs.CellularChannelPowerHistogram, radio: specs.CellularContext
) -> specs.ChannelPowerHistogram:
    """return the `ChannelPowerHistogram` spec with the field values in `spec`.

    A `detector_period` of None in `spec` selects one OFDM symbol period for a
    subcarrier spacing of `radio.subcarrier_spacing`.
    """
    detector_period = spec.detector_period
    if detector_period is None:
        detector_period = symbol_period(radio.subcarrier_spacing)
    return specs.ChannelPowerHistogram.from_spec(spec, detector_period=detector_period)
