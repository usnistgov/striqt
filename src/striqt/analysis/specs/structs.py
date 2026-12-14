"""data structures that specify waveform characteristics"""

from __future__ import annotations as __

import fractions
import typing
from math import inf
from typing import TYPE_CHECKING, Optional, Union

import msgspec
from typing_extensions import Self

import striqt.waveform as sw

from . import helpers, types

_TS = typing.TypeVar('_TS', bound='SpecBase')

# msgspec.structs.replace only calls __post_init__ from 0.21, and 0.21
# dropped Python 3.9
_REPLACE_RUNS_POST_INIT = tuple(int(s) for s in msgspec.__version__.split('.')[:2]) >= (
    0,
    21,
)


class SpecBase(
    msgspec.Struct,
    kw_only=True,
    frozen=True,
    forbid_unknown_fields=True,
    cache_hash=True,
):
    """the base of every spec struct.

    An instance is a frozen, keyword-only `msgspec.Struct` that rejects unknown
    fields. Construction converts list and dict field values to tuple and
    `frozendict`. An instance round-trips through `to_dict` and `from_dict`
    unchanged.
    """

    def replace(self, **attrs) -> Self:
        """return a copy of `self` with the field values in `attrs`.

        Args:
            **attrs: field values, keyed by field name

        Returns:
            `self` when `attrs` is empty; otherwise a copy rebuilt through `validate`

        Raises:
            msgspec.ValidationError: when a value does not satisfy the annotated type
                or constraints of the field
        """
        if len(attrs) == 0:
            return self
        new = msgspec.structs.replace(self, **attrs)
        if not _REPLACE_RUNS_POST_INIT:
            new.__post_init__()
        return new.validate()

    def to_dict(self, unfreeze: bool = False, allow_tuple_keys: bool = True) -> dict:
        """return the field values of `self` as a dict of builtin values.

        Args:
            unfreeze: True converts nested tuple and `frozendict` values to list and
                dict
            allow_tuple_keys: False renders tuple dict keys as JSON array strings

        Returns:
            a dict keyed by field name; `fractions.Fraction` values are strings and
            `frozendict` values are dicts
        """
        if allow_tuple_keys:
            enc_hook = helpers._enc_hook
        else:
            enc_hook = helpers._enc_hook_no_tuple_keys

        map = msgspec.to_builtins(self, enc_hook=enc_hook)

        if unfreeze:
            depths = helpers.inspect_freeze_depths(type(self))
            for name, depth in depths.items():
                map[name] = helpers.unfreeze(map[name], depth)

        return map

    @classmethod
    def from_dict(cls, d: dict | helpers.frozendict) -> Self:
        """return an instance of `cls` converted from the field values in `d`.

        Args:
            d: field values keyed by name; a float for a `fractions.Fraction` field
                converts to the fraction of its decimal representation

        Raises:
            msgspec.ValidationError: when a required field is missing, a key is not a
                field, or a value does not convert to the annotated type
        """
        return helpers.convert_dict(d, type=cls)

    @classmethod
    def from_spec(cls, other: SpecBase) -> Self:
        return helpers.convert_spec(other, type=cls)

    def validate(self) -> Self:
        """return an equal instance rebuilt through `to_dict` and `from_dict`.

        Raises:
            msgspec.ValidationError: when a field value does not satisfy the annotated
                type or constraints
        """
        return _validate(self)

    def __post_init__(self):
        for name in helpers.inspect_freeze_depths(type(self)):
            v = getattr(self, name)
            if isinstance(v, (tuple, dict, list, helpers.frozendict)):
                # freeze converts every level, because a value annotated `Any` can
                # hold containers below the depth from inspect_freeze_depths
                frozen = helpers.freeze(v)
                msgspec.structs.force_setattr(self, name, frozen)


@sw.util.lru_cache(1024)
def _validate(spec: _TS) -> _TS:
    return spec.from_dict(spec.to_dict())


class Capture(SpecBase, kw_only=True, frozen=True):
    """bare minimum information about an IQ acquisition"""

    # acquisition
    duration: types.Duration = 0.1
    sample_rate: types.SampleRate = 15.36e6
    analysis_bandwidth: types.AnalysisBandwidth = inf

    def __post_init__(self):
        from ..lib import util

        super().__post_init__()

        if not util.isroundmod(self.duration * self.sample_rate, 1):
            raise ValueError(
                f'duration {self.duration!r} is not an integer multiple of sample period'
            )


class RadioContext(SpecBase, kw_only=True, frozen=True):
    """the radio settings of an acquisition, each None when not known."""

    center_frequency: Union[types.CenterFrequency, None] = None
    trigger_strobe: Union[types.TriggerStrobe, None] = None


class AnalysisFilter(SpecBase, kw_only=True, frozen=True):
    """the overlap-add filter and resampler design applied to the IQ of a capture.

    `nfft` is the block size (in samples) of the filter and `nfft_out` the block size
    of its output, so a `nfft_out` other than `nfft` resamples by ``nfft_out / nfft``
    and None selects `nfft`. `window` and `nfft` set the transition band of the
    filter.
    """

    nfft: int = 8192
    window: types.WindowType = 'hamming'
    nfft_out: int | None = None


class FilteredCapture(Capture, kw_only=True, frozen=True):
    """a `Capture` with the overlap-add filter and resampler design of its IQ."""

    # filtering and resampling
    analysis_filter: AnalysisFilter = msgspec.field(default_factory=AnalysisFilter)


class Analysis(SpecBase, kw_only=True, frozen=True):
    """the base of every measurement spec.

    The fields of a subclass are the keyword arguments of one measurement.
    """


class ErrorBound(SpecBase, kw_only=True, frozen=True):
    """an error bound on the elements of one output.

    `rms` bounds the error over all elements and `peak` the error at any one
    element, both in the units of the `Tolerance` field.
    """

    rms: float
    peak: float


class Tolerance(SpecBase, kw_only=True, frozen=True):
    """the roundoff error budget of one measurement output.

    The budget depends on the capture and the spec alone, not on the output
    values. Elements more than `off_peak_dBc.peak` below the peak are not bounded.
    The peak is the matched-filter bin of the matched input, e.g., the FFT bin at
    the frequency of a tone or the detector sample at the time of an impulse.
    """

    units: typing.Annotated[
        str, helpers.Meta("units of `on_peak`: 'dB', or the linear units of the output")
    ]
    rtol: typing.Annotated[
        float, helpers.Meta('relative error bound on each output value, as a ratio')
    ]
    on_peak: typing.Annotated[
        ErrorBound,
        helpers.Meta(
            'absolute error bound, in `units`, on the elements at the peak of the '
            'output'
        ),
    ]
    off_peak_dBc: typing.Annotated[
        Union[ErrorBound, None],
        helpers.Meta(
            'levels below the output peak, as negative values, at which the rms and '
            'the worst-case amplitude errors equal the amplitude of the element, or '
            'None to apply `on_peak` to every element',
            'dBc',
        ),
    ] = None


class AnalysisGroup(SpecBase, kw_only=True, frozen=True):
    """base class for a defining set of Analysis specs"""


# %% Spectral analysis
class STFTBase(Analysis, kw_only=True, frozen=True, dict=True):
    """the spec of the frequency grid and the hop period of an STFT."""

    frequency_resolution: float
    fractional_overlap: fractions.Fraction = 0  # ty: ignore[invalid-assignment]
    window_fill: fractions.Fraction = 1  # ty: ignore[invalid-assignment]
    integration_bandwidth: typing.Optional[float] = None


class STFTSettings(SpecBase, kw_only=True, frozen=True):
    """the spec of the taper and the frequency span of an STFT."""

    window: types.WindowType
    trim_stopband: bool = True
    lo_bandstop: Union[types.LOBandstop, None] = None


# msgspec rejects 2 bases that both declare fields, so each `_*Fields` class is
# composed at run time, and the class statement is read only by the type checker
if TYPE_CHECKING:

    class _FrequencyAnalysisFields(
        STFTBase, STFTSettings, kw_only=True, frozen=True
    ): ...

else:
    _FrequencyAnalysisFields = helpers.compose(STFTBase, STFTSettings)


class FrequencyAnalysisSpecBase(_FrequencyAnalysisFields, kw_only=True, frozen=True):
    """the STFT settings shared by the spectrum measurements.

    The FFT size is the capture `sample_rate` divided by `frequency_resolution`,
    and the quotient must be a whole number. `fractional_overlap` is the overlap of
    consecutive windows and `window_fill` the nonzero part of each window, both as
    fractions of that size. `integration_bandwidth` is the width of the adjacent
    bins summed after the FFT, a multiple of `frequency_resolution`, or None for no
    summing. `trim_stopband` True limits the frequency axis to the
    `analysis_bandwidth` of the capture when that bandwidth is finite.
    """


class SpectrogramSettings(STFTSettings, kw_only=True, frozen=True):
    """the fields of `Spectrogram` other than those of `STFTBase`."""

    time_aperture: typing.Optional[float] = None


if TYPE_CHECKING:

    class _SpectrogramFields(
        FrequencyAnalysisSpecBase, SpectrogramSettings, kw_only=True, frozen=True
    ): ...

else:
    _SpectrogramFields = helpers.compose(FrequencyAnalysisSpecBase, SpectrogramSettings)


class Spectrogram(_SpectrogramFields, kw_only=True, frozen=True):
    """the keyword block of `spectrogram`.

    The time step is the hop period set by `fractional_overlap` and
    `frequency_resolution` when `time_aperture` is None. Otherwise, `time_aperture`
    (in s) is the time step and must be a whole multiple of the hop period set by
    `fractional_overlap` and `frequency_resolution`. Each value is the average power
    of the STFT windows in one time step.
    """


class PowerSpectralDensitySettings(STFTSettings, kw_only=True, frozen=True):
    """the fields of `PowerSpectralDensity` other than those of `STFTBase`."""

    time_statistic: tuple[Union[str, float], ...] = ('mean',)


if TYPE_CHECKING:

    class _PowerSpectralDensityFields(
        FrequencyAnalysisSpecBase,
        PowerSpectralDensitySettings,
        kw_only=True,
        frozen=True,
    ): ...

else:
    _PowerSpectralDensityFields = helpers.compose(
        FrequencyAnalysisSpecBase, PowerSpectralDensitySettings
    )


class PowerSpectralDensity(_PowerSpectralDensityFields, kw_only=True, frozen=True):
    """the keyword block of `power_spectral_density`.

    The STFT fields are those of `FrequencyAnalysisSpecBase`. `power_spectral_density`
    reduces the spectrogram of those fields over time once per entry of
    `time_statistic`, so the output holds one trace per entry. ``'mean'`` is the
    Welch estimate, and a float in ``[0, 1]`` a quantile.
    """


class SpectrogramHistogram(
    Spectrogram,
    kw_only=True,
    frozen=True,
):
    """the keyword block of `spectrogram_histogram`.

    The STFT fields are those of `Spectrogram`, including `time_aperture`.
    `power_low`, `power_high`, and `power_resolution` set the bin edges of the
    histogram over the spectrogram pixels, with ``-inf`` and ``inf`` bins for the
    pixels outside that range.
    """

    power_low: types.PowerBinMin
    power_high: types.PowerBinMax
    power_resolution: types.PowerBinStep


class SpectrogramHistogramRatio(
    SpectrogramHistogram,
    kw_only=True,
    frozen=True,
):
    """the keyword block of `spectrogram_ratio_histogram`.

    The fields are those of `SpectrogramHistogram`, and `power_low`, `power_high`,
    and `power_resolution` set the bin edges of the histogram of the pixel-by-pixel
    ratio (in dB) of the spectrograms of the 2 ports, rather than of the pixel power.
    """


# %% Cellular 5G NR synchronization
class SSBBase(Analysis, kw_only=True, frozen=True):
    """the numerology and the band of a 5G NR synchronization signal block."""

    subcarrier_spacing: types.CellularSubcarrierSpacing
    sample_rate: float = 15.36e6 / 2
    frequency_offset: float = 0


class Cellular5GNRSSBSpectrogramSettings(SpecBase, kw_only=True, frozen=True):
    """the fields of `Cellular5GNRSSBSpectrogram` other than those of `SSBBase`."""

    discovery_periodicity: float = 20e-3
    max_block_count: typing.Optional[int] = None
    window: types.WindowType = 'blackmanharris'
    lo_bandstop: Union[types.LOBandstop, None] = None


if TYPE_CHECKING:

    class _Cellular5GNRSSBSpectrogramFields(
        SSBBase, Cellular5GNRSSBSpectrogramSettings, kw_only=True, frozen=True
    ): ...

else:
    _Cellular5GNRSSBSpectrogramFields = helpers.compose(
        SSBBase, Cellular5GNRSSBSpectrogramSettings
    )


class Cellular5GNRSSBSpectrogram(
    _Cellular5GNRSSBSpectrogramFields, kw_only=True, frozen=True
):
    """the keyword block of `cellular_5g_ssb_spectrogram`.

    The spectrogram is evaluated for one burst set per `discovery_periodicity` (in
    s) in the capture, across the band of width `sample_rate` (in Hz) centered at
    `frequency_offset` (in Hz from the capture center). `frequency_offset` must be a
    multiple of `subcarrier_spacing`.
    """


class SSBCorrelatorBase(SSBBase, kw_only=True, frozen=True):
    """the numerology, the band, and the lag span of a 5G NR SSB correlation."""

    symbol_indexes: types.CellSSBSymbolIndexes = 'auto'
    max_lag_symbols: Union[types.MaxLagSymbols, None] = None


class SSBCorrelationSettings(SpecBase, kw_only=True, frozen=True):
    """the fields shared by the 5G NR PSS and SSS correlation and sync keyword blocks,
    other than those of `SSBCorrelatorBase`.
    """

    discovery_periodicity: float = 20e-3
    shared_spectrum: bool = False
    delay: float = 0


if TYPE_CHECKING:

    class _Cellular5GNRSSBCorrelatorFields(
        SSBCorrelatorBase,
        SSBCorrelationSettings,
        RadioContext,
        kw_only=True,
        frozen=True,
    ): ...

else:
    _Cellular5GNRSSBCorrelatorFields = helpers.compose(
        SSBCorrelatorBase, SSBCorrelationSettings, RadioContext
    )


class _Cellular5GNRSSBCorrelator(
    _Cellular5GNRSSBCorrelatorFields, kw_only=True, frozen=True
):
    """the fields shared by the 5G NR PSS and SSS correlation and sync keyword blocks.

    The band at `frequency_offset` (in Hz from the capture center) is shifted to
    baseband and resampled to `sample_rate` (in S/s). The correlation covers one
    block per `discovery_periodicity` (in s) of the capture, and the lags of each
    block start at `delay` (in s), a whole number of samples at `sample_rate`. With
    `symbol_indexes` set to ``'auto'``, `shared_spectrum` True selects the
    shared-spectrum candidate blocks of SSB case A or C (3GPP TS 38.213 §4.1).
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if not sw.arrays.isroundmod(self.delay * self.sample_rate, 1):
            raise msgspec.ValidationError('delay * sample_rate must be an integer')


class Cellular5GNRSSBCorrelatorSettings(
    SSBCorrelationSettings, kw_only=True, frozen=True
):
    """the fields of the PSS and SSS correlators other than those of `SSBCorrelatorBase`."""

    max_block_count: typing.Optional[int] = 1


if TYPE_CHECKING:

    class _Cellular5GNRSSBBlockCorrelatorFields(
        _Cellular5GNRSSBCorrelator,
        Cellular5GNRSSBCorrelatorSettings,
        kw_only=True,
        frozen=True,
    ): ...

else:
    _Cellular5GNRSSBBlockCorrelatorFields = helpers.compose(
        _Cellular5GNRSSBCorrelator, Cellular5GNRSSBCorrelatorSettings
    )


class Cellular5GNRPSSCorrelator(
    _Cellular5GNRSSBBlockCorrelatorFields, kw_only=True, frozen=True
):
    """the keyword block of `cellular_5g_pss_correlation`.

    The band at `frequency_offset` is shifted to baseband and resampled to
    `sample_rate`, and ``delay * sample_rate`` must be a whole number. With
    `symbol_indexes` set to ``'auto'``, the SSB case (3GPP TS 38.213 §4.1) is
    determined by `subcarrier_spacing`, `shared_spectrum`, and the capture center
    frequency, and a `max_lag_symbols` of None selects a lag span of 4 symbols, or 5
    when the candidate blocks of the case are 5 or more symbols apart. The output
    holds one block per `discovery_periodicity` in the capture up to
    `max_block_count`, or every block when that count is None.
    """

    # `Cellular5GNRSSSCorrelator` has the same fields, but the registry requires a
    # unique spec type for each measurement


class Cellular5GNRSSSCorrelator(
    _Cellular5GNRSSBBlockCorrelatorFields, kw_only=True, frozen=True
):
    """the keyword block of `cellular_5g_sss_correlation`.

    The band at `frequency_offset` is shifted to baseband and resampled to
    `sample_rate`, and ``delay * sample_rate`` must be a whole number. With
    `symbol_indexes` set to ``'auto'``, the SSS symbol of each block in the SSB case
    (3GPP TS 38.213 §4.1) is determined by `subcarrier_spacing`, `shared_spectrum`,
    and the capture center frequency, and a `max_lag_symbols` of None selects a lag
    span of 4 symbols, or 5 when the candidate blocks of the case are 5 or more
    symbols apart. The output holds one block per `discovery_periodicity` in the
    capture up to `max_block_count`, or every block when that count is None.
    """


class Cellular5GNRSSBSyncSettings(SSBCorrelationSettings, kw_only=True, frozen=True):
    """the fields of the PSS and SSS sync other than those of `SSBCorrelatorBase` and `window_fill`."""

    per_port: types.PerPortSync = False
    max_beams: Union[types.MaxBeams, None] = None


if TYPE_CHECKING:

    class _Cellular5GNRSSBSyncFields(
        _Cellular5GNRSSBCorrelator,
        Cellular5GNRSSBSyncSettings,
        kw_only=True,
        frozen=True,
    ): ...

else:
    _Cellular5GNRSSBSyncFields = helpers.compose(
        _Cellular5GNRSSBCorrelator, Cellular5GNRSSBSyncSettings
    )


class _Cellular5GNRSSBSync(_Cellular5GNRSSBSyncFields, frozen=True, kw_only=True):
    window_fill: types.WindowFill = 1


class Cellular5GNPSSSync(_Cellular5GNRSSBSync, kw_only=True, frozen=True):
    """the keyword block of the `cellular_5g_pss_sync` measurement and signal trigger.

    The correlator fields are those of `Cellular5GNRPSSCorrelator` without
    `max_block_count`, so the correlation includes every block in the capture. The
    peak search averages the correlation power over the first `max_beams` candidate
    blocks of the burst set, or every candidate block when None, and over the ports
    when `per_port` is False, then weights the lags of each OFDM symbol by a taper
    that spans `window_fill` of one OFDM symbol period.
    """

    # same as SSS, but the registry requires unique spec types


class Cellular5GNSSSSync(_Cellular5GNRSSBSync, kw_only=True, frozen=True):
    """the keyword block of the `cellular_5g_sss_sync` measurement and signal trigger.

    The correlator fields are those of `Cellular5GNRSSSCorrelator` without
    `max_block_count`, so the correlation includes every block in the capture. The
    peak search averages the correlation power over the first `max_beams` candidate
    blocks of the burst set, or every candidate block when None, and over the ports
    when `per_port` is False, then weights the lags of each OFDM symbol by a taper
    that spans `window_fill` of one OFDM symbol period.
    """


# %% Cellular resource grid
def _validate_range(
    name: str, value: int | tuple[int, int | None], path: tuple[str, ...] = ()
) -> None:
    if not isinstance(value, tuple):
        return
    start, stop = value
    if stop is None:
        if start > 0:
            raise helpers.SpecValidationError(
                'Expected an end value, since `start` is greater than 0',
                path + (f'.{name}',),
            )
        return
    if stop < start:
        raise helpers.SpecValidationError(
            'Expected an end value at or after `start`', path + (f'.{name}',)
        )


class CellularCyclicAutocorrelatorBase(Analysis, kw_only=True, frozen=True):
    """the fields of `CellularCyclicAutocorrelator` other than those of
    `CellularCyclicAutocorrelatorSettings`.
    """

    subcarrier_spacings: types.CellularSubcarrierSpacingTuple = (15e3, 30e3, 60e3)
    frame_slots: types.CellularFrame = None
    generation: typing.Literal['4G', '5G'] = '5G'


class CellularCyclicAutocorrelatorSettings(SpecBase, kw_only=True, frozen=True):
    """the fields of `CellularCyclicAutocorrelator` other than those of `CellularCyclicAutocorrelatorBase`."""

    frame_range: Union[int, tuple[int, int]] = (0, 1)
    symbol_range: Union[int, tuple[int, Union[int, None]]] = (0, None)


if TYPE_CHECKING:

    class _CellularCyclicAutocorrelatorFields(
        CellularCyclicAutocorrelatorBase,
        CellularCyclicAutocorrelatorSettings,
        kw_only=True,
        frozen=True,
    ): ...

else:
    _CellularCyclicAutocorrelatorFields = helpers.compose(
        CellularCyclicAutocorrelatorBase, CellularCyclicAutocorrelatorSettings
    )


class CellularCyclicAutocorrelator(
    _CellularCyclicAutocorrelatorFields, kw_only=True, frozen=True
):
    """the keyword block of `cellular_cyclic_autocorrelation`.

    `frame_range` and `symbol_range` are a count of indexes from 0 or a
    ``(start, stop)`` pair as for the Python builtin `range`, and must select at least
    one 10 ms frame inside the capture and at least one symbol in ``[-14, 13]``.
    `generation` and `subcarrier_spacings` select the OFDM numerologies correlated,
    one symbol lag per spacing, and `frame_slots` must hold a downlink slot at each
    spacing, where None fills the frame with downlink.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_range('frame_range', self.frame_range)
        _validate_range('symbol_range', self.symbol_range)


class CellularResourcePowerHistogramBase(
    Analysis, kw_only=True, frozen=True, dict=True
):
    """the fields of `CellularResourcePowerHistogram` other than those of
    `CellularResourcePowerHistogramSettings`.
    """

    subcarrier_spacing: types.CellularSubcarrierSpacing
    guard_bandwidths: types.GuardBandwidths = (0, 0)
    frame_slots: types.CellularFrame = None
    special_symbols: types.CellularSpecialSymbols = None


class CellularResourcePowerHistogramSettings(SpecBase, kw_only=True, frozen=True):
    """the fields of `CellularResourcePowerHistogram` other than those of `CellularResourcePowerHistogramBase`."""

    window: types.WindowType
    power_low: types.PowerBinMin
    power_high: types.PowerBinMax
    power_resolution: types.PowerBinStep
    average_rbs: types.CellularAverageRBs = False
    average_slots: types.CellularAverageSlots = False
    cyclic_prefix: types.CellularCyclicPrefix = 'normal'
    lo_bandstop: Union[types.LOBandstop, None] = None


if TYPE_CHECKING:

    class _CellularResourcePowerHistogramFields(
        CellularResourcePowerHistogramBase,
        CellularResourcePowerHistogramSettings,
        kw_only=True,
        frozen=True,
    ): ...

else:
    _CellularResourcePowerHistogramFields = helpers.compose(
        CellularResourcePowerHistogramBase, CellularResourcePowerHistogramSettings
    )


class CellularResourcePowerHistogram(
    _CellularResourcePowerHistogramFields, kw_only=True, frozen=True
):
    """the keyword block of `cellular_resource_power_histogram`.

    `subcarrier_spacing` and `cyclic_prefix` set the resource grid of the STFT: one
    bin per subcarrier, or per 6 or 12 subcarriers when `average_rbs` is ``'half'``
    or True, and one hop of `window` per OFDM symbol. The symbols are split into
    downlink and uplink by `frame_slots`, where None fills the frame with downlink
    and an ``'s'`` slot requires `special_symbols`. With `average_slots`, the power
    is averaged over each slot, which must span a whole number of hops, and
    `power_low`, `power_high`, and `power_resolution` set the bin edges of the
    histogram of the grid elements outside the `guard_bandwidths`.
    """


# %% Channel power
class DetectorBase(Analysis, kw_only=True, frozen=True):
    """the base of the channel power measurement specs."""

    detector_period: types.DetectorPeriod


class ChannelPowerTimeSeriesSettings(SpecBase, kw_only=True, frozen=True):
    """the fields of `ChannelPowerTimeSeries` other than those of `DetectorBase`."""

    power_detectors: types.PowerDetectors = ('rms', 'peak')


if TYPE_CHECKING:

    class _ChannelPowerTimeSeriesFields(
        DetectorBase, ChannelPowerTimeSeriesSettings, kw_only=True, frozen=True
    ): ...

else:
    _ChannelPowerTimeSeriesFields = helpers.compose(
        DetectorBase, ChannelPowerTimeSeriesSettings
    )


class ChannelPowerTimeSeries(_ChannelPowerTimeSeriesFields, kw_only=True, frozen=True):
    """the keyword block of `channel_power_time_series`"""


class ChannelPowerHistogramSettings(
    ChannelPowerTimeSeriesSettings, kw_only=True, frozen=True
):
    """the fields of `ChannelPowerHistogram` other than those of `DetectorBase`."""

    power_low: types.PowerBinMin
    power_high: types.PowerBinMax
    power_resolution: types.PowerBinStep


if TYPE_CHECKING:

    class _ChannelPowerHistogramFields(
        ChannelPowerTimeSeries,
        ChannelPowerHistogramSettings,
        kw_only=True,
        frozen=True,
    ): ...

else:
    _ChannelPowerHistogramFields = helpers.compose(
        ChannelPowerTimeSeries, ChannelPowerHistogramSettings
    )


class ChannelPowerHistogram(_ChannelPowerHistogramFields, kw_only=True, frozen=True):
    """the keyword block of `channel_power_histogram`.

    `detector_period` and `power_detectors` are those of `channel_power_time_series`,
    and `power_low`, `power_high`, and `power_resolution` set the bin edges of the
    histogram of those readings, with ``-inf`` and ``inf`` bins for the readings
    outside that range.
    """


class CyclicChannelPowerBase(DetectorBase, kw_only=True, frozen=True):
    """the fields of `CyclicChannelPower` other than those of `CyclicChannelPowerSettings`."""

    cyclic_period: types.CyclicPeriod


class CyclicChannelPowerSettings(SpecBase, kw_only=True, frozen=True):
    """the fields of `CyclicChannelPower` other than those of `CyclicChannelPowerBase`."""

    power_detectors: types.PowerDetectors = ('rms', 'peak')
    cyclic_statistics: types.CyclicStatistics = ('min', 'mean', 'max')


if TYPE_CHECKING:

    class _CyclicChannelPowerFields(
        CyclicChannelPowerBase, CyclicChannelPowerSettings, kw_only=True, frozen=True
    ): ...

else:
    _CyclicChannelPowerFields = helpers.compose(
        CyclicChannelPowerBase, CyclicChannelPowerSettings
    )


class CyclicChannelPower(_CyclicChannelPowerFields, kw_only=True, frozen=True):
    """the keyword block of `cyclic_channel_power`.

    `detector_period` must be a whole number of samples at the capture `sample_rate`,
    `cyclic_period` a whole number of detector periods, and the capture `duration` a
    whole number of cycles. `cyclic_channel_power` returns one trace of
    ``cyclic_period / detector_period`` lags for each pair of an entry of
    `power_detectors` and an entry of `cyclic_statistics`, so the trace length does
    not depend on the capture `duration`.
    """


# %% Waveforms
class IQWaveform(
    Analysis,
    kw_only=True,
    frozen=True,
):
    """the keyword block of `iq_waveform`.

    The returned samples run from `start_time_sec` to `stop_time_sec`, in s from the
    start of the capture and truncated to a whole sample at the capture
    `sample_rate`. A bound of None selects the start or the end of the capture, and
    a bound outside the capture is clamped to the capture.
    """

    start_time_sec: typing.Optional[float] = None
    stop_time_sec: typing.Optional[float] = None
    resolution_margin: types.ResolutionMargin = 20


class BuiltinAnalyses(AnalysisGroup, kw_only=True, frozen=True, omit_defaults=True):
    """the ``analysis:`` block of a sweep: one optional field per registered measurement.

    Each field is set to the spec of the measurement with the name of the field, or
    to ``None`` when that measurement is not evaluated. `to_dict` omits the ``None``
    fields.
    """

    channel_power_time_series: Optional[ChannelPowerTimeSeries] = None
    channel_power_histogram: Optional[ChannelPowerHistogram] = None
    cyclic_channel_power: Optional[CyclicChannelPower] = None
    spectrogram: Optional[Spectrogram] = None
    power_spectral_density: Optional[PowerSpectralDensity] = None
    spectrogram_histogram: Optional[SpectrogramHistogram] = None
    spectrogram_ratio_histogram: Optional[SpectrogramHistogramRatio] = None
    cellular_5g_pss_sync: Optional[Cellular5GNPSSSync] = None
    cellular_5g_pss_correlation: Optional[Cellular5GNRPSSCorrelator] = None
    cellular_5g_sss_sync: Optional[Cellular5GNSSSSync] = None
    cellular_5g_sss_correlation: Optional[Cellular5GNRSSSCorrelator] = None
    cellular_5g_ssb_spectrogram: Optional[Cellular5GNRSSBSpectrogram] = None
    cellular_cyclic_autocorrelation: Optional[CellularCyclicAutocorrelator] = None
    cellular_resource_power_histogram: Optional[CellularResourcePowerHistogram] = None
    iq_waveform: Optional[IQWaveform] = None


class BuiltinTriggers(AnalysisGroup, kw_only=True, frozen=True, omit_defaults=True):
    """the struct form of the ``signal_trigger:`` field of a source.

    The struct has one optional field per trigger, but exactly one field is set.
    The value of the set field is the spec of the trigger measurement with the name
    of the field. The ``analysis:`` block need not enable that measurement.
    """

    cellular_5g_pss_sync: Optional[Cellular5GNPSSSync] = None
    cellular_5g_sss_sync: Optional[Cellular5GNSSSSync] = None


# %% Cellular sweeps
class CellularChannelPowerTimeSeriesSettings(
    ChannelPowerTimeSeriesSettings, kw_only=True, frozen=True
):
    """the `ChannelPowerTimeSeries` settings of a `Cellular5GNRAnalysis`."""

    detector_period: Optional[types.DetectorPeriod] = None


class CellularChannelPowerHistogramSettings(
    ChannelPowerHistogramSettings, kw_only=True, frozen=True
):
    """the `ChannelPowerHistogram` settings of a `Cellular5GNRAnalysis`."""

    detector_period: Optional[types.DetectorPeriod] = None


class Cellular5GNRAnalysis(SpecBase, frozen=True, kw_only=True):
    """the settings of each measurement in a sweep over 5G NR channels.

    The measurement with the name of a field is disabled when the value of the field
    is None.
    """

    spectrogram: Optional[SpectrogramSettings] = None
    power_spectral_density: Optional[PowerSpectralDensitySettings] = None
    cellular_resource_power_histogram: Optional[
        CellularResourcePowerHistogramSettings
    ] = None
    cellular_5g_pss_correlation: Optional[Cellular5GNRSSBCorrelatorSettings] = None
    cellular_5g_pss_sync: Optional[Cellular5GNRSSBSyncSettings] = None
    cellular_5g_ssb_spectrogram: Optional[Cellular5GNRSSBSpectrogramSettings] = None
    cyclic_channel_power: Optional[CyclicChannelPowerSettings] = None
    channel_power_time_series: Optional[CellularChannelPowerTimeSeriesSettings] = None
    channel_power_histogram: Optional[CellularChannelPowerHistogramSettings] = None
    cellular_cyclic_autocorrelation: Optional[CellularCyclicAutocorrelatorSettings] = (
        None
    )
    iq_waveform: Optional[IQWaveform] = None
