"""data structures that specify waveform characteristics"""

from __future__ import annotations as __

import math
import typing
from math import inf
from typing import Optional, Union

import pydantic
from pydantic import Field, model_validator
from typing_extensions import Self

import striqt.waveform as sw

from . import helpers, types


class SpecBase(pydantic.BaseModel):
    """the base of every spec class.

    An instance is a frozen, keyword-only `pydantic.BaseModel` that rejects unknown
    fields. Construction validates the field values, converts list and dict field
    values to tuple and `frozendict`, and raises `SpecValidationError` for a value
    that does not validate. An instance round-trips through `to_dict` and
    `from_dict` unchanged.
    """

    model_config = pydantic.ConfigDict(
        frozen=True,
        extra='forbid',
        arbitrary_types_allowed=True,
        validate_default=True,
        # the schema of a spec class is built at the first validation, because the
        # schema build of every spec class takes about 0.1 s of the import
        defer_build=True,
    )

    __tag_field__: typing.ClassVar[Optional[str]] = None
    __omit_none__: typing.ClassVar[bool] = False
    """whether `to_dict` leaves out each field with a value of None"""

    _hash: Optional[int] = pydantic.PrivateAttr(None)
    _frozen_dict: Optional[helpers.frozendict[str, typing.Any]] = pydantic.PrivateAttr(
        None
    )

    def __init__(self, **data: typing.Any) -> None:
        try:
            super().__init__(**data)
        except pydantic.ValidationError as ex:
            raise helpers.from_pydantic(ex, data) from None

    @classmethod
    def model_rebuild(
        cls,
        *,
        force: bool = False,
        raise_errors: bool = True,
        _parent_namespace_depth: int = 2,
        _types_namespace: Optional[typing.Mapping[str, typing.Any]] = None,
    ) -> Optional[bool]:
        """build the validation schema of the class, unless the schema is built.

        Args:
            force: whether to build a schema that is already built
            raise_errors: whether `model_rebuild` raises for an annotation that does
                not resolve; False selects a return value of False

        Returns:
            None when the schema is already built and `force` is False, otherwise
            True for a completed build and False for a failed build.
        """
        if _types_namespace is None:
            # a type variable bound written as a string is evaluated in
            # `helpers.TYPES_NAMESPACE`
            _types_namespace = helpers.TYPES_NAMESPACE
        return super().model_rebuild(
            force=force,
            raise_errors=raise_errors,
            _parent_namespace_depth=_parent_namespace_depth,
            _types_namespace=_types_namespace,
        )

    def model_post_init(self, context: typing.Any, /) -> None:
        values = self.__dict__
        for name, value in values.items():
            if isinstance(value, (tuple, dict, list, helpers.frozendict)):
                # `freeze` converts a container at every nesting depth, because a
                # value annotated `Any` can hold a container at any nesting depth
                values[name] = helpers.freeze(value)

    def __eq__(self, other: object) -> bool:
        return other.__class__ is self.__class__ and self.__dict__ == other.__dict__

    def __hash__(self) -> int:
        # `__pydantic_private__` is read directly, because attribute access to
        # `_hash` goes through `BaseModel.__getattr__` and takes about 1 us per call
        private = self.__pydantic_private__
        if private is None:
            return hash((self.__class__, tuple(self.__dict__.values())))
        cached = private['_hash']
        if cached is None:
            cached = hash((self.__class__, tuple(self.__dict__.values())))
            private['_hash'] = cached
        return cached

    def __getstate__(self) -> dict[typing.Any, typing.Any]:
        state = super().__getstate__()
        private = state.get('__pydantic_private__')
        if private:
            # the hash of a `str` field value differs in a process with another
            # hash seed, so the cached hash is not valid there
            private = {**private, '_hash': None, '_frozen_dict': None}
            state = {**state, '__pydantic_private__': private}
        return state

    def replace(self, **attrs: typing.Any) -> Self:
        """return a copy of `self` with the field values in `attrs`.

        Args:
            **attrs: field values, keyed by field name

        Returns:
            `self` when `attrs` is empty; otherwise a validated copy

        Raises:
            SpecValidationError: when a value does not satisfy the annotated type
                or constraints of the field
        """
        if len(attrs) == 0:
            return self
        return self.__class__(**{**self.__dict__, **attrs})

    @typing.overload
    def to_dict(self, *, frozen: typing.Literal[False]) -> dict[str, typing.Any]: ...

    @typing.overload
    def to_dict(
        self, *, frozen: typing.Literal[True] = True
    ) -> helpers.frozendict[str, typing.Any]: ...

    def to_dict(
        self, *, frozen: bool = True
    ) -> typing.Union[dict[str, typing.Any], helpers.frozendict[str, typing.Any]]:
        """return the field values of `self` as a mapping of builtin values.

        The mapping is keyed by field name. A `fractions.Fraction` value is
        converted to a string. A nested spec is converted to a mapping.

        Args:
            frozen: True selects a `frozendict` with nested `frozendict` and tuple
                values, built at the first call and returned by each later call;
                False selects a new dict with nested dicts and lists, for a JSON
                or YAML encoder
        """
        if not frozen:
            return helpers.to_builtins(self, False)
        private = self.__pydantic_private__
        if private is None:
            return helpers.to_builtins(self, True)
        cached = private['_frozen_dict']
        if cached is None:
            cached = helpers.to_builtins(self, True)
            private['_frozen_dict'] = cached
        return cached

    @classmethod
    def from_dict(cls, d: dict | helpers.frozendict) -> Self:
        """return an instance of `cls` converted from the field values in `d`.

        Args:
            d: field values keyed by name; a float for a `fractions.Fraction` field
                converts to the fraction of its decimal representation

        Raises:
            SpecValidationError: when a required field is missing, a key is not a
                field, or a value does not convert to the annotated type
        """
        return cls(**d)

    @classmethod
    def from_spec(cls, other: SpecBase, **overrides: typing.Any) -> Self:
        return helpers.convert_spec(other, cls, **overrides)


class Capture(SpecBase):
    """bare minimum information about an IQ acquisition"""

    # acquisition
    duration: types.Duration = 0.1
    sample_rate: types.SampleRate = 15.36e6
    analysis_bandwidth: types.AnalysisBandwidth = inf

    @model_validator(mode='after')
    def _check_whole_sample_count(self) -> Self:
        if not sw.arrays.isroundmod(self.duration * self.sample_rate, 1):
            raise ValueError(
                f'duration {self.duration!r} is not an integer multiple of sample period'
            )
        return self


class RadioContext(SpecBase):
    """the radio settings of an acquisition, each None when not known."""

    center_frequency: Union[types.CenterFrequency, None] = None
    trigger_strobe: Union[types.TriggerStrobe, None] = None
    timebase: Union[types.Timebase, None] = None


def check_cell_channel(channel: CellChannelFields) -> None:
    """check the `subcarrier_spacing`, `frame_slots`, and `special_symbols` of `channel`.

    Raises:
        SpecValidationError: at ``$.subcarrier_spacing``, if the spacing is not
            15 kHz times a power of 2 (3GPP TS 38.211 §4.2); at ``$.frame_slots``,
            if the value has a length other than 1 or the count of slots in a
            10 ms radio frame at `subcarrier_spacing`, or has a character other
            than ``'d'``, ``'u'``, or ``'s'`` in either case; at
            ``$.special_symbols``, if `frame_slots` has an ``'s'`` slot and
            `special_symbols` is None

    References:
        3GPP TS 38.211, "NR; Physical channels and modulation", §4.2
        (Numerologies), https://www.3gpp.org/dynareport/38211.htm
    """
    spacing = channel.subcarrier_spacing
    numerology = math.log2(spacing / 15e3) if spacing > 0 else -1.0
    if numerology < 0 or numerology != round(numerology):
        raise helpers.SpecValidationError(
            f'Expected 15e3 Hz times a power of 2 (15e3, 30e3, 60e3, ...), got '
            f'{spacing!r}',
            ('.subcarrier_spacing',),
        )

    frame_slots = channel.frame_slots
    if frame_slots is None:
        return
    slots = round(10 * spacing / 15e3)
    if len(frame_slots) not in (1, slots):
        raise helpers.SpecValidationError(
            f'Expected 1 or {slots} slot characters for a 10 ms radio frame at '
            f'a `subcarrier_spacing` of {spacing!r} Hz, got {len(frame_slots)}',
            ('.frame_slots',),
        )
    unknown = sorted(set(frame_slots.lower()) - set('dus'))
    if unknown:
        raise helpers.SpecValidationError(
            "Expected only 'd', 'u', or 's' slot characters in either case, got "
            f'{"".join(unknown)!r}',
            ('.frame_slots',),
        )
    if 's' in frame_slots.lower() and channel.special_symbols is None:
        raise helpers.SpecValidationError(
            "Expected `special_symbols`, since `frame_slots` has an 's' slot",
            ('.special_symbols',),
        )


class CellChannelFields(SpecBase):
    """the fields that describe one 5G NR channel."""

    subcarrier_spacing: types.CellularSubcarrierSpacing = 30e3
    ssb_frequency_offset: types.CellSSBFrequencyOffset = 0
    ssb_case: types.CellSSBCase = 'auto'
    guard_bandwidth_lower: types.CellGuardBandwidthLower = 0
    guard_bandwidth_upper: types.CellGuardBandwidthUpper = 0
    frame_slots: types.CellularFrame = None
    special_symbols: types.CellularSpecialSymbols = None

    @model_validator(mode='after')
    def _validate_cell_channel_fields(self) -> Self:
        check_cell_channel(self)
        return self


class CellularContext(CellChannelFields, RadioContext):
    """the radio settings and the cellular channel parameters of an acquisition."""


class AnalysisFilter(SpecBase):
    """the overlap-add filter and resampler design applied to the IQ of a capture.

    `nfft` is the block size (in samples) of the filter and `nfft_out` the block size
    of its output, so a `nfft_out` other than `nfft` resamples by ``nfft_out / nfft``
    and None selects `nfft`. `window` and `nfft` set the transition band of the
    filter.
    """

    nfft: int = 8192
    window: types.WindowType = 'hamming'
    nfft_out: int | None = None


class FilteredCapture(Capture):
    """a `Capture` with the overlap-add filter and resampler design of its IQ."""

    # filtering and resampling
    analysis_filter: AnalysisFilter = Field(default_factory=AnalysisFilter)


class Analysis(SpecBase):
    """the base of every measurement spec.

    The fields of a subclass are the keyword arguments of one measurement.
    """


class ErrorBound(SpecBase):
    """an error bound on the elements of one output.

    `rms` bounds the error over all elements and `peak` the error at any one
    element, both in the units of the `Tolerance` field.
    """

    rms: float
    peak: float


class Tolerance(SpecBase):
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


class AnalysisGroup(SpecBase):
    """base class for a defining set of Analysis specs"""

    __omit_none__: typing.ClassVar[bool] = True


# %% Spectral analysis
class STFTBase(Analysis):
    """the spec of the frequency grid and the hop period of an STFT."""

    frequency_resolution: float
    fractional_overlap: types.Fraction = 0  # ty: ignore[invalid-assignment]
    window_fill: types.Fraction = 1  # ty: ignore[invalid-assignment]
    integration_bandwidth: typing.Optional[float] = None


class STFTSettings(SpecBase):
    """the spec of the taper and the frequency span of an STFT."""

    window: types.WindowType
    trim_stopband: bool = True
    lo_bandstop: Union[types.LOBandstop, None] = None


class FrequencyAnalysisSpecBase(STFTSettings, STFTBase):
    """the STFT settings shared by the spectrum measurements.

    The FFT size is the capture `sample_rate` divided by `frequency_resolution`,
    and the quotient must be a whole number. `fractional_overlap` is the overlap of
    consecutive windows and `window_fill` the nonzero part of each window, both as
    fractions of that size. `integration_bandwidth` is the width of the adjacent
    bins summed after the FFT, a multiple of `frequency_resolution`, or None for no
    summing. `trim_stopband` True limits the frequency axis to the
    `analysis_bandwidth` of the capture when that bandwidth is finite.
    """


class SpectrogramSettings(STFTSettings):
    """the fields of `Spectrogram` other than those of `STFTBase`."""

    time_aperture: typing.Optional[float] = None


class Spectrogram(SpectrogramSettings, FrequencyAnalysisSpecBase):
    """the keyword block of `spectrogram`.

    The time step is the hop period set by `fractional_overlap` and
    `frequency_resolution` when `time_aperture` is None. Otherwise, `time_aperture`
    (in s) is the time step and must be a whole multiple of the hop period set by
    `fractional_overlap` and `frequency_resolution`. Each value is the average power
    of the STFT windows in one time step.
    """


class PowerSpectralDensitySettings(STFTSettings):
    """the fields of `PowerSpectralDensity` other than those of `STFTBase`."""

    time_statistic: tuple[Union[str, float], ...] = ('mean',)


class PowerSpectralDensity(PowerSpectralDensitySettings, FrequencyAnalysisSpecBase):
    """the keyword block of `power_spectral_density`.

    The STFT fields are those of `FrequencyAnalysisSpecBase`. `power_spectral_density`
    reduces the spectrogram of those fields over time once per entry of
    `time_statistic`, so the output holds one trace per entry. ``'mean'`` is the
    Welch estimate, and a float in ``[0, 1]`` a quantile.
    """


class SpectrogramHistogram(Spectrogram):
    """the keyword block of `spectrogram_histogram`.

    The STFT fields are those of `Spectrogram`, including `time_aperture`.
    `power_low`, `power_high`, and `power_resolution` set the bin edges of the
    histogram over the spectrogram pixels, with ``-inf`` and ``inf`` bins for the
    pixels outside that range.
    """

    power_low: types.PowerBinMin
    power_high: types.PowerBinMax
    power_resolution: types.PowerBinStep


class SpectrogramHistogramRatio(SpectrogramHistogram):
    """the keyword block of `spectrogram_ratio_histogram`.

    The fields are those of `SpectrogramHistogram`, and `power_low`, `power_high`,
    and `power_resolution` set the bin edges of the histogram of the pixel-by-pixel
    ratio (in dB) of the spectrograms of the 2 ports, rather than of the pixel power.
    """


# %% Cellular 5G NR synchronization
class Cellular5GNRSSBSpectrogram(Analysis):
    """the keyword block of `cellular_5g_ssb_spectrogram`.

    The spectrogram is evaluated for one burst set per `discovery_periodicity` (in
    s) in the capture, across a band of width `sample_rate` (in Hz).
    """

    discovery_periodicity: float = 20e-3
    max_block_count: typing.Optional[int] = None
    window: types.WindowType = 'blackmanharris'
    lo_bandstop: Union[types.LOBandstop, None] = None
    sample_rate: float = 15.36e6 / 2


class SSBCorrelationSettings(Analysis):
    """the fields shared by the 5G NR PSS correlation and PSS sync keyword blocks."""

    discovery_periodicity: float = 20e-3
    shared_spectrum: bool = False
    delay: float = 0


def _check_whole_sample_delay(delay: float, sample_rate: float) -> None:
    if not sw.arrays.isroundmod(delay * sample_rate, 1):
        raise helpers.ValidationError('delay * sample_rate must be an integer')


class _Cellular5GNRSSBBlockCorrelator(SSBCorrelationSettings):
    max_block_count: typing.Optional[int] = 1
    sample_rate: float = 15.36e6 / 2
    max_lag_symbols: Union[types.MaxLagSymbols, None] = None

    @model_validator(mode='after')
    def _check_correlator_delay(self) -> Self:
        _check_whole_sample_delay(self.delay, self.sample_rate)
        return self


class Cellular5GNRPSSCorrelator(_Cellular5GNRSSBBlockCorrelator):
    """the keyword block of `cellular_5g_pss_correlation`.

    ``delay * sample_rate`` must be a whole number. The output holds one block per
    `discovery_periodicity` in the capture up to `max_block_count`, or every block
    when that count is None.
    """


class _Cellular5GNRSSBSync(SSBCorrelationSettings):
    per_port: types.PerPortSync = False
    max_beams: Union[types.MaxBeams, None] = None
    sample_rate: float = 15.36e6 / 2
    max_lag_symbols: Union[types.MaxLagSymbols, None] = None
    window_fill: types.WindowFill = 1

    @model_validator(mode='after')
    def _check_sync_delay(self) -> Self:
        _check_whole_sample_delay(self.delay, self.sample_rate)
        return self


class Cellular5GNPSSSync(_Cellular5GNRSSBSync):
    """the keyword block of the `cellular_5g_pss_sync` measurement and signal trigger.

    The correlator fields are those of `Cellular5GNRPSSCorrelator` without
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


class CellularCyclicAutocorrelator(Analysis):
    """the keyword block of `cellular_cyclic_autocorrelation`."""

    frame_range: Union[int, tuple[int, int]] = (0, 1)
    symbol_range: Union[int, tuple[int, Union[int, None]]] = (0, None)
    subcarrier_spacings: Optional[types.CellularSubcarrierSpacingTuple] = None
    generation: typing.Literal['4G', '5G'] = '5G'

    @model_validator(mode='after')
    def _check_ranges(self) -> Self:
        _validate_range('frame_range', self.frame_range)
        _validate_range('symbol_range', self.symbol_range)
        return self


class CellularResourcePowerHistogram(Analysis):
    """the keyword block of `cellular_resource_power_histogram`."""

    window: types.WindowType
    power_low: types.PowerBinMin
    power_high: types.PowerBinMax
    power_resolution: types.PowerBinStep
    average_rbs: types.CellularAverageRBs = False
    average_slots: types.CellularAverageSlots = False
    cyclic_prefix: types.CellularCyclicPrefix = 'normal'
    lo_bandstop: Union[types.LOBandstop, None] = None


# %% Channel power
class ChannelPowerTimeSeriesSettings(Analysis):
    """the fields of `ChannelPowerTimeSeries` other than `detector_period`."""

    power_detectors: types.PowerDetectors = ('rms', 'peak')


class ChannelPowerTimeSeries(ChannelPowerTimeSeriesSettings):
    """the keyword block of `channel_power_time_series`"""

    detector_period: types.DetectorPeriod


class ChannelPowerHistogramSettings(ChannelPowerTimeSeriesSettings):
    """the fields of `ChannelPowerHistogram` other than `detector_period`."""

    power_low: types.PowerBinMin
    power_high: types.PowerBinMax
    power_resolution: types.PowerBinStep


class ChannelPowerHistogram(ChannelPowerHistogramSettings):
    """the keyword block of `channel_power_histogram`.

    `detector_period` and `power_detectors` are those of `channel_power_time_series`,
    and `power_low`, `power_high`, and `power_resolution` set the bin edges of the
    histogram of those readings, with ``-inf`` and ``inf`` bins for the readings
    outside that range.
    """

    detector_period: types.DetectorPeriod


class CyclicChannelPowerSettings(Analysis):
    """the fields of `CyclicChannelPower` other than `detector_period` and
    `cyclic_period`.
    """

    power_detectors: types.PowerDetectors = ('rms', 'peak')
    cyclic_statistics: types.CyclicStatistics = ('min', 'mean', 'max')


class CyclicChannelPower(CyclicChannelPowerSettings):
    """the keyword block of `cyclic_channel_power`.

    `detector_period` must be a whole number of samples at the capture `sample_rate`,
    `cyclic_period` a whole number of detector periods, and the capture `duration` a
    whole number of cycles. `cyclic_channel_power` returns one trace of
    ``cyclic_period / detector_period`` lags for each pair of an entry of
    `power_detectors` and an entry of `cyclic_statistics`, so the trace length does
    not depend on the capture `duration`.
    """

    detector_period: types.DetectorPeriod
    cyclic_period: types.CyclicPeriod


# %% Waveforms
class IQWaveform(Analysis):
    """the keyword block of `iq_waveform`.

    The returned samples run from `start_time_sec` to `stop_time_sec`, in s from the
    start of the capture and truncated to a whole sample at the capture
    `sample_rate`. A bound of None selects the start or the end of the capture, and
    a bound outside the capture is clamped to the capture.
    """

    start_time_sec: typing.Optional[float] = None
    stop_time_sec: typing.Optional[float] = None
    resolution_margin: types.ResolutionMargin = 20


class BuiltinAnalyses(AnalysisGroup):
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
    cellular_5g_ssb_spectrogram: Optional[Cellular5GNRSSBSpectrogram] = None
    cellular_cyclic_autocorrelation: Optional[CellularCyclicAutocorrelator] = None
    cellular_resource_power_histogram: Optional[CellularResourcePowerHistogram] = None
    iq_waveform: Optional[IQWaveform] = None


class BuiltinTriggers(AnalysisGroup):
    """the struct form of the ``signal_trigger:`` field of a source.

    The struct has one optional field per trigger, but exactly one field is set.
    The value of the set field is the spec of the trigger measurement with the name
    of the field. The ``analysis:`` block need not enable that measurement.
    """

    cellular_5g_pss_sync: Optional[Cellular5GNPSSSync] = None


# %% Cellular sweeps
class CellularSpectrogram(SpectrogramSettings, Analysis):
    """the keyword block of `spectrogram` for a capture of a 5G NR channel.

    The fields are those of `Spectrogram` other than those of `STFTBase`. The
    `STFTBase` fields are set from the `subcarrier_spacing` in the radio context of
    the capture:

    - the frequency resolution is half of the subcarrier spacing;
    - the hop period is one OFDM symbol period;
    - the integration bandwidth is 12 subcarrier spacings, the width of one
      resource block.
    """


class CellularPowerSpectralDensity(PowerSpectralDensitySettings, Analysis):
    """the keyword block of `power_spectral_density` for a capture of a 5G NR channel.

    The fields are those of `PowerSpectralDensity` other than those of `STFTBase`.
    The `STFTBase` fields are set from the `subcarrier_spacing` in the radio context
    of the capture:

    - the frequency resolution is half of the subcarrier spacing;
    - the hop period is one OFDM symbol period;
    - the integration bandwidth is one subcarrier spacing.
    """


class CellularCyclicChannelPower(CyclicChannelPowerSettings):
    """the keyword block of `cyclic_channel_power` for a capture of a 5G NR channel.

    The fields are those of `CyclicChannelPower` other than `detector_period` and
    `cyclic_period`. The detector period is one OFDM symbol period at the
    `subcarrier_spacing` of the radio context of the capture, and the cyclic period
    is one 10 ms radio frame.
    """


class CellularChannelPowerTimeSeries(ChannelPowerTimeSeriesSettings):
    """the keyword block of `channel_power_time_series` for a capture of a 5G NR channel.

    The fields are those of `ChannelPowerTimeSeries`. A `detector_period` of None
    selects one OFDM symbol period at the `subcarrier_spacing` of the radio context
    of the capture.
    """

    detector_period: Optional[types.DetectorPeriod] = None


class CellularChannelPowerHistogram(ChannelPowerHistogramSettings):
    """the keyword block of `channel_power_histogram` for a capture of a 5G NR channel.

    The fields are those of `ChannelPowerHistogram`. A `detector_period` of None
    selects one OFDM symbol period at the `subcarrier_spacing` of the radio context
    of the capture.
    """

    detector_period: Optional[types.DetectorPeriod] = None


class Cellular5GNRAnalysis(AnalysisGroup):
    """the ``analysis:`` block of a sweep over 5G NR channels.

    Each field is set to the spec of the measurement with the name of the field, or
    to None when that measurement is not evaluated. A measurement with an output
    that depends on the subcarrier spacing reads `subcarrier_spacing` from the radio
    context of the capture under evaluation.
    """

    spectrogram: Optional[CellularSpectrogram] = None
    power_spectral_density: Optional[CellularPowerSpectralDensity] = None
    cellular_resource_power_histogram: Optional[CellularResourcePowerHistogram] = None
    cellular_5g_pss_correlation: Optional[Cellular5GNRPSSCorrelator] = None
    cellular_5g_pss_sync: Optional[Cellular5GNPSSSync] = None
    cellular_5g_ssb_spectrogram: Optional[Cellular5GNRSSBSpectrogram] = None
    cyclic_channel_power: Optional[CellularCyclicChannelPower] = None
    channel_power_time_series: Optional[CellularChannelPowerTimeSeries] = None
    channel_power_histogram: Optional[CellularChannelPowerHistogram] = None
    cellular_cyclic_autocorrelation: Optional[CellularCyclicAutocorrelator] = None
    iq_waveform: Optional[IQWaveform] = None
