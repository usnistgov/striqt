"""spec classes for sensor actions, action blocks, sources, peripherals, and captures.

pydantic resolves the field annotations when each class is created.
"""

from __future__ import annotations as __

import math
import typing
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Generic,
    Literal,
    Optional,
    Union,
    cast,
)

from pydantic import BeforeValidator, Field, model_validator
from typing_extensions import Self

import striqt.analysis as sa

# re-exported through striqt.sensor.specs as the annotation of any analysis bundle
from striqt.analysis.specs import (
    AnalysisGroup,
    BuiltinAnalyses,
    BuiltinTriggers,
    Capture,
    CellChannelFields,
    Cellular5GNRAnalysis,
    CellularContext,
    RadioContext,
    SpecBase,
    frozendict,
)
from striqt.analysis.specs.helpers import Meta, error_at

from ..lib.typing import SA, SC, SP, SS, TypeVar, hint_signature
from . import types

if TYPE_CHECKING:
    _T = TypeVar('_T')
    _TS = TypeVar('_TS')

    from ..lib.typing import ClassDecorator


# %% Capture specs


class SensorCapture(Capture):
    """Capture specification for a generic waveform with resampling support.

    Construction rejects a `port` tuple with a repeated index, a tuple in a `PerPort`
    field when `port` is a scalar, and a tuple in a `PerPort` field with a length
    other than the port count.
    """

    # acquisition
    port: types.Port
    lo_shift: types.LOShift = 'none'
    host_resample: bool = True
    backend_sample_rate: Optional[types.BackendSampleRate] = None
    external_lo_frequency: types.LOFrequency = None
    burst: types.BurstCount = 1

    @model_validator(mode='after')
    def _validate_sensor_capture(self) -> Self:
        from . import captures

        captures.validate_ports(self)
        return self


class SoapyCapture(SensorCapture):
    """the capture of a SoapySDR source: a `SensorCapture` with a tuned frequency and gain."""

    center_frequency: types.CenterFrequency
    gain: types.Gain


class SingleToneCapture(SensorCapture):
    """a capture from a `FunctionSource` that generates one unit-amplitude tone."""

    frequency_offset: types.FrequencyOffset = 0
    snr: Optional[types.SNR] = None


class DiracDeltaCapture(SensorCapture):
    """the capture of a `FunctionSource` that generates one impulse in a field of zeros.

    The impulse is at the sample nearest the time offset from the start of the
    capture, with an amplitude in dB relative to 1.
    """

    time: types.TimeOffset = 0
    power: types.Power = 0


class SawtoothCapture(SensorCapture):
    """the capture of a `FunctionSource` that generates a real sawtooth ramp.

    Each ramp rises from 0 toward the peak amplitude over one period, and the ramps
    reset at the start of the capture.
    """

    period: types.Period = 0.01
    power: types.Power = 0


class NoiseCapture(SensorCapture):
    """the capture of a `FunctionSource` that generates circular white Gaussian noise.

    The noise is drawn independently on each port, with a total power (mW) equal to
    the power spectral density times the source sample rate.
    """

    noise_psd: types.PSD = 1e-17


class FileCapture(SensorCapture):
    """Capture specification read from a file, with support for None sentinels"""

    @model_validator(mode='after')
    def _validate_file_capture(self) -> Self:
        if self.backend_sample_rate is not None:
            raise error_at(
                'backend_sample_rate is fixed by the file source',
                ('backend_sample_rate',),
            )
        return self


class CellCapture(CellChannelFields, SoapyCapture):
    """the capture of one 5G NR channel from a SoapySDR source."""


class CellFileCapture(CellChannelFields, FileCapture):
    """the capture of one 5G NR channel from a file source."""


# %% Source specs


class BurstOptions(SpecBase):
    """the `bursts` block of a `Source`: the policy for the segments of a capture burst.

    A capture with `burst` above 1 is acquired as that many back-to-back segments
    with the stream left enabled. For a device source, the acquisition thread drops
    a segment of such a capture or raises `AcquisitionOverrunError` when the queue
    of acquisitions ahead of analysis is full. The acquisition thread waits for a
    free slot when the source is a function source or a file source, or when the
    capture has `burst` 1.
    """

    on_gap: types.OnGap = 'skip'
    buffers: types.BurstBuffers = 1
    trigger_on: types.TriggerOn = 'first'


class SourceTweaks(SpecBase):
    """the properties of a source that are fixed for a source class.

    A source class holds one instance in `tweaks`. The values are not fields of the
    source spec, so a sweep file does not set the values.
    """

    transient_holdoff_time: types.TransientHoldoffTime = 0
    dynamic_range: types.DynamicRange = None
    dynamic_range_bandwidth: types.DynamicRangeBandwidth = None


class SoapyTweaks(SourceTweaks):
    """the properties of a SoapySDR device that are fixed for a `SoapySource` class."""

    rx_enable_delay: types.RxEnableDelay = 0.0
    shared_internal_rx_lo: types.SharedRxLO = False
    share_stream_across_ports: types.ShareStreamAcrossPorts = False
    time_source_names: types.TimeSourceNames = Field(default_factory=frozendict)
    clock_source_names: types.ClockSourceNames = Field(default_factory=frozendict)
    time_sources: types.TimeSources = None
    clock_sources: types.ClockSources = None
    pps_time_key: types.PPSTimeKey = 'pps'


class Source(SpecBase):
    """run-time characteristics of the radio that are left invariant during a sweep"""

    tweaks: ClassVar[SourceTweaks] = SourceTweaks()
    default_timebase: ClassVar[Optional[types.Timebase]] = None
    """the timebase of the sample timestamps from an instance of the class; None
    when the timebase is not known or depends on the fields of the instance"""

    # acquisition
    master_clock_rate: types.MasterClockRate

    # synchronization and triggering
    trigger_strobe: Union[float, None] = None
    signal_trigger: Union[str, BuiltinTriggers, None] = None

    array_backend: types.ArrayBackend = 'numpy'
    bursts: BurstOptions = Field(default_factory=BurstOptions)

    # a subclass may declare `calibration` or `transport_dtype` as a field. On an
    # instance of a class without the field, `__getattr__` returns None for
    # `calibration` and `default_transport_dtype` for `transport_dtype`
    default_transport_dtype: ClassVar[types.TransportDType] = 'float32'
    if TYPE_CHECKING:
        calibration: str | None = None
        transport_dtype: types.TransportDType = 'float32'
    else:

        def __getattr__(self, name: str) -> Any:
            if name == 'calibration':
                return None
            if name == 'transport_dtype':
                return type(self).default_transport_dtype
            return super().__getattr__(name)

    def check_sweep(
        self,
        sweep: Sweep[Any, Any, Any, Any],
        info: Optional[SourceInfo] = None,
    ) -> None:
        """raise if `sweep` breaks a rule of the source class.

        The base implementation accepts every sweep.

        Args:
            sweep: the sweep with this source as `source`
            info: the device information of the open source; None when the source
                is not open

        Raises:
            SpecValidationError: if a subclass rejects `sweep`
        """

    def radio_context(self, capture: SensorCapture) -> RadioContext:
        """return the radio context of an acquisition of `capture` from this source.

        The `trigger_strobe` of the context is the `trigger_strobe` of this source,
        with None in place of 0. The `center_frequency` of the context is
        `capture.center_frequency` when `capture` is a `SoapyCapture`, and None
        otherwise. The `timebase` of the context is the return value of
        `source_timebase` for this source.

        Args:
            capture: an expanded capture of a sweep with this source as `source`

        Returns:
            a `CellularContext` built by `cellular_context` when `capture` is a
            `CellChannelFields`, otherwise a `RadioContext`
        """
        trigger_strobe = self.trigger_strobe or None
        center_frequency = None
        if isinstance(capture, SoapyCapture):
            center_frequency = capture.center_frequency
        timebase = source_timebase(self)
        if isinstance(capture, CellChannelFields):
            return cellular_context(capture, center_frequency, trigger_strobe, timebase)
        return RadioContext(
            center_frequency=center_frequency,
            trigger_strobe=trigger_strobe,
            timebase=timebase,
        )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        misplaced = sorted(
            set(vars(cls)) & set(sa.specs.helpers.field_names(type(cls.tweaks)))
        )
        if misplaced:
            raise TypeError(
                f'{cls.__name__} sets {misplaced} as class attributes; set these '
                f'names in `tweaks`'
            )


class SoapySource(Source):
    """the ``source`` block of a sweep for a SoapySDR device.

    The device clock is set at the time selected by `time_sync_at`, to the value
    selected by `time_epoch`.

    Raises:
        ValueError: if `signal_trigger` is a string other than the name of a
            registered trigger, or a `BuiltinTriggers` that does not enable exactly
            1 trigger
        SpecValidationError: if `tweaks.time_sources` is not None and does not
            include `time_source`, if `tweaks.clock_sources` is not None and does
            not include `clock_source`, or if `trigger_strobe` is set with a
            `time_epoch` of ``'elapsed'`` and a `time_sync_at` of ``'acquire'``
    """

    # `SoapyTweaks` is a subclass of the `SourceTweaks` declared on `Source`
    tweaks: ClassVar[SoapyTweaks] = SoapyTweaks()  # ty: ignore[incompatible-mutable-override]

    calibration: Optional[str] = None
    transport_dtype: types.SoapyTransportDType = 'float32'
    time_source: types.TimeSource = 'internal'
    time_epoch: types.TimeEpoch = 'host'
    time_sync_at: types.TimeSyncOn = 'acquire'
    clock_source: types.ClockSource = 'internal'
    receive_retries: types.ReceiveRetries = 0
    adc_overload_limit: types.ADCOverloadLimit = -1
    if_overload_limit: types.IFOverloadLimit = None

    @model_validator(mode='after')
    def _validate_soapy_source(self) -> Self:
        from striqt.analysis.lib.register import registry

        trigger = self.signal_trigger
        if trigger is None:
            pass
        elif isinstance(trigger, BuiltinTriggers):
            if len(sa.specs.helpers.enabled_specs(trigger)) != 1:
                raise ValueError('signal_trigger must enable exactly one trigger')
        elif trigger not in registry.signal_trigger:
            registered = {k for k in registry.signal_trigger if isinstance(k, str)}
            raise ValueError(f'signal_trigger must be one of {registered!r}')
        return self

    @model_validator(mode='after')
    def _validate_soapy_timing(self) -> Self:
        tweaks = type(self).tweaks
        for name, supported in (
            ('time_source', tweaks.time_sources),
            ('clock_source', tweaks.clock_sources),
        ):
            value = getattr(self, name)
            if supported is not None and value not in supported:
                raise error_at(
                    f'Expected one of {supported!r} for {type(self).__name__}, '
                    f'got {value!r}',
                    (name,),
                )
        # the strobe grid is whole multiples of `trigger_strobe` in device time, so
        # a device clock that is set to 0 before each capture restarts the grid
        restarts = self.time_epoch == 'elapsed' and self.time_sync_at == 'acquire'
        if self.trigger_strobe and restarts:
            raise error_at(
                'Expected `time_sync_at: open` or `time_epoch: host` with a '
                'trigger strobe',
                ('trigger_strobe',),
            )
        return self

    def check_sweep(
        self,
        sweep: Sweep[Any, Any, Any, Any],
        info: Optional[SourceInfo] = None,
    ) -> None:
        """raise if `sweep` breaks the `shared_internal_rx_lo` rule of the source class.

        Args:
            sweep: the sweep with this source as `source`
            info: the device information of the open source; has no effect

        Raises:
            SpecValidationError: with the `shared_internal_rx_lo` tweak, if the
                frequencies requested from the radio differ between the receiver
                ports of a capture
        """
        from . import action

        action.check_soapy_sweep(sweep, info)


def soapy_timebase(source: SoapySource) -> types.Timebase:
    """return the timebase of the sample timestamps from a SoapySDR device.

    The timebase is selected by `source.time_epoch` and `source.time_source`:

    - ``'elapsed'`` and ``'internal'``: ``'elapsed'``
    - ``'elapsed'`` and ``'external'`` or ``'gps'``: ``'pps_elapsed'``
    - ``'host'`` and ``'internal'``: ``'host_utc'``
    - ``'host'`` and ``'external'`` or ``'gps'``: ``'pps_utc'``
    """
    on_pps = source.time_source != 'internal'
    if source.time_epoch == 'elapsed':
        return 'pps_elapsed' if on_pps else 'elapsed'
    return 'pps_utc' if on_pps else 'host_utc'


_TIMEBASES = typing.get_args(typing.get_args(types.Timebase)[0])


@sa.util.lru_cache()
def _read_timebase(path: str, modified_ns: int) -> Optional[types.Timebase]:
    # `modified_ns` is part of the cache key, so a store that is written again is
    # read again
    data = sa.io.load(path)
    try:
        if 'start_time' not in data.variables:
            return None
        timebase = data['start_time'].attrs.get('timebase')
    finally:
        data.close()
    return timebase if timebase in _TIMEBASES else None


def stored_timebase(path: Union[str, Path]) -> Optional[types.Timebase]:
    """return the ``timebase`` attr of the ``start_time`` coordinate in a zarr store.

    A relative `path` is resolved from the current working directory. The return
    value is cached in the process, keyed by the resolved path and the modification
    time of the store.

    Returns:
        a `types.Timebase`; None when `path` does not exist, when the store has no
        ``start_time`` coordinate, or when the ``timebase`` attr is absent or is not
        a `types.Timebase` value
    """
    resolved = Path(path).resolve()
    if not resolved.exists():
        return None
    return _read_timebase(str(resolved), resolved.stat().st_mtime_ns)


def source_timebase(source: Source) -> Optional[types.Timebase]:
    """return the timebase of the sample timestamps from `source`.

    The return value is selected by the class of `source`:

    - `SoapySource`: the return value of `soapy_timebase`
    - `NoSource`: the `timebase` field
    - `ZarrIQSource`: the return value of `stored_timebase` for the `path` field
    - any other class: the `default_timebase` of the class

    Returns:
        a `types.Timebase`, or None when the timebase is not known
    """
    if isinstance(source, SoapySource):
        return soapy_timebase(source)
    if isinstance(source, NoSource):
        return source.timebase
    if isinstance(source, ZarrIQSource):
        return stored_timebase(source.path)
    return type(source).default_timebase


def cellular_context(
    capture: CellChannelFields,
    center_frequency: Optional[types.CenterFrequency] = None,
    trigger_strobe: Optional[float] = None,
    timebase: Optional[types.Timebase] = None,
) -> CellularContext:
    """return the radio context built from the channel fields of `capture`.

    Args:
        capture: sets the channel fields of the context
        center_frequency: the carrier frequency (in Hz); None when the frequency
            is unknown
        trigger_strobe: the period (in s) of the trigger strobe of the source; None
            when the source has no strobe
        timebase: the timebase of the sample timestamps; None when the timebase is
            not known
    """
    channel = {
        name: getattr(capture, name)
        for name in sa.specs.helpers.field_names(CellChannelFields)
    }
    return CellularContext(
        center_frequency=center_frequency,
        trigger_strobe=trigger_strobe,
        timebase=timebase,
        **channel,
    )


class FunctionSource(Source):
    """the ``source`` block of a sweep for a synthetic waveform generator.

    The source generates the waveform of each capture at the declared port count, in
    ``complex64``, and a squared magnitude of 1 is 1 mW.
    """

    # make these configurable, to support matching hardware for warmup sweeps
    num_rx_ports: int
    default_transport_dtype: ClassVar[types.TransportDType] = 'complex64'
    # the clock of `sources/base.py:VirtualSource` is 0 at corrected sample 0 of the
    # first armed capture
    default_timebase: ClassVar[Optional[types.Timebase]] = 'elapsed'


class NoSource(Source):
    """the ``source`` block of a sweep that acquires empty buffers.

    The number of buffer rows is the declared port count, so the buffers of a warmup
    sweep match those of the hardware sweep that follows.
    """

    # make these configurable, to support matching hardware for warmup sweeps
    num_rx_ports: int
    transport_dtype: types.TransportDType = 'float32'
    timebase: Optional[types.Timebase] = 'host_utc'


class FileSource(Source):
    """the ``source`` block of a sweep that reads IQ from a file."""

    path: types.WaveformInputPath
    center_frequency: Optional[types.CenterFrequency] = None

    def radio_context(self, capture: SensorCapture) -> RadioContext:
        """return the radio context of an acquisition of `capture` from this source.

        The return value has `trigger_strobe` and the `center_frequency` of this
        source.

        Args:
            capture: an expanded capture of a sweep with this source as `source`
        """
        context = super().radio_context(capture)
        return context.replace(center_frequency=self.center_frequency)


class MATSource(FileSource):
    """the ``source`` block of a sweep that reads IQ from a MATLAB ``.mat`` file.

    The file is opened when the source opens and each capture is read from the
    array at the declared key, in ``complex64``, with the squared magnitude in the
    declared power units. The backend sample rate is read from the file, so a
    capture that sets one is rejected.
    """

    file_format: types.Format = 'auto'
    file_metadata: Union[types.FileMetadata, None] = None
    loop: types.FileLoop = False
    default_transport_dtype: ClassVar[types.TransportDType] = 'complex64'
    key: Union[str, None] = None
    power_units: types.PowerUnits = 'a.u.'


class TDMSSource(FileSource):
    """a source of IQ from a TDMS file with int16 I and Q channels.

    Full-scale int16 is scaled to the ``reference_level_dBm`` header of the file. The
    squared magnitude of the scaled IQ is in mW.
    """

    default_transport_dtype: ClassVar[types.TransportDType] = 'complex64'
    power_units: types.PowerUnits = 'mW'


class ZarrIQSource(FileSource):
    """the ``source`` block of a sweep that reads IQ from the ``iq_waveform`` variable of a zarr store.

    The selection narrows the variable to a 2-D array of ``(port, iq_sample)``, and
    the center frequency, gain, port, and sample rate coordinates of the store are
    the radio settings of each acquisition. A selection that leaves another number of dimensions is
    rejected when the source opens.
    """

    center_frequency: types.CenterFrequency
    select: types.ZarrSelect = Field(default_factory=frozendict)
    default_transport_dtype: ClassVar[types.TransportDType] = 'complex64'


# %% Sweep metadata - not used in sweep control flow


@hint_signature(SoapyTweaks)
def tweak_soapy(**kwargs: Any) -> ClassDecorator:
    """set the named `SoapyTweaks` fields on the decorated `SoapySource` subclass.

    The keywords are the fields of `SoapyTweaks`. A field that is not named has the
    value from the `tweaks` of the parent class.

    Returns:
        a class decorator that assigns `tweaks` on the class and returns the class

    Raises:
        TypeError: from the returned decorator, when the decorated class is not a
            `SoapySource` subclass or a keyword is not a field of `SoapyTweaks`
    """

    def decorate(cls: type[_TS]) -> type[_TS]:
        if not (isinstance(cls, type) and issubclass(cls, SoapySource)):
            raise TypeError('tweak_soapy decorates a subclass of SoapySource')
        unknown = sorted(set(kwargs) - set(sa.specs.helpers.field_names(SoapyTweaks)))
        if unknown:
            raise TypeError(f'{unknown} are not fields of SoapyTweaks')
        cls.tweaks = cls.tweaks.replace(**kwargs)
        return cls

    return decorate


def has_dynamic_range(source: Source) -> bool:
    """return whether `capture_dynamic_range` can return a value for `source`.

    Returns:
        True when the `tweaks` of `source` have a `dynamic_range` and a
        `dynamic_range_bandwidth`, when the `transport_dtype` of `source` is
        ``'int16'``, or when `source` has a `calibration` that is not None
    """
    if (
        source.tweaks.dynamic_range is not None
        and source.tweaks.dynamic_range_bandwidth is not None
    ):
        return True
    if source.transport_dtype == 'int16':
        return True
    return getattr(source, 'calibration', None) is not None


def capture_dynamic_range(
    source: Source,
    capture: sa.specs.Capture,
    *,
    power_scale: Any = None,
    system_noise: Any = None,
) -> Optional[float]:
    """return the dynamic range (in dB) of the acquisition of `capture` from `source`.

    The dynamic range is the ratio of the largest IQ sample power to the noise
    power in the capture bandwidth. The capture bandwidth is `capture.analysis_bandwidth`
    when finite and `capture.sample_rate` otherwise. The return value is selected
    by the first of 4 rules that applies:

    - `power_scale` and `system_noise` are given: the ratio of ``2 * power_scale``
      to the noise power in the capture bandwidth, at the port with the largest
      ratio
    - the `tweaks` of `source` have a `dynamic_range` and a
      `dynamic_range_bandwidth`: `dynamic_range`, scaled by the ratio of
      `dynamic_range_bandwidth` to the capture bandwidth
    - the `transport_dtype` of `source` is ``'int16'``: 98.08 dB, the quantization
      SNR ``6.02 * 16 + 1.76`` of an ideal 16-bit converter
    - otherwise: None

    Args:
        source: selects the rule through its `tweaks` and `transport_dtype`
        capture: sets the capture bandwidth
        power_scale: the calibrated power (in mW) of an IQ sample of unit magnitude,
            one value per port or a scalar; None when the source is not calibrated
        system_noise: the input-referred noise power density (in dBm/Hz), one value
            per port or a scalar; None when the source is not calibrated

    Returns:
        the dynamic range in dB, or None
    """
    if math.isfinite(capture.analysis_bandwidth):
        bandwidth = capture.analysis_bandwidth
    else:
        bandwidth = capture.sample_rate

    if power_scale is not None and system_noise is not None:
        import numpy as np

        full_scale = 10 * np.log10(2 * np.asarray(power_scale, dtype='float64'))
        noise = np.asarray(system_noise, dtype='float64') + 10 * math.log10(bandwidth)
        return float(np.max(full_scale - noise))

    if (
        source.tweaks.dynamic_range is not None
        and source.tweaks.dynamic_range_bandwidth is not None
    ):
        scale = source.tweaks.dynamic_range_bandwidth / bandwidth
        return source.tweaks.dynamic_range + 10 * math.log10(scale)

    if source.transport_dtype == 'int16':
        return 6.02 * 16 + 1.76

    return None


class Description(SpecBase):
    """the ``description`` block of an action spec: free-text metadata stored with the spec"""

    summary: Optional[str] = None
    version: str = 'unversioned'


class SharedPlotOptions(SpecBase):
    """the ``plotter`` block of a plot hint: the facet layout and the title and filename templates.

    The column and row facets are distinct dataset dimensions, and the title,
    label, and filename templates are formatted from the coordinates of the plotted
    dataset.
    """

    # further validation in striqt.figures.specs subclass
    style: Union[str, None] = None
    col: Union[str, None] = 'port'
    row: Union[str, None] = None
    col_label_format: str = 'Port {port}'
    row_label_format: Union[str, None] = None
    col_wrap: Union[int, None] = None
    suptitle_fmt: str = '{start_time}'
    filename_fmt: str = '{name} {start_time}.svg'


class DataOptions(SpecBase):
    """the ``data`` block of a plot hint: the subset of a dataset that one figure plots.

    The dataset is narrowed by the sweep index, the query, and the selection, and
    is split by the grouping dimensions into one figure per group.
    """

    # further validation in striqt.figures.specs subclass
    groupby_dims: tuple[str, ...] = ()
    sweep_index: int
    query: Union[str, None] = None
    select: frozendict[str, Any] = Field(default_factory=frozendict)


class PlotOptions(SpecBase):
    """the ``plot_hint`` block of a `Sweep`: the data subset, the facet layout, and the plot function arguments of each variable.

    One figure is drawn per group of the data block for each variable entry.
    """

    # further validation in striqt.figures.specs subclass
    data: DataOptions
    plotter: SharedPlotOptions
    variables: frozendict[str, frozendict[str, Any]] = Field(default_factory=frozendict)


# %% Sequencing specs


class LoopBase(SpecBase):
    """the base of the entries in the ``loops`` block of a `CapturePlan`.

    Loops are nested in declaration order, outermost first.
    """

    __tag_field__: ClassVar[Optional[str]] = 'kind'

    kind: str
    field: Union[str, None]

    def get_points(self) -> list:
        raise NotImplementedError


class Range(LoopBase):
    """a loop over the values of a field in equal steps from a start toward a stop.

    The last point is the point nearest the stop, so the stop is a point when the
    span is a whole number of steps. The loop has 1 point when the start equals the
    stop.
    """

    kind: Literal['range'] = 'range'
    field: str
    start: float
    stop: float
    step: float

    def get_points(self) -> list:
        import numpy as np

        if self.start == self.stop:
            return [self.start]

        a = np.arange(self.start, self.stop + self.step / 2, self.step)
        return a.tolist()


class Repeat(LoopBase):
    """a loop that repeats the whole expanded capture sequence a number of times.

    A `Repeat` is accepted only as the first (outermost) loop, and names no field.
    """

    kind: Literal['repeat'] = 'repeat'
    field: None = None
    count: int = 1

    def get_points(self) -> list[int]:
        return list(range(self.count))


class List(LoopBase):
    """a loop over an explicit list of values of a field, in the listed order."""

    kind: Literal['list'] = 'list'
    field: str
    values: tuple[
        Union[frozendict[str, Any], tuple[Any, ...], str, float, int, bool, None], ...
    ]

    def get_points(self) -> list:
        return list(self.values)


class FrequencyBinRange(LoopBase):
    """a loop over a field on a grid of equal steps symmetric about 0.

    The points are spaced by `step` on a grid centered on 0 that spans
    ``ceil((stop - start) / step)`` steps, and a point outside `start` to `stop` at
    either end of the grid is dropped. Each point is a multiple of the step or of
    half the step.
    """

    kind: Literal['frequencybinrange'] = 'frequencybinrange'
    field: str
    start: float
    stop: float
    step: float

    def get_points(self) -> list[float]:
        from math import ceil

        import numpy as np

        span = self.stop - self.start
        count = ceil(span / self.step)
        expanded_span = count * self.step
        points = np.linspace(-expanded_span / 2, expanded_span / 2, count + 1)
        if points[0] < self.start:
            points = points[1:]
        if points[-1] > self.stop:
            points = points[:-1]
        return points.tolist()


LoopSpec = Annotated[
    Union[Repeat, List, Range, FrequencyBinRange], Field(discriminator='kind')
]


# %% Port specs


class PortInfoBase(SpecBase):
    """the base of the entries in the ``ports`` block of a `CapturePlan`.

    An entry describes the device connected to one receiver port. The fields of a
    subclass are stored as capture coordinates.
    """

    __tag_field__: ClassVar[Optional[str]] = 'kind'

    kind: str


class AntennaInfo(PortInfoBase):
    """the description of a receiver port connected to an antenna"""

    kind: Literal['antenna'] = 'antenna'
    name: Annotated[str, Meta('Antenna name')] = ''
    model: Annotated[str, Meta('Antenna model')] = ''
    polarization: Annotated[str, Meta('Antenna polarization')] = ''
    height: Annotated[
        Optional[float],
        Meta('Antenna height', 'm', description='Antenna height above ground level'),
    ] = None


class MeasurementInfo(PortInfoBase):
    """the description of a receiver port cabled to a device under test or a test instrument"""

    kind: Literal['measurement'] = 'measurement'
    name: Annotated[str, Meta('Connected device name')] = ''
    model: Annotated[str, Meta('Connected device model')] = ''


class NoiseDiodeInfo(PortInfoBase):
    """the description of a receiver port connected to a noise diode during a Y-factor calibration"""

    kind: Literal['noise_diode'] = 'noise_diode'
    enr: types.ENR
    ambient_temperature: types.AmbientTemperature
    name: Annotated[str, Meta('Noise diode name')] = ''
    model: Annotated[str, Meta('Noise diode model')] = ''


PortInfo = Annotated[
    Union[AntennaInfo, MeasurementInfo, NoiseDiodeInfo], Field(discriminator='kind')
]
PortInfoList = tuple[Optional[PortInfo], ...]


# %% Sensor description specs


class SensorInfo(SpecBase):
    """the location of a sensor, in the ``sensor`` block of a `CapturePlan`.

    Each field of a subclass must be a float, a str, an int, or a bool. An int or
    bool field of a subclass must not be optional.
    """

    latitude: Annotated[
        Optional[float], Meta('Sensor latitude', 'deg', ge=-90, le=90)
    ] = None
    longitude: Annotated[
        Optional[float], Meta('Sensor longitude', 'deg', ge=-180, le=180)
    ] = None
    altitude: Annotated[
        Optional[float],
        Meta(
            'Sensor altitude', 'm', description='Sensor altitude above mean sea level'
        ),
    ] = None


# %% Peripheral specs
class Peripherals(SpecBase):
    """the base of the ``peripherals`` block of an action spec, with no fields of its own"""


class NoPeripherals(Peripherals):
    """the ``peripherals`` block of an action binding without peripheral hardware, with no fields"""


class ManualYFactorSpec(Peripherals):
    """the `calibration:` block of a `ManualYFactorCalibration`.

    `detector_period` None selects the one `duration` shared by the captures and
    loops as the bin of the generated `channel_power_time_series` analysis, and a
    bound spec with more than one duration is rejected.
    """

    implied_loops: types.ImpliedLoops = ()
    detector_period: Optional[types.DetectorPeriod] = None


# %% Top-level Sweep specifications
# compatibility names for the bundles, which striqt.analysis.specs defines
BundledAnalysis = BuiltinAnalyses
BundledTriggers = BuiltinTriggers


class Sink(SpecBase):
    """the output block of every action spec"""

    path: Optional[str] = '{spec_name}-{start_time}'
    """output location, with each ``{field}`` replaced by the value returned by
    `paths.get_path_fields` for that field; None selects no output"""
    log_path: Optional[str] = None
    log_level: str = 'info'


class ZarrSink(Sink):
    """the output block of a `Sweep`: the settings of the zarr store written by the sweep."""

    store: types.StoreFormat = 'directory'
    max_threads: types.CompressionThreads = None
    max_chunk_bytes: types.ChunkBytes = 10_000_000


def _widen_sink(value: Any) -> Any:
    if type(value) is Sink:
        return value.to_dict()
    return value


# a `Sink` instance validates as a `ZarrSink` with the same field values, e.g., the
# `Sink` copied from a calibration spec
if TYPE_CHECKING:
    _SweepSink = ZarrSink
else:
    _SweepSink = Annotated[ZarrSink, BeforeValidator(_widen_sink)]


class Extension(SpecBase):
    """the `extensions:` block of an action spec"""

    import_path: Optional[types.ExtensionPath] = None
    import_name: types.ModuleName = None


class SweepOptions(SpecBase):
    """the ``options`` block of a `Sweep`: IQ reuse, the Nyquist filter of the expansion, and the GPU warmup."""

    reuse_iq: types.ReuseIQ = False
    loop_only_nyquist: types.LoopOnlyNyquist = False
    skip_warmup: types.SkipWarmup = False


BINDING_TAG_FIELD = 'binding'


def _require_group_fields(
    group: type[AnalysisGroup], names: tuple[str, ...], action: str
) -> None:
    """raise unless `group` declares each of `names` as `BuiltinAnalyses` does.

    Raises:
        TypeError: if `group` lacks one of `names`, or declares the field with a spec
            type other than that of the `BuiltinAnalyses` field
    """
    fields = sa.specs.helpers.field_types(group)
    builtin = sa.specs.helpers.field_types(BuiltinAnalyses)
    for name in names:
        if name not in fields:
            raise TypeError(
                f'{action} needs an analysis group with a {name!r} field, but '
                f'{group.__name__} has none'
            )
        if fields[name] != builtin[name]:
            raise TypeError(
                f'{action} needs {group.__name__}.{name} to be {builtin[name]!r}, '
                f'not {fields[name]!r}'
            )


class _TypeVarBounds:
    """the namespace of ``specs`` in the string bounds of `SS`, `SP`, and `SC`"""

    Source = Source
    SensorCapture = SensorCapture
    Peripherals = Peripherals
    SpecBase = SpecBase


sa.specs.helpers.TYPES_NAMESPACE.update(specs=_TypeVarBounds, sa=sa)


class ActionBase(SpecBase, Generic[SS, SA]):
    """the base of the top-level specs: an `ActionSpec` or a `DeployedCapturePlan`.

    An instance is decoded from a file against a class of an action binding or
    constructed in code. The block types of a bound class are the spec types of the
    binding named by the ``binding`` tag.
    """

    # `bind_action` adds the tag field to the tagged subclass of each binding:
    #
    # binding: str

    description: Description = Description()
    source: SS
    extensions: Extension = Extension()
    sink: Sink = Sink()

    # each of these 4 class variables is None, other than on the classes created by
    # `bind_action` for a binding
    schema: ClassVar[Any] = None
    implementation: ClassVar[Any] = None
    controller: ClassVar[Any] = None
    sweep_cls: ClassVar[Any] = None

    @classmethod
    def check_schema(cls, schema: Any) -> None:
        """raise if the spec types of `schema` cannot configure this action.

        The base implementation accepts every schema.

        Args:
            schema: the `Schema` of the binding

        Raises:
            TypeError: if a spec type of `schema` lacks a field the action requires
        """


class ActionSpec(ActionBase[SS, SA], Generic[SS, SP, SA]):
    """the top-level spec of an action.

    The `source`, `peripherals`, and `sink` blocks name the resources opened by the
    action.
    """

    peripherals: SP = cast(SP, Peripherals())


PORTS_META = Meta(
    'Port descriptions',
    description=(
        'The device connected to each receiver port, in the order of the port index; '
        '`null` for a port without a description'
    ),
)
SENSOR_META = Meta(
    'Sensor description',
    description=(
        'The location of the sensor; each field that is '
        'set is stored as a `sensor_<field>` coordinate without a dimension'
    ),
)
BY_SOURCE_META = Meta(
    'Source entries',
    description=(
        'The `captures`, `ports`, `peripherals`, and `sensor` of each source, by '
        'source id or source name; the entry for the open source sets those 4 '
        'fields of the spec that is run'
    ),
)


class SourceEntry(SpecBase, Generic[SC]):
    """the fields of a `CapturePlan` for one source, in the ``by_source`` block of a `DeployedCapturePlan`."""

    captures: tuple[SC, ...] = ()
    """the entries over which the `loops` of the plan are expanded for the source;
    empty selects captures built only from the loop points"""
    ports: PortInfoList = ()
    """the device connected to each receiver port of the source, in the order of the
    receiver port index; None for a receiver port without a description"""
    peripherals: Peripherals = Peripherals()
    """the ``peripherals`` block of the plan for the source; the default has no
    fields"""
    sensor: SensorInfo = SensorInfo()
    """the location of the sensor for the source; the default has no location"""


class CapturePlan(ActionSpec[SS, SP, SA], Generic[SS, SP, SC, SA]):
    """the spec of an action that runs a sequence of captures expanded from loops.

    The `loops` are expanded over `captures` into the sequence of captures run by
    the action. Construction rejects a `Repeat` loop that is not the outermost entry,
    2 loops over the same field, and a loop over a field that the `captures` entries
    set to different values.
    """

    captures: tuple[SC, ...] = ()
    loops: tuple[LoopSpec, ...] = ()
    ports: Annotated[PortInfoList, PORTS_META] = ()
    sensor: Annotated[SensorInfo, SENSOR_META] = SensorInfo()

    @model_validator(mode='after')
    def _validate_capture_plan(self) -> Self:
        from . import action

        action._validate_loops(self.loops)
        action._validate_loop_capture_collisions(self.loops, self.captures)
        return self


class DeployedCapturePlan(ActionBase[SS, SA]):
    """a capture plan with the `captures`, `ports`, `peripherals`, and `sensor` of each source.

    A subclass returned by `action.deployed` has the fields of one `CapturePlan`
    class other than those 4.
    Construction validates the `CapturePlan` for each key of `by_source`.
    """

    by_source: Annotated[frozendict[str, SourceEntry[Any]], BY_SOURCE_META]

    plan_cls: ClassVar[Any] = None
    """the `CapturePlan` class instantiated for each key of `by_source` at construction; with None, construction does not instantiate a `CapturePlan`"""

    @model_validator(mode='after')
    def _validate_deployed_capture_plan(self) -> Self:
        from . import action

        action._validate_source_entries(self)
        return self


class Sweep(CapturePlan[SS, SP, SC, SA]):
    """the spec of a sweep.

    Construction validates each unique capture against the registered measurements
    and the conditioning signal path.
    """

    sink: _SweepSink = ZarrSink()
    plot_hint: Union[PlotOptions, None] = None
    analysis: SA = cast(SA, BuiltinAnalyses())
    options: SweepOptions = SweepOptions(reuse_iq=False, loop_only_nyquist=False)

    @model_validator(mode='after')
    def _validate_sweep(self) -> Self:
        from . import action

        group = action.analysis_group_type(self)
        if not isinstance(self.analysis, group):
            raise error_at(
                f'Expected an instance of {group.__name__}, not '
                f'{type(self.analysis).__name__}',
                ('analysis',),
            )
        action.validate_sweep(self)
        action.validate_action(self)
        return self


class ManualYFactorCalibration(CapturePlan[SS, SP, SC, SA]):
    """the spec of a Y-factor calibration with a hand-switched noise diode.

    More than one capture is accepted only when `calibration.implied_loops` is not
    empty. A spec is rejected when `source.calibration` is not None or a capture has
    `burst` other than 1. A bound spec is rejected when `ports` lacks a
    `NoiseDiodeInfo` entry for a calibrated port, or when the calibration sweep
    cannot be derived from the spec.
    """

    calibration: ManualYFactorSpec = ManualYFactorSpec()

    @model_validator(mode='after')
    def _validate_manual_y_factor_calibration(self) -> Self:
        from . import action

        if len(self.captures) > 1 and not self.calibration.implied_loops:
            raise error_at(
                'Expected at most one capture in a calibration sweep, unless the '
                'calibration peripheral declares `implied_loops`',
                ('captures',),
            )
        for i, capture in enumerate(self.captures):
            if capture.burst != 1:
                raise error_at(
                    'Expected 1, since a calibration indexes one acquisition per '
                    'capture',
                    ('captures', i, 'burst'),
                )
        if self.source.calibration is not None:
            raise error_at(
                'Expected `null`, since a calibration sweep cannot itself be calibrated',
                ('source', 'calibration'),
            )
        action.validate_action(self)
        return self

    @classmethod
    def check_schema(cls, schema: Any) -> None:
        """raise unless `schema.analysis` declares `channel_power_time_series`."""
        _require_group_fields(
            schema.analysis, ('channel_power_time_series',), cls.__name__
        )


class Cellular5GNRSweep(CapturePlan[SS, SP, SC, SA]):
    """the spec of a sweep over 5G NR channels, with one capture per channel.

    The measurements enabled in `analysis` are evaluated on each expanded capture
    at the `subcarrier_spacing` of that capture.
    """

    sink: _SweepSink = ZarrSink()
    plot_hint: Union[PlotOptions, None] = None
    options: SweepOptions = SweepOptions()
    analysis: Cellular5GNRAnalysis = Cellular5GNRAnalysis()

    @model_validator(mode='after')
    def _validate_cellular5_g_n_r_sweep(self) -> Self:
        from . import action

        action.validate_action(self)
        return self

    @classmethod
    def check_schema(cls, schema: Any) -> None:
        """raise unless `schema` can configure a sweep over 5G NR channels.

        Raises:
            TypeError: if `schema.capture` is not a subclass of `CellChannelFields`,
                or if `schema.analysis` is not a subclass of `Cellular5GNRAnalysis`
        """
        if not issubclass(schema.capture, CellChannelFields):
            raise TypeError(
                f'{cls.__name__} needs a capture type that is a subclass of '
                f'CellCapture or CellFileCapture, but {schema.capture.__name__} is '
                'not'
            )
        if not issubclass(schema.analysis, Cellular5GNRAnalysis):
            raise TypeError(
                f'{cls.__name__} needs an analysis group that is a subclass of '
                f'Cellular5GNRAnalysis, but {schema.analysis.__name__} is not'
            )


# %% Non-Sweep specs
# `AcquisitionInfo` and its subclasses are internal messages. `__init__` checks the
# names of the keywords and does not validate the values
class AcquisitionInfo(SpecBase):
    """the metadata of one acquisition"""

    source_id: types.SourceID = ''
    source_name: types.SourceName = ''
    sweep_index: int = 0
    capture_index: int = 0
    burst_index: int = 0

    def __init__(self, **data: Any) -> None:
        fields = type(self).model_fields
        unknown = sorted(set(data) - set(fields))
        if unknown:
            raise TypeError(f'Unexpected keyword argument {unknown[0]!r}')
        values = {}
        for name, info in fields.items():
            if name in data:
                values[name] = data[name]
            elif info.is_required():
                raise TypeError(f'Missing required argument {name!r}')
            else:
                values[name] = info.get_default(call_default_factory=True)
        object.__setattr__(self, '__dict__', values)
        object.__setattr__(self, '__pydantic_fields_set__', set(data))
        object.__setattr__(self, '__pydantic_extra__', None)
        object.__setattr__(
            self, '__pydantic_private__', {'_hash': None, '_frozen_dict': None}
        )


class SoapyAcquisitionInfo(AcquisitionInfo):
    """extra coordinate information returned from an acquisition"""

    sweep_start_time: Union[types.SweepStartTime, None] = None
    start_time: Union[types.StartTime, None]
    backend_sample_rate: Optional[types.BackendSampleRate]
    source_id: types.SourceID = ''


class FileAcquisitionInfo(AcquisitionInfo):
    """the `AcquisitionInfo` of a file source: the radio settings read from the file.

    The center frequency, gain, port, and backend sample rate are read from the file
    header or coordinates, in place of the settings that a hardware source tunes.
    """

    center_frequency: types.CenterFrequency = float('nan')
    backend_sample_rate: types.BackendSampleRate
    port: types.Port = 0
    gain: types.Gain = float('nan')
    source_id: types.SourceID = ''


class SourceInfo(SpecBase):
    """the capabilities of an open source, as returned by `get_info`.

    With a port count of None, a port tuple of any length is accepted. The retry
    count is the receive retry setting in force during the probe.
    """

    num_rx_ports: Union[int, None]
    retries: Union[int, None] = None
