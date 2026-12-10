"""spec structs for sensor actions, action blocks, sources, peripherals, and captures.

msgspec resolves the field annotations at runtime. Field types are written as
`Union`/`Optional`, with every referenced name bound in this module.
"""

from __future__ import annotations as __

import math
import warnings
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Optional,
    Union,
    cast,
)

import msgspec

import striqt.analysis as sa
from striqt.analysis import Trigger

# pd must be bound here for msgspec to resolve the 'pd.Timestamp' types in `types`
from striqt.analysis.lib.util import pd  # noqa: F401

# re-exported through striqt.sensor.specs as the annotation of any analysis bundle
from striqt.analysis.specs import (
    AnalysisGroup,
    BuiltinAnalyses,
    BuiltinTriggers,
    Capture,
    SpecBase,
)
from striqt.analysis.specs.helpers import SpecValidationError, subset_of

from ..lib.typing import SA, SC, SP, SS, TypeVar, hint_signature
from . import types

if TYPE_CHECKING:
    from . import sequencing

    _T = TypeVar('_T')
    _TS = TypeVar('_TS')
    from typing_extensions import Self as _Self

    from ..lib.typing import ClassDecorator


# %% Capture specs


class SensorCapture(Capture, frozen=True, kw_only=True):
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
    adjust_analysis: types.AnalysisAdjustments = msgspec.field(default_factory=dict)
    external_lo_frequency: types.LOFrequency = None
    burst: types.BurstCount = 1

    def __post_init__(self):
        from . import captures

        super().__post_init__()
        captures.validate_ports(self)


class SoapyCapture(SensorCapture, frozen=True, kw_only=True):
    """the capture of a SoapySDR source: a `SensorCapture` with a tuned frequency and gain."""

    center_frequency: types.CenterFrequency
    gain: types.Gain


class SingleToneCapture(SensorCapture, frozen=True, kw_only=True):
    """the capture of a `FunctionSource` that generates one unit-amplitude tone.

    The tone is offset from the center frequency by a baseband frequency. White noise
    is added at the SNR below the tone power, and an SNR of None adds no noise.
    """

    frequency_offset: types.FrequencyOffset = 0
    snr: Optional[types.SNR] = None


class DiracDeltaCapture(SensorCapture, frozen=True, kw_only=True):
    """the capture of a `FunctionSource` that generates one impulse in a field of zeros.

    The impulse is at the sample nearest the time offset from the start of the
    capture, with an amplitude in dB relative to 1.
    """

    time: types.TimeOffset = 0
    power: types.Power = 0


class SawtoothCapture(SensorCapture, kw_only=True, frozen=True, dict=True):
    """the capture of a `FunctionSource` that generates a real sawtooth ramp.

    Each ramp rises from 0 toward the peak amplitude over one period, and the ramps
    reset at the start of the capture.
    """

    period: types.Period = 0.01
    power: types.Power = 0


class NoiseCapture(SensorCapture, kw_only=True, frozen=True, dict=True):
    """the capture of a `FunctionSource` that generates circular white Gaussian noise.

    The noise is drawn independently on each port, with a total power (mW) equal to
    the power spectral density times the source sample rate.
    """

    noise_psd: types.PSD = 1e-17


class FileCapture(SensorCapture, frozen=True, kw_only=True):
    """Capture specification read from a file, with support for None sentinels"""

    def __post_init__(self):
        super().__post_init__()
        if self.backend_sample_rate is not None:
            raise TypeError('backend_sample_rate is fixed by the file source')


# %% Source specs


class BurstOptions(SpecBase, frozen=True, kw_only=True):
    """the `bursts` block of a `Source`: the policy for the segments of a capture burst.

    A capture with `burst` above 1 is acquired as that many back-to-back segments
    with the stream left enabled, and the segments are sample-contiguous. The
    hardware clock syncs once per burst. Acquisition of a capture with `burst` 1
    blocks until a buffer slot is free and is never dropped.
    """

    on_gap: types.OnGap = 'skip'
    buffers: types.BurstBuffers = 1
    trigger_on: types.TriggerOn = 'first'


class SourceTweaks(SpecBase, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """the properties of a source that are fixed for a source class.

    A source class holds one instance in `tweaks`. The values are not fields of the
    source spec, so a sweep file does not set the values.
    """

    transient_holdoff_time: types.TransientHoldoffTime = 0
    dynamic_range: types.DynamicRange = None
    dynamic_range_bandwidth: types.DynamicRangeBandwidth = None


class SoapyTweaks(SourceTweaks, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """the properties of a SoapySDR device that are fixed for a `SoapySource` class."""

    rx_enable_delay: types.RxEnableDelay = 0.0
    shared_internal_rx_lo: types.SharedRxLO = False
    share_stream_across_ports: types.ShareStreamAcrossPorts = False


class Source(SpecBase, frozen=True, kw_only=True):
    """run-time characteristics of the radio that are left invariant during a sweep"""

    tweaks: ClassVar[SourceTweaks] = SourceTweaks()

    # acquisition
    master_clock_rate: types.MasterClockRate

    # synchronization and triggering
    trigger_strobe: Union[float, None] = None
    signal_trigger: Union[str, BuiltinTriggers, None] = None

    array_backend: types.ArrayBackend = 'numpy'
    bursts: BurstOptions = msgspec.field(default_factory=BurstOptions)

    # unannotated so that a subclass can declare this as a schema field. The source
    # implementations read the attribute.
    calibration = None
    transport_dtype = 'float32'
    if TYPE_CHECKING:
        calibration: str | None
        transport_dtype: types.TransportDType

    def __post_init__(self):
        if isinstance(self.bursts, dict):
            # the binding call form of Controller passes the fields of to_dict()
            bursts = msgspec.convert(self.bursts, BurstOptions)
            msgspec.structs.force_setattr(self, 'bursts', bursts)
        super().__post_init__()

    def check_sweep(
        self,
        sweep: Sweep[Any, Any, Any, Any],
        source_id: Optional[str] = None,
        info: Optional[SourceInfo] = None,
    ) -> None:
        """raise if `sweep` breaks a rule of the source class.

        The base implementation accepts every sweep.

        Args:
            sweep: the sweep with this source as `source`
            source_id: the hex id of the open source; None when the source is not
                open
            info: the device information of the open source; None when the source
                is not open

        Raises:
            SpecValidationError: if a subclass rejects `sweep`
        """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        misplaced = sorted(set(vars(cls)) & set(type(cls.tweaks).__struct_fields__))
        if misplaced:
            raise TypeError(
                f'{cls.__name__} sets {misplaced} as class attributes; set these '
                f'names in `tweaks`'
            )


class SoapySource(Source, frozen=True, kw_only=True):
    """the ``source`` block of a sweep for a SoapySDR device.

    The time and clock sources, the time sync point, and the overload limits are set
    on the device when the source opens, and the IQ is in full-scale units unless a
    calibration path is set. Construction rejects a signal trigger that names no
    registered trigger or that does not enable exactly 1 trigger.
    """

    # `SoapyTweaks` is a subclass of the `SourceTweaks` declared on `Source`
    tweaks: ClassVar[SoapyTweaks] = SoapyTweaks()  # ty: ignore[incompatible-mutable-override]

    calibration: Optional[str] = None
    transport_dtype: types.SoapyTransportDType = 'float32'
    time_source: types.TimeSource = 'host'
    time_sync_at: types.TimeSyncOn = 'acquire'
    clock_source: types.ClockSource = 'internal'
    receive_retries: types.ReceiveRetries = 0
    adc_overload_limit: types.ADCOverloadLimit = -1
    if_overload_limit: types.IFOverloadLimit = None

    def __post_init__(self):
        from striqt.analysis.lib.register import registry

        super().__post_init__()

        if self.transport_dtype not in ('int16', 'float32'):
            raise ValueError("transport_dtype must be 'int16' or 'float32'")

        trigger = self.signal_trigger
        if trigger is None:
            pass
        elif isinstance(trigger, BuiltinTriggers):
            if len(trigger.to_dict()) != 1:
                raise ValueError('signal_trigger must enable exactly one trigger')
        elif trigger not in registry.signal_trigger:
            registered = {k for k in registry.signal_trigger if isinstance(k, str)}
            raise ValueError(f'signal_trigger must be one of {registered!r}')

    def check_sweep(
        self,
        sweep: Sweep[Any, Any, Any, Any],
        source_id: Optional[str] = None,
        info: Optional[SourceInfo] = None,
    ) -> None:
        """raise if `sweep` breaks the `shared_internal_rx_lo` rule of the source class.

        Args:
            sweep: the sweep with this source as `source`
            source_id: selects the `adjust_captures` block applied to the captures,
                by the hex id of the open source; None selects only ``'defaults'``
            info: the device information of the open source; has no effect

        Raises:
            SpecValidationError: with the `shared_internal_rx_lo` tweak, if the
                frequencies requested from the radio differ between the receiver
                ports of a capture
        """
        from . import action

        action.check_soapy_sweep(sweep, source_id, info)


class FunctionSource(Source, kw_only=True, frozen=True):
    """the ``source`` block of a sweep for a synthetic waveform generator.

    The source generates the waveform of each capture at the declared port count, in
    ``complex64``, and a squared magnitude of 1 is 1 mW.
    """

    # make these configurable, to support matching hardware for warmup sweeps
    num_rx_ports: int
    transport_dtype = 'complex64'


class NoSource(Source, frozen=True, kw_only=True):
    """the ``source`` block of a sweep that acquires empty buffers.

    The number of buffer rows is the declared port count, so the buffers of a warmup
    sweep match those of the hardware sweep that follows.
    """

    # make these configurable, to support matching hardware for warmup sweeps
    num_rx_ports: int


class MATSource(Source, kw_only=True, frozen=True):
    """the ``source`` block of a sweep that reads IQ from a MATLAB ``.mat`` file.

    The file is opened when the source opens and each capture is read from the
    array at the declared key, in ``complex64``, with the squared magnitude in the
    declared power units. The backend sample rate is read from the file, so a
    capture that sets one is rejected.
    """

    path: types.WaveformInputPath
    file_format: types.Format = 'auto'
    file_metadata: Union[types.FileMetadata, None] = None
    loop: types.FileLoop = False
    transport_dtype = 'complex64'
    key: Union[str, None] = None
    power_units: types.PowerUnits = 'a.u.'


class TDMSSource(Source, frozen=True, kw_only=True):
    """a source of IQ from a TDMS file with int16 I and Q channels.

    Full-scale int16 is scaled to the ``reference_level_dBm`` header of the file. The
    squared magnitude of the scaled IQ is in mW.
    """

    path: types.WaveformInputPath
    transport_dtype = 'complex64'
    power_units: types.PowerUnits = 'mW'


class ZarrIQSource(Source, frozen=True, kw_only=True):
    """the ``source`` block of a sweep that reads IQ from the ``iq_waveform`` variable of a zarr store.

    The selection narrows the variable to a 2-D array of ``(port, iq_sample)``, and
    the center frequency, gain, port, and sample rate coordinates of the store are
    the radio settings of each acquisition. A selection that leaves another number of dimensions is
    rejected when the source opens.
    """

    path: types.WaveformInputPath
    center_frequency: types.CenterFrequency
    select: types.ZarrSelect = msgspec.field(default_factory=dict)
    transport_dtype = 'complex64'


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
        cls.tweaks = msgspec.structs.replace(cls.tweaks, **kwargs)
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


class Description(SpecBase, frozen=True, kw_only=True):
    """the ``description`` block of an action spec: free-text metadata stored with the spec"""

    summary: Optional[str] = None
    version: str = 'unversioned'


class SharedPlotOptions(
    SpecBase, frozen=True, kw_only=True, forbid_unknown_fields=True
):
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


class DataOptions(SpecBase, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """the ``data`` block of a plot hint: the subset of a dataset that one figure plots.

    The dataset is narrowed by the sweep index, the query, and the selection, and
    is split by the grouping dimensions into one figure per group.
    """

    # further validation in striqt.figures.specs subclass
    groupby_dims: tuple[str, ...] = ()
    sweep_index: int
    query: Union[str, None] = None
    select: dict[str, Any] = msgspec.field(default_factory=dict)


class PlotOptions(SpecBase, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """the ``plot_hint`` block of a `Sweep`: the data subset, the facet layout, and the plot function arguments of each variable.

    One figure is drawn per group of the data block for each variable entry.
    """

    # further validation in striqt.figures.specs subclass
    data: DataOptions
    plotter: SharedPlotOptions
    variables: dict[str, dict[str, Any]] = msgspec.field(default_factory=dict)


# %% Sequencing specs


class LoopBase(SpecBase, tag=str.lower, tag_field='kind', frozen=True, kw_only=True):
    """the base of the entries in the ``loops`` block of a `CapturePlan`.

    A loop names a field of either the capture or the analysis, and `get_points`
    returns the values that the field takes, one expanded capture per point. Loops
    are nested in declaration order, outermost first.
    """

    field: Union[str, None]
    isin: types.IsIn = 'capture'

    def get_points(self) -> list:
        raise NotImplementedError


class Range(LoopBase, frozen=True, kw_only=True):
    """a loop over the values of a field from a start to a stop in equal steps.

    The stop is included when the span is a whole number of steps, and the loop has
    one point when the start equals the stop.
    """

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


class Repeat(LoopBase, frozen=True, kw_only=True):
    """a loop that repeats the whole expanded capture sequence a number of times.

    A `Repeat` is accepted only as the first (outermost) loop, and names no field.
    """

    field: None = None
    count: int = 1

    def get_points(self) -> list[int]:
        return list(range(self.count))


class List(LoopBase, frozen=True, kw_only=True):
    """a loop over an explicit list of values of a field, in the listed order."""

    field: str
    values: tuple[Union[dict[str, Any], str, float, int, bool, None], ...]

    def get_points(self) -> list:
        return list(self.values)


class FrequencyBinRange(LoopBase, frozen=True, kw_only=True):
    """a loop over a field on a grid of equal steps symmetric about 0.

    The points are spaced by `step` on a grid centered on 0 that spans
    ``ceil((stop - start) / step)`` steps, and a point outside `start` to `stop` at
    either end of the grid is dropped. Each point is a multiple of the step or of
    half the step.
    """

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


LoopSpec = Union[Repeat, List, Range, FrequencyBinRange]


# %% Peripheral specs
class Peripherals(SpecBase, frozen=True, kw_only=True):
    """the base of the ``peripherals`` block of an action spec, with no fields of its own"""


class NoPeripherals(Peripherals, frozen=True, kw_only=True):
    """the ``peripherals`` block of a sensor binding without peripheral hardware, with no fields"""


class ManualYFactorSpec(Peripherals, frozen=True, kw_only=True):
    """the `calibration:` block of a `ManualYFactorCalibration`.

    `detector_period` None selects the one `duration` shared by the captures and
    loops as the bin of the generated `channel_power_time_series` analysis, and a
    bound spec with more than one duration is rejected.
    """

    enr: types.ENR
    ambient_temperature: types.AmbientTemperature
    implied_loops: types.ImpliedLoops = ()
    detector_period: Optional[types.DetectorPeriod] = None


ManualYFactorPeripheral = ManualYFactorSpec


# %% Top-level Sweep specifications
# compatibility names for the bundles, which striqt.analysis.specs defines
BundledAnalysis = BuiltinAnalyses
BundledTriggers = BuiltinTriggers


class Sink(SpecBase, frozen=True, kw_only=True):
    """the output block of every action spec.

    `path` is the output location, with the ``{field}`` templates of
    `paths.get_path_fields` expanded, and None selects no output. `log_path` and
    `log_level` configure the log file independently of `path`.
    """

    path: Optional[str] = '{spec_name}-{start_time}'
    log_path: Optional[str] = None
    log_level: str = 'info'


class ZarrSink(Sink, frozen=True, kw_only=True):
    """the output block of a `Sweep`: a zarr store with one row per port of each capture.

    The store is allocated when the sink opens, and each capture is written as the
    chunks of the store fill.
    """

    store: types.StoreFormat = 'directory'
    max_threads: types.CompressionThreads = None
    batched_write_count: types.BatchedWriteCount = 1
    max_chunk_bytes: types.ChunkBytes = 10_000_000

    def __post_init__(self):
        super().__post_init__()
        if self.batched_write_count != 1:
            warnings.warn(
                'ZarrSink.batched_write_count is ignored and will be removed: the sink '
                'writes each capture as the chunks of the store fill',
                DeprecationWarning,
                stacklevel=2,
            )


class Extension(SpecBase, frozen=True, kw_only=True):
    """the `extensions:` block of an action spec.

    `import_path` is inserted into ``sys.path`` and `import_name` is imported before
    the rest of the spec is decoded. The module may call `bind_sensor` for the
    ``sensor_binding`` that the spec names.
    """

    import_path: Optional[types.ExtensionPath] = None
    import_name: types.ModuleName = None


class SweepOptions(SpecBase, frozen=True, kw_only=True):
    """the ``options`` block of a `Sweep`: IQ reuse, the Nyquist filter of the expansion, and the GPU warmup.

    With IQ reuse, the IQ of the previous acquisition serves a capture with the same
    radio settings, and the Nyquist filter drops each expanded capture with a finite
    analysis bandwidth above the sample rate of the capture. The warmup runs the sweep once
    over empty buffers before the first acquisition when a GPU backend is in use.
    """

    reuse_iq: bool = False
    loop_only_nyquist: bool = False
    skip_warmup: types.SkipWarmup = True


SWEEP_TAG_FIELD = 'sensor_binding'


def _require_group_fields(
    group: type[AnalysisGroup], names: tuple[str, ...], action: str
) -> None:
    """raise unless `group` declares each of `names` as `BuiltinAnalyses` does.

    Raises:
        TypeError: if `group` lacks one of `names`, or declares the field with a spec
            type other than that of the `BuiltinAnalyses` field
    """
    fields = {f.name: f.type for f in msgspec.structs.fields(group)}
    builtin = {f.name: f.type for f in msgspec.structs.fields(BuiltinAnalyses)}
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


class ActionSpec(SpecBase, Generic[SS, SP, SA], frozen=True, kw_only=True):
    """the top-level spec that an action runs.

    An instance is decoded from a file against the tagged class of a sensor binding
    or constructed in code. The `source`, `peripherals`, and `sink` blocks name
    the resources that every action opens. `source` and `peripherals` are the spec
    types of the binding named by the ``sensor_binding`` tag.
    """

    # the subclasses that bind_sensor creates add the tag field, which msgspec reads
    # to select the subclass to decode:
    #
    # sensor_binding: str

    description: Description = Description()
    source: SS
    peripherals: SP = cast(SP, Peripherals())
    extensions: Extension = Extension()
    sink: Sink = Sink()

    # set only on the subclasses that bind_sensor creates
    schema: ClassVar[Any] = None
    sensor: ClassVar[Any] = None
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


class CapturePlan(
    ActionSpec[SS, SP, SA], Generic[SS, SP, SC, SA], frozen=True, kw_only=True
):
    """the spec of an action that runs a sequence of captures expanded from loops.

    The `loops` are expanded over `captures` into the sequence of captures run by
    the action. Construction rejects a
    `Repeat` loop that is not the outermost entry, 2 loops over the same field, and
    a capture loop over a field that the `captures` entries set to different values.
    """

    captures: tuple[SC, ...] = ()
    loops: tuple[LoopSpec, ...] = ()

    def __post_init__(self) -> None:
        from . import action

        super().__post_init__()
        action._validate_loops(self.loops)
        action._validate_loop_capture_collisions(self.loops, self.captures)

    def capture_adjuster(self) -> Optional[sequencing.CaptureAdjuster]:
        """return the `CaptureAdjuster` applied to each expanded capture, or None."""
        return None


class Sweep(CapturePlan[SS, SP, SC, SA], frozen=True, kw_only=True):
    """the spec of a sweep.

    `analysis` is an instance of the group that `Schema.analysis` names for the
    binding, and is evaluated on each expanded capture with the `adjust_analysis`
    of the capture applied on top. `options` selects the warmup, IQ reuse, and the
    `loop_only_nyquist` filter of the expansion. Construction validates each unique
    capture against the registered measurements and the conditioning signal path.
    """

    sink: ZarrSink = ZarrSink()
    plot_hint: Union[PlotOptions, None] = None
    analysis: SA = cast(SA, BuiltinAnalyses())
    options: SweepOptions = SweepOptions(reuse_iq=False, loop_only_nyquist=False)

    def __post_init__(self) -> None:
        from . import action

        super().__post_init__()
        group = action.analysis_group_type(self)
        if not isinstance(self.analysis, group):
            raise SpecValidationError(
                f'Expected an instance of {group.__name__}, not '
                f'{type(self.analysis).__name__}',
                ('.analysis',),
            )
        action.validate_sweep(self)
        action.validate_action(self)


class ManualYFactorCalibration(CapturePlan[SS, SP, SC, SA], frozen=True, kw_only=True):
    """the spec of a Y-factor calibration with a hand-switched noise diode.

    An `analysis` block is accepted, discarded, and reported with a
    `DeprecationWarning`. More than one capture is accepted only when
    `calibration.implied_loops` names the fields in which the captures differ.
    `source.calibration` must be None, and every capture must have `burst` equal to
    1. A bound spec is rejected when the runner cannot derive the calibration sweep.
    """

    calibration: ManualYFactorSpec
    analysis: Any = None

    def __post_init__(self) -> None:
        from . import action

        super().__post_init__()

        if self.analysis is not None:
            warnings.warn(
                'the `analysis` block of a calibration is ignored: the calibration '
                'generates its own analysis. The block is accepted until the next '
                'release.',
                DeprecationWarning,
                stacklevel=2,
            )
            # the block is a dict, which the frozen struct's hash cannot include
            msgspec.structs.force_setattr(self, 'analysis', None)

        if len(self.captures) > 1 and not self.calibration.implied_loops:
            raise SpecValidationError(
                'Expected at most one capture in a calibration sweep, unless the '
                'calibration peripheral declares `implied_loops`',
                ('.captures',),
            )
        for i, capture in enumerate(self.captures):
            if capture.burst != 1:
                raise SpecValidationError(
                    'Expected 1, since a calibration indexes one acquisition per '
                    'capture',
                    ('.captures', f'[{i}]', '.burst'),
                )
        if self.source.calibration is not None:
            raise SpecValidationError(
                'Expected `null`, since a calibration sweep cannot itself be calibrated',
                ('.source', '.calibration'),
            )
        action.validate_action(self)

    @classmethod
    def check_schema(cls, schema: Any) -> None:
        """raise unless `schema.analysis` declares `channel_power_time_series`."""
        _require_group_fields(
            schema.analysis, ('channel_power_time_series',), cls.__name__
        )


# the cyclic prefix model is validated at 30 kHz only (strict xfails in
# tests/waveform/test_waveform_comms_phy_3gpp.py cover 15 and 60 kHz)
SUPPORTED_SUBCARRIER_SPACINGS = frozenset({30e3})


class CellChannel(SpecBase, frozen=True, kw_only=True):
    """one 5G NR channel of the `cell_channels` table of a `Cellular5GNRSweep`.

    A capture with the `center_frequency` of the channel is acquired at the sample
    rate that `striqt.waveform.comms_5gnr.nr_sample_rate` derives from
    `channel_bandwidth` and `subcarrier_spacing`, at or above `min_sample_rate`,
    with `analysis_bandwidth` equal to `channel_bandwidth`. The cellular measurement
    parameters are set from the remaining fields through the `adjust_analysis` of
    the capture, with `ssb_case` None selecting the TS 38.213 §4.1 case for the
    spacing (``'c'`` at 30 kHz). Only a `subcarrier_spacing` of 30 kHz is accepted, and
    `tdd_frame_slots` is 1 character per slot of the 10 ms frame or 1 character for
    every slot.
    """

    center_frequency: types.CenterFrequencyScalar
    channel_bandwidth: types.ChannelBandwidth
    subcarrier_spacing: types.CellularSubcarrierSpacing = 30e3
    ssb_frequency_offset: types.SSBFrequencyOffset = 0.0
    ssb_case: Optional[types.CellSSBSymbolIndexes] = None
    channel_guard_bandwidths: types.ChannelGuardBandwidths = (0.0, 0.0)
    tdd_frame_slots: types.CellularFrame = None
    tdd_special_symbols: types.CellularSpecialSymbols = None
    min_sample_rate: Optional[types.MinSampleRate] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.subcarrier_spacing not in SUPPORTED_SUBCARRIER_SPACINGS:
            raise SpecValidationError(
                f'Expected one of {sorted(SUPPORTED_SUBCARRIER_SPACINGS)!r}',
                ('.subcarrier_spacing',),
            )
        slots = round(10 * self.subcarrier_spacing / 15e3)
        if self.tdd_frame_slots is not None and len(self.tdd_frame_slots) not in (
            1,
            slots,
        ):
            raise SpecValidationError(
                f'Expected 1 or {slots} slot characters for a 10 ms frame at this '
                'subcarrier spacing',
                ('.tdd_frame_slots',),
            )


@subset_of(
    sa.specs.Spectrogram,
    without=(
        'frequency_resolution',
        'fractional_overlap',
        'window_fill',
        'integration_bandwidth',
    ),
)
class CellularSpectrogramSpec(SpecBase, frozen=True, kw_only=True):
    """the settings of the `Spectrogram` measurement in a `Cellular5GNRSweep`.

    The fields of `Spectrogram` absent here are set by the sweep from the cell channel.
    """

    window: types.WindowType
    lo_bandstop: Optional[types.LOBandstop] = None
    time_aperture: Optional[float] = None
    trim_stopband: bool = True


@subset_of(
    sa.specs.PowerSpectralDensity,
    without=(
        'frequency_resolution',
        'fractional_overlap',
        'window_fill',
        'integration_bandwidth',
    ),
)
class CellularPowerSpectralDensitySpec(SpecBase, frozen=True, kw_only=True):
    """the settings of the `PowerSpectralDensity` measurement in a `Cellular5GNRSweep`.

    The fields of `PowerSpectralDensity` absent here are set by the sweep from the cell channel.
    """

    window: types.WindowType
    time_statistic: tuple[Union[str, float], ...] = ('mean',)
    lo_bandstop: Optional[types.LOBandstop] = None
    trim_stopband: bool = True


@subset_of(
    sa.specs.CellularResourcePowerHistogram,
    without=(
        'subcarrier_spacing',
        'guard_bandwidths',
        'frame_slots',
        'special_symbols',
    ),
)
class CellularResourcePowerHistogramSpec(SpecBase, frozen=True, kw_only=True):
    """the settings of the `CellularResourcePowerHistogram` measurement in a `Cellular5GNRSweep`.

    The fields of `CellularResourcePowerHistogram` absent here are set by the sweep from the cell channel.
    """

    window: types.WindowType
    power_low: types.PowerBinMin
    power_high: types.PowerBinMax
    power_resolution: types.PowerBinStep
    average_rbs: types.CellularAverageRBs = False
    average_slots: types.CellularAverageSlots = False
    cyclic_prefix: types.CellularCyclicPrefix = 'normal'
    lo_bandstop: Optional[types.LOBandstop] = None


@subset_of(
    sa.specs.Cellular5GNRPSSCorrelator,
    without=(
        'subcarrier_spacing',
        'sample_rate',
        'frequency_offset',
        'symbol_indexes',
        'max_lag_symbols',
    ),
)
class CellularPSSCorrelationSpec(SpecBase, frozen=True, kw_only=True):
    """the settings of the `Cellular5GNRPSSCorrelator` measurement in a `Cellular5GNRSweep`.

    The fields of `Cellular5GNRPSSCorrelator` absent here are set by the sweep from the cell channel.
    """

    discovery_periodicity: float = 20e-3
    delay: float = 0.0
    shared_spectrum: bool = False
    max_block_count: Optional[int] = 1


@subset_of(
    sa.specs.Cellular5GNPSSSync,
    without=(
        'subcarrier_spacing',
        'sample_rate',
        'frequency_offset',
        'symbol_indexes',
        'max_lag_symbols',
        'window_fill',
    ),
)
class CellularPSSSyncSpec(SpecBase, frozen=True, kw_only=True):
    """the settings of the `Cellular5GNPSSSync` measurement in a `Cellular5GNRSweep`.

    The fields of `Cellular5GNPSSSync` absent here are set by the sweep from the cell channel.
    """

    discovery_periodicity: float = 20e-3
    delay: float = 0.0
    shared_spectrum: bool = False
    per_port: types.PerPortSync = False
    max_beams: Optional[types.MaxBeams] = None


@subset_of(
    sa.specs.Cellular5GNRSSBSpectrogram,
    without=('subcarrier_spacing', 'sample_rate', 'frequency_offset'),
)
class CellularSSBSpectrogramSpec(SpecBase, frozen=True, kw_only=True):
    """the settings of the `Cellular5GNRSSBSpectrogram` measurement in a `Cellular5GNRSweep`.

    The fields of `Cellular5GNRSSBSpectrogram` absent here are set by the sweep from the cell channel.
    """

    window: types.WindowType = 'blackmanharris'
    discovery_periodicity: float = 20e-3
    max_block_count: Optional[int] = None
    lo_bandstop: Optional[types.LOBandstop] = None


@subset_of(sa.specs.CyclicChannelPower, without=('cyclic_period', 'detector_period'))
class CellularCyclicChannelPowerSpec(SpecBase, frozen=True, kw_only=True):
    """the settings of the `CyclicChannelPower` measurement in a `Cellular5GNRSweep`.

    The fields of `CyclicChannelPower` absent here are set by the sweep from the cell channel.
    """

    power_detectors: types.PowerDetectors = ('rms', 'peak')
    cyclic_statistics: types.CyclicStatistics = ('min', 'mean', 'max')


@subset_of(sa.specs.ChannelPowerTimeSeries, optional=('detector_period',))
class CellularChannelPowerTimeSeriesSpec(SpecBase, frozen=True, kw_only=True):
    """the settings of the `ChannelPowerTimeSeries` measurement in a `Cellular5GNRSweep`."""

    detector_period: Optional[types.DetectorPeriod] = None
    power_detectors: types.PowerDetectors = ('rms', 'peak')


@subset_of(sa.specs.ChannelPowerHistogram, optional=('detector_period',))
class CellularChannelPowerHistogramSpec(SpecBase, frozen=True, kw_only=True):
    """the settings of the `ChannelPowerHistogram` measurement in a `Cellular5GNRSweep`."""

    power_low: types.PowerBinMin
    power_high: types.PowerBinMax
    power_resolution: types.PowerBinStep
    detector_period: Optional[types.DetectorPeriod] = None
    power_detectors: types.PowerDetectors = ('rms', 'peak')


@subset_of(
    sa.specs.CellularCyclicAutocorrelator,
    without=('subcarrier_spacings', 'frame_slots', 'generation'),
)
class CellularCyclicAutocorrelationSpec(SpecBase, frozen=True, kw_only=True):
    """the settings of the `CellularCyclicAutocorrelator` measurement in a `Cellular5GNRSweep`.

    The fields of `CellularCyclicAutocorrelator` absent here are set by the sweep from the cell channel.
    """

    frame_range: Union[int, tuple[int, int]] = (0, 1)
    symbol_range: Union[int, tuple[int, Union[int, None]]] = (0, None)


@subset_of(sa.specs.IQWaveform)
class CellularIQWaveformSpec(SpecBase, frozen=True, kw_only=True):
    """the `IQWaveform` settings that a `Cellular5GNRSweep` sets directly.

    The remaining fields of `IQWaveform` are derived from the cell channel of the
    sweep.
    """

    start_time_sec: Optional[float] = None
    stop_time_sec: Optional[float] = None
    resolution_margin: types.ResolutionMargin = 20


class Cellular5GNRAnalysis(SpecBase, frozen=True, kw_only=True):
    """the per-measurement settings of a `Cellular5GNRSweep`.

    Each field is named for a measurement, and None disables the measurement. A
    block enables the measurement and holds only the parameters that the channel
    does not fix. The remaining parameters are set from the `cell_channels` entry at
    the center frequency of the capture and from the subcarrier spacing, or stay at
    the measurement default.
    """

    spectrogram: Optional[CellularSpectrogramSpec] = None
    power_spectral_density: Optional[CellularPowerSpectralDensitySpec] = None
    cellular_resource_power_histogram: Optional[CellularResourcePowerHistogramSpec] = (
        None
    )
    cellular_5g_pss_correlation: Optional[CellularPSSCorrelationSpec] = None
    cellular_5g_pss_sync: Optional[CellularPSSSyncSpec] = None
    cellular_5g_ssb_spectrogram: Optional[CellularSSBSpectrogramSpec] = None
    cyclic_channel_power: Optional[CellularCyclicChannelPowerSpec] = None
    channel_power_time_series: Optional[CellularChannelPowerTimeSeriesSpec] = None
    channel_power_histogram: Optional[CellularChannelPowerHistogramSpec] = None
    cellular_cyclic_autocorrelation: Optional[CellularCyclicAutocorrelationSpec] = None
    iq_waveform: Optional[CellularIQWaveformSpec] = None


class Cellular5GNRSweep(CapturePlan[SS, SP, SC, SA], frozen=True, kw_only=True):
    """the spec of a sweep over 5G NR channels.

    Each entry of `captures` names a channel of `cell_channels` by
    `center_frequency`, and the entry in the derived `Sweep` has the `sample_rate`
    and `analysis_bandwidth` computed from the matched channel. Construction rejects a
    loop over `center_frequency` and 2 `cell_channels` entries with the same
    `center_frequency`, and construction of an instance of a class from
    `bind_sensor` rejects matched channels that differ in subcarrier spacing.
    """

    sink: ZarrSink = ZarrSink()
    plot_hint: Union[PlotOptions, None] = None
    options: SweepOptions = SweepOptions()
    cell_channels: dict[str, CellChannel]
    analysis: Cellular5GNRAnalysis = Cellular5GNRAnalysis()

    def __post_init__(self) -> None:
        from . import action

        # checked before the CapturePlan loop checks, which would otherwise report the
        # same loop with a less specific collision error
        for i, loop in enumerate(self.loops):
            if getattr(loop, 'field', None) == 'center_frequency':
                raise SpecValidationError(
                    'Expected no loop over center_frequency: list the channels as '
                    'captures',
                    (f'.loops[{i}]', '.field'),
                )
        super().__post_init__()
        seen: dict[float, str] = {}
        for label, channel in self.cell_channels.items():
            other = seen.setdefault(channel.center_frequency, label)
            if other != label:
                raise SpecValidationError(
                    f'Expected unique center frequencies, but {other!r} and '
                    f'{label!r} share {channel.center_frequency!r}',
                    ('.cell_channels', f'[{label!r}]', '.center_frequency'),
                )
        action.validate_action(self)

    @classmethod
    def check_schema(cls, schema: Any) -> None:
        """raise unless `schema` can configure a sweep over cell channels.

        The capture type must have a `center_frequency` field, and `schema.analysis`
        must declare every field of `Cellular5GNRAnalysis` with the spec type of the
        `BuiltinAnalyses` field of that name.

        Raises:
            TypeError: if the capture type lacks `center_frequency`, or if
                `schema.analysis` lacks a field or declares a different spec type
        """
        if 'center_frequency' not in schema.capture.__struct_fields__:
            raise TypeError(
                f'{cls.__name__} needs a capture type with a center_frequency field, '
                f'but {schema.capture.__name__} has none'
            )
        _require_group_fields(
            schema.analysis, Cellular5GNRAnalysis.__struct_fields__, cls.__name__
        )


# %% Non-Sweep specs
# a msgspec.Struct stands in for a dataclass here to support kw_only=True on
# python < 3.10. These structs are internal messages and are not validated, and the
# type checker covers the fields.
class AcquisitionInfo(msgspec.Struct, kw_only=True, frozen=True):
    """the metadata of one acquisition"""

    # duck-type methods and structure of SpecBase

    source_id: types.SourceID = ''
    sweep_index: int = 0
    capture_index: int = 0
    burst_index: int = 0

    signal_trigger: Union[Trigger, None] = None

    def replace(self, **attrs) -> _Self:
        """return a copy of `self` with the fields named in `attrs` replaced"""
        return msgspec.structs.replace(self, **attrs)

    def to_dict(self) -> dict:
        """return the fields of `self` as a dict"""
        return msgspec.structs.asdict(self)

    @classmethod
    def from_dict(cls: type[_T], d: dict) -> _T:
        try:
            return cls(**d)
        except:
            print(d)
            raise


class SoapyAcquisitionInfo(AcquisitionInfo, kw_only=True, frozen=True):
    """extra coordinate information returned from an acquisition"""

    sweep_start_time: Union[types.SweepStartTime, None] = None
    start_time: Union[types.StartTime, None]
    backend_sample_rate: Optional[types.BackendSampleRate]
    source_id: types.SourceID = ''


class FileAcquisitionInfo(AcquisitionInfo, kw_only=True, frozen=True):
    """the `AcquisitionInfo` of a file source: the radio settings read from the file.

    The center frequency, gain, port, and backend sample rate are read from the file
    header or coordinates, in place of the settings that a hardware source tunes.
    """

    center_frequency: types.CenterFrequency = float('nan')
    backend_sample_rate: types.BackendSampleRate
    port: types.Port = 0
    gain: types.Gain = float('nan')
    source_id: types.SourceID = ''


class SourceInfo(SpecBase, kw_only=True, frozen=True, cache_hash=True):
    """the capabilities of an open source, as returned by `get_info`.

    With a port count of None, a port tuple of any length is accepted. The retry
    count is the receive retry setting in force during the probe.
    """

    num_rx_ports: Union[int, None]
    retries: Union[int, None] = None
