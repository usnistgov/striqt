"""the action that runs a `Cellular5GNRSweep` as a `Sweep`.

The `Sweep` is built once per spec and memoized by `build_cellular_sweep`.
"""

from __future__ import annotations as __

from collections.abc import Collection, Generator, Iterable, Mapping
from typing import Any, Generic

import msgspec

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib import register as sa_register
from striqt.analysis.lib.util import xr
from striqt.analysis.specs.helpers import SpecValidationError

from ... import specs
from .. import compute
from ..resources import Resources
from ..sinks import SinkBase
from ..typing import PC, PS, SA, SC, SP, SS
from . import core
from .registry import registry


def ssb_symbol_indexes(channel: specs.CellChannel) -> Any:
    """return the SSB case of `channel` for the `symbol_indexes` analysis parameter.

    `ssb_case` is returned when set. Otherwise the case is ``'a'`` at 15 kHz and
    ``'c'`` at 30 kHz (3GPP TS 38.213 §4.1), and ``'auto'`` at any other spacing.
    """
    if channel.ssb_case is not None:
        return channel.ssb_case
    return {15e3: 'a', 30e3: 'c'}.get(channel.subcarrier_spacing, 'auto')


def match_channel(
    capture: specs.SensorCapture,
    cell_channels: Mapping[str, specs.CellChannel],
    index: int,
) -> specs.CellChannel:
    """return the channel of `cell_channels` at the `center_frequency` of `capture`.

    Args:
        capture: a capture with a `center_frequency` field, scalar or one value per
            port
        cell_channels: the channels, keyed by label
        index: the position of `capture` among the captures of the spec, reported in
            the location of a raised error

    Raises:
        SpecValidationError: if `capture` has no `center_frequency`, if the ports
            differ in center frequency, or if no channel is at that frequency
    """
    at = (f'.captures[{index}]', '.center_frequency')
    center_frequency = getattr(capture, 'center_frequency', None)
    if center_frequency is None:
        raise SpecValidationError('Expected a center frequency', at)
    frequencies = set(specs.captures.ensure_tuple(center_frequency))
    if len(frequencies) != 1:
        raise SpecValidationError(
            'Expected one center frequency across the ports of a cellular capture', at
        )
    (frequency,) = frequencies
    for channel in cell_channels.values():
        if channel.center_frequency == frequency:
            return channel
    raise SpecValidationError(
        f'Expected the center frequency of a channel in `cell_channels`, got '
        f'{frequency!r}',
        at,
    )


def _field_defaults(cls: type[msgspec.Struct]) -> dict[str, Any]:
    return {f.name: f.default for f in msgspec.structs.fields(cls)}


def resolve_capture(
    capture: SC,
    channel: specs.CellChannel,
    index: int,
    consumed_keys: Collection[str] | None = None,
) -> SC:
    """return `capture` with the radio and analysis settings of `channel`.

    `sample_rate` is the `nr_sample_rate` of the channel bandwidth, subcarrier spacing,
    and `min_sample_rate`, and `analysis_bandwidth` is the channel bandwidth. The
    `frequency_offset`, `guard_bandwidths`, `frame_slots`, `special_symbols`,
    `subcarrier_spacing`, and `symbol_indexes` entries of `adjust_analysis` are set from
    the channel. A key that the capture already sets in `adjust_analysis` keeps the
    value of the capture.

    Args:
        capture: a capture with `sample_rate` and `analysis_bandwidth` at the class
            default or the derived value
        channel: the matched `CellChannel`
        index: the position of `capture` among the captures of the spec, reported in
            the location of a raised error
        consumed_keys: the keys kept among the generated `adjust_analysis` entries, or
            None to keep every key

    Raises:
        SpecValidationError: if the capture sets a `sample_rate` or
            `analysis_bandwidth` other than the class default or the derived value
    """
    sample_rate = sw.comms_5gnr.nr_sample_rate(
        channel.channel_bandwidth,
        channel.subcarrier_spacing,
        min_sample_rate=channel.min_sample_rate,
    )
    derived = {
        'sample_rate': sample_rate,
        'analysis_bandwidth': channel.channel_bandwidth,
    }
    defaults = _field_defaults(type(capture))
    for name, value in derived.items():
        given = getattr(capture, name)
        if given not in (defaults[name], value):
            raise SpecValidationError(
                f'Expected the default or the derived value {value!r}, since '
                f'`{name}` follows from the channel (set `min_sample_rate` in the '
                'channel to raise the sample rate)',
                (f'.captures[{index}]', f'.{name}'),
            )

    generated = {
        'frequency_offset': channel.ssb_frequency_offset,
        'guard_bandwidths': channel.channel_guard_bandwidths,
        'frame_slots': channel.tdd_frame_slots,
        'special_symbols': channel.tdd_special_symbols,
        'subcarrier_spacing': channel.subcarrier_spacing,
        'symbol_indexes': ssb_symbol_indexes(channel),
    }
    if consumed_keys is not None:
        generated = {k: v for k, v in generated.items() if k in consumed_keys}
    adjust_analysis = {**generated, **dict(capture.adjust_analysis)}
    return capture.replace(adjust_analysis=adjust_analysis, **derived)


def analysis_parameter_names(analysis: specs.AnalysisGroup) -> frozenset[str]:
    """return the field names of every enabled measurement in `analysis`."""
    names: set[str] = set()
    for meas in analysis.to_dict().values():
        if meas is not None:
            names.update(meas)
    return frozenset(names)


def channel_subcarrier_spacing(channels: Mapping[int, specs.CellChannel]) -> float:
    """return the one subcarrier spacing of the channels in `channels`.

    Args:
        channels: the channel matched to each capture, keyed by capture index

    Raises:
        SpecValidationError: if the channels differ in spacing, or there are none
    """
    spacings = {c.subcarrier_spacing for c in channels.values()}
    if len(spacings) != 1:
        raise SpecValidationError(
            'Expected the channels of the captures to share one subcarrier spacing, '
            f'got {sorted(spacings)!r}',
            ('.cell_channels',),
        )
    (spacing,) = spacings
    return spacing


# measurement parameters that `resolve_capture` writes into the `adjust_analysis` of
# each capture from the matched channel
PER_CAPTURE = frozenset({
    'frequency_offset',
    'guard_bandwidths',
    'frame_slots',
    'special_symbols',
    'subcarrier_spacing',
    'symbol_indexes',
})


def cellular_analysis(
    spec: specs.Cellular5GNRSweep[Any, Any, Any, Any], subcarrier_spacing: float
) -> specs.AnalysisGroup:
    """return the `Sweep` analysis group expanded from the blocks of `spec.analysis`.

    Each enabled block becomes the measurement spec with the same name as the block.
    A string `signal_trigger` requires the enabled block of the trigger measurement,
    but a struct-form `signal_trigger` does not require a block.

    Args:
        spec: the cellular sweep spec with the blocks to expand
        subcarrier_spacing: the subcarrier spacing (Hz) from which the derived
            measurement parameters are computed

    Raises:
        SpecValidationError: if `spec.source.signal_trigger` is a string that is not
            a registered trigger, or a registered trigger without an enabled block
            for its measurement
    """
    result = sa.specs.cellular.cellular_parameters(spec.analysis, subcarrier_spacing)

    # the trigger measurement named by a string reads its spec from the sweep analysis,
    # so the analysis must enable that measurement. A struct-form signal_trigger
    # includes the spec
    trigger = spec.source.signal_trigger
    if isinstance(trigger, str):
        if trigger not in sa_register.registry.signal_trigger:
            names = sorted(
                k for k in sa_register.registry.signal_trigger if isinstance(k, str)
            )
            raise SpecValidationError(
                f'Expected one of the registered triggers {names!r}, or the struct '
                f'form of signal_trigger, got {trigger!r}',
                ('.source', '.signal_trigger'),
            )
        block = sa_register.get_signal_trigger_measurement_name(trigger)
        if block not in sa.specs.Cellular5GNRAnalysis.__struct_fields__:
            raise SpecValidationError(
                f'The cellular analysis has no `{block}` block for the trigger '
                f'{trigger!r}; use the struct form of signal_trigger',
                ('.source', '.signal_trigger'),
            )
        if block not in result:
            raise SpecValidationError(
                f'Expected a `{block}` block, since the source triggers on {trigger!r}',
                ('.analysis', f'.{block}'),
            )

    return specs.action.analysis_group_type(spec).from_dict(result)


@sa.util.lru_cache()
def build_cellular_sweep(
    spec: specs.Cellular5GNRSweep[SS, SP, SC, SA],
) -> specs.Sweep[SS, SP, SC, SA]:
    """return the `Sweep` derived from a `Cellular5GNRSweep`.

    The captures of `spec` are resolved against `cell_channels` by `resolve_capture`.
    The analysis is the `cellular_analysis` of `spec` at the one subcarrier spacing of
    the channels. The other fields of `spec` are copied. The result is an instance of
    the `sweep_cls` of the spec class and is memoized by `spec`.

    Raises:
        TypeError: if the class of `spec` is not bound to a sensor
        SpecValidationError: for a loop over `center_frequency`, a capture without a
            channel, channels of mixed subcarrier spacing, or a capture that sets a
            derived field
    """
    sweep_cls = type(spec).sweep_cls
    if sweep_cls is None:
        raise TypeError('the cellular sweep spec is not bound to a sensor')

    for i, loop in enumerate(spec.loops):
        if getattr(loop, 'field', None) == 'center_frequency':
            raise SpecValidationError(
                'Expected no loop over center_frequency: list the channels as captures',
                (f'.loops[{i}]', '.field'),
            )

    channels = {
        i: match_channel(c, spec.cell_channels, i) for i, c in enumerate(spec.captures)
    }
    scs = channel_subcarrier_spacing(channels)
    analysis = cellular_analysis(spec, scs)
    consumed = analysis_parameter_names(analysis)
    captures = tuple(
        resolve_capture(c, channels[i], i, consumed)
        for i, c in enumerate(spec.captures)
    )

    return sweep_cls(
        description=spec.description,
        source=spec.source,
        peripherals=spec.peripherals,
        extensions=spec.extensions,
        sink=spec.sink,
        captures=captures,
        loops=spec.loops,
        plot_hint=spec.plot_hint,
        analysis=analysis,
        options=spec.options,
    )


@registry.runner(spec_type=specs.Cellular5GNRSweep)
class Cellular5GNRSweepRunner(Generic[SS, SP, SC, SA, PS, PC]):
    """the runner of a `Cellular5GNRSweep`."""

    spec: specs.Cellular5GNRSweep[SS, SP, SC, SA]

    def __init__(self, spec: specs.Cellular5GNRSweep[SS, SP, SC, SA]) -> None:
        self.spec = spec

    @property
    def sweep(self) -> specs.Sweep[SS, SP, SC, SA]:
        """the `Sweep` built by `build_cellular_sweep` from `spec`.

        Raises:
            TypeError: if the class of `spec` is not bound to a sensor
            SpecValidationError: if `build_cellular_sweep` rejects the captures,
                loops, or channels of `spec`
        """
        return build_cellular_sweep(self.spec)

    def open_sink(
        self, format_path: specs.paths.PathFormatter | None, *, force: bool = False
    ) -> SinkBase[SC]:
        """return the `open_capture_sink` of `sweep` and `spec`."""
        return core.open_capture_sink(self.sweep, self.spec, format_path, force=force)

    def iterate(
        self,
        resources: Resources[SS, SP, SC, SA, PS, PC],
        *,
        always_yield: bool = False,
        yield_values: bool = True,
        loop: bool = False,
        captures: Iterable[SC] | None = None,
    ) -> Generator[xr.Dataset | compute.DelayedDataset | None]:
        return core.iterate_captures(
            resources,
            always_yield=always_yield,
            yield_values=yield_values,
            loop=loop,
            captures=captures,
        )
