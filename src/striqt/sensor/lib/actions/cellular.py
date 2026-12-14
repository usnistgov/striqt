"""the action that runs a `Cellular5GNRSweep` as a `Sweep`.

The `Sweep` is built once per spec and memoized by `build_cellular_sweep`.
"""

from __future__ import annotations as __

from collections.abc import Mapping
from typing import Any

import msgspec

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib import register as sa_register
from striqt.analysis.specs.helpers import SpecValidationError, validation_path

from ... import specs
from ..typing import PC, PS, SA, SC, SP, SS
from . import core
from .registry import registry
from .sweep import SweepRunner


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


def channel_analysis(
    spec: specs.Cellular5GNRSweep[Any, Any, Any, Any], channel: specs.CellChannel
) -> specs.AnalysisGroup:
    """return the analysis group of `spec` for a capture at `channel`."""
    builtin = sa.specs.cellular.cellular_analyses(
        spec.analysis,
        channel.subcarrier_spacing,
        frequency_offset=channel.ssb_frequency_offset,
        symbol_indexes=ssb_symbol_indexes(channel),
        guard_bandwidths=channel.channel_guard_bandwidths,
        frame_slots=channel.tdd_frame_slots,
        special_symbols=channel.tdd_special_symbols,
    )
    return specs.action.analysis_group_type(spec).from_spec(builtin)


def resolve_capture(
    capture: SC,
    channel: specs.CellChannel,
    index: int,
    adjust_analysis: Mapping[str, Any] | None = None,
) -> SC:
    """return `capture` with the sample rate and the analysis bandwidth of `channel`.

    The `adjust_analysis` of the return value is the `adjust_analysis` argument,
    updated with the `adjust_analysis` of `capture`.

    Args:
        capture: a capture with `sample_rate` and `analysis_bandwidth` at the class
            default or the derived value
        channel: the channel at the center frequency of `capture`; sets `sample_rate`
            through `nr_sample_rate`, and `analysis_bandwidth` to `channel_bandwidth`
        index: the position of `capture` among the captures of the spec, reported in
            the location of a raised error
        adjust_analysis: analysis parameters to set for the capture, keyed by field
            name; None selects no parameters

    Raises:
        SpecValidationError: if the capture sets a `sample_rate` or
            `analysis_bandwidth` other than the class default or the derived value
    """
    derived = {
        'sample_rate': sw.comms_5gnr.nr_sample_rate(
            channel.channel_bandwidth,
            channel.subcarrier_spacing,
            min_sample_rate=channel.min_sample_rate,
        ),
        'analysis_bandwidth': channel.channel_bandwidth,
    }
    defaults = {f.name: f.default for f in msgspec.structs.fields(type(capture))}
    for name, value in derived.items():
        if getattr(capture, name) not in (defaults[name], value):
            raise SpecValidationError(
                f'Expected the default or the derived value {value!r}, since '
                f'`{name}` follows from the channel (set `min_sample_rate` in the '
                'channel to raise the sample rate)',
                (f'.captures[{index}]', f'.{name}'),
            )

    adjustments = {**(adjust_analysis or {}), **capture.adjust_analysis}
    return capture.replace(adjust_analysis=adjustments, **derived)


def check_signal_trigger(spec: specs.Cellular5GNRSweep[Any, Any, Any, Any]) -> None:
    """raise unless `spec.analysis` enables the measurement of a string trigger.

    A struct-form `signal_trigger` holds the spec of the trigger measurement, so
    `spec.analysis` need not enable that measurement.

    Raises:
        SpecValidationError: if `spec.source.signal_trigger` is a string that is not
            a registered trigger, or is a registered trigger with a measurement
            disabled in `spec.analysis`
    """
    trigger = spec.source.signal_trigger
    if not isinstance(trigger, str):
        return
    if trigger not in sa_register.registry.signal_trigger:
        names = sorted(
            k for k in sa_register.registry.signal_trigger if isinstance(k, str)
        )
        raise SpecValidationError(
            f'Expected one of the registered triggers {names!r}, or the struct '
            f'form of signal_trigger, got {trigger!r}',
            ('.source', '.signal_trigger'),
        )
    name = sa_register.get_signal_trigger_measurement_name(trigger)
    if name not in sa.specs.Cellular5GNRAnalysis.__struct_fields__:
        raise SpecValidationError(
            f'The cellular analysis has no `{name}` block for the trigger '
            f'{trigger!r}; use the struct form of signal_trigger',
            ('.source', '.signal_trigger'),
        )
    if getattr(spec.analysis, name) is None:
        raise SpecValidationError(
            f'Expected a `{name}` block, since the source triggers on {trigger!r}',
            ('.analysis', f'.{name}'),
        )


@sa.util.lru_cache()
def build_cellular_sweep(
    spec: specs.Cellular5GNRSweep[SS, SP, SC, SA],
) -> specs.Sweep[SS, SP, SC, SA]:
    """return the `Sweep` derived from a `Cellular5GNRSweep`.

    `derive_sweep` copies `spec`, other than the analysis and the captures. The
    analysis is the return value of `channel_analysis` at the channel of the first
    capture. The `adjust_analysis` of each capture maps the name of each analysis
    parameter that differs between the analysis of the sweep and the return value of
    `channel_analysis` at the channel of that capture to the value at that channel. A
    key in the `adjust_analysis` of a capture of `spec` is set to the value in `spec`.

    Returns:
        a `Sweep` of the type ``type(spec).sweep_cls``, memoized by `spec`

    Raises:
        TypeError: if the class of `spec` is not bound to a sensor
        SpecValidationError: for a spec without captures, a capture without a
            channel, a capture with a `sample_rate` or an `analysis_bandwidth`
            rejected by `resolve_capture`, a string `signal_trigger` rejected by
            `check_signal_trigger`, or channels that require different values for the
            same analysis parameter in 2 measurements
    """
    if type(spec).sweep_cls is None:
        raise TypeError(f'{type(spec).__name__} is not bound to a sensor')

    check_signal_trigger(spec)
    channels = [
        match_channel(c, spec.cell_channels, i) for i, c in enumerate(spec.captures)
    ]
    if len(channels) == 0:
        raise SpecValidationError('Expected at least one capture', ('.captures',))
    analysis = channel_analysis(spec, channels[0])

    captures = []
    for i, (capture, channel) in enumerate(zip(spec.captures, channels)):
        with validation_path('.cell_channels'):
            adjustments = specs.sequencing.analysis_adjustments(
                analysis, channel_analysis(spec, channel)
            )
        captures.append(resolve_capture(capture, channel, i, adjustments))

    return core.derive_sweep(spec, captures=tuple(captures), analysis=analysis)


@registry.runner(spec_type=specs.Cellular5GNRSweep)
class Cellular5GNRSweepRunner(SweepRunner[SS, SP, SC, SA, PS, PC]):
    """the runner of a `Cellular5GNRSweep`."""

    # the methods inherited from `SweepRunner` require only an action spec in `spec`
    spec: specs.Cellular5GNRSweep[SS, SP, SC, SA]  # ty: ignore[incompatible-attribute-override]

    def __init__(self, spec: specs.Cellular5GNRSweep[SS, SP, SC, SA]) -> None:
        self.spec = spec

    @property
    def sweep(self) -> specs.Sweep[SS, SP, SC, SA]:
        """the `Sweep` built by `build_cellular_sweep` from `spec`.

        Raises:
            TypeError: if the class of `spec` is not bound to a sensor
            SpecValidationError: if `build_cellular_sweep` rejects `spec`
        """
        return build_cellular_sweep(self.spec)
