"""the action that runs a `Cellular5GNRSweep` as a `Sweep`.

The `Sweep` is built once per spec and memoized by `build_cellular_sweep`.
"""

from __future__ import annotations as __

from typing import Any

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib import register as sa_register
from striqt.analysis.specs.helpers import SpecValidationError

from ... import specs
from ..typing import PC, PS, SA, SC, SP, SS
from . import core
from .registry import registry
from .sweep import SweepRunner


def cellular_analysis(
    spec: specs.Cellular5GNRSweep[Any, Any, Any, Any],
) -> specs.AnalysisGroup:
    """return the analysis group of `spec` at `spec.subcarrier_spacing`."""
    builtin = sa.specs.cellular.cellular_analyses(
        spec.analysis, spec.subcarrier_spacing
    )
    return specs.action.analysis_group_type(spec).from_spec(builtin)


def check_frame_slots(spec: specs.Cellular5GNRSweep[Any, Any, Any, Any]) -> None:
    """raise if the `frame_slots` of an expanded capture is not a valid radio frame.

    Raises:
        SpecValidationError: if the `frame_slots` of a capture has a length other
            than 1 or the count of slots in a 10 ms radio frame at
            `spec.subcarrier_spacing`, has a character other than ``'d'``, ``'u'``,
            or ``'s'`` in either case, or has an ``'s'`` slot when the
            `special_symbols` of the capture is None
    """
    slots = round(10 * spec.subcarrier_spacing / 15e3)
    for capture, locate in specs.sequencing.located_captures(spec):
        frame_slots = capture.frame_slots
        if frame_slots is None:
            continue
        if len(frame_slots) not in (1, slots):
            raise SpecValidationError(
                f'Expected 1 or {slots} slot characters for a 10 ms radio frame at '
                f'a `subcarrier_spacing` of {spec.subcarrier_spacing!r} Hz, got '
                f'{len(frame_slots)}',
                ('.frame_slots',),
                locate(),
            )
        unknown = sorted(set(frame_slots.lower()) - set('dus'))
        if unknown:
            raise SpecValidationError(
                "Expected only 'd', 'u', or 's' slot characters in either case, got "
                f'{"".join(unknown)!r}',
                ('.frame_slots',),
                locate(),
            )
        if 's' in frame_slots.lower() and capture.special_symbols is None:
            raise SpecValidationError(
                "Expected `special_symbols`, since `frame_slots` has an 's' slot",
                ('.special_symbols',),
                locate(),
            )


SSB_CASE_MEASUREMENTS = (
    'cellular_5g_pss_correlation',
    'cellular_5g_pss_sync',
    'cellular_5g_sss_correlation',
)


def ssb_case_specs(
    spec: specs.Cellular5GNRSweep[Any, Any, Any, Any],
) -> list[Any]:
    """return the spec of each PSS or SSS measurement that runs for `spec`.

    Returns:
        a list with the spec of each measurement named in `SSB_CASE_MEASUREMENTS`
        that is not None in the analysis group of `spec` or in a struct
        `spec.source.signal_trigger`
    """
    blocks = [cellular_analysis(spec)]
    trigger = spec.source.signal_trigger
    if trigger is not None and not isinstance(trigger, str):
        blocks.append(trigger)

    found = []
    for block in blocks:
        for name in SSB_CASE_MEASUREMENTS:
            measurement = getattr(block, name, None)
            if measurement is not None:
                found.append(measurement)
    return found


def check_ssb_cases(spec: specs.Cellular5GNRSweep[Any, Any, Any, Any]) -> None:
    """validate the `ssb_case` of each expanded capture of `spec`.

    Each capture is checked with each measurement spec returned by `ssb_case_specs`.

    Raises:
        SpecValidationError: if `striqt.waveform.comms_5gnr.select_ssb_case` rejects
            the `ssb_case` of a capture with the `subcarrier_spacing` and
            `shared_spectrum` of a measurement spec, at the `center_frequency` that
            `spec.source.radio_context` returns for the capture
    """
    measurements = ssb_case_specs(spec)
    if len(measurements) == 0:
        return

    for capture, locate in specs.sequencing.located_captures(spec):
        radio = spec.source.radio_context(capture)
        for measurement in measurements:
            try:
                sw.comms_5gnr.select_ssb_case(
                    measurement.subcarrier_spacing,
                    radio.center_frequency,
                    measurement.shared_spectrum,
                    capture.ssb_case,
                )
            except ValueError as ex:
                raise SpecValidationError(str(ex), ('.ssb_case',), locate()) from ex


def check_sample_rates(spec: specs.Cellular5GNRSweep[Any, Any, Any, Any]) -> None:
    """raise unless the `sample_rate` of each expanded capture fits its channel.

    The minimum `sample_rate` of a capture is the return value of
    `striqt.waveform.comms_5gnr.nr_sample_rate` for the `analysis_bandwidth` of the
    capture and `spec.subcarrier_spacing`.

    Raises:
        SpecValidationError: if the `analysis_bandwidth` of a capture is not a 3GPP
            TS 38.104 FR1 channel bandwidth at `spec.subcarrier_spacing`, or if the
            `sample_rate` of a capture is below the minimum
    """
    for capture, locate in specs.sequencing.located_captures(spec):
        try:
            minimum = sw.comms_5gnr.nr_sample_rate(
                capture.analysis_bandwidth, spec.subcarrier_spacing
            )
        except ValueError as ex:
            raise SpecValidationError(
                str(ex), ('.analysis_bandwidth',), locate()
            ) from ex
        if capture.sample_rate < minimum:
            raise SpecValidationError(
                f'Expected at least {minimum!r} S/s for a channel bandwidth '
                f'(`analysis_bandwidth`) of {capture.analysis_bandwidth!r} Hz, got '
                f'{capture.sample_rate!r}',
                ('.sample_rate',),
                locate(),
            )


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
    if name not in sa.specs.helpers.field_names(sa.specs.Cellular5GNRAnalysis):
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

    The `analysis` field of the `Sweep` is the return value of `cellular_analysis`.

    Returns:
        a `Sweep` of the type ``type(spec).sweep_cls``, memoized by `spec`

    Raises:
        TypeError: if the class of `spec` is not bound to a sensor
        SpecValidationError: for a string `signal_trigger` rejected by
            `check_signal_trigger`, or a capture rejected by `check_sample_rates`,
            `check_frame_slots`, or `check_ssb_cases`
    """
    if type(spec).sweep_cls is None:
        raise TypeError(f'{type(spec).__name__} is not bound to a sensor')

    check_signal_trigger(spec)
    check_sample_rates(spec)
    check_frame_slots(spec)
    check_ssb_cases(spec)
    return core.derive_sweep(spec, analysis=cellular_analysis(spec))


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
