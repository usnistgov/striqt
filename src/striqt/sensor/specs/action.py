"""validation of action specs and of the loops, captures, and analysis of a `Sweep`"""

from __future__ import annotations as __

import contextlib
import copy
import functools
import math
import re
from collections import Counter
from collections.abc import Generator
from typing import TYPE_CHECKING, Annotated, Any, Callable, cast

import pydantic

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib import register as sa_register
from striqt.analysis.specs.helpers import SpecValidationError, validation_path

from . import captures, sequencing, structs, types

if TYPE_CHECKING:
    from typing_extensions import TypeVar

    from ..lib.typing import SC

    _AB = TypeVar('_AB', bound='structs.ActionBase[Any, Any]')


def validate_action(spec: structs.ActionSpec[Any, Any, Any]) -> None:
    """check that the action runner for `spec` derives a `Sweep` from `spec`.

    An unbound spec, or a spec type with no runner, is not checked.

    Raises:
        ValidationError: if a field of `spec` is rejected when the `Sweep` is
            derived
    """
    if type(spec).sweep_cls is None:
        return
    try:
        from ..lib.actions.registry import runner_for
    except ImportError:
        return
    try:
        runner = runner_for(spec)
    except TypeError:
        return
    _ = runner.sweep


def has_source_entries(spec: structs.ActionBase[Any, Any]) -> bool:
    """return whether `spec` is a `DeployedCapturePlan`."""
    return isinstance(spec, structs.DeployedCapturePlan)


_ENTRY_FIELDS = ('captures', 'ports', 'peripherals', 'sensor')
_DEPLOYED_ATTR = '_striqt_deployed_cls'


def _entry_type(plan_cls: type[structs.CapturePlan[Any, Any, Any, Any]]) -> Any:
    """return the `by_source` value type for `plan_cls`.

    The type is a `SourceEntry` subclass with the capture, `peripherals`, and
    `sensor` types of `plan_cls`. An instance of another `SourceEntry` class
    validates as that subclass from its field values.
    """
    capture_cls = captures.get_capture_type(plan_cls)
    if not isinstance(capture_cls, type):
        # an unbound plan class leaves the capture type variable free
        capture_cls = structs.SensorCapture
    fields = plan_cls.model_fields
    peripherals_cls = fields['peripherals'].annotation
    sensor_cls = fields['sensor'].annotation
    if not isinstance(peripherals_cls, type):
        peripherals_cls = structs.Peripherals
    entry_cls = cast(Any, pydantic.create_model)(
        f'{plan_cls.__name__}.SourceEntry',
        __base__=structs.SourceEntry[capture_cls],
        peripherals=(peripherals_cls, pydantic.Field(default_factory=peripherals_cls)),
        sensor=(sensor_cls, pydantic.Field(default_factory=sensor_cls)),
    )

    def widen_entry(value: Any) -> Any:
        is_entry = isinstance(value, structs.SourceEntry)
        if is_entry and not isinstance(value, entry_cls):
            return value.to_dict()
        return value

    # ty reads the validator classes of pydantic as `object` under the 3.9 rules
    widened = cast(Any, pydantic.BeforeValidator)(widen_entry)
    return Annotated[entry_cls, widened]


def deployed(
    plan_cls: type[structs.CapturePlan[Any, Any, Any, Any]],
) -> type[structs.DeployedCapturePlan[Any, Any]]:
    """return the `DeployedCapturePlan` class for the capture plan class `plan_cls`.

    The returned class has each field of `plan_cls` other than `captures`, `ports`,
    `peripherals`, and `sensor`, and has `by_source` with those 4 fields for each
    source. Repeated calls with the same `plan_cls` return the same class. The
    binding attributes of the returned class (`schema`, `implementation`,
    `controller`, `sweep_cls`) are those of `plan_cls` at the first call.

    Args:
        plan_cls: a `CapturePlan` subclass, bound by `bind_action` or unbound

    Raises:
        TypeError: if `plan_cls` is not a `CapturePlan` subclass
    """
    if not (isinstance(plan_cls, type) and issubclass(plan_cls, structs.CapturePlan)):
        raise TypeError(f'{plan_cls!r} is not a CapturePlan subclass')
    cached = plan_cls.__dict__.get(_DEPLOYED_ATTR)
    if cached is not None:
        return cached

    fields: dict[str, Any] = {}
    for name, info in plan_cls.model_fields.items():
        if name in _ENTRY_FIELDS:
            continue
        fields[name] = (info.annotation, copy.copy(info))
    fields['by_source'] = (
        Annotated[
            sa.specs.helpers.frozendict[str, _entry_type(plan_cls)],
            structs.BY_SOURCE_META,
        ],
        ...,
    )
    cls = cast(Any, pydantic.create_model)(
        f'{plan_cls.__name__}.deployed',
        __base__=structs.DeployedCapturePlan,
        __module__=plan_cls.__module__,
        **fields,
    )
    cls.__tag_field__ = plan_cls.__tag_field__
    for attr in ('schema', 'implementation', 'controller', 'sweep_cls'):
        setattr(cls, attr, getattr(plan_cls, attr))
    cls.plan_cls = plan_cls
    setattr(plan_cls, _DEPLOYED_ATTR, cls)
    return cls


def _validate_source_entries(plan: structs.DeployedCapturePlan[Any, Any]) -> None:
    """validate the `CapturePlan` for each key of ``plan.by_source``.

    The `CapturePlan` for a key is validated only when ``type(plan).plan_cls`` is
    not None.

    Raises:
        ValidationError: if `by_source` is empty, or if the `CapturePlan` for a
            key is rejected
    """
    if len(plan.by_source) == 0:
        raise SpecValidationError(
            'Expected at least 1 entry, keyed by a source id or a source name',
            ('.by_source',),
        )
    if type(plan).plan_cls is None:
        return
    for key in plan.by_source:
        _replace_source_entry(plan, key)


def source_entry_specs(
    spec: structs.ActionBase[Any, Any],
) -> tuple[structs.ActionSpec[Any, Any, Any], ...]:
    """return the `CapturePlan` for each key of the `by_source` of `spec`.

    Returns:
        ``(spec,)`` for a `spec` that is not a `DeployedCapturePlan`; otherwise
        the return value of `resolve_source_entry` for each key as the source id,
        in key order

    Raises:
        ValidationError: if the `CapturePlan` for a key is rejected
    """
    if not isinstance(spec, structs.DeployedCapturePlan):
        return (cast('structs.ActionSpec[Any, Any, Any]', spec),)
    return tuple(_replace_source_entry(spec, key) for key in spec.by_source)


def _replace_source_entry(
    spec: structs.DeployedCapturePlan[Any, Any], key: str
) -> structs.CapturePlan[Any, Any, Any, Any]:
    """return the validated `CapturePlan` for one `by_source` entry of `spec`.

    Args:
        spec: a spec of a class returned by `deployed`
        key: the key of the entry

    Returns:
        an instance of ``type(spec).plan_cls`` with the `captures`, `ports`,
        `peripherals`, and `sensor` of the entry, and with every other field of
        `spec`

    Raises:
        ValidationError: if the plan is rejected; the path of a failure in one of
            those 4 fields starts with ``.by_source[k]``, where ``k`` is the repr of
            `key`
    """
    plan_cls = type(spec).plan_cls
    entry = spec.by_source[key]
    values = {
        name: getattr(spec, name)
        for name in type(spec).model_fields
        if name != 'by_source' and name in plan_cls.model_fields
    }
    values.update({field: getattr(entry, field) for field in _ENTRY_FIELDS})
    try:
        return plan_cls(**values)
    except SpecValidationError as ex:
        raise _at_source_entry(ex, key, _ENTRY_FIELDS) from None


def _at_source_entry(
    error: SpecValidationError, key: str, fields: tuple[str, ...]
) -> SpecValidationError:
    """return a copy of `error` located in the `by_source` entry at `key`.

    `_at_source_entry` writes ``.by_source[k]`` before each path and each location that
    starts with a field name in `fields`, where ``k`` is the repr of `key`. For
    example, ``.captures[2]`` becomes ``.by_source['radio-03'].captures[2]``. The same
    rule applies to each error in `error.others`. Any other path or location is
    copied from `error`.
    """
    path = error.path
    if path[:1] in {(f'.{field}',) for field in fields}:
        path = ('.by_source', f'[{key!r}]', *path)
    # `(?!\w)` rejects a longer field name that starts with a name in `fields`,
    # e.g., ``.captures_extra``
    names = '|'.join(re.escape(field) for field in fields)
    token = re.compile(rf'^\.({names})(?!\w)')
    locations = tuple(
        token.sub(lambda m: f'.by_source[{key!r}]{m.group()}', location, count=1)
        for location in error.locations
    )
    others = tuple(_at_source_entry(other, key, fields) for other in error.others)
    return type(error)(error.message, path, locations, others)


def resolve_source_entry(
    spec: structs.ActionBase[Any, Any],
    source_id: types.SourceID | None,
    source_name: str | None,
) -> structs.ActionSpec[Any, Any, Any]:
    """return the `CapturePlan` of a `DeployedCapturePlan` for a source.

    The `by_source` entry of `spec` is selected by 2 rules, in order:

    1. the entry with the key `source_id`;
    2. the entry with the key `source_name`, when `source_name` is not None.

    Args:
        spec: an action spec; a spec that is not a `DeployedCapturePlan` is
            returned unchanged
        source_id: the id of the source; None selects by `source_name` only
        source_name: the name of the source; None selects by `source_id` only

    Returns:
        a validated instance of ``type(spec).plan_cls`` with the `captures`,
        `ports`, `peripherals`, and `sensor` of the selected entry

    Raises:
        ValidationError: if `by_source` has no key equal to `source_id` or
            `source_name`, or if the plan for the entry is rejected
    """
    if not isinstance(spec, structs.DeployedCapturePlan):
        return cast('structs.ActionSpec[Any, Any, Any]', spec)
    for key in (source_id, source_name):
        if key is not None and key in spec.by_source:
            return _replace_source_entry(spec, key)
    raise SpecValidationError(
        f'Expected a key equal to the source id {source_id!r} or the source '
        f'name {source_name!r}, got {sorted(spec.by_source)!r}',
        ('.by_source',),
    )


def null_sink(spec: _AB) -> _AB:
    """return `spec` with ``sink.path`` None, so that a run of the spec writes no store."""
    return spec.replace(sink=spec.sink.replace(path=None))


def restore_sink(
    resolved: structs.ActionSpec[Any, Any, Any],
    original: structs.ActionBase[Any, Any],
) -> structs.ActionSpec[Any, Any, Any]:
    """return `resolved` with the `sink` of `original`, e.g., after a run of ``null_sink(original)``."""
    return resolved.replace(sink=original.sink)


def analysis_group_type(
    spec: structs.ActionSpec[Any, Any, Any],
) -> type[sa.specs.AnalysisGroup]:
    """return the analysis group type of the binding of `spec`.

    The group is `schema.analysis` of the bound class, or `BuiltinAnalyses` for an
    instance of an unbound spec class.
    """
    schema = type(spec).schema
    if schema is None:
        return structs.BuiltinAnalyses
    return schema.analysis


def validate_sweep(
    sweep: structs.Sweep[Any, Any, SC, Any],
    info: structs.SourceInfo | None = None,
) -> None:
    """validate the loops, measurement names, analysis, and signal path of `sweep`.

    The function runs 10 checks in order and raises at the first rejected item:

    * the `loops` entries: a `repeat` only outermost, and at most one loop per field;
    * a loop over a field that the `captures` entries set to different values;
    * a measurement name, or a dimension or coordinate name of an enabled
      measurement, that shadows a capture field;
    * a `sensor` with a field set: no sensor coordinate named like a capture field or
      a port coordinate;
    * `options.reuse_iq` together with a capture `burst` above 1, and a capture
      `burst` above 1 with a `duration` that is not a whole number of
      `source.trigger_strobe` periods;
    * the ports of the captures: every capture has one port, or every capture has
      the same tuple of several ports;
    * a non-empty `ports`: an entry for each port index of the captures, and no
      port coordinate named like a capture field;
    * each unique capture against the registered measurements;
    * the conditioning signal path: the signal trigger of the sweep, and the
      resampler design, analysis filter, and LO shift of each unique capture;
    * the rules of the source type, through `sweep.source.check_sweep`.

    The last 6 checks read the captures expanded by `loop_captures`.

    Args:
        sweep: the sweep with the `source`, `loops`, `captures`, `ports`, `sensor`,
            `analysis`, and `options` to validate
        info: the device information of the open source, passed to
            `sweep.source.check_sweep`; None before the source is open

    Raises:
        SpecValidationError: when a check rejects an item, at the path of the item
    """
    _validate_loops(sweep.loops)
    _validate_loop_capture_collisions(sweep.loops, sweep.captures)
    _validate_measurement_names(sweep)
    _validate_sensor(sweep)
    _validate_bursts(sweep)
    _validate_port_sequence(sweep)
    _validate_ports(sweep)
    _validate_sweep_analysis(sweep)
    _validate_sweep_corrections(sweep)
    sweep.source.check_sweep(sweep, info)


def _validate_loops(loops: tuple[structs.LoopSpec, ...]) -> None:
    if len(loops) == 0:
        return

    # an outermost repeat is legal, so the offset reports the index in the sweep
    # rather than in the slice
    offset = 1 if loops[0].field is None else 0
    fields = [l.field for l in loops[offset:]]

    counts = Counter(fields)

    if None in counts:
        index = offset + fields.index(None)
        raise SpecValidationError(
            'Expected a `repeat` loop only as the outermost (first) entry',
            ('.loops', f'[{index}]'),
        )

    common = counts.most_common(1)

    if len(common) == 0:
        return

    (which, howmany), *_ = common
    if howmany > 1:
        repeated = [offset + i for i, f in enumerate(fields) if f == which]
        raise SpecValidationError(
            f'Expected at most one loop over field `{which}`, which is already '
            f'looped at $.loops[{repeated[0]}]',
            ('.loops', f'[{repeated[1]}]'),
        )


_MISSING = object()


def _validate_loop_capture_collisions(
    loops: tuple[structs.LoopSpec, ...], captures: tuple[structs.SensorCapture, ...]
) -> None:
    """reject a loop over a field that the `captures:` entries set to different values.

    Raises:
        SpecValidationError: if 2 entries of `captures` have different values in the
            field of a loop
    """
    if len(captures) < 2:
        return

    for index, loop in enumerate(loops):
        if loop.field is None:
            continue

        values = [getattr(c, loop.field, _MISSING) for c in captures]
        if any(v is _MISSING for v in values):
            # _build_loop_points_dict reports an unknown loop field later
            continue

        for j, value in enumerate(values[1:], start=1):
            if value != values[0]:
                raise SpecValidationError(
                    f'Expected field `{loop.field}` to be looped or set per '
                    'capture, not both',
                    ('.loops', f'[{index}]'),
                    ('.captures[0]', f'.captures[{j}]'),
                )


def _validate_measurement_names(sweep: structs.Sweep) -> None:
    """reject a measurement, dimension, or coordinate named like a capture field.

    A sweep with neither `captures` nor an action binding is not checked.

    Raises:
        SpecValidationError: if a measurement in `sweep.analysis` has the name of a
            capture field, or if a measurement enabled in `sweep.analysis` is
            registered with a dimension or a coordinate that has the name of a
            capture field
    """
    if len(sweep.captures) == 0 and sweep.implementation is None:
        return
    coord_fields = set(sa.specs.helpers.field_names(captures.get_capture_type(sweep)))

    invalid = set(sa.specs.helpers.field_names(sweep.analysis)) & coord_fields
    if len(invalid) > 0:
        raise SpecValidationError(
            f'Object contains measurement `{min(invalid)}`, which '
            'shadows a capture field of the same name',
            ('.analysis',),
        )

    # each capture field is a coordinate along `capture` in the stored dataset
    enabled = sa_register.enabled_measurements(sweep.analysis, registered_only=True)
    for name, _, info in enabled:
        coords = sa_register.registry.coordinates
        names = {*info.dims, *(coords[func].name for func in info.coord_factories)}
        if names & coord_fields:
            raise SpecValidationError(
                f'The measurement has a dimension or a coordinate named '
                f'`{min(names & coord_fields)}`, which is also a capture field',
                ('.analysis', f'.{name}'),
            )


def _validate_bursts(
    sweep: structs.Sweep[Any, Any, SC, Any],
) -> None:
    """check each expanded capture with `burst` above 1 against the sweep.

    The rules, each located at the first capture that violates the rule:

    * `options.reuse_iq` must be false;
    * with a `source.trigger_strobe`, `duration` must be a whole number of strobe
      periods.

    Raises:
        SpecValidationError: at ``$.options.reuse_iq`` or at the `duration` of the
            capture
    """
    strobe = sweep.source.trigger_strobe or 0
    for capture, locate in sequencing.located_captures(sweep):
        if capture.burst == 1:
            continue
        if sweep.options.reuse_iq:
            raise SpecValidationError(
                'Expected false, since the reuse cache holds one acquisition and a '
                'capture burst produces several',
                ('.options', '.reuse_iq'),
                locate(),
            )
        if strobe and not sw.isroundmod(capture.duration, strobe):
            raise SpecValidationError(
                'Expected a whole number of `trigger_strobe` periods, since the '
                'segments of a burst start on the strobe grid',
                ('.duration',),
                locate(),
            )


def _validate_port_sequence(
    sweep: structs.Sweep[Any, Any, SC, Any],
) -> None:
    """check that the expanded captures of `sweep` have the same port pattern.

    The pattern is that of the first capture: one port, where every other capture
    must have one port, or a tuple of several ports, where every other capture must
    have the same tuple. A tuple of 1 port is one port.

    Raises:
        SpecValidationError: at the `port` of the first capture that departs from
            the pattern
    """
    first: tuple[int, ...] | None = None
    for capture, locate in sequencing.located_captures(sweep):
        ports = captures.ensure_tuple(capture.port)
        if first is None:
            first = ports
            continue
        if len(first) == 1 and len(ports) == 1:
            continue
        if ports == first:
            continue
        if len(first) == 1:
            expected = 'one port, as in the first capture'
        else:
            expected = f'the ports {first!r} of the first capture'
        raise SpecValidationError(
            f'Expected {expected}, since a sweep cycles between single ports or '
            f'acquires the same ports in every capture',
            ('.port',),
            locate(),
        )


def _validate_ports(
    sweep: structs.Sweep[Any, Any, SC, Any],
) -> None:
    """check a non-empty `sweep.ports` against the expanded captures of `sweep`.

    Raises:
        SpecValidationError: at ``$.ports``, if a port coordinate returned by
            `captures.port_info_coords` has the name of a capture field, or if
            `ports` has no entry at a port index of a capture
    """
    if len(sweep.ports) == 0:
        return
    capture_fields = set(sa.specs.helpers.field_names(captures.get_capture_type(sweep)))
    shadowed = capture_fields & {c.name for c in captures.port_info_coords(sweep.ports)}
    if shadowed:
        raise SpecValidationError(
            f'Object sets the port coordinate `{min(shadowed)}`, which shadows a '
            'capture field of the same name',
            ('.ports',),
        )
    for capture, locate in sequencing.located_captures(sweep):
        largest = max(captures.ensure_tuple(capture.port))
        if largest >= len(sweep.ports):
            raise SpecValidationError(
                f'Expected at least {largest + 1} entries, one for each port index '
                f'through {largest}; write `null` for a port without a description',
                ('.ports',),
                locate(),
            )


def _validate_sensor(
    sweep: structs.Sweep[Any, Any, SC, Any],
) -> None:
    """check the names of the `sweep.sensor` coordinates against the other coordinates.

    A `sensor` with every field at the default is not checked.

    Raises:
        SpecValidationError: at ``$.sensor``, if a coordinate returned by
            `captures.sensor_info_values` has the name of a capture field or of a
            port coordinate
    """
    names = set(captures.sensor_info_values(sweep.sensor))
    if not names:
        return
    taken = set(sa.specs.helpers.field_names(captures.get_capture_type(sweep)))
    taken |= {c.name for c in captures.port_info_coords(sweep.ports)}
    shadowed = taken & names
    if shadowed:
        raise SpecValidationError(
            f'Object sets the sensor coordinate `{min(shadowed)}`, which shadows a '
            'capture field or a port coordinate of the same name',
            ('.sensor',),
        )


def check_soapy_sweep(
    sweep: structs.Sweep[Any, Any, Any, Any],
    info: structs.SourceInfo | None = None,
) -> None:
    """check the expanded captures of `sweep` against the tweaks of its SoapySDR source.

    With the `shared_internal_rx_lo` tweak, the frequency requested from the radio
    (`compute.radio_frequencies`) must be the same for every receiver port of a
    capture. A capture that is not a `SoapyCapture` is not checked.

    Args:
        sweep: the sweep with a `SoapySource` source
        info: the device information of the open source; has no effect

    Raises:
        SpecValidationError: at the `center_frequency` of the first capture with
            different requested frequencies on its receiver ports
    """
    from ..lib import compute

    if not sweep.source.tweaks.shared_internal_rx_lo:
        return
    mcr = sweep.source.master_clock_rate
    for capture, locate in sequencing.located_captures(sweep):
        if not isinstance(capture, structs.SoapyCapture):
            continue
        frequencies = compute.radio_frequencies(capture, mcr)
        if len({round(f, 3) for f in frequencies}) <= 1:
            continue
        raise SpecValidationError(
            f'Expected one frequency requested from the radio for all ports, after '
            f'`external_lo_frequency`, since one internal local oscillator tunes '
            f'every receiver port of the source; got {frequencies!r} Hz',
            ('.center_frequency',),
            locate(),
        )


def _validate_sweep_analysis(
    sweep: structs.Sweep[Any, Any, SC, Any],
) -> None:
    """validate `sweep.analysis` on each unique (capture, radio context) of `sweep`.

    A sweep with no measurement enabled in `analysis` is not expanded or checked.

    Raises:
        SpecValidationError: for the first capture rejected by a measurement,
            located by the `sweep.captures` entry and the loop point of the capture
    """

    if not sa.specs.helpers.enabled_specs(sweep.analysis):
        return

    seen = set()
    for capture, locate in sequencing.located_captures(sweep):
        radio = sweep.source.radio_context(capture)
        projected = sa.specs.helpers.convert_spec_cached(sa.specs.Capture, capture)
        if (projected, radio) in seen:
            continue
        seen.add((projected, radio))
        with _located_in_sweep(locate):
            sa_register.validate_group(capture, sweep.analysis, radio)


def _validate_sweep_corrections(
    sweep: structs.Sweep[Any, Any, SC, Any],
) -> None:
    """reject each unique capture of `sweep` that conditioning cannot process.

    The checks are the trigger lookup, the analysis filter band of each capture
    with a finite `analysis_bandwidth`, the resampler design, and the LO shift of
    the overlap-add resampler when `USE_OARESAMPLE` is set. The resampler and LO
    shift checks are not run on a `FileCapture`.

    Raises:
        SpecValidationError: at ``$.source.signal_trigger`` when `sweep.analysis`
            lacks the measurement that the trigger runs, or otherwise at the
            `analysis_bandwidth`, `sample_rate`, or `lo_shift` field of the first
            rejected capture, located by the `sweep.captures` entry and the loop
            point that produced the capture
    """
    from ..lib import compute
    from ..lib.compute import corrections

    if sweep.source.signal_trigger is not None:
        with validation_path('.source', '.signal_trigger'):
            compute.get_trigger_from_spec(sweep.source, sweep.analysis)

    seen = set()
    for capture, origin in sequencing.loop_capture_origins(sweep).items():
        projected = sa.specs.helpers.convert_spec_cached(structs.SensorCapture, capture)
        if projected in seen:
            continue
        seen.add(projected)
        locate = functools.partial(
            sequencing.describe_capture_origin, sweep.loops, capture, origin
        )
        with _located_in_sweep(locate):
            if math.isfinite(capture.analysis_bandwidth):
                with validation_path(
                    *_capture_field_path(origin, 'analysis_bandwidth')
                ):
                    corrections.validate_fir_band(capture)

            if isinstance(capture, structs.FileCapture):
                continue

            mcr = sweep.source.master_clock_rate
            try:
                design = compute.design_resampler(capture, mcr)
            except (ValueError, TypeError):
                field = _rejected_resampler_field(capture, mcr)
                with validation_path(*_capture_field_path(origin, field)):
                    raise

            if compute.needs_resample(design, capture) and corrections.USE_OARESAMPLE:
                with validation_path(*_capture_field_path(origin, 'lo_shift')):
                    corrections.validate_oaresample_shift(design)


def _rejected_resampler_field(
    capture: structs.SensorCapture, master_clock_rate: float
) -> str:
    from ..lib import compute

    if capture.lo_shift == 'none':
        return 'sample_rate'
    unshifted = capture.replace(lo_shift='none')
    try:
        compute.design_resampler(unshifted, master_clock_rate)
    except (ValueError, TypeError):
        return 'sample_rate'
    return 'lo_shift'


@contextlib.contextmanager
def _located_in_sweep(
    locate: Callable[[], tuple[str, ...]],
) -> Generator[None, None, None]:
    """re-raise a `SpecValidationError` at the locations returned by `locate`."""
    try:
        yield
    except SpecValidationError as ex:
        raise ex.at(*locate()) from ex.__cause__


def _capture_field_path(
    origin: sequencing.CaptureOrigin, field: str
) -> tuple[str, ...]:
    """locate `field` in the `captures:` entry of `origin`, as path parts.

    The path is empty for a capture built from loops alone.
    """
    if origin.spec_index is None:
        return ()
    return ('.captures', f'[{origin.spec_index}]', f'.{field}')
