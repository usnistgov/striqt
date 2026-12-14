"""expansion of a sweep specification into the captures run by the sweep"""

from __future__ import annotations as __

import dataclasses
import itertools
import math
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Optional, Protocol, cast

import msgspec

import striqt.analysis as sa
from striqt.analysis.specs.helpers import (
    SpecValidationError,
    _dec_hook,
    frozendict,
)

from . import captures, structs, types

if TYPE_CHECKING:
    from ..lib.typing import SC, TypeAlias

    _LoopPointsDict: TypeAlias = dict[tuple[types.IsIn, str], list]


# %% loop expansion


class CaptureAdjuster(Protocol):
    """a hashable object that computes field values to set on a capture."""

    def __hash__(self) -> int: ...

    def updates(
        self, capture: Mapping[str, Any], source_id: types.SourceID | None
    ) -> dict[str, Any]:
        """return the field values to set on `capture`.

        Args:
            capture: the field values of one capture, keyed by field name
            source_id: the hex id of the source for which the values are computed;
                None selects the values common to every source

        Returns:
            a dict of the values to set, keyed by capture field name
        """
        ...

    def path_fields(self, source_id: types.SourceID | None) -> dict[str, str]:
        """return the string values set on every capture, keyed by field name."""
        ...


@dataclasses.dataclass(frozen=True)
class CaptureOrigin:
    """the `sweep.captures` entry and the loop point of one expanded capture."""

    capture_index: int
    """position in the expanded capture tuple"""

    spec_index: Optional[int]
    """index into `sweep.captures`, or None when the sweep lists no captures"""

    loop_points: frozendict
    """the loop value of each looped field, keyed by ``(isin, field)``"""


def loop_captures(
    sweep: structs.Sweep[Any, Any, SC, Any],
    source_id: types.SourceID | None = None,
    *,
    only_fields: tuple[str, ...] | None = None,
    limit: int | None = None,
) -> tuple[SC, ...]:
    """expand `sweep.loops` over `sweep.captures` into a flat tuple of captures.

    The loops are nested in declaration order, outermost first, with `sweep.captures`
    innermost. For example, 2 captures under a 3-point loop give 6 captures ordered
    ``(point0, capture0), (point0, capture1), (point1, capture0), ...``. A leading
    `Repeat` is not expanded.

    The capture class is that of `sweep.captures[0]`, or `schema.capture` of the
    sensor binding when `sweep.captures` is empty. The points of a capture loop are
    coerced to the type of the looped field in the capture class.

    Each capture is assembled in 3 passes. A field set in several passes is set to
    the value from the last of those passes:

    1. the entry from `sweep.captures`, with the loop point applied;
    2. the values that the `CaptureAdjuster` from `sweep.capture_adjuster()` returns
       for the output of pass 1 and `source_id`. Pass 2 is omitted when
       `sweep.capture_adjuster()` returns None;
    3. the loop point again.

    When `sweep.captures` is empty, pass 1 starts from the loop point in place of an
    entry. Passes 1 and 2 must then set every required field of the capture class.

    A loop with ``isin='analysis'`` names a measurement parameter. The points of the
    analysis loops are merged into the `adjust_analysis` mapping of the capture for
    every value of `only_fields`.

    The tuple is a function of 8 inputs: `sweep.captures`, `sweep.loops`,
    `sweep.capture_adjuster()`, ``sweep.options.loop_only_nyquist``, the capture class,
    `source_id`, `only_fields`, and `limit`. A repeated call with equal inputs
    returns the identical tuple while the earlier expansion is among the 128 most
    recently used expansions.

    The tuple is empty when the sweep has neither captures nor loop points. The
    tuple is also empty when `loop_only_nyquist` is set and every expanded capture
    has a finite `analysis_bandwidth` above the `sample_rate` of that capture.

    Args:
        sweep: the sweep with the `captures` and `loops` to expand, and with the
            ``options.loop_only_nyquist`` flag
        source_id: the hex id of the source for which pass 2 computes the values;
            None selects the values common to every source
        only_fields: the field names of the capture loops to keep; None selects
            every capture loop
        limit: the maximum number of expanded captures before the
            `loop_only_nyquist` filter; None selects every expanded capture

    Returns:
        the expanded captures in expansion order, as instances of the capture class
        of the sweep

    Raises:
        msgspec.ValidationError: if a capture loop names a field that the capture
            class does not declare, if the sweep has neither captures nor a sensor
            binding, if a loop point does not convert to the type of the capture
            field, or if an expanded capture does not convert to the capture class
            (a `Meta` bound, a `Capture.__post_init__` rule, or a required field
            left unset)
    """

    args, kws = _expansion_args(
        sweep, source_id, only_fields, limit, sweep.options.loop_only_nyquist
    )
    return _expand_capture_loops_with_origins(*args, **kws)[0]


def repeat_captures(
    sweep: structs.Sweep[Any, Any, SC, Any],
    source_id: types.SourceID | None = None,
) -> tuple[SC, ...]:
    """return the captures that `sweep` runs, repeated by a leading `Repeat`.

    A `Repeat` at ``sweep.loops[0]`` repeats the `loop_captures` tuple `count` times,
    one whole pass after another. Every other loop is expanded by `loop_captures`.

    Args:
        sweep: the sweep to expand, as `loop_captures`
        source_id: as `loop_captures`

    Returns:
        `count` copies of the `loop_captures` tuple under a leading `Repeat`, otherwise
        the `loop_captures` tuple

    Raises:
        msgspec.ValidationError: as `loop_captures`
    """
    captures = loop_captures(sweep, source_id)
    if len(sweep.loops) > 0 and isinstance(sweep.loops[0], structs.Repeat):
        captures = sweep.loops[0].count * captures
    return captures


def count_acquisitions(
    sweep: structs.Sweep[Any, Any, SC, Any],
    source_id: types.SourceID | None = None,
    *,
    loop: bool = False,
) -> int:
    """return the number of acquisitions produced by one run of `sweep`.

    Each capture returned by `repeat_captures` contributes `burst` acquisitions. A
    segment dropped at run time under ``bursts.on_gap='skip'`` is counted, so the
    count is an upper bound on the number of acquisitions delivered.

    Args:
        sweep: the sweep to expand, as `loop_captures`
        source_id: as `loop_captures`
        loop: True selects the unbounded run that cycles through the captures

    Returns:
        the acquisition count, or -1 when `loop` is True
    """
    if loop:
        return -1
    return sum(c.burst for c in repeat_captures(sweep, source_id))


def expand_bursts(captures: Iterable[SC]) -> tuple[SC, ...]:
    """return `captures` with each entry repeated `burst` times in place."""
    return tuple(c for c in captures for _ in range(c.burst))


def loop_capture_origins(
    sweep: structs.Sweep[Any, Any, SC, Any],
    source_id: types.SourceID | None = None,
    *,
    only_fields: tuple[str, ...] | None = None,
    limit: int | None = None,
) -> frozendict[SC, CaptureOrigin]:
    """map each capture returned by `loop_captures` to the origin of the capture.

    The arguments are those of `loop_captures`.

    Returns:
        a `frozendict` from each distinct capture to the `CaptureOrigin` of the first
        occurrence of the capture, keyed in expansion order

    Raises:
        msgspec.ValidationError: if `loop_captures` raises for the same arguments
    """
    args, kws = _expansion_args(
        sweep, source_id, only_fields, limit, sweep.options.loop_only_nyquist
    )
    captures, origins = _expand_capture_loops_with_origins(*args, **kws)

    # setdefault keeps the first origin of a repeated capture, where
    # frozendict(zip(...)) would keep the last
    first: dict[SC, CaptureOrigin] = {}
    for capture, origin in zip(captures, origins):
        first.setdefault(capture, origin)

    return frozendict(first)


@sa.util.lru_cache()
def max_by_frequency(
    field: str,
    sweep_captures: tuple[structs.SoapyCapture, ...],
    loops: tuple[structs.LoopSpec, ...] = (),
) -> dict[types.Port, dict[types.CenterFrequency, Any]]:
    """return the maximum of `field` over the expanded captures.

    The maximum is taken per port and center frequency.
    """

    map = {}
    looped_captures = _expand_capture_loops_with_origins(
        sweep_captures, loops, only_fields=(field, 'center_frequency')
    )[0]

    for c in looped_captures:
        for pc in captures.split_capture_ports(c):
            current = map.setdefault(pc.port, {}).setdefault(pc.center_frequency, None)
            v = getattr(pc, field)

            if current is None or v > current:
                map[pc.port][pc.center_frequency] = v

    return map


@sa.util.lru_cache()
def adjust_analysis(
    analyses: structs.AnalysisGroup,
    adjust_analysis: Mapping[str, Any] | None,
) -> structs.AnalysisGroup:
    if adjust_analysis is None or len(adjust_analysis) == 0:
        return analyses

    result = analyses.to_dict(unfreeze=True)

    used_names = set()

    for analysis_kws in result.values():
        matching_names = analysis_kws.keys() & adjust_analysis.keys()
        used_names |= matching_names
        for field in matching_names:
            analysis_kws[field] = adjust_analysis[field]

    unused_names = adjust_analysis.keys() - used_names

    if len(unused_names) > 0:
        logger = sa.util.get_logger('sweep')
        logger.warning(
            f'analysis_adjust keys {unused_names} do not match any analysis parameters'
        )

    return sa.specs.helpers.freeze(type(analyses).from_dict(result))


def _acquisition_value(
    name: str, capture: structs.SensorCapture, source: structs.Source
) -> Any:
    """return the field `name` read from `capture`, or else from `source`.

    The return value is None when neither struct has the field, or when the field
    is nan.
    """
    if name in capture.__struct_fields__:
        value = getattr(capture, name)
    elif name in source.__struct_fields__:
        value = getattr(source, name)
    else:
        return None

    if isinstance(value, float) and math.isnan(value):
        return None
    return value


@sa.util.lru_cache()
def bind_acquisition_fields(
    analysis: structs.AnalysisGroup,
    capture: structs.SensorCapture,
    source: structs.Source,
) -> structs.AnalysisGroup:
    """return `analysis` with the acquisition fields set from `capture` and `source`.

    The acquisition fields are the fields that an enabled measurement spec marks
    with `sa.specs.helpers.ACQUISITION`. An acquisition field left at None is set to
    the field with the same name in `capture`, or else in `source`. An acquisition
    field with a value other than None is kept.

    Returns:
        an analysis group with the type of `analysis`; an acquisition field stays
        None when neither `capture` nor `source` has the field, or when the value is
        nan
    """
    changes: dict[str, Any] = {}
    for meas_name in analysis.__struct_fields__:
        spec = getattr(analysis, meas_name)
        if spec is None:
            continue

        updates: dict[str, Any] = {}
        for name in sa.specs.helpers.acquisition_fields(type(spec)):
            if getattr(spec, name) is not None:
                continue
            value = _acquisition_value(name, capture, source)
            if value is not None:
                updates[name] = value

        if updates:
            changes[meas_name] = msgspec.structs.replace(spec, **updates)

    if not changes:
        return analysis
    return msgspec.structs.replace(analysis, **changes)


def bind_analysis(
    analysis: structs.AnalysisGroup,
    capture: structs.SensorCapture,
    source: structs.Source,
) -> structs.AnalysisGroup:
    """return `analysis` adjusted for `capture`, with the acquisition fields set.

    The return value is `analysis` after 2 steps: `adjust_analysis` with
    `capture.adjust_analysis`, then `bind_acquisition_fields`. A value set by
    `capture.adjust_analysis` on an acquisition field is thus kept.

    Args:
        capture: an expanded capture of the sweep, read for `adjust_analysis` and
            for the acquisition fields
        source: read for each acquisition field that `capture` lacks
    """
    adjusted = adjust_analysis(analysis, capture.adjust_analysis)
    return bind_acquisition_fields(adjusted, capture, source)


def analysis_adjustments(
    template: structs.AnalysisGroup, adjusted: structs.AnalysisGroup
) -> dict[str, Any]:
    """return the `adjust_analysis` mapping that changes `template` into `adjusted`.

    Args:
        template: the analysis group to adjust
        adjusted: a group of the same type with the same measurements enabled

    Returns:
        a dict from the name of each measurement field that differs between the 2
        groups to the value in `adjusted`

    Raises:
        ValueError: if the 2 groups differ in type or in the measurements enabled, or
            if `adjust_analysis` does not return `adjusted` for `template` and the
            mapping, which is the case when 2 measurements require different values
            for fields with the same name
    """
    names = type(adjusted).__struct_fields__
    enabled = [name for name in names if getattr(adjusted, name) is not None]
    if type(template) is not type(adjusted) or enabled != [
        name for name in names if getattr(template, name) is not None
    ]:
        raise ValueError(
            'Expected 2 analysis groups of one type with the same measurements enabled'
        )

    result: dict[str, Any] = {}
    for name in enabled:
        before, after = getattr(template, name), getattr(adjusted, name)
        for field in type(after).__struct_fields__:
            value = getattr(after, field)
            if value != getattr(before, field):
                result[field] = value

    # `adjust_analysis` sets a value on every measurement field with the name of a
    # key, so the check fails when 2 fields with the same name differ in value
    if adjust_analysis(template, sa.specs.helpers.freeze(result)) != adjusted:
        raise ValueError(
            f'Expected one value for each of the fields {sorted(result)!r} across the '
            'measurements'
        )
    return result


def _resolve_capture_cls(sweep: structs.CapturePlan[Any, Any, SC, Any]) -> type[SC]:
    if len(sweep.captures) > 0:
        return type(sweep.captures[0])
    elif sweep.sensor is None:
        raise SpecValidationError(
            'Expected a non-empty `captures` list, unless the sweep is bound to a '
            'sensor with striqt.sensor.bind_sensor',
            ('.captures',),
        )
    else:
        from .dataclasses import Schema

        assert isinstance(sweep.schema, Schema)
        return sweep.schema.capture


def _expansion_args(
    plan: structs.CapturePlan[Any, Any, SC, Any],
    source_id: types.SourceID | None,
    only_fields: tuple[str, ...] | None,
    limit: int | None,
    loop_only_nyquist: bool,
) -> tuple[tuple, dict]:
    """marshal `plan` into the arguments of `_expand_capture_loops_with_origins`."""

    args = (plan.captures, plan.loops, plan.capture_adjuster())
    # lru_cache keys on keyword insertion order, so one fixed order maps equal plans
    # to one cache entry and the expanded captures are identical, not just equal
    kws = {
        'source_id': source_id,
        'cls': _resolve_capture_cls(plan),
        'only_fields': only_fields,
        'loop_only_nyquist': loop_only_nyquist,
        'limit': limit,
    }
    return args, kws


@sa.util.lru_cache()
def _expand_capture_loops_with_origins(
    captures: tuple[SC, ...],
    loops: tuple[structs.LoopSpec, ...],
    adjust: CaptureAdjuster | None = None,
    *,
    source_id: types.SourceID | None = None,
    cls: type[SC] | None = None,
    only_fields: tuple[str, ...] | None = None,
    loop_only_nyquist: bool = False,
    limit: int | None = None,
) -> tuple[tuple[SC, ...], tuple[CaptureOrigin, ...]]:
    """expand `loops` over `captures` into captures paired with the origin of each.

    The precedence rules and the other arguments are those of `loop_captures`.

    Args:
        cls: the capture class to instantiate; required when `captures` is empty

    Returns:
        ``(captures, origins)`` of equal length, in expansion order after the
        `loop_only_nyquist` filter

    Raises:
        msgspec.ValidationError: as `loop_captures`
    """
    if len(captures) == 0 and len(loops) == 0:
        return (), ()
    if cls is None:
        assert len(captures) > 0
        cls = type(captures[0])
    assert issubclass(cls, structs.Capture)

    loop_points = _build_loop_points_dict(loops, cls, only_fields)

    if len(captures) == 0 and len(loop_points) == 0:
        # a capture of field defaults is not built without captures or loop points
        return (), ()

    loop_starts = {k: v[0] for k, v in loop_points.items() if len(v) > 0}
    defaults = _merge_analysis_loops(loop_starts)
    loop_combos = itertools.product(*loop_points.values())

    cdicts = cast(tuple[dict, ...], _to_builtins(captures))
    spec_indexes: list[int | None] = (
        list(range(len(cdicts))) if len(cdicts) > 0 else [None]
    )

    result = []
    origins = []
    for i, values in enumerate(loop_combos):
        if limit is not None and i * len(captures) >= limit:
            break

        point = dict(zip(loop_points.keys(), values))
        loop_point = _merge_analysis_loops(point)

        if len(cdicts) > 0:
            new = (_merge_capture_updates(defaults, c, loop_point) for c in cdicts)
        else:
            new = [_merge_capture_updates(defaults, loop_point)]

        if adjust is not None:
            # `adjust.updates` reads the fields of the looped capture, so the loop
            # point is applied before the updates. The loop point is applied again
            # after the updates, so a field named in both a loop and an update is
            # set to the loop value
            new = (
                _merge_capture_updates(c, adjust.updates(c, source_id), loop_point)
                for c in new
            )

        # analysis loop points are not coerced in _build_loop_points_dict and may
        # still be an unhashable list or dict from yaml
        frozen_point = frozendict({
            k: sa.specs.helpers.freeze(v) for k, v in point.items()
        })

        result += list(new)
        origins += [
            CaptureOrigin(0, spec_index, frozen_point) for spec_index in spec_indexes
        ]

    if limit is not None:
        result = result[:limit]
        origins = origins[:limit]

    if len(result) == 0:
        return (), ()
    else:
        try:
            expanded = msgspec.convert(
                result, tuple[cls, ...], strict=False, dec_hook=_dec_hook
            )
        except msgspec.ValidationError as ex:
            raise _expanded_capture_error(loops, result, origins, cls, ex) from ex

    if loop_only_nyquist:
        keep = [
            (c, o)
            for c, o in zip(expanded, origins)
            if not math.isfinite(c.analysis_bandwidth)
            or c.sample_rate >= c.analysis_bandwidth
        ]
        expanded = tuple(c for c, _ in keep)
        origins = [o for _, o in keep]

    # the position in the returned tuple is known only after the nyquist filter
    numbered = tuple(
        CaptureOrigin(i, o.spec_index, o.loop_points) for i, o in enumerate(origins)
    )

    return expanded, numbered


@sa.util.lru_cache()
def _build_loop_points_dict(
    loops: tuple[structs.LoopBase, ...],
    capture_cls: type[SC],
    only_fields: tuple[str, ...] | None = None,
) -> _LoopPointsDict:
    """map ``(isin, field)`` to the points of each loop in `loops`.

    Capture loop points are coerced to the capture field type, while analysis loop
    points are left as decoded.

    Args:
        loops: the loops of the sweep, in declaration order
        capture_cls: the capture class that declares the looped capture fields
        only_fields: the field names of the capture loops to keep, beside every
            analysis loop; None selects every capture loop

    Returns:
        the points of each loop with a `field`, in `loops` order, keyed by
        ``(loop.isin, loop.field)``; `repeat` loops are omitted

    Raises:
        SpecValidationError: at ``$.loops`` for a capture loop over a field not
            declared by `capture_cls`, or at ``$.loops[i]`` for a point that
            does not convert to the type of the field
    """
    loop_points: _LoopPointsDict = {}
    loop_indexes: dict[tuple[types.IsIn, str], int] = {}

    for index, loop in enumerate(loops):
        if loop.field is None:
            continue
        loop_points[loop.isin, loop.field] = loop.get_points()
        loop_indexes[loop.isin, loop.field] = index

    if only_fields is not None:
        loop_points = {
            (isin, name): points
            for (isin, name), points in loop_points.items()
            if isin == 'analysis' or name in only_fields
        }

    field_types = sa.specs.helpers.get_capture_field_types(capture_cls)
    available = {name for isin, name in loop_points if isin == 'capture'}

    extra = available - set(field_types)
    if len(extra) > 0:
        raise SpecValidationError(
            f'Object contains unknown field `{min(extra)}` for capture type '
            f'`{sa.util.qualified_name(capture_cls)}`',
            ('.loops',),
        )

    for (isin, name), points in loop_points.items():
        if isin != 'capture':
            continue
        try:
            loop_points[isin, name] = msgspec.convert(
                points, list[field_types[name]], strict=False, dec_hook=_dec_hook
            )
        except msgspec.ValidationError as ex:
            raise _loop_point_error(
                loop_indexes[isin, name], name, points, field_types[name], ex
            ) from ex

    return loop_points


def _locate_conversion_failure(
    values: Iterable[Any], element_type: Any
) -> tuple[int, msgspec.ValidationError] | None:
    """return the first element of `values` not convertible to `element_type` alone.

    Returns:
        ``(index, error)`` of the first element that does not convert, or None when
        no single element reproduces the failure of the bulk conversion
    """
    for index, value in enumerate(values):
        try:
            msgspec.convert(value, element_type, strict=False, dec_hook=_dec_hook)
        except msgspec.ValidationError as element_ex:
            return index, element_ex

    return None


def _loop_point_error(
    index: int,
    name: str,
    points: list,
    field_type: Any,
    ex: msgspec.ValidationError,
) -> SpecValidationError:
    """build the error for the loop at ``$.loops[index]`` with unconvertible points.

    Returns:
        a `SpecValidationError` naming the first point that does not convert alone
        and the field `name`, or one with the message of `ex` when no single point
        reproduces the failure
    """
    path = ('.loops', f'[{index}]')
    located = _locate_conversion_failure(points, field_type)

    if located is None:
        return SpecValidationError(str(ex), path)

    point_index, point_ex = located
    point = points[point_index]
    return SpecValidationError(
        f'{point_ex} for loop point {point!r} over field `{name}`', path
    )


def _expanded_capture_error(
    loops: tuple[structs.LoopBase, ...],
    captures: list[dict],
    origins: list[CaptureOrigin],
    capture_cls: type[SC],
    ex: msgspec.ValidationError,
) -> msgspec.ValidationError:
    """build the error for an invalid expanded capture, located in the sweep.

    Returns:
        a `SpecValidationError` at the locations `describe_capture_origin` gives for
        the first capture that does not convert alone, or `ex` unchanged when no
        single capture reproduces the failure
    """
    located = _locate_conversion_failure(captures, capture_cls)

    if located is None:
        return ex

    index, capture_ex = located
    locations = describe_capture_origin(loops, captures[index], origins[index])

    if isinstance(capture_ex, SpecValidationError):
        return capture_ex.at(*locations)

    return SpecValidationError(str(capture_ex), locations=locations)


def _merge_analysis_loops(points: _LoopPointsDict) -> dict[str, Any]:
    """regroup `points` by field, with analysis points under ``'adjust_analysis'``"""

    updates: dict[str, Any] = {}
    analysis_updates = {}
    for (target, field), value in points.items():
        if target == 'capture':
            updates[field] = value
        else:
            analysis_updates[field] = value
    if analysis_updates:
        updates['adjust_analysis'] = analysis_updates

    return updates


def _merge_capture_updates(*dicts: dict[str, Any]) -> dict[str, Any]:
    """merge `dicts` left to right, with the later value of a repeated key winning.

    The ``'adjust_analysis'`` mappings of the dicts are merged the same way into
    one mapping.
    """
    capture = {}
    adjust_analysis = {}
    for d in dicts:
        adjust_analysis.update(d.get('adjust_analysis', {}))
        capture.update(d)
    if adjust_analysis:
        capture['adjust_analysis'] = adjust_analysis
    return capture


def _to_builtins(obj: Any) -> Any:
    return msgspec.to_builtins(obj, enc_hook=sa.specs.helpers._enc_hook)


# %% describing captures


@sa.util.lru_cache()
def describe_capture(
    capture: structs.Capture,
    fields: tuple[str, ...],
    *,
    join: str = ', ',
) -> str:
    """return the `fields` of `capture` as ``name: value`` text joined by `join`."""
    diffs = []

    for name in fields:
        desc = sa.labels.describe_field(capture, name, sep=': ')
        diffs.append(desc)

    return join.join(diffs)


@dataclasses.dataclass(frozen=True)
class LoopChoices:
    """the values of one loop of a sweep, with a text label for each value."""

    field: str
    """the capture field or measurement parameter that the loop varies"""

    isin: types.IsIn
    """``'capture'`` when `field` is a capture field, ``'analysis'`` when `field`
    is a measurement parameter"""

    values: tuple[Any, ...]
    """the distinct loop points in order of first appearance in the expanded plan,
    coerced to the field type for a capture loop and as decoded for an analysis
    loop"""

    labels: tuple[str, ...]
    """one label per entry of `values`, in the units of the capture field for a
    capture loop and as ``repr`` for an analysis loop"""


@dataclasses.dataclass(frozen=True)
class PlanChoices:
    """the capture entries and loop values of a sweep, labeled for selection."""

    captures: tuple[str, ...]
    """one label ``'capture {i}'`` per entry of `sweep.captures`, in order; empty when
    the sweep lists no captures"""

    loops: tuple[LoopChoices, ...]
    """one entry per loop of `sweep.loops` with a `field`, in declaration order"""


def plan_choices(
    sweep: structs.Sweep[Any, Any, SC, Any],
    source_id: types.SourceID | None = None,
) -> PlanChoices:
    """list the capture entries and loop values of `sweep` as labeled choices.

    The loop values are read in expansion order from the origins returned by
    `loop_capture_origins`. A loop that contributes no point to the expanded plan is
    listed with empty `values` and `labels`.

    Args:
        sweep: the sweep to expand, as `loop_captures`
        source_id: as `loop_captures`

    Returns:
        the `PlanChoices` of `sweep`

    Raises:
        msgspec.ValidationError: as `loop_captures`
    """
    origins = tuple(loop_capture_origins(sweep, source_id).values())
    capture_cls = _resolve_capture_cls(sweep)

    loops = []
    for loop in sweep.loops:
        if loop.field is None:
            continue
        key = (loop.isin, loop.field)
        values = tuple(
            dict.fromkeys(o.loop_points[key] for o in origins if key in o.loop_points)
        )
        if loop.isin == 'capture':
            m = sa.labels.measurand_from_field(capture_cls, loop.field)
        else:
            m = None
        labels = tuple(sa.labels.describe_value(v, m) for v in values)
        loops.append(LoopChoices(loop.field, loop.isin, values, labels))

    return PlanChoices(
        captures=tuple(f'capture {i}' for i in range(len(sweep.captures))),
        loops=tuple(loops),
    )


def _same(a: Any, b: Any) -> bool:
    return a is b or bool(a == b)


def select_plan(
    sweep: structs.Sweep[Any, Any, SC, Any],
    source_id: types.SourceID | None = None,
    *,
    capture: int | None = None,
    loops: Mapping[tuple[str, str], Any] | None = None,
) -> tuple[SC, ...]:
    """return the expanded captures that match a capture entry and loop values.

    Args:
        sweep: the sweep to expand, as `loop_captures`
        source_id: as `loop_captures`
        capture: the index into `sweep.captures` of the entry to keep; `None` keeps
            every entry
        loops: the value to keep for each loop, keyed by ``(isin, field)``; every
            value is kept for a loop absent from the mapping, and for `None`

    Returns:
        the matching captures of `loop_capture_origins`, in expansion order, or
        empty when none match

    Raises:
        KeyError: if a key of `loops` names no loop of `sweep`
        msgspec.ValidationError: as `loop_captures`
    """
    known = {(loop.isin, loop.field) for loop in sweep.loops if loop.field is not None}
    wanted = {} if loops is None else dict(loops)
    unknown = set(wanted) - known
    if len(unknown) > 0:
        raise KeyError(f'no loop in the sweep matches {min(unknown)!r}')

    frozen = {k: sa.specs.helpers.freeze(v) for k, v in wanted.items()}

    def matches(origin: CaptureOrigin) -> bool:
        if capture is not None and origin.spec_index != capture:
            return False
        return all(
            k in origin.loop_points and _same(origin.loop_points[k], v)
            for k, v in frozen.items()
        )

    origins = loop_capture_origins(sweep, source_id)
    return tuple(c for c, o in origins.items() if matches(o))


def describe_capture_origin(
    loops: tuple[structs.LoopBase, ...],
    capture: structs.SensorCapture | Mapping[str, Any],
    origin: CaptureOrigin,
) -> tuple[str, ...]:
    """return the locations of an expanded capture in the sweep spec.

    The return value has up to 2 location strings, in this order:

    - ``'.loops: {...}'`` with the repr of the loop point dict, when the dict is not
      empty;
    - ``'.captures[i]'``, when `origin.spec_index` is the integer ``i``.

    When `loops` holds a `Repeat`, the loop point dict has 1 entry with the loop tag
    as the key and 0 as the value. The dict has 1 entry per loop with a point in
    `origin`, with the field name as the key. The value for a capture loop is the
    value of the field in `capture`, and the value for an analysis loop is the point
    in `origin`. The entries are in `loops` order.

    Args:
        loops: the `loops` of the sweep, in declaration order
        capture: the expanded capture, or the mapping assembled by the expansion
            for a capture that failed to convert to the capture class
        origin: the `CaptureOrigin` at the position of `capture` in the expansion

    Returns:
        a tuple of 0, 1, or 2 location strings
    """
    points = {}

    for loop in loops:
        if loop.field is None:
            # a Repeat is not expanded here, so only the first pass is validated
            points[type(loop).__struct_config__.tag] = 0
        elif (loop.isin, loop.field) not in origin.loop_points:
            # dropped by only_fields
            continue
        elif loop.isin == 'capture':
            # the capture value is the coerced value
            points[loop.field] = _read_capture_field(capture, loop.field)
        else:
            points[loop.field] = origin.loop_points[loop.isin, loop.field]

    locations = []

    if len(points) > 0:
        locations.append(f'.loops: {points!r}')

    if origin.spec_index is not None:
        locations.append(f'.captures[{origin.spec_index}]')

    return tuple(locations)


def _read_capture_field(
    capture: structs.SensorCapture | Mapping[str, Any], field: str
) -> Any:
    if isinstance(capture, Mapping):
        return capture[field]
    else:
        return getattr(capture, field)
