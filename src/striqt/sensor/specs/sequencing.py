"""expansion of a sweep specification into the captures run by the sweep"""

from __future__ import annotations as __

import contextlib
import dataclasses
import itertools
import math
from collections.abc import Generator, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Optional, cast

import striqt.analysis as sa
from striqt.analysis.specs.helpers import Loc, error_at, frozendict

from . import captures, structs, types

if TYPE_CHECKING:
    from ..lib.typing import SC, TypeAlias

    _LoopPointsDict: TypeAlias = dict[str, list]


# %% loop expansion


@dataclasses.dataclass(frozen=True)
class CaptureOrigin:
    """the position in `sweep.captures` of the entry from which a capture is expanded."""

    spec_index: Optional[int]
    """index into `sweep.captures`, or None when the sweep lists no captures"""


def loop_captures(
    sweep: structs.Sweep[Any, Any, SC, Any],
    *,
    limit: int | None = None,
) -> tuple[SC, ...]:
    """expand `sweep.loops` over `sweep.captures` into a flat tuple of captures.

    The loops are nested in declaration order, outermost first, with `sweep.captures`
    innermost. For example, 2 captures under a 3-point loop give 6 captures ordered
    ``(point0, capture0), (point0, capture1), (point1, capture0), ...``. A leading
    `Repeat` is not expanded.

    The capture class is that of `sweep.captures[0]`, or `schema.capture` of the
    action binding when `sweep.captures` is empty. The points of a loop are coerced
    to the type of the looped field in the capture class.

    Each capture is the entry from `sweep.captures` with the loop point applied, so
    a field named in both the entry and a loop is set to the loop value. When
    `sweep.captures` is empty, each capture is built from the loop point, so the
    loops must set every required field of the capture class.

    The tuple is a function of 5 inputs: `sweep.captures`, `sweep.loops`,
    ``sweep.options.loop_only_nyquist``, the capture class, and `limit`. A repeated
    call with equal inputs returns the identical tuple while the earlier expansion
    is among the 128 most recently used expansions.

    The tuple is empty when the sweep has neither captures nor loop points. The
    tuple is also empty when `loop_only_nyquist` is set and every expanded capture
    has a finite `analysis_bandwidth` above the `sample_rate` of that capture.

    Args:
        sweep: the sweep with the `captures` and `loops` to expand, and with the
            ``options.loop_only_nyquist`` flag
        limit: the maximum number of expanded captures before the
            `loop_only_nyquist` filter; None selects every expanded capture

    Returns:
        the expanded captures in expansion order, as instances of the capture class
        of the sweep

    Raises:
        ValidationError: if a loop names a field not declared by the capture
            class, if the sweep has neither captures nor an action binding, if a loop point does not
            convert to the type of the capture field, or if an expanded capture does not convert to the capture class
            (a `Meta` bound, a rule of a `Capture` validator, or a required field
            left unset)
    """

    return _expand_plan(sweep, limit)[0]


def repeat_captures(
    sweep: structs.Sweep[Any, Any, SC, Any],
) -> tuple[SC, ...]:
    """return the captures that `sweep` runs, repeated by a leading `Repeat`.

    A `Repeat` at ``sweep.loops[0]`` repeats the `loop_captures` tuple `count` times,
    one whole pass after another. Every other loop is expanded by `loop_captures`.

    Args:
        sweep: the sweep to expand, as `loop_captures`

    Returns:
        `count` copies of the `loop_captures` tuple under a leading `Repeat`, otherwise
        the `loop_captures` tuple

    Raises:
        ValidationError: as `loop_captures`
    """
    captures = loop_captures(sweep)
    if len(sweep.loops) > 0 and isinstance(sweep.loops[0], structs.Repeat):
        captures = sweep.loops[0].count * captures
    return captures


def count_acquisitions(
    sweep: structs.Sweep[Any, Any, SC, Any],
    *,
    loop: bool = False,
) -> int:
    """return the number of acquisitions produced by one run of `sweep`.

    Each capture returned by `repeat_captures` contributes `burst` acquisitions. A
    segment dropped at run time under ``bursts.on_gap='skip'`` is counted, so the
    count is an upper bound on the number of acquisitions delivered.

    Args:
        sweep: the sweep to expand, as `loop_captures`
        loop: True selects the unbounded run that cycles through the captures

    Returns:
        the acquisition count, or -1 when `loop` is True
    """
    if loop:
        return -1
    return sum(c.burst for c in repeat_captures(sweep))


def loop_capture_origins(
    sweep: structs.Sweep[Any, Any, SC, Any],
) -> frozendict[SC, CaptureOrigin]:
    """map each capture returned by `loop_captures` to the origin of the capture.

    Args:
        sweep: the sweep to expand, as `loop_captures`

    Returns:
        a `frozendict` from each distinct capture to the `CaptureOrigin` of the first
        occurrence of the capture, keyed in expansion order

    Raises:
        ValidationError: as `loop_captures`
    """
    captures, origins = _expand_plan(sweep)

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


def located_captures(
    plan: structs.CapturePlan[Any, Any, SC, Any],
) -> Iterator[tuple[SC, CaptureLocation]]:
    """iterate the expanded captures of `plan` with the location of each.

    The `loop_only_nyquist` filter is applied only to a plan with an `options` field.

    Yields:
        ``(capture, where)`` in expansion order, where `where` is the return value
        of `locate_capture` for `capture`; iteration ends when the captures are
        exhausted

    Raises:
        ValidationError: as `loop_captures`
    """
    for capture, origin in zip(*_expand_plan(plan)):
        yield capture, locate_capture(plan.loops, capture, origin)


def field_values(
    plan: structs.CapturePlan[Any, Any, Any, Any], field: str
) -> tuple[Any, ...]:
    """return the values of the capture field `field` set by the loops or the captures of `plan`.

    For a plan with a loop over `field`, the values are the points of that loop, in
    loop order. Otherwise, the values are the distinct values of `field` in the
    entries of `plan.captures`, in the order of first appearance.

    Returns:
        the values, not coerced to the type of the capture field; empty for a plan
        with no loop over `field` and no captures
    """
    for loop in plan.loops:
        if loop.field == field:
            return tuple(loop.get_points())

    values: list[Any] = []
    for capture in plan.captures:
        value = getattr(capture, field)
        if value not in values:
            values.append(value)
    return tuple(values)


def port_values(plan: structs.CapturePlan[Any, Any, Any, Any]) -> tuple[Any, ...]:
    """return the `port` values set by the loops or the captures of `plan`.

    For a plan with a loop over `port`, the values are the points of that loop, in
    loop order. Otherwise, the values are the distinct `port` values of the entries
    of `plan.captures`, in the order of first appearance.

    Returns:
        the `port` values, each a port index or a tuple of port indexes
    """
    return field_values(plan, 'port')


def sweep_ports(
    plan: structs.CapturePlan[Any, Any, Any, Any],
) -> tuple[int, ...]:
    """return the receiver port indexes named by the captures of `plan`.

    The indexes are read from `port_values`, so the port of a capture removed by the
    `loop_only_nyquist` filter is included.

    Returns:
        the distinct port indexes in ascending order
    """
    ports = {
        int(port)
        for value in port_values(plan)
        if value is not None
        for port in captures.ensure_tuple(value)
    }
    return tuple(sorted(ports))


def _expand_plan(
    plan: structs.CapturePlan[Any, Any, SC, Any],
    limit: int | None = None,
) -> tuple[tuple[SC, ...], tuple[CaptureOrigin, ...]]:
    """return the expanded captures of `plan` and the `CaptureOrigin` of each.

    Raises:
        SpecValidationError: if `plan` has neither captures nor an action binding
    """
    if len(plan.captures) == 0 and plan.implementation is None:
        raise error_at(
            'Expected a non-empty `captures` list, unless the sweep is bound to a '
            'sensor with striqt.sensor.bind_action',
            ('captures',),
        )

    # a `CapturePlan` other than a `Sweep` may have no `options`
    options = getattr(plan, 'options', None)

    # lru_cache keys on keyword insertion order, so one fixed order maps equal plans
    # to one cache entry and the expanded captures are identical, not just equal
    return _expand_capture_loops_with_origins(
        plan.captures,
        plan.loops,
        cls=cast('type[SC]', captures.get_capture_type(plan)),
        loop_only_nyquist=options is not None and options.loop_only_nyquist,
        limit=limit,
    )


@sa.util.lru_cache()
def _expand_capture_loops_with_origins(
    captures: tuple[SC, ...],
    loops: tuple[structs.LoopSpec, ...],
    *,
    cls: type[SC] | None = None,
    only_fields: tuple[str, ...] | None = None,
    loop_only_nyquist: bool = False,
    limit: int | None = None,
) -> tuple[tuple[SC, ...], tuple[CaptureOrigin, ...]]:
    """expand `loops` over `captures` into captures paired with the origin of each.

    Args:
        cls: the capture class to instantiate; required when `captures` is empty

    Returns:
        ``(captures, origins)`` of equal length, in expansion order after the
        `loop_only_nyquist` filter

    Raises:
        ValidationError: if an expanded capture does not convert to `cls`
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

    defaults = {k: v[0] for k, v in loop_points.items() if len(v) > 0}
    loop_combos = itertools.product(*loop_points.values())

    cdicts = cast(
        'tuple[Mapping[str, Any], ...]', sa.specs.helpers.to_builtins(captures, True)
    )
    spec_indexes: list[int | None] = (
        list(range(len(cdicts))) if len(cdicts) > 0 else [None]
    )

    result = []
    origins = []
    for i, values in enumerate(loop_combos):
        if limit is not None and i * len(captures) >= limit:
            break

        loop_point = dict(zip(loop_points.keys(), values))

        if len(cdicts) > 0:
            new = ({**defaults, **c, **loop_point} for c in cdicts)
        else:
            new = [{**defaults, **loop_point}]

        result += list(new)
        origins += [CaptureOrigin(spec_index) for spec_index in spec_indexes]

    if limit is not None:
        result = result[:limit]
        origins = origins[:limit]

    if len(result) == 0:
        return (), ()
    else:
        try:
            expanded = sa.specs.helpers.convert(result, tuple[cls, ...])
        except sa.specs.ValidationError as ex:
            kept = tuple(
                loop
                for loop in loops
                if loop.field is None or loop.field in loop_points
            )
            # the first part of the `loc` is the index of the expanded capture
            first = ex.errors(include_url=False)[0]
            index, *parts = first['loc']
            index = int(index)
            where = locate_capture(kept, result[index], origins[index])
            raise capture_error(first['msg'], where, *parts) from ex

    if loop_only_nyquist:
        keep = [
            (c, o)
            for c, o in zip(expanded, origins)
            if not math.isfinite(c.analysis_bandwidth)
            or c.sample_rate >= c.analysis_bandwidth
        ]
        expanded = tuple(c for c, _ in keep)
        origins = [o for _, o in keep]

    return expanded, tuple(origins)


@sa.util.lru_cache()
def _build_loop_points_dict(
    loops: tuple[structs.LoopBase, ...],
    capture_cls: type[SC],
    only_fields: tuple[str, ...] | None = None,
) -> _LoopPointsDict:
    """map the field name of each loop in `loops` to the points of the loop.

    The points are coerced to the type of the capture field.

    Args:
        loops: the loops of the sweep, in declaration order
        capture_cls: the capture class that declares the looped fields
        only_fields: the field names of the loops to keep; None selects every loop

    Returns:
        the points of each loop with a `field`, in `loops` order, keyed by
        `loop.field`; `repeat` loops are omitted

    Raises:
        SpecValidationError: at ``('loops',)`` for a loop over a field not declared by
            `capture_cls`, or at ``('loops', i)`` for a point that does not convert to
            the type of the field
    """
    loop_points: _LoopPointsDict = {}
    loop_indexes: dict[str, int] = {}

    for index, loop in enumerate(loops):
        if loop.field is None:
            continue
        loop_points[loop.field] = loop.get_points()
        loop_indexes[loop.field] = index

    if only_fields is not None:
        loop_points = {
            name: points for name, points in loop_points.items() if name in only_fields
        }

    field_types = sa.specs.helpers.field_types(capture_cls)

    extra = set(loop_points) - set(field_types)
    if len(extra) > 0:
        raise error_at(
            f'Object contains unknown field `{min(extra)}` for capture type '
            f'`{sa.util.qualified_name(capture_cls)}`',
            ('loops',),
        )

    for name, points in loop_points.items():
        try:
            loop_points[name] = sa.specs.helpers.convert(
                points, list[field_types[name]]
            )
        except sa.specs.ValidationError as ex:
            first = ex.errors(include_url=False)[0]
            raise error_at(
                f'{first["msg"]} for loop point {first["input"]!r} over field `{name}`',
                ('loops', loop_indexes[name]),
            ) from ex

    return loop_points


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
    """the name of the looped capture field"""

    values: tuple[Any, ...]
    """the distinct loop points in order of first appearance in the expanded plan,
    coerced to the type of the capture field"""

    labels: tuple[str, ...]
    """one label per entry of `values`, in the units of the capture field"""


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
) -> PlanChoices:
    """list the capture entries and loop values of `sweep` as labeled choices.

    The values of a loop are the values of the looped field in the captures returned
    by `loop_captures`. A loop that contributes no point to the expanded plan is
    listed with empty `values` and `labels`.
    """
    expanded = loop_captures(sweep)
    capture_cls = captures.get_capture_type(sweep)

    loops = []
    for loop in sweep.loops:
        if loop.field is None:
            continue
        values = tuple(dict.fromkeys(getattr(c, loop.field) for c in expanded))
        m = sa.labels.measurand_from_field(capture_cls, loop.field)
        labels = tuple(sa.labels.describe_value(v, m) for v in values)
        loops.append(LoopChoices(loop.field, values, labels))

    return PlanChoices(
        captures=tuple(f'capture {i}' for i in range(len(sweep.captures))),
        loops=tuple(loops),
    )


def _same(a: Any, b: Any) -> bool:
    return a is b or bool(a == b)


def select_plan(
    sweep: structs.Sweep[Any, Any, SC, Any],
    *,
    capture: int | None = None,
    loops: Mapping[str, Any] | None = None,
) -> tuple[SC, ...]:
    """return the expanded captures that match a capture entry and loop values.

    Args:
        sweep: the sweep to expand, as `loop_captures`
        capture: the index into `sweep.captures` of the entry to keep; `None` keeps
            every entry
        loops: the value to keep for each loop, keyed by field name; every
            value is kept for a loop absent from the mapping, and for `None`

    Returns:
        the matching captures, in expansion order

    Raises:
        KeyError: if a key of `loops` is not the `field` of a loop in `sweep`
        ValidationError: as `loop_captures`
    """
    known = {loop.field for loop in sweep.loops if loop.field is not None}
    wanted = {} if loops is None else dict(loops)
    unknown = set(wanted) - known
    if len(unknown) > 0:
        raise KeyError(f'no loop in the sweep matches {min(unknown)!r}')

    frozen = {k: sa.specs.helpers.freeze(v) for k, v in wanted.items()}

    def matches(expanded: SC, origin: CaptureOrigin) -> bool:
        if capture is not None and origin.spec_index != capture:
            return False
        return all(_same(getattr(expanded, k), v) for k, v in frozen.items())

    origins = loop_capture_origins(sweep)
    return tuple(c for c, o in origins.items() if matches(c, o))


@dataclasses.dataclass(frozen=True)
class CaptureLocation:
    """the entry and the loop point of a sweep spec that expand into one capture."""

    spec_index: Optional[int]
    """index into `sweep.captures`, or None when the sweep lists no captures"""
    loop_point: Mapping[str, Any]
    """the value of each looped field in the capture, keyed by field name in loop
    order; a `Repeat` loop has the loop tag as the key and 0 as the value"""


def locate_capture(
    loops: tuple[structs.LoopBase, ...],
    capture: structs.SensorCapture | Mapping[str, Any],
    origin: CaptureOrigin,
) -> CaptureLocation:
    """return the location of an expanded capture in the sweep spec.

    Args:
        loops: the loops expanded into `capture`, in declaration order
        capture: the expanded capture, or the mapping assembled by the expansion
            for a capture that failed to convert to the capture class
        origin: the `CaptureOrigin` at the position of `capture` in the expansion
    """
    points = {}

    for loop in loops:
        if loop.field is None:
            # a Repeat is not expanded here, so only the first pass is validated
            points[loop.kind] = 0
        else:
            # the capture value is the coerced value
            points[loop.field] = _read_capture_field(capture, loop.field)

    return CaptureLocation(origin.spec_index, points)


def capture_error(
    message: str, where: CaptureLocation, *parts: str | int, also: tuple[Loc, ...] = ()
) -> sa.specs.ValidationError:
    """return a validation error located at an expanded capture.

    The message of the error is `message`, followed by the loop point of `where`
    when the loop point is not empty.

    Args:
        message: the text of the failure
        where: the location of the expanded capture
        parts: the `loc` of the failure in the capture, e.g., a field name; not
            written for a capture built from loops only
        also: further locations of the same failure, from the root of the sweep

    Returns:
        an error with one line error at each location in `also`, then one line
        error at ``('captures', i, *parts)`` for the entry ``i`` of `where`, or at
        ``('loops',)`` for a capture built from loops only
    """
    if where.loop_point:
        message = f'{message} (loop point {dict(where.loop_point)!r})'
    if where.spec_index is None:
        loc: Loc = ('loops',)
    else:
        loc = ('captures', where.spec_index, *parts)
    return error_at(message, *also, loc)


@contextlib.contextmanager
def capture_errors(
    where: CaptureLocation, *parts: str | int
) -> Generator[None, None, None]:
    """locate a validation failure raised in the block at an expanded capture.

    Yields:
        None, once, for the body of the ``with`` block

    Raises:
        ValidationError: the return value of `capture_error` for `where` and
            `parts`, in place of a `ValueError` or a `TypeError` raised in the
            block; for a `ValidationError`, the message is the message of the
            first line error, and `also` is the `loc` of each line error
    """
    try:
        yield
    except sa.specs.ValidationError as ex:
        lines = ex.errors(include_url=False)
        also = tuple(tuple(line['loc']) for line in lines)
        raise capture_error(lines[0]['msg'], where, *parts, also=also) from ex
    except (ValueError, TypeError) as ex:
        raise capture_error(str(ex), where, *parts) from ex


def _read_capture_field(
    capture: structs.SensorCapture | Mapping[str, Any], field: str
) -> Any:
    if isinstance(capture, Mapping):
        return capture[field]
    else:
        return getattr(capture, field)
