"""validation of action specs and of the loops, captures, and analysis of a `Sweep`"""

from __future__ import annotations as __

import contextlib
import functools
import math
import re
from collections import Counter
from collections.abc import Generator
from typing import TYPE_CHECKING, Any, Callable

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib import register as sa_register
from striqt.analysis.specs.helpers import SpecValidationError, validation_path

from . import captures, sequencing, structs, types

if TYPE_CHECKING:
    from ..lib.typing import SC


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
        from ..lib.actions.registry import registry
    except ImportError:
        return
    try:
        runner_cls = registry.lookup(spec)
    except TypeError:
        return
    _ = runner_cls(spec).sweep


def has_site_entries(spec: structs.ActionSpec[Any, Any, Any]) -> bool:
    """return whether `spec` has a `site_captures` entry or a `site_port_info` entry."""
    return bool(
        getattr(spec, 'site_captures', None) or getattr(spec, 'site_port_info', None)
    )


_SITE_FIELDS = {'site_captures': 'captures', 'site_port_info': 'port_info'}


def _validate_site_entries(plan: structs.CapturePlan[Any, Any, Any, Any]) -> None:
    """validate the `site_captures` and `site_port_info` entries on copies of `plan`.

    A copy is validated for each key of `site_captures`, with the entry as
    `captures` and the `site_port_info` entry with the same key, when present, as
    `port_info`. For a plan without `site_captures`, a copy is validated for each
    key of `site_port_info`, with the entry as `port_info`.

    Raises:
        ValidationError: if `plan` sets both `captures` and `site_captures` or both
            `port_info` and `site_port_info`, or if a copy is rejected; a failure in
            ``captures[i]`` of the copy for the key ``k`` is located at
            ``.site_captures['k'][i]``, and a failure in `port_info` at
            ``.site_port_info['k']``
    """
    for site_field, field in _SITE_FIELDS.items():
        if getattr(plan, site_field) and len(getattr(plan, field)) > 0:
            raise SpecValidationError(
                f'Expected no `{field}` in a spec with `{site_field}`', (f'.{field}',)
            )
    for keys in _site_keys(plan):
        _replace_site_entries(plan, keys)


def _site_keys(spec: structs.ActionSpec[Any, Any, Any]) -> list[dict[str, str]]:
    """return the entry key of each site field, for each key of the site entries.

    The keys are those of `site_captures`, or those of `site_port_info` for a spec
    without `site_captures`. Each item maps ``'site_captures'`` or
    ``'site_port_info'`` to the key, for the fields with an entry at that key.
    """
    site_captures = getattr(spec, 'site_captures', None)
    site_port_info = getattr(spec, 'site_port_info', None)
    return [
        {
            site_field: key
            for site_field in _SITE_FIELDS
            if key in (getattr(spec, site_field, None) or ())
        }
        for key in site_captures or site_port_info or ()
    ]


def site_specs(
    spec: structs.ActionSpec[Any, Any, Any],
) -> tuple[structs.ActionSpec[Any, Any, Any], ...]:
    """return one copy of `spec` for each key of the site entries.

    Returns:
        ``(spec,)`` for a spec for which `has_site_entries` returns False;
        otherwise the copies in key order, each with the entries at one key as
        `captures` and `port_info`, and both `site_captures` and `site_port_info`
        empty
    """
    if not has_site_entries(spec):
        return (spec,)
    return tuple(_replace_site_entries(spec, keys) for keys in _site_keys(spec))


def _replace_site_entries(
    spec: structs.ActionSpec[Any, Any, Any], keys: dict[str, str]
) -> structs.ActionSpec[Any, Any, Any]:
    """return a validated copy of `spec` with no `site_captures` or `site_port_info`.

    Args:
        spec: a spec with the `site_captures` and `site_port_info` fields
        keys: maps ``'site_captures'`` or ``'site_port_info'`` to the key of the
            entry that replaces `captures` or `port_info`

    Raises:
        ValidationError: if the copy is rejected; the path of a failure in a
            replaced field starts with the `site_captures` entry or the
            `site_port_info` entry selected by `keys`
    """
    changes: dict[str, Any] = {site_field: {} for site_field in _SITE_FIELDS}
    for site_field, key in keys.items():
        changes[_SITE_FIELDS[site_field]] = getattr(spec, site_field)[key]
    try:
        return spec.replace(**changes)
    except SpecValidationError as ex:
        located = ex
    for site_field, key in keys.items():
        located = _at_site_entry(located, site_field, key)
    raise located from None


def _at_site_entry(
    error: SpecValidationError, site_field: str, key: str
) -> SpecValidationError:
    """return `error` with each path in the replaced field located in the entry `key`.

    The replaced field is `captures` for the `site_field` ``'site_captures'``, and
    `port_info` for ``'site_port_info'``. A path or a location that starts with the
    replaced field starts with ``.site_captures['key']`` or
    ``.site_port_info['key']`` in the return value, where ``'key'`` is the repr of
    `key`. The same rule applies to each error in `error.others`. Any other path or
    location is copied from `error`.
    """
    field = _SITE_FIELDS[site_field]
    entry = f'.{site_field}[{key!r}]'
    path = error.path
    if path[:1] == (f'.{field}',):
        path = (f'.{site_field}', f'[{key!r}]', *path[1:])
    # `(?!\w)` rejects a longer field name that starts with `field`, e.g.,
    # ``.captures_extra``
    token = re.compile(rf'^\.{field}(?!\w)')
    locations = tuple(
        token.sub(lambda _: entry, location, count=1) for location in error.locations
    )
    others = tuple(_at_site_entry(other, site_field, key) for other in error.others)
    return type(error)(error.message, path, locations, others)


def resolve_site(
    spec: structs.ActionSpec[Any, Any, Any],
    source_id: types.SourceID | None,
    source_name: str | None,
) -> structs.ActionSpec[Any, Any, Any]:
    """return `spec` with the `site_captures` and `site_port_info` entries for a source.

    The entry of each of the 2 fields is selected by 2 rules, in order:

    1. the entry with the key `source_id`;
    2. the entry with the key `source_name`, when `source_name` is not None.

    Args:
        spec: an action spec; a spec for which `has_site_entries` returns False is
            returned unchanged
        source_id: the id of the source; None selects by `source_name` only
        source_name: the name of the source; None selects by `source_id` only

    Returns:
        a validated copy of `spec` with the selected `site_captures` entry as
        `captures`, the selected `site_port_info` entry as `port_info`, and both
        `site_captures` and `site_port_info` empty

    Raises:
        ValidationError: if `site_captures` or `site_port_info` has entries and
            no key equal to `source_id` or `source_name`, or if the copy is rejected
    """
    if not has_site_entries(spec):
        return spec
    keys: dict[str, str] = {}
    for site_field in _SITE_FIELDS:
        entries = getattr(spec, site_field)
        if not entries:
            continue
        found = [k for k in (source_id, source_name) if k is not None and k in entries]
        if not found:
            raise SpecValidationError(
                f'Expected a key equal to the source id {source_id!r} or the source '
                f'name {source_name!r}, got {sorted(entries)!r}',
                (f'.{site_field}',),
            )
        keys[site_field] = found[0]
    return _replace_site_entries(spec, keys)


def null_sink(
    spec: structs.ActionSpec[Any, Any, Any],
) -> structs.ActionSpec[Any, Any, Any]:
    """return `spec` with ``sink.path`` None, so that a run of the spec writes no store."""
    return spec.replace(sink=spec.sink.replace(path=None))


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
    source_id: types.SourceID | None = None,
    info: structs.SourceInfo | None = None,
) -> None:
    """validate the loops, measurement names, analysis, and signal path of `sweep`.

    The function runs 9 checks in order and raises at the first rejected item:

    * the `loops` entries: a `repeat` only outermost, and at most one loop per field;
    * a loop over a field that the `captures` entries set to different values;
    * a measurement name that shadows a capture field;
    * `options.reuse_iq` together with a capture `burst` above 1, and a capture
      `burst` above 1 with a `duration` that is not a whole number of
      `source.trigger_strobe` periods;
    * the ports of the captures: every capture has one port, or every capture has
      the same tuple of several ports;
    * a non-empty `port_info`: an entry for each port index of the captures, and no
      port coordinate named like a capture field;
    * each unique capture against the registered measurements;
    * the conditioning signal path: the signal trigger of the sweep, and the
      resampler design, analysis filter, and LO shift of each unique capture;
    * the rules of the source type, through `sweep.source.check_sweep`.

    The last 6 checks read the captures that `loop_captures` expands for
    `source_id`.

    Args:
        sweep: the sweep with the `source`, `loops`, `captures`, `port_info`,
            `analysis`, and `options` to validate
        source_id: hex id of the open source, which selects the `adjust_captures`
            block applied after ``'defaults'``; None applies only ``'defaults'``
        info: the device information of the open source, passed to
            `sweep.source.check_sweep`; None before the source is open

    Raises:
        SpecValidationError: when a check rejects an item, at the path of the item
    """
    _validate_loops(sweep.loops)
    _validate_loop_capture_collisions(sweep.loops, sweep.captures)
    _validate_measurement_names(sweep)
    _validate_bursts(sweep, source_id)
    _validate_port_sequence(sweep, source_id)
    _validate_port_info(sweep, source_id)
    _validate_sweep_analysis(sweep, source_id)
    _validate_sweep_corrections(sweep, source_id)
    sweep.source.check_sweep(sweep, source_id, info)


@sa.util.lru_cache()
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


@sa.util.lru_cache()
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
    """reject a measurement named like a capture field.

    A sweep with neither `captures` nor a sensor binding is not checked.

    Raises:
        SpecValidationError: at ``$.analysis``, for the first such measurement
    """
    if len(sweep.captures) == 0 and sweep.sensor is None:
        return
    coord_fields = set(sa.specs.helpers.field_names(captures.get_capture_type(sweep)))

    invalid = set(sa.specs.helpers.field_names(sweep.analysis)) & coord_fields
    if len(invalid) > 0:
        raise SpecValidationError(
            f'Object contains measurement `{min(invalid)}`, which '
            'shadows a capture field of the same name',
            ('.analysis',),
        )


def _validate_bursts(
    sweep: structs.Sweep[Any, Any, SC, Any],
    source_id: types.SourceID | None = None,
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
    for capture, locate in sequencing.located_captures(sweep, source_id):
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
    source_id: types.SourceID | None = None,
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
    for capture, locate in sequencing.located_captures(sweep, source_id):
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


def _validate_port_info(
    sweep: structs.Sweep[Any, Any, SC, Any],
    source_id: types.SourceID | None = None,
) -> None:
    """check a non-empty `sweep.port_info` against the expanded captures of `sweep`.

    Raises:
        SpecValidationError: at ``$.port_info``, if a port coordinate returned by
            `captures.port_info_coords` has the name of a capture field, or if
            `port_info` has no entry at a port index of a capture
    """
    if len(sweep.port_info) == 0:
        return
    capture_fields = set(sa.specs.helpers.field_names(captures.get_capture_type(sweep)))
    shadowed = capture_fields & {
        c.name for c in captures.port_info_coords(sweep.port_info)
    }
    if shadowed:
        raise SpecValidationError(
            f'Object sets the port coordinate `{min(shadowed)}`, which shadows a '
            'capture field of the same name',
            ('.port_info',),
        )
    for capture, locate in sequencing.located_captures(sweep, source_id):
        largest = max(captures.ensure_tuple(capture.port))
        if largest >= len(sweep.port_info):
            raise SpecValidationError(
                f'Expected at least {largest + 1} entries, one for each port index '
                f'through {largest}; write `null` for a port without a description',
                ('.port_info',),
                locate(),
            )


def check_soapy_sweep(
    sweep: structs.Sweep[Any, Any, Any, Any],
    source_id: types.SourceID | None = None,
    info: structs.SourceInfo | None = None,
) -> None:
    """check the expanded captures of `sweep` against the tweaks of its SoapySDR source.

    With the `shared_internal_rx_lo` tweak, the frequency requested from the radio
    (`compute.radio_frequencies`) must be the same for every receiver port of a
    capture. A capture that is not a `SoapyCapture` is not checked.

    Args:
        sweep: the sweep with a `SoapySource` source
        source_id: selects the `adjust_captures` block applied to the captures, by
            the hex id of the open source; None selects only ``'defaults'``
        info: the device information of the open source; has no effect

    Raises:
        SpecValidationError: at the `center_frequency` of the first capture with
            different requested frequencies on its receiver ports
    """
    from ..lib import compute

    if not sweep.source.tweaks.shared_internal_rx_lo:
        return
    mcr = sweep.source.master_clock_rate
    for capture, locate in sequencing.located_captures(sweep, source_id):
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
    source_id: types.SourceID | None = None,
) -> None:
    """validate `sweep.analysis` on each unique (capture, radio context) of `sweep`.

    A sweep with no measurement enabled in `analysis` is not expanded or checked.

    Raises:
        SpecValidationError: for the first capture rejected by a measurement,
            located by the `sweep.captures` entry and the loop point of the capture
    """

    if len(sweep.analysis.to_dict()) == 0:
        return

    seen = set()
    for capture, locate in sequencing.located_captures(sweep, source_id):
        radio = sweep.source.radio_context(capture)
        projected = sa.specs.helpers.convert_spec_cached(sa.specs.Capture, capture)
        if (projected, radio) in seen:
            continue
        seen.add((projected, radio))
        with _located_in_sweep(locate):
            sa_register.validate_group(capture, sweep.analysis, radio)


def _validate_sweep_corrections(
    sweep: structs.Sweep[Any, Any, SC, Any],
    source_id: types.SourceID | None = None,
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
    for capture, origin in sequencing.loop_capture_origins(sweep, source_id).items():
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
