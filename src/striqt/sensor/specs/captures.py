"""utilities on individual captures and the ports of a capture"""

from __future__ import annotations as __

import dataclasses
import math
import numbers
from typing import TYPE_CHECKING, Any, get_args

import striqt.analysis as sa
from striqt.analysis.specs.helpers import SpecValidationError

from . import structs

if TYPE_CHECKING:
    from ..lib.typing import SC, TypeVar

    _T = TypeVar('_T')


def get_capture_type(
    plan: structs.CapturePlan | type[structs.CapturePlan],
) -> type[structs.SensorCapture]:
    """return the capture class of a capture plan or of a capture plan class.

    The class is selected by the first of 3 rules that applies:

    - an instance with `captures`: the class of ``captures[0]``
    - a class bound by `bind_action`, or an instance of that class: `schema.capture` of
      the binding
    - any other class or instance: the element type in the hint of the `captures`
      field

    Returns:
        the capture class, or the type variable of the capture parameter for an
        unbound class that leaves the parameter free
    """
    if not isinstance(plan, structs.CapturePlan):
        return _declared_capture_type(plan)
    if len(plan.captures) > 0:
        return type(plan.captures[0])
    return _declared_capture_type(type(plan))


def _declared_capture_type(
    plan_cls: type[structs.CapturePlan],
) -> type[structs.SensorCapture]:
    if plan_cls.implementation is not None:
        return plan_cls.schema.capture
    hints = sa.specs.helpers.get_capture_field_types(plan_cls)
    return get_args(hints['captures'])[0]


@dataclasses.dataclass(frozen=True)
class PortInfoCoord:
    """a capture coordinate with values from the `ports` entries of a `CapturePlan`."""

    name: str
    """the coordinate name, ``'port_kind'`` or ``<kind>_<field>``"""
    kind: str | None
    """the `kind` of the entries with the field; None for ``'port_kind'``"""
    field: str
    """the name of the `ports` entry field with the coordinate value at a port"""
    attrs: dict[str, Any]
    """with coordinate `standard_name` and optional `units`"""
    fill: Any
    """the value for a port with no entry, a None field, or an entry of another kind"""


_PORT_INFO_FILL: dict[type, Any] = {float: math.nan, str: ''}


def _port_info_kind_coords(
    cls: type[structs.PortInfoBase],
) -> tuple[PortInfoCoord, ...]:
    tag = sa.specs.helpers.tag_of(cls)
    assert tag is not None
    kind = tag[1]
    coords = []
    for field in sa.specs.helpers.spec_fields(cls):
        if field.name == tag[0]:
            continue
        attrs, default = sa.specs.helpers.infer_coord_info(field.type)
        fill = _PORT_INFO_FILL[type(default)]
        coords.append(
            PortInfoCoord(f'{kind}_{field.name}', kind, field.name, attrs, fill)
        )
    return tuple(coords)


@sa.util.lru_cache()
def port_info_coords(
    port_info: tuple[structs.PortInfoBase | None, ...],
) -> tuple[PortInfoCoord, ...]:
    """return the capture coordinates with values from the entries of `port_info`.

    The return value is empty when every entry of `port_info` is None. Otherwise
    the first coordinate is ``'port_kind'``. The coordinates for each field other
    than `kind` of each entry class in `port_info` follow, in the order of first
    use.
    """
    classes = list(dict.fromkeys(type(info) for info in port_info if info is not None))
    if not classes:
        return ()
    coords = [
        PortInfoCoord('port_kind', None, 'kind', {'standard_name': 'Port kind'}, '')
    ]
    for cls in classes:
        coords.extend(_port_info_kind_coords(cls))
    return tuple(coords)


def port_info_values(
    port_info: tuple[structs.PortInfoBase | None, ...], ports: tuple[int, ...]
) -> dict[str, list[Any]]:
    """return the value of each `port_info` coordinate at each of `ports`.

    Args:
        port_info: the description of each receiver port, by port index
        ports: receiver port indexes; the value at a port index is the fill value of
            the coordinate when `port_info` has no entry at the index, a None entry,
            an entry of another `kind`, or None in the field

    Returns:
        one list of ``len(ports)`` values for each coordinate returned by
        `port_info_coords`, keyed by coordinate name
    """
    values: dict[str, list[Any]] = {}
    for coord in port_info_coords(port_info):
        column = []
        for port in ports:
            info = port_info[port] if port < len(port_info) else None
            value = None
            if info is not None and coord.kind in (None, info.kind):
                value = getattr(info, coord.field)
            column.append(coord.fill if value is None else value)
        values[coord.name] = column
    return values


@dataclasses.dataclass(frozen=True)
class SensorInfoCoord:
    """a dataset coordinate without a dimension, with the value of one `SensorInfo` field."""

    name: str
    """the coordinate name, ``sensor_<field>``"""
    field: str
    """the name of the `SensorInfo` field with the coordinate value"""
    attrs: dict[str, Any]
    """with coordinate `standard_name` and optional `units`"""
    fill: Any
    """the value for a None field: NaN for a float field, ``''`` for a str field"""


@sa.util.lru_cache()
def sensor_info_coords(
    sensor_cls: type[structs.SensorInfo],
) -> tuple[SensorInfoCoord, ...]:
    """return the coordinates with values from the fields of `sensor_cls`, in field order.

    Raises:
        TypeError: if a field of `sensor_cls` is not a float, a str, an int, or a
            bool, or if an int or bool field is optional
    """
    coords = []
    for field in sa.specs.helpers.spec_fields(sensor_cls):
        resolved = sa.specs.helpers.resolve_hint(field.type)
        scalar = resolved.members in ((float,), (str,), (int,), (bool,))
        if resolved.per_port or not scalar:
            raise TypeError(
                f'{sensor_cls.__name__}.{field.name} must be a float, str, int, or '
                f'bool, since a sensor field is stored as a scalar coordinate'
            )
        (member,) = resolved.members
        if resolved.optional and member not in _PORT_INFO_FILL:
            raise TypeError(
                f'{sensor_cls.__name__}.{field.name} must not be optional, since an '
                f'{member.__name__} coordinate has no value for None'
            )
        attrs = sa.specs.helpers.hint_attrs(field.type)
        fill = _PORT_INFO_FILL.get(member)
        coords.append(SensorInfoCoord(f'sensor_{field.name}', field.name, attrs, fill))
    return tuple(coords)


def _is_default_sensor(sensor: structs.SensorInfo) -> bool:
    try:
        return sensor == type(sensor)()
    except SpecValidationError:
        # a subclass with a required field has no default instance
        return False


def sensor_info_values(sensor: structs.SensorInfo) -> dict[str, Any]:
    """return the value of each `sensor_info_coords` coordinate for `sensor`.

    Returns:
        an empty dict for a `sensor` with every field at the default; otherwise one
        value for each coordinate returned by `sensor_info_coords` for the class of
        `sensor`, keyed by coordinate name, with the fill value of the coordinate
        for a None field
    """
    if _is_default_sensor(sensor):
        return {}
    values = {}
    for coord in sensor_info_coords(type(sensor)):
        value = getattr(sensor, coord.field)
        values[coord.name] = coord.fill if value is None else value
    return values


@sa.util.lru_cache()
def _per_port_fields(capture_cls: type[structs.SensorCapture]) -> tuple[str, ...]:
    """return the names of the `PerPort` fields of `capture_cls` other than `port`."""
    hints = sa.specs.helpers.get_capture_field_types(capture_cls)
    return tuple(
        name
        for name, hint in hints.items()
        if name != 'port' and sa.specs.types.is_per_port(hint)
    )


def validate_ports(capture: structs.SensorCapture) -> None:
    """raise if the `port` and `PerPort` fields of `capture` are inconsistent.

    A tuple in a `PerPort` field (`gain`, `center_frequency`,
    `external_lo_frequency`, and the `PerPort` fields of a subclass) is accepted
    only when `port` is a tuple of the same length. A field without the `PerPort`
    marker is not checked.

    Raises:
        SpecValidationError: at ``$.port`` if `port` is a tuple with a repeated
            index, or at the `PerPort` field that is a tuple when `port` is a
            scalar or has a length other than the port count
    """
    port = capture.port
    if isinstance(port, tuple) and len(set(port)) != len(port):
        raise SpecValidationError('port indices must be unique', ('.port',))

    for name in _per_port_fields(type(capture)):
        value = getattr(capture, name)
        if not isinstance(value, tuple):
            continue
        if not isinstance(port, tuple):
            raise SpecValidationError(
                f'{name} must be a single value unless multiple ports are specified',
                (f'.{name}',),
            )
        if len(value) != len(port):
            raise SpecValidationError(
                f'{name}, when specified as a tuple, must match port count',
                (f'.{name}',),
            )


@sa.util.lru_cache(maxsize=30000)
def split_capture_ports(capture: SC) -> tuple[SC, ...]:
    """split a multi-port capture into one single-port capture per entry of `port`.

    Each tuple-valued field is distributed by position, with or without the
    `PerPort` marker. A capture with a scalar `port` is returned as the only
    element.

    Returns:
        one capture per port, in `port` order

    Raises:
        ValueError: if a tuple-valued field has a length other than the number of
            ports
    """

    if isinstance(capture.port, numbers.Number):
        return (capture,)
    else:
        assert isinstance(capture.port, tuple)

    remaps = [{} for i in range(len(capture.port))]

    for field in sa.specs.helpers.field_names(capture):
        values = getattr(capture, field)
        if not isinstance(values, tuple):
            continue
        if len(values) != len(capture.port):
            raise ValueError(
                f'{field!r} has {len(values)} values for {len(capture.port)} ports'
            )

        for remap, value in zip(remaps, values):
            remap[field] = value

    return tuple(capture.replace(**remap) for remap in remaps)


def port_count(capture: structs.SensorCapture) -> int:
    """return the number of receiver ports named by the `port` field of `capture`."""
    return len(ensure_tuple(capture.port))


def ensure_tuple(obj: _T | tuple[_T, ...], size: int | None = None) -> tuple[_T, ...]:
    if isinstance(obj, tuple):
        if size is not None and len(obj) == 1:
            return obj * size
        else:
            return obj
    elif size is None:
        return (obj,)
    else:
        return (obj,) * size
