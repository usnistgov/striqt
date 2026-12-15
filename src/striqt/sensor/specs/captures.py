"""utilities on individual captures and the ports of a capture"""

from __future__ import annotations as __

import numbers
from typing import TYPE_CHECKING, get_args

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
    - a class bound to a sensor, or an instance of that class: `schema.capture` of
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


@sa.util.lru_cache()
def _declared_capture_type(
    plan_cls: type[structs.CapturePlan],
) -> type[structs.SensorCapture]:
    if plan_cls.sensor is not None:
        return plan_cls.schema.capture
    fields = {f.name: f for f in sa.specs.helpers.spec_fields(plan_cls)}
    return get_args(fields['captures'].type)[0]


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


@sa.util.lru_cache()
def split_capture_ports(capture: SC) -> list[SC]:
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
        return [capture]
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

    return [capture.replace(**remap) for remap in remaps]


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
