"""bindings of sensor implementation classes to spec types.

Each binding pairs a `Controller` subclass with an action spec class built by
`pydantic.create_model`. The registry of bindings is module-global.
"""

from __future__ import annotations as __

import dataclasses
import sys
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Generic,
    Literal,
    Optional,
    Union,
    cast,
)

from pydantic import BeforeValidator, Field, create_model, model_validator

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib.register import check_group_registered

from .. import specs
from .controller import Controller, bind_controller
from .peripherals import NoPeripherals
from .typing import PC, PS, SA, SC, SP, SS, Peripherals, SourceBackend, TypeVar

if TYPE_CHECKING:
    from collections.abc import Iterable

TC2 = TypeVar('TC2', bound=specs.SensorCapture)
TP2 = TypeVar('TP2', bound=specs.Peripherals)
TS2 = TypeVar('TS2', bound=specs.Source)


class BindingRegistry(
    sw.util.Registry[str, 'type[Controller[Any, Any, Any, Any, Any, Any]]']
):
    """map from the registry key of a binding to the bound controller class."""

    def unregister(self, keys: Iterable[str]) -> None:
        """remove the bindings registered under `keys`.

        A mock binding is removed with its origin binding and with its target
        binding. A spec decoded before the call keeps its class and its controller.

        Args:
            keys: registry keys; a key that is not registered is skipped
        """
        removed = {self.pop(key) for key in keys if key in self}
        for mock, (mock_key, cls) in list(_mocks.items()):
            origin, target, registered = mock
            if removed.intersection((origin, target, cls)):
                del _mocks[mock]
                if registered and self.get(mock_key) is cls:
                    del self[mock_key]


registry = BindingRegistry('sensor.bindings')

# the registry key and the controller of each mock binding, keyed by the origin
# controller, the target controller, and `register`
_mocks: sw.util.Registry[
    tuple[type[Controller], type[Controller], bool], tuple[str, type[Controller]]
] = sw.util.Registry('sensor.mock_bindings')


@dataclasses.dataclass()
class Implementation(Generic[SS, SP, SC]):
    """the implementation classes of a sensor"""

    source_cls: type[SourceBackend[SS, SC]]
    """the source backend class instantiated from the `source` block of a spec"""
    action_cls: type[specs.ActionSpec[SS, SP, Any]] = specs.ActionSpec
    """the action spec type to bind; the default `specs.ActionSpec` selects
    `Schema.action`, or `specs.Sweep` when `Schema.action` is None"""
    peripherals_cls: type[Peripherals[SP, SC] | NoPeripherals[SP, SC]] = NoPeripherals
    """the peripherals class instantiated from a `Sweep`; `NoPeripherals` opens
    nothing"""

    def __post_init__(self):
        assert issubclass(self.source_cls, SourceBackend)
        assert issubclass(self.action_cls, specs.ActionSpec)
        assert issubclass(self.peripherals_cls, Peripherals)


@dataclasses.dataclass()
class BoundImplementation(Implementation[SS, SP, SC]):
    """a bound `Implementation` with the tagged action spec class as `action_cls`"""

    def __post_init__(self) -> None:
        super().__post_init__()
        assert isinstance(self.action_cls, type)
        if not issubclass(self.action_cls, specs.ActionSpec):
            raise TypeError('action_cls is not an ActionSpec subclass')


def _resolve_action_type(
    implementation: Implementation[Any, Any, Any],
    schema: specs.Schema[Any, Any, Any, Any, Any, Any],
) -> type[specs.ActionSpec[Any, Any, Any]]:
    """return the action spec type selected by `implementation.action_cls` and `schema.action`.

    The `action_cls` of a `BoundImplementation` is read as `specs.ActionSpec`. The
    return value is selected by 3 rules:

    - `implementation.action_cls` is `specs.ActionSpec` and `schema.action` is None:
      `specs.Sweep`;
    - `implementation.action_cls` is `specs.ActionSpec` and `schema.action` is a type:
      `schema.action`;
    - `implementation.action_cls` is another type, and `schema.action` is None or that
      type: `implementation.action_cls`.

    Raises:
        TypeError: if `implementation.action_cls` is not `specs.ActionSpec`, and
            `schema.action` is a type other than `implementation.action_cls`
    """
    if isinstance(implementation, BoundImplementation):
        from_implementation = specs.ActionSpec
    else:
        from_implementation = implementation.action_cls
    from_schema = schema.action

    if from_implementation is specs.ActionSpec:
        return specs.Sweep if from_schema is None else from_schema
    if from_schema is None or from_schema is from_implementation:
        return from_implementation

    raise TypeError(
        f'implementation.action_cls {from_implementation!r} and schema.action {from_schema!r} '
        'name different action spec types'
    )


def bind_action(
    key: str,
    implementation: Implementation[TS2, TP2, TC2],
    schema: specs.Schema[SS, SP, SC, SA, PS, PC],
    register: bool = True,
    *,
    module: Optional[str] = None,
) -> type[Controller[SS, SP, SC, SA, PS, PC]]:
    """bind the implementation classes of a sensor to spec types under `key`.

    `bind_action` creates a tagged subclass of the action spec type, with `key` as
    the tag in the ``binding`` field.

    The tagged subclass has 4 class attributes:

    - `implementation`: the `BoundImplementation` with the tagged subclass as `action_cls`
    - `schema`: the `schema` argument
    - `controller`: the returned class
    - `sweep_cls`: the bound `Sweep` class with the same spec types, or the tagged
      subclass when the action spec type is a `Sweep` subclass

    Args:
        key: the ``binding`` value of sweep files, and the registry key
        implementation: the source backend class and the peripherals class of the binding
        schema: the spec types of the source, the peripherals, the captures, and
            the analysis group
        register: if True, the binding is registered under `key` for
            `get_controller`, and the tagged subclass is added to the union
            returned by `get_tagged_sweep_type`
        module: the `__module__` of the returned class; None selects the module of
            the caller

    Returns:
        a `Controller` subclass with the `implementation` and `schema` class attributes of
        the tagged subclass

    Raises:
        TypeError: if `implementation` is not a `Implementation` or `schema` is not a `Schema`
        TypeError: if `register` is True and `key` is already registered
        TypeError: if `implementation` is not a `BoundImplementation`, `implementation.action_cls` is
            not `specs.ActionSpec`, and `schema.action` is a type other than
            `implementation.action_cls`
        TypeError: if `schema.source` is a `FileSource` subclass and
            `schema.capture` is not a `FileCapture` subclass
        TypeError: if the `check_schema` of the action spec type rejects `schema`
        TypeError: if the spec type of a field in `schema.analysis` has no
            registered measurement
    """
    if not isinstance(implementation, Implementation):
        raise TypeError('implementation argument must be an Implementation instance')

    if not isinstance(schema, specs.Schema):
        raise TypeError('schema argument must be a Schema instance')

    if register and key in registry:
        raise TypeError(f'an action binding named {key!r} was already registered')

    if issubclass(schema.source, specs.FileSource) and not issubclass(
        schema.capture, specs.FileCapture
    ):
        raise TypeError(
            f'the file source spec {schema.source.__name__} needs a capture type '
            f'that is a subclass of FileCapture, but {schema.capture.__name__} is not'
        )

    action_type = _resolve_action_type(implementation, schema)
    action_type.check_schema(schema)
    check_group_registered(schema.analysis)
    specs.captures.sensor_info_coords(schema.sensor)

    binding = BoundImplementation(
        source_cls=cast(type[SourceBackend[SS, SC]], implementation.source_cls),
        action_cls=cast('type[specs.ActionSpec[SS, SP, Any]]', action_type),
        peripherals_cls=cast(
            'type[Peripherals[SP, SC] | NoPeripherals[SP, SC]]',
            implementation.peripherals_cls,
        ),
    )

    tagged_cls = _bind_spec_class(key, action_type, schema, binding, tag=True)

    if issubclass(action_type, specs.Sweep):
        sweep_cls = tagged_cls
    else:
        sweep_cls = _bind_spec_class(f'{key}.sweep', specs.Sweep, schema, binding)
    _set_class_attrs(tagged_cls, sweep_cls, sweep_cls=sweep_cls)

    # `binding.action_cls` is assigned in place because the bound spec classes and
    # the controller reference this same `BoundImplementation` object
    binding.action_cls = tagged_cls

    cls = bind_controller(binding, schema)
    _set_class_attrs(tagged_cls, sweep_cls, controller=cls)

    if module is None:
        module = sys._getframe(1).f_globals.get('__name__') or schema.__module__
    cls.__module__ = module

    if register:
        registry.register(key, cls)

    return cls


def get_registry() -> dict[str, type[Controller[Any, Any, Any, Any, Any, Any]]]:
    return dict(registry)


def unregister(keys: Iterable[str]) -> None:
    """remove the bindings registered under `keys` from the registry.

    A mock binding is removed with its origin binding and with its target binding.
    A spec decoded before the call keeps its class and its controller.

    Args:
        keys: registry keys; a key that is not registered is skipped
    """
    registry.unregister(keys)


def mock_binding(
    origin: type[Controller], target: str | type[Controller], register: bool = True
) -> type[Controller[Any, Any, Any, Any, Any, Any]]:
    """bind the spec types of `origin` to the implementation classes of `target`.

    The tagged spec class of the returned controller is a subclass of the spec
    class of `origin`, while the controller opens the source and peripherals of
    `target`. Repeated calls with the same `origin`, the same target controller,
    and the same `register` return the same class until `unregister` removes
    `origin`, the target binding, or the mock binding.

    Args:
        origin: the controller with the sweep, capture, and peripherals spec types
        target: the registry key or controller class with the source backend
        register: if True, the binding is registered under
            ``mock_<target>_<sweep class>``
    """
    ctrl_cls = get_controller(target) if isinstance(target, str) else target

    # `sw.util.clear_caches` does not empty `_mocks`, so a second call with the same
    # `origin`, target controller, and `register` returns the controller bound by the
    # first call
    mock = (origin, ctrl_cls, register)
    if mock in _mocks:
        return _mocks[mock][1]

    mock_name = f'mock_{target}_{origin.implementation.action_cls.__name__}'
    cls = bind_action(
        mock_name,
        Implementation(
            source_cls=ctrl_cls.implementation.source_cls,
            peripherals_cls=ctrl_cls.implementation.peripherals_cls,
            action_cls=origin.implementation.action_cls,
        ),
        specs.Schema(
            source=ctrl_cls.schema.source,
            capture=origin.schema.capture,
            peripherals=origin.schema.peripherals,
            arm_like=origin.schema.arm_like,
            init_like=ctrl_cls.schema.init_like,
            analysis=origin.schema.analysis,
            sensor=origin.schema.sensor,
        ),
        register=register,
        module=origin.__module__,
    )
    _mocks[mock] = (mock_name, cls)
    return cls


def get_controller(
    key: str | specs.ActionSpec, mock_source: str | None = None
) -> type[Controller]:
    """return the controller class bound to `key`.

    Args:
        key: a registry key, or an instance of a spec class bound by `bind_action`
        mock_source: the registry key of the `target` binding given to `mock_binding`,
            with the controller bound to `key` as `origin`; None selects the
            controller bound to `key`

    Raises:
        KeyError: if `key` or `mock_source` is a string that is not registered, or
            if `key` is an instance of a spec class that `bind_action` did not bind
        TypeError: if `key` is neither a string nor an `ActionSpec`
    """
    if isinstance(key, specs.ActionSpec):
        ctrl_cls = type(key).controller
        if ctrl_cls is None:
            raise KeyError(type(key).__name__)
    elif isinstance(key, str):
        ctrl_cls = registry[key]
    else:
        raise TypeError('key must be a string')

    if mock_source is not None:
        return mock_binding(ctrl_cls, mock_source)
    else:
        return ctrl_cls


def get_tagged_sweep_type() -> type[specs.ActionSpec]:
    """return the union of the tagged spec classes of the registered bindings.

    Raises:
        TypeError: if the registry is empty
    """
    if not registry:
        raise TypeError('no bindings have been defined')
    tagged = [cls.implementation.action_cls for cls in registry.values()]
    return cast(Any, Union[tuple(tagged)])


def _bind_spec_class(
    name: str,
    base: type[specs.ActionSpec[Any, Any, Any]],
    schema: specs.Schema[Any, Any, Any, Any, Any, Any],
    binding: BoundImplementation[Any, Any, Any],
    *,
    tag: bool = False,
) -> type[specs.ActionSpec[Any, Any, Any]]:
    """return a subclass of `base` with the spec fields typed from `schema`.

    With `tag`, the class is tagged `name` in the ``binding`` field. The
    constructor of the returned class raises `TypeError` when `mock_source` is a
    string that is not a registry key.
    """
    fields: dict[str, Any] = {
        'mock_source': (Optional[str], None),
        'source': (schema.source, Field(default_factory=schema.source)),
        'peripherals': (
            schema.peripherals,
            Field(default_factory=schema.peripherals),
        ),
    }
    if 'captures' in sa.specs.helpers.field_names(base):
        fields['captures'] = (tuple[schema.capture, ...], ())
        fields['sensor'] = (
            Annotated[schema.sensor, specs.structs.SENSOR_META],
            Field(default_factory=schema.sensor),
        )
        entry_cls = cast(Any, create_model)(
            f'{name}.SourceEntry',
            __base__=specs.structs.SourceEntry[schema.capture],
            peripherals=(
                schema.peripherals,
                Field(default_factory=schema.peripherals),
            ),
            sensor=(schema.sensor, Field(default_factory=schema.sensor)),
        )

        def widen_entry(value: Any) -> Any:
            # a `SourceEntry` of another class validates as `entry_cls` with the same
            # field values, e.g., an instance of the unbound `SourceEntry`
            is_entry = isinstance(value, specs.structs.SourceEntry)
            if is_entry and not isinstance(value, entry_cls):
                return value.to_dict()
            return value

        # ty reads the validator classes of pydantic as `object` under the 3.9 rules
        widened = cast(Any, BeforeValidator)(widen_entry)

        fields['by_source'] = (
            Annotated[
                sa.specs.helpers.frozendict[str, Annotated[entry_cls, widened]],
                specs.structs.BY_SOURCE_META,
            ],
            Field(default_factory=sa.specs.helpers.frozendict),
        )
    # only `Sweep.analysis` is the analysis group. The calibration and cellular specs
    # each declare `analysis` with a different block type
    if issubclass(base, specs.Sweep):
        fields['analysis'] = (schema.analysis, Field(default_factory=schema.analysis))
    if tag:
        fields[specs.BINDING_TAG_FIELD] = (Literal[name], name)

    def check_mock_source(self: Any) -> Any:
        if self.mock_source is not None and self.mock_source not in registry:
            raise TypeError(
                f'mock_source {self.mock_source!r}: no action was bound with this name. '
                f'valid binding names are {tuple(registry)!r}'
            )
        return self

    cls = cast(Any, create_model)(
        name,
        __base__=base,
        __validators__={
            '_check_mock_source': model_validator(mode='after')(check_mock_source)
        },
        **fields,
    )
    if tag:
        cls.__tag_field__ = specs.BINDING_TAG_FIELD
    _set_class_attrs(cls, implementation=binding, schema=schema)
    return cast('type[specs.ActionSpec[Any, Any, Any]]', cls)


def _set_class_attrs(*classes: type, **attrs: Any) -> None:
    """set the class attributes `attrs` on each of `classes`"""
    for cls in classes:
        for name, value in attrs.items():
            setattr(cls, name, value)
