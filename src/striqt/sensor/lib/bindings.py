from __future__ import annotations as __
import functools
from typing import (
    overload,
    Any,
    Callable,
    cast,
    Generic,
    Literal,
    Optional,
    Protocol,
    Union,
)
import dataclasses
import inspect
import sys

from typing_extensions import ParamSpec

from .controller import Controller
from .peripherals import NoPeripherals, PeripheralsBase
from . import sinks, util
from .. import specs
from .typing import Peripherals, PC, PS, SC, SS, SP, SourceBackend, TypeVar
import striqt.analysis as sa
import striqt.waveform as sw
import msgspec

TC2 = TypeVar('TC2', bound=specs.SensorCapture)
TP2 = TypeVar('TP2', bound=specs.Peripherals)
TS2 = TypeVar('TS2', bound=specs.Source)
PS2 = ParamSpec('PS2')
PC2 = ParamSpec('PC2')


class BoundSweep(specs.Sweep[SS, SP, SC], frozen=True, kw_only=True):
    mock_sensor: specs.types.MockSensor = None


registry: dict[str, 'type[Controller[Any, Any, Any, Any, Any]]'] = {}
tagged_sweeps: type[specs.Sweep] | None = None


def tagged_subclass(
    name: str, cls: type[specs.Sweep], tag_field: str
) -> type[specs.Sweep]:
    """build a subclass of binding.sweep_spec for use in a tagged union"""
    kls = msgspec.defstruct(
        name,
        (),
        bases=(cls,),
        frozen=True,
        tag=str,
        tag_field=tag_field,
        kw_only=True,
    )

    return cast(type[specs.Sweep], kls)


@dataclasses.dataclass()
class Sensor(Generic[SS, SP, SC]):
    source: type[SourceBackend[SS, SC]]
    sweep_spec: type[specs.Sweep[SS, SP, SC]]
    peripherals: type[Peripherals[SP, SC]]
    sink: type[sinks.SinkBase[SC]]

    def __post_init__(self):
        assert issubclass(self.source, SourceBackend)
        assert issubclass(self.sweep_spec, specs.Sweep)
        assert issubclass(self.peripherals, Peripherals)
        assert issubclass(self.sink, sinks.SinkBase)


def sensor(
    *,
    source: type[SourceBackend[SS, SC]],
    sweep_spec: type[specs.Sweep[SS, SP, SC]] = specs.Sweep,
    peripherals: type[Peripherals[SP, SC]] = NoPeripherals,
    sink: type[sinks.SinkBase[SC]] = sinks.ZarrCaptureSink,
) -> Sensor[SS, SP, SC]:
    return Sensor(**locals())


@dataclasses.dataclass()
class SensorBinding(Sensor[SS, SP, SC], Generic[SS, SP, SC, PS, PC]):
    schema: 'specs.Schema[SS, SP, SC, PS, PC]'
    sweep_spec: 'type[BoundSweep[SS, SP, SC]]'  # pyright: ignore

    def __post_init__(self):
        super().__post_init__()
        assert isinstance(self.schema, specs.Schema)


def bind_sensor(
    key: str,
    sensor: 'Sensor[TS2, TP2, TC2]',
    schema: 'specs.Schema[SS, SP, SC, PS, PC]',
    register: bool = True,
) -> 'type[Controller[SS, SP, SC, PS, PC]]':
    """register a binding between specifications and controller classes.

    Args:
        key: the key used when instantiating from yaml/json
        sensor: the binding classes
    """
    if not isinstance(sensor, Sensor):
        raise TypeError('sensor argument must be a Sensor instance')

    if not isinstance(schema, specs.Schema):
        raise TypeError('schema argument must be a Sensor instance')

    if register and key in registry:
        print(registry)
        raise TypeError(f'a sensor binding named {key!r} was already registered')

    binding_ = SensorBinding(
        source=cast(type[SourceBackend[SS, SC]], sensor.source),
        sweep_spec=sensor.sweep_spec,  # type: ignore
        peripherals=sensor.peripherals,  # pyright: ignore
        sink=cast(type[sinks.SinkBase[SC]], sensor.sink),
        schema=schema,  # pyright: ignore
    )

    class sweep_cls(sensor.sweep_spec, frozen=True, kw_only=True):  # ty: ignore
        binding = binding_

        mock_source: Optional[str] = None
        source: binding_.schema.source = msgspec.field(
            default_factory=binding_.schema.source  # ty: ignore
        )
        captures: tuple[binding_.schema.capture, ...] = ()
        peripherals: binding_.schema.peripherals = msgspec.field(
            default_factory=binding_.schema.peripherals
        )

        def __post_init__(self):
            if self.mock_source is None:
                pass
            elif self.mock_source not in registry.keys():
                raise TypeError(
                    f'mock_sensor {self.mock_source!r}: no sensor was bound with this name. '
                    f'valid binding names are {tuple(registry)!r}'
                )
            super().__post_init__()

    # caller_mod = sys._getframe(1).f_globals.get('__name__')
    # sweep_cls.__module__ = caller_mod or schema.__module__
    sweep_cls = tagged_subclass(key, sweep_cls, specs.SWEEP_TAG_FIELD) # ty: ignore

    binding = dataclasses.replace(binding_, sweep_spec=sweep_cls)

    global tagged_sweeps
    if tagged_sweeps is None:
        tagged_sweeps = BoundSweep
    else:
        tagged_sweeps = Union[tagged_sweeps, BoundSweep]  # pyright: ignore

    controller_cls = _bind_controller_cls(binding)
    if register:
        registry[key] = controller_cls

    return controller_cls 


def get_registry() -> 'dict[str, type[Controller[Any, Any, Any, Any, Any]]]':
    return dict(registry)


def mock_binding(
    origin: SensorBinding, target: str | SensorBinding, register: bool = True
) -> 'type[Controller]':
    mock_name = f'mock_{target}_{origin.sweep_spec.__name__}'

    if isinstance(target, str):
        mock_binding = get_binding(target)
    else:
        mock_binding = target

    cls = bind_sensor(
        mock_name,
        Sensor(
            source=mock_binding.source,
            peripherals=mock_binding.peripherals,
            sweep_spec=origin.sweep_spec,
            sink=mock_binding.sink,
        ),
        specs.Schema(
            source=mock_binding.schema.source,
            capture=origin.schema.capture,
            peripherals=origin.schema.peripherals,
            arm_like=origin.schema.arm_like,
            init_like=mock_binding.schema.init_like,
        ),
        register=register,
    )

    caller_mod = sys._getframe(1).f_globals.get('__name__')
    cls.__module__ = caller_mod or origin.__module__
    return cls


@sa.util.lru_cache()
def get_controller_cls(
    key: str | specs.Sweep, mock_source: str | None = None
) -> 'type[Controller]':
    if isinstance(key, specs.Sweep):
        ctl_cls = registry[type(key).__name__]
    elif isinstance(key, str):
        ctl_cls = registry[key]
    else:
        raise TypeError('key must be a string')

    if mock_source is not None:
        return mock_binding(ctl_cls.binding, mock_source)
    else:
        return ctl_cls


def get_binding(
    key: str | specs.Sweep, mock_source: str | None = None
) -> 'SensorBinding':
    return get_controller_cls(key, mock_source).binding


def get_tagged_sweep_type() -> type[specs.Sweep]:
    """return a tagged union type that msgspec can decode"""
    if tagged_sweeps is None:
        raise TypeError('no bindings have been defined')
    return tagged_sweeps  # pyright: ignore


def _bind_controller_cls(binding_: SensorBinding[SS, SP, SC, PS, PC]) -> 'type[Controller[SS, SP, SC, PS, PC]]':
    class C(Controller):
        binding = binding_

    self_cls = type(binding_)
    C.__name__ = f'{self_cls.__name__}.controller'
    C.__qualname__ = f'{self_cls.__qualname__}.controller'
    source_spec = binding_.schema.source
    spec_longname = f'{source_spec.__module__}.{source_spec.__qualname__}'
    C.__doc__ = '\n\n'.join((
        Controller.__doc__ or '',
        binding_.source.__doc__ or '',
        f"Parameters:\n   See :class:`{spec_longname}`"
    ))
    C.__signature__ = inspect.signature(binding_.schema.source) # ty: ignore
    C.__module__ = binding_.__module__

    return C


def _bind_sweep_cls(key: str, binding_: SensorBinding[SS, SP, SC, PS, PC], sensor: Sensor) -> 'type[specs.Sweep[SS, SP, SC]]':

    return sweep_cls