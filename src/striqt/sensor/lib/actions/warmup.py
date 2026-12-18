"""the warmup: a one-capture `NoSource` sweep run before a GPU sweep.

The imports and the JIT compilation of the analysis run during the warmup, before the
first hardware capture. The warmup sweep is derived from the sweep to run, and the
resources of the warmup are opened without hardware or files.
"""

from __future__ import annotations as __

import functools
from typing import TYPE_CHECKING, Any, cast

from ... import specs
from .. import sinks
from ..compute import gpu
from ..resources import Resources
from ..typing import SA, SC

if TYPE_CHECKING:
    from ..controller import Controller
    from .core import ActionRunner


# functools rather than sw.util.lru_cache, which clear_caches() empties. After a clear,
# the next call would bind a second controller and sweep class for the same origin.
@functools.lru_cache
def warmup_binding(
    origin: type[Controller[Any, Any, Any, Any, Any, Any]],
) -> type[Controller[specs.NoSource, specs.NoPeripherals, Any, Any, Any, Any]]:
    """return the unregistered ``warmup`` binding for the spec types of `origin`.

    The binding combines the implementation classes and source spec of the
    ``warmup`` sensor with the capture, peripherals, and analysis spec types of
    `origin`. The result is memoized by `origin`.
    """
    from ...bindings import warmup
    from .. import bindings

    schema = specs.Schema(
        source=warmup.schema.source,
        init_like=warmup.schema.init_like,
        capture=origin.schema.capture,
        arm_like=origin.schema.arm_like,
        peripherals=origin.schema.peripherals,
        analysis=origin.schema.analysis,
        action=specs.Sweep,
    )
    return bindings.bind_sensor(
        f'warmup_{origin.sensor.sweep_spec_cls.__name__}',
        warmup.sensor,
        schema,
        register=False,
        module=__name__,
    )


def derive_warmup_sweep(
    sweep_spec: specs.Sweep[Any, Any, SC, SA], count: int = 1
) -> specs.Sweep[specs.NoSource, specs.NoPeripherals, SC, SA]:
    """return the warmup `Sweep` for `sweep_spec`.

    The source is a `NoSource`. Each field of `specs.Source` and the
    `transport_dtype` are copied from `sweep_spec.source`, other than
    `trigger_strobe`, which is None. The `num_rx_ports` is ``max(port) + 1`` over the
    ports returned by `specs.sequencing.sweep_ports`.

    The captures are the first `count` captures expanded from `sweep_spec`, each
    with `burst` 1. The loops are empty. `analysis` is copied. `sink` is copied with
    `path` None, and `options` with `skip_warmup` True.

    Args:
        sweep_spec: the sweep to run after the warmup
        count: the number of expanded captures to keep

    Returns:
        an instance of the sweep class bound by `warmup_binding` for the controller
        class of `sweep_spec`
    """
    # the binding registry has no key for the class of a sweep built by an action
    binding = warmup_binding(type(sweep_spec).controller)

    ports = specs.sequencing.sweep_ports(sweep_spec)
    max_rx_ports = max(ports) + 1 if ports else 0

    origin = sweep_spec.source
    fields = {name: getattr(origin, name) for name in specs.Source.model_fields}
    fields.update(
        num_rx_ports=max_rx_ports,
        transport_dtype=origin.transport_dtype,
        # a strobe would only add a wait for the next strobe edge
        trigger_strobe=None,
    )
    source = binding.schema.source(**fields)

    sweep_cls = cast(
        'type[specs.Sweep[specs.NoSource, specs.NoPeripherals, SC, SA]]',
        binding.sensor.sweep_spec_cls,
    )
    looped = sweep_cls(
        source=source,
        captures=sweep_spec.captures,
        loops=sweep_spec.loops,
        analysis=sweep_spec.analysis,
        sink=sweep_spec.sink.replace(path=None),
        # a warmup sweep has no warmup of its own
        options=sweep_spec.options.replace(skip_warmup=True),
    )

    captures = specs.sequencing.loop_captures(looped, limit=count)
    captures = tuple(c.replace(burst=1) for c in captures)

    return looped.replace(captures=captures, loops=())


def warmup_sweep_for(
    sweep: specs.Sweep[Any, Any, SC, SA],
) -> specs.Sweep[Any, Any, SC, SA] | None:
    """return the warmup `Sweep` for `sweep`, or None.

    None is returned when `sweep.options.skip_warmup` is set or `sweep_touches_gpu`
    is false for `sweep`.
    """
    if sweep.options.skip_warmup or not gpu.sweep_touches_gpu(sweep):
        return None
    return derive_warmup_sweep(sweep)


def open_warmup_resources(
    runner: ActionRunner[
        Any, specs.NoSource, specs.NoPeripherals, specs.SensorCapture, SA, ..., ...
    ],
) -> Resources[specs.NoSource, specs.NoPeripherals, specs.SensorCapture, SA, ..., ...]:
    """return the `Resources` of a warmup `runner` with no hardware or files.

    The ``source`` entry is a `NoSource` controller for `runner.sweep.source`, not
    entered. The peripherals are `NoPeripherals`, the sink is a `NoSink`, and
    `calibration` and `format_path` are None.
    """
    from ...bindings import warmup

    sweep = runner.sweep
    return Resources(
        action_spec=runner.spec,
        sweep_spec=sweep,
        runner=runner,
        source=warmup.from_source_spec(sweep.source, analysis=sweep.analysis),
        peripherals=warmup.sensor.peripherals_cls(sweep),
        sink=sinks.NoSink(sweep),
        calibration=None,
        format_path=None,
    )
