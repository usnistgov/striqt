"""the warmup: a one-capture `NoSource` sweep run before a GPU sweep.

The imports and the JIT compilation of the analysis run during the warmup, before the
first hardware capture. The warmup sweep is derived from the sweep to run, and the
resources of the warmup are opened without hardware or files.
"""

from __future__ import annotations as __

import functools
from typing import TYPE_CHECKING, Any, cast

import striqt.analysis as sa

from ... import specs
from .. import sinks
from ..compute import gpu
from ..resources import Resources
from ..typing import SA, SC

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..controller import Controller
    from ..sources import NoSource
    from ..typing import Array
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
        sensor=origin.schema.sensor,
        action=specs.Sweep,
    )
    return bindings.bind_action(
        f'warmup_{origin.implementation.action_cls.__name__}',
        warmup.implementation,
        schema,
        register=False,
        module=__name__,
    )


# the array shapes, the kernels, and the code path of the acquisition and the
# analysis do not depend on these capture fields
_NOT_SHAPE_FIELDS = ('center_frequency', 'gain', 'external_lo_frequency', 'burst')


def _shape_key(capture: specs.SensorCapture) -> sa.specs.helpers.frozendict[str, Any]:
    """return a key that is equal for 2 captures with the same warmup.

    The key has the port count and each field of `capture` other than `port` and
    the 4 fields of `_NOT_SHAPE_FIELDS`.
    """
    fields = {
        name: value
        for name, value in capture.to_dict().items()
        if name not in _NOT_SHAPE_FIELDS
    }
    fields['port'] = specs.captures.port_count(capture)
    return sa.specs.helpers.frozendict(fields)


def derive_warmup_sweep(
    sweep_spec: specs.Sweep[Any, Any, SC, SA],
    max_shapes: int = 4,
    burst_limit: int = 2,
) -> specs.Sweep[specs.NoSource, specs.NoPeripherals, SC, SA]:
    """return the warmup `Sweep` for `sweep_spec`.

    The source is a `NoSource`. Each field of `specs.Source` and the
    `transport_dtype` are copied from `sweep_spec.source`, other than 3 fields:

    - `trigger_strobe`: None
    - `timebase`: the timebase of `sweep_spec.source`
    - `bursts`: `buffers` is the sum of `burst` over the warmup captures or the
      `buffers` of `sweep_spec.source`, whichever is larger

    The `num_rx_ports` is ``max(port) + 1`` over the ports returned by
    `specs.sequencing.sweep_ports`.

    The captures are selected from the captures expanded from `sweep_spec`. A
    capture is kept when no earlier capture has the same port count and the same
    value of each field other than `port`, `center_frequency`, `gain`,
    `external_lo_frequency`, and `burst`. The `burst` of a kept capture is the
    largest `burst` over the captures with those same values, limited to
    `burst_limit`. The loops are empty. `analysis` is copied. `sink` is copied with
    `path` None, and `options` with `skip_warmup` True.

    Logs on the ``sweep`` logger at INFO when more than `max_shapes` captures
    qualify.

    Args:
        sweep_spec: the sweep to run after the warmup
        max_shapes: the largest number of captures kept
        burst_limit: the largest `burst` of a kept capture, at least 1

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
        timebase=specs.structs.source_timebase(origin),
    )
    source = binding.schema.source(**fields)

    sweep_cls = cast(
        'type[specs.Sweep[specs.NoSource, specs.NoPeripherals, SC, SA]]',
        binding.implementation.action_cls,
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

    shapes: dict[sa.specs.helpers.frozendict[str, Any], SC] = {}
    largest_burst: dict[sa.specs.helpers.frozendict[str, Any], int] = {}
    for capture in specs.sequencing.loop_captures(looped):
        key = _shape_key(capture)
        shapes.setdefault(key, capture)
        largest_burst[key] = max(largest_burst.get(key, 1), capture.burst)

    if len(shapes) > max_shapes:
        sa.util.get_logger('sweep').info(
            f'the warmup runs {max_shapes} of {len(shapes)} capture shapes'
        )

    captures = tuple(
        c.replace(burst=min(largest_burst[key], burst_limit))
        for key, c in list(shapes.items())[:max_shapes]
    )

    # `Controller.acquire_burst` drops or rejects a burst segment when each of the
    # `bursts.buffers` slots of the acquisition queue is full. A `NoSource` read
    # returns at once, so the queue has a slot for each segment of the warmup.
    segments = sum(c.burst for c in captures)
    bursts = origin.bursts.replace(buffers=max(origin.bursts.buffers, segments))

    return looped.replace(
        source=source.replace(bursts=bursts), captures=captures, loops=()
    )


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


def _post_acquire_hook(
    origin: specs.Sweep[Any, Any, Any, Any],
) -> Callable[[specs.AcquiredIQ, Array], None] | None:
    """return the `post_acquire` of the source class of `origin`, bound to the source.

    The return value is None when the source class does not declare `post_acquire`. A
    `calibration` path with a ``{field}`` template is replaced by None in the bound
    source spec.
    """
    source_cls = type(origin).controller.implementation.source_cls
    post_acquire = getattr(source_cls, 'post_acquire', None)
    if post_acquire is None:
        return None

    source = origin.source
    calibration = source.calibration
    if calibration is not None and specs.paths.get_format_fields(calibration):
        # a `calibration` path with a `{field}` template is formatted with the id of
        # the open device, but the warmup does not open the device
        source = source.replace(calibration=None)
    return functools.partial(post_acquire, source)


def open_warmup_resources(
    runner: ActionRunner[
        Any, specs.NoSource, specs.NoPeripherals, specs.SensorCapture, SA, ..., ...
    ],
    origin: specs.Sweep[Any, Any, Any, Any] | None = None,
) -> Resources[specs.NoSource, specs.NoPeripherals, specs.SensorCapture, SA, ..., ...]:
    """return the `Resources` for a run of the warmup `runner`.

    The return value has these entries:

    - ``source``: a `NoSource` controller for `runner.sweep.source`, not entered
    - ``peripherals``: a `NoPeripherals`
    - ``sink``: a `NoSink`
    - ``calibration`` and ``format_path``: None

    When the source class of `origin` declares `post_acquire`, the `NoSource` backend
    calls that function with the source spec of `origin` on each acquisition.

    Args:
        runner: the runner of the warmup sweep
        origin: the sweep from which the warmup sweep was derived; None selects no
            `post_acquire` call
    """
    from ...bindings import warmup

    sweep = runner.sweep
    source = warmup.from_source_spec(sweep.source, analysis=sweep.analysis)
    if origin is not None:
        backend = cast('NoSource', source.backend)
        backend.post_acquire_hook = _post_acquire_hook(origin)

    return Resources(
        action_spec=runner.spec,
        sweep_spec=sweep,
        runner=runner,
        source=source,
        peripherals=warmup.implementation.peripherals_cls(sweep),
        sink=sinks.NoSink(sweep),
        calibration=None,
        format_path=None,
    )
