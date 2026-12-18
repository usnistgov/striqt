"""open the hardware and software resources of an action as one context.

The source, peripherals, sink, calibration file, log file, and compute warmup open
concurrently in `util.threadpool`. A failure in one closes the others.
"""

from __future__ import annotations as __

import concurrent.futures
import contextlib
import dataclasses
import os
import sys
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Generic, cast

import typing_extensions

import striqt.analysis as sa

from .. import specs
from . import bindings, compute, controller, io, util
from .peripherals import NoPeripherals
from .sinks import SinkBase
from .sources import buffers
from .typing import PC, PS, SA, SC, SP, SS, Peripherals

if TYPE_CHECKING:
    import xarray as xr

    from .actions.core import ActionRunner
    from .typing import (
        AnalysisSelector,
        AnalyzedCallback,
        CachedCallback,
        PromptCallback,
        SourceOpenCallback,
        SweepCallbacksKws,
    )


@dataclasses.dataclass(frozen=True)
class SweepCallbacks:
    """the hooks of one run of an action.

    An exception from any hook ends the run. `select_analysis`, `on_analyzed`, and
    `on_sink_cached` run in the analysis thread. That thread blocks until the hook
    returns.
    """

    on_source_opened: SourceOpenCallback | None = None
    """hook run once with ``(sweep, source_id)`` in a worker thread after the source
    opens and before the first capture"""
    on_analyzed: AnalyzedCallback | None = None
    """hook run with the `DelayedDataset` of each acquisition before the sink
    receives the dataset; the `extra_data` of the dataset lacks the peripheral
    entries"""
    on_sink_cached: CachedCallback | None = None
    """hook run with ``(resources, cache, capture, result, **kwargs)`` each time a
    measurement fills a `KwArgCache`; `kwargs` are the measurement keywords"""
    select_analysis: AnalysisSelector | None = None
    """hook run with ``(capture, analysis)`` before each analysis, returning the
    group to evaluate in place of the adjusted `analysis`; None selects the whole
    group"""
    prompt: PromptCallback | None = None
    """hook run with the text of each operator prompt, returning the operator's
    answer; None reads one line from stdin through `blocking_input`"""


if TYPE_CHECKING:
    # the Generic parameters are for type checking only on python < 3.10

    class Resources(typing_extensions.TypedDict, Generic[SS, SP, SC, SA, PS, PC]):
        """the open resources over which an action runs.

        `action_spec` is the spec the action runs. `runner` is the action built from
        `action_spec`. `sweep_spec` is the `Sweep` for which the hardware is open.
        `callbacks` are the `SweepCallbacks` of the run; a missing key means none.
        """

        source: controller.Controller[SS, SP, SC, SA, PS, PC]
        sink: SinkBase
        peripherals: Peripherals[SP, SC]
        except_context: typing_extensions.NotRequired[AbstractContextManager]
        action_spec: specs.ActionSpec[Any, SP, SA]
        sweep_spec: specs.Sweep[SS, SP, SC, SA]
        runner: ActionRunner[Any, SS, SP, SC, SA, PS, PC]
        calibration: xr.Dataset | None
        format_path: specs.paths.PathFormatter | None
        callbacks: typing_extensions.NotRequired[SweepCallbacks]

    class AnyResources(
        typing_extensions.TypedDict,
        Generic[SS, SP, SC, SA, PS, PC],
        total=False,
        closed=True,
    ):
        """`Resources` with every key optional"""

        source: controller.Controller[SS, SP, SC, SA, PS, PC]
        sink: SinkBase
        peripherals: Peripherals[SP, SC]
        except_context: typing_extensions.NotRequired[AbstractContextManager]
        action_spec: specs.ActionSpec[Any, SP, SA]
        sweep_spec: specs.Sweep[SS, SP, SC, SA]
        runner: ActionRunner[Any, SS, SP, SC, SA, PS, PC]
        calibration: xr.Dataset | None
        format_path: specs.paths.PathFormatter | None
        callbacks: typing_extensions.NotRequired[SweepCallbacks]

else:
    # the Generic parameters are for type checking only on python < 3.10
    class Resources(typing_extensions.TypedDict):
        """the open resources over which an action runs.

        `action_spec` is the spec the action runs. `runner` is the action built from
        `action_spec`. `sweep_spec` is the `Sweep` for which the hardware is open.
        `callbacks` are the `SweepCallbacks` of the run; a missing key means none.
        """

        source: controller.Controller
        sink: SinkBase
        peripherals: typing_extensions.NotRequired[Peripherals]
        except_context: typing_extensions.NotRequired[AbstractContextManager]
        action_spec: specs.ActionSpec
        sweep_spec: specs.Sweep
        runner: ActionRunner
        calibration: xr.Dataset | None
        format_path: specs.paths.PathFormatter | None
        callbacks: typing_extensions.NotRequired[SweepCallbacks]

    class AnyResources(typing_extensions.TypedDict, total=False, closed=True):
        """`Resources` with every key optional"""

        source: controller.Controller
        sink: SinkBase
        peripherals: typing_extensions.NotRequired[Peripherals]
        except_context: typing_extensions.NotRequired[AbstractContextManager]
        action_spec: specs.ActionSpec
        sweep_spec: specs.Sweep
        runner: ActionRunner
        calibration: xr.Dataset | None
        format_path: specs.paths.PathFormatter | None
        callbacks: typing_extensions.NotRequired[SweepCallbacks]


def prompt_hook(resources: Resources[SS, SP, SC, SA, PS, PC]) -> PromptCallback:
    """return the operator prompt of ``resources['callbacks']``, or
    `sa.util.blocking_input` when the key is missing or the hook is None."""
    callbacks = resources.get('callbacks')
    if callbacks is None or callbacks.prompt is None:
        return sa.util.blocking_input
    return callbacks.prompt


def _timeit(desc: str = '') -> sa.util.stage:
    return sa.util.stage(
        desc, log_level=sa.util.PERFORMANCE_INFO, logger_suffix='sweep'
    )


def _open_sink(
    runner: ActionRunner[Any, SS, SP, SC, SA, PS, PC],
    format_path: specs.paths.PathFormatter | None = None,
) -> SinkBase[SC]:
    with sa.util.stage(
        'open sink', log_level=sa.util.PERFORMANCE_INFO, logger_suffix='sweep'
    ):
        return runner.open_sink(format_path)


class ConnectionManager(contextlib.ExitStack, Generic[SS, SP, SC, SA, PS, PC]):
    """the open contexts of one action spec, opened on entry and closed on exit.

    Construction stores the spec and its options; nothing opens until `__enter__`,
    which yields the `Resources` dict. `set_callbacks` sets the hooks of the runs
    before entry.
    """

    _resources: AnyResources[SS, SP, SC, SA, PS, PC]

    def __init__(
        self,
        spec: specs.ActionSpec[SS, SP, SA],
        spec_path: str | Path | None = None,
        *,
        test_only: bool = False,
    ):
        super().__init__()
        self._spec = spec
        self._spec_path = spec_path
        self._test_only = test_only
        self._callbacks = SweepCallbacks()
        self._opened = False
        self._resources = AnyResources()

    def set_callbacks(
        self,
        callbacks: SweepCallbacks | None = None,
        /,
        **hooks: typing_extensions.Unpack[SweepCallbacksKws],
    ) -> ConnectionManager[SS, SP, SC, SA, PS, PC]:
        """set the hooks of the runs over the resources and return the manager.

        `hooks` replace the named fields of `callbacks`, or of the hooks set so far
        when `callbacks` is None; the fields of `SweepCallbacks` are the accepted
        keywords.

        Raises:
            RuntimeError: if the resources are already open, since
                `on_source_opened` runs during the open
        """
        if self._opened:
            raise RuntimeError('set the callbacks before entering the resources')
        base = self._callbacks if callbacks is None else callbacks
        self._callbacks = dataclasses.replace(base, **hooks)
        return self

    # ExitStack is inherited for the callback registry. `with` yields the collected
    # resources rather than the stack
    def __enter__(self) -> Resources[SS, SP, SC, SA, PS, PC]:  # ty: ignore[incompatible-method-override]
        if not self._opened:
            self._opened = True
            _open(self)
        return self.resources

    @util.cached_property
    def resources(self) -> Resources[SS, SP, SC, SA, PS, PC]:
        missing = Resources.__required_keys__ - set(self._resources.keys())

        # at runtime, __required_keys__ includes the NotRequired fields
        missing = missing - {'peripherals', 'except_context', 'callbacks'}
        if len(missing) == 0:
            return cast(Resources[SS, SP, SC, SA, PS, PC], self._resources)
        else:
            raise TypeError(f'connections {missing!r} are incomplete')


def _setup_logging(sink: specs.Sink, formatter):
    log_path = formatter(sink.log_path)
    util.log_to_file(log_path, sink.log_level)


def _open_devices(
    conn: ConnectionManager,
    ctrl_cls: type[controller.Controller],
    spec: specs.Sweep,
    skip_peripherals: bool = False,
    format_path: specs.paths.PathFormatter | None = None,
    more_rx_ports: tuple[int, ...] = (),
    entry_runner: concurrent.futures.Future[ActionRunner] | None = None,
):
    """open the source and peripherals, with `NoPeripherals` when `skip_peripherals`.

    The peripherals are not opened when the result of `entry_runner` is an
    exception.

    Args:
        more_rx_ports: receiver ports on which the stream opens, beyond the ports
            of `spec`
        entry_runner: a future for the runner with the sweep from which the
            peripherals are constructed and set up; None selects `spec`
    """

    source = util.threadpool.submit(
        ctrl_cls.from_sweep_spec, spec, format_path, more_rx_ports=more_rx_ports
    )

    peripherals_cls: type[Peripherals] = (
        NoPeripherals if skip_peripherals else ctrl_cls.implementation.peripherals_cls
    )
    peripherals = util.threadpool.submit(
        _open_peripherals, peripherals_cls, spec, entry_runner
    )

    opened: Peripherals | None = None
    with util.ExceptionStack() as exc:
        with exc.defer():
            source = conn._resources['source'] = source.result()
            conn.enter_context(source)

        with exc.defer():
            opened = peripherals.result()
            if opened is not None:
                conn._resources['peripherals'] = opened
                # ty 0.0.81 does not accept a Protocol with __enter__/__exit__ as
                # an AbstractContextManager
                conn.enter_context(opened)  # ty: ignore[invalid-argument-type]

    if opened is None:
        return

    if entry_runner is not None:
        runner = _entry_runner(entry_runner)
        if runner is None:
            return
        spec = runner.sweep
        source.set_sweep(spec)

    # setup runs only after both the source and the peripherals are open
    opened.setup(spec.captures, spec.loops)


def resident_bytes_bound(sweep: specs.Sweep[Any, Any, Any, Any]) -> int:
    """return an upper bound (bytes) on the raw IQ resident during a run of `sweep`.

    The bound counts ``sweep.source.bursts.buffers + 2`` acquisitions: the queued
    segments, the one under analysis, and the one being written. Each acquisition is
    sized as the largest read over the captures returned by
    `specs.sequencing.repeat_captures` for `sweep`. The size of a read is the port
    count of the capture, times 8 bytes per complex64 sample, times the read count
    returned by `get_read_count` with the correction overlaps and the holdoff. The
    bound covers only the `x` arrays, not the resampled, filtered, or analyzed
    copies.

    Args:
        sweep: the sweep to size, with the `bursts` policy of its source
    """
    captures = specs.sequencing.repeat_captures(sweep)
    largest = 0
    for capture in captures:
        overlaps = compute.get_correction_overlaps(
            capture, sweep.source, sweep.analysis
        )
        count = buffers.get_read_count(
            capture, sweep.source, include_holdoff=True, overlap=sum(overlaps)
        )
        ports = specs.captures.port_count(capture)
        largest = max(largest, ports * 8 * count)
    return (sweep.source.bursts.buffers + 2) * largest


def _prepare_sweep(spec: specs.Sweep, callbacks: SweepCallbacks) -> None:
    bound = resident_bytes_bound(spec)
    sa.util.get_logger('sweep').info(
        f'resident IQ bound: {bound} bytes ({bound / 1e6:.1f} MB) over '
        f'{spec.source.bursts.buffers} queued acquisitions'
    )

    if callbacks.on_source_opened is not None:
        callbacks.on_source_opened(spec, controller.lookup.id(spec.source))


def _resolve_source_entry(
    spec: specs.ActionSpec[SS, SP, SA],
) -> specs.ActionSpec[SS, SP, SA]:
    """return `spec` with the fields of the `by_source` entry for its source.

    The call blocks until the controller for `spec.source` has set the source id.

    Raises:
        ValidationError: if `by_source` has entries and no key equal to the id or the
            name of the source, or if the resolved copy of `spec` is rejected
        TimeoutError: if no controller is constructed for `spec.source` within
            the timeout of `controller.lookup`
        RuntimeError: if the source closes before the controller stores the
            source id
    """
    source_id = controller.lookup.id(spec.source)
    source_name = controller.lookup.name(spec.source)
    resolved = specs.action.resolve_source_entry(spec, source_id, source_name)
    return cast('specs.ActionSpec[SS, SP, SA]', resolved)


def _entry_runner(
    entry_runner: concurrent.futures.Future[ActionRunner],
) -> ActionRunner | None:
    """return ``entry_runner.result()``, or None when that call raises."""
    try:
        return entry_runner.result()
    except BaseException:
        # `_open` raises the exception from `entry_runner`
        return None


def _open_peripherals(
    peripherals_cls: type[Peripherals],
    spec: specs.Sweep,
    entry_runner: concurrent.futures.Future[ActionRunner] | None = None,
) -> Peripherals | None:
    """return the peripherals constructed from `spec` or from a resolved sweep.

    Args:
        entry_runner: a future for the runner with the sweep from which the
            peripherals are constructed; None selects `spec`

    Returns:
        an instance of `peripherals_cls`, or None when ``entry_runner.result()``
        raises
    """
    if entry_runner is not None:
        runner = _entry_runner(entry_runner)
        if runner is None:
            return None
        spec = runner.sweep
    with _timeit('open peripherals'):
        return peripherals_cls(spec)


def _open_entry_sink(
    entry_runner: concurrent.futures.Future[ActionRunner],
    format_path: specs.paths.PathFormatter | None = None,
) -> SinkBase | None:
    runner = _entry_runner(entry_runner)
    if runner is None:
        return None
    return _open_sink(runner, format_path)


def _prepare_entry_sweep(
    entry_runner: concurrent.futures.Future[ActionRunner], callbacks: SweepCallbacks
) -> None:
    runner = _entry_runner(entry_runner)
    if runner is not None:
        _prepare_sweep(runner.sweep, callbacks)


def open_resources(
    spec: specs.ActionSpec[SS, SP, SA],
    spec_path: str | Path | None = None,
    *,
    test_only: bool = False,
) -> ConnectionManager[SS, SP, SC, SA, PS, PC]:
    """return the manager that opens the sensor resources for `spec`.

    On entry, the source, peripherals, sink, calibration file, and log file open
    concurrently for the `sweep` of the action runner built from `spec`, while the
    compute warmup runs in the calling thread. The manager yields the open
    `Resources` and closes the source, the peripherals, and the sink on exit. A
    caller that sets `SweepCallbacks` hooks must call
    `ConnectionManager.set_callbacks` before entry.
    Entry logs on the ``sweep`` logger at INFO when the resources start to open.
    With a `spec_path`, the process working directory between entry and exit is the
    parent directory of `spec_path`.

    For a `spec` with a `by_source` entry, the runner, the peripherals, the sink, and
    the `Resources` are built from the return value of `specs.action.resolve_source_entry`
    for the id and the name of the open source. The
    stream of the source opens on the receiver ports named in the captures at every
    source key. The compute warmup runs the captures at the first source key.

    Args:
        spec: the action spec that selects the action runner and the action binding
        spec_path: the file from which `spec` was read, the source of the
            ``{spec_name}`` and ``{parent_name}`` path fields; None leaves those
            fields unset
        test_only: if True, open `NoPeripherals` in place of the peripherals and
            skip the compute warmup

    Raises:
        TypeError: on entry, if no action runner is registered for the type of `spec`
        KeyError: on entry, if `bind_action` did not bind the type of `spec`
        ValidationError: on entry, if `spec` has a `by_source` entry and no key equals
            the id or the name of the open source
        ExceptionGroup: on entry, if more than one resource fails to open; when one
            resource fails, entry raises the exception from that resource
    """
    return ConnectionManager(spec, spec_path, test_only=test_only)


@sa.util.stage('open resources', log_level=sa.util.INFO, logger_suffix='sweep')
def _open(conn: ConnectionManager[SS, SP, SC, SA, PS, PC]) -> None:
    """open every resource of `conn` into `conn._resources`, and close every opened one on a failure."""

    import numpy as np  # noqa: F401  avoids import concurrency bugs on python < 3.15

    from .compute import prepare_compute

    logger = sa.util.get_logger('sweep')
    logger.log(sa.util.INFO, 'opening sensor resources')

    from . import actions

    spec = conn._spec
    spec_path = conn._spec_path
    test_only = conn._test_only
    callbacks = conn._callbacks

    fmt = specs.paths.PathFormatter(spec, spec_path=spec_path)

    if spec_path is not None:
        conn.callback(os.chdir, os.getcwd())
        os.chdir(str(Path(spec_path).parent))

    by_source = specs.action.has_source_entries(spec)
    try:
        ctrl_cls = bindings.get_controller(spec)
        # the source id is set after the device opens, so the device and the warmup
        # are given the sweep for the first source key. The stream opens on the
        # receiver ports of the sweep for every source key, because the stream
        # cannot add a port after the open.
        early, *others = (
            actions.runner_for(site) for site in specs.action.source_entry_specs(spec)
        )
        sweep = early.sweep
        more_rx_ports = tuple(
            sorted({p for o in others for p in specs.sequencing.sweep_ports(o.sweep)})
        )
    except BaseException:
        conn.close()
        raise

    def entry_runner() -> ActionRunner:
        if not by_source:
            return early
        return actions.runner_for(_resolve_source_entry(spec))

    exc = util.ExceptionStack('failed to open resources', cancel_on_except=True)
    with util.share_thread_interrupts():
        runner_future = util.threadpool.submit(entry_runner)
        devices = util.threadpool.submit(
            _open_devices,
            conn,
            ctrl_cls,
            sweep,
            test_only,
            fmt,
            more_rx_ports,
            runner_future if by_source else None,
        )
        prep_sweep = util.threadpool.submit(
            _prepare_entry_sweep, runner_future, callbacks
        )
        sink = util.threadpool.submit(_open_entry_sink, runner_future, fmt)

        with exc.defer():
            # foreground thread 1: initialize warmup sweeps
            try:
                compute_iter = prepare_compute(sweep, skip_warmup=test_only)
                next(compute_iter)
            except Exception:
                util.cancel_threads()
                raise

        if sweep.source.calibration is not None:
            read_calibration = cast(
                'Callable[..., xr.Dataset | None]', io.read_calibration
            )
            cal = util.threadpool.submit(
                _timeit('read calibration')(read_calibration),
                sweep.source.calibration,
                fmt,
            )
        else:
            cal = None
        if sweep.sink.log_path is not None:
            log_setup = util.threadpool.submit(_setup_logging, sweep.sink, fmt)
        else:
            log_setup = None

        with exc.defer():
            # finish any warmups
            try:
                for _ in compute_iter:
                    pass
            except Exception:
                util.cancel_threads()
                raise

        runner = early
        with exc.defer():
            runner = runner_future.result()
        with exc.defer():
            opened_sink = sink.result()
            if opened_sink is not None:
                conn._resources['sink'] = opened_sink
                conn.enter_context(opened_sink)
        with exc.defer():
            devices.result()
        with exc.defer():
            if cal is not None:
                cal = cal.result()
            conn._resources['calibration'] = cal
        with exc.defer():
            if log_setup is not None:
                log_setup.result()
        with exc.defer():
            prep_sweep.result()

    try:
        exc.handle()
    except:
        conn.__exit__(*sys.exc_info())
        raise

    conn._resources['sweep_spec'] = runner.sweep
    conn._resources['action_spec'] = runner.spec
    conn._resources['runner'] = runner
    conn._resources['format_path'] = fmt
    conn._resources['callbacks'] = callbacks
