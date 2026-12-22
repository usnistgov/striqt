"""the runner contract and the capture pipeline that every action runs.

A dedicated thread acquires the captures and puts each acquisition on a bounded
`AcquisitionQueue`. The calling thread takes one acquisition per step, analyzes the
acquisition taken in the previous step, and submits the sink write of the analysis
before that to `util.threadpool`. Exceptions from the 3 stages of one step are
collected in an `ExceptionStack` and raised together at the end of that step.
"""

from __future__ import annotations as __

import contextlib
import contextvars
import itertools
import threading
from collections.abc import Generator, Iterable, Mapping, Sized
from pathlib import Path
from queue import Empty
from typing import TYPE_CHECKING, Any, Optional, Protocol

import striqt.analysis as sa
from striqt.analysis.lib.util import np, xr

from ... import specs
from .. import compute, io, util
from ..compute import corrections
from ..controller import AcquisitionQueue
from ..resources import AnyResources, Resources
from ..sinks import NoSink, SinkBase, ZarrCaptureSink
from ..typing import PC, PS, SA, SC, SP, SS, TA, Unpack

if TYPE_CHECKING:
    from ..typing import Array


class ActionRunner(Protocol[TA, SS, SP, SC, SA, PS, PC]):
    """the role of the object that runs one action spec: derive the `Sweep`, open the
    sink, and iterate the captures."""

    spec: TA
    """the action spec given at construction"""

    def __init__(self, spec: TA) -> None:
        """store `spec`; nothing is opened or derived."""
        ...

    @property
    def sweep(self) -> specs.Sweep[SS, SP, SC, SA]:
        """the `Sweep` derived from `spec`, with the source, peripherals, and sink to open.

        Raises:
            ValidationError: if a field of `spec` is rejected
        """
        ...

    def open_sink(
        self, format_path: specs.paths.PathFormatter | None, *, force: bool = False
    ) -> SinkBase[SC]:
        """return the sink for `sweep`, not yet entered.

        A ``sweep.sink.path`` of None selects a sink that writes nothing.

        Args:
            format_path: the formatter of the ``{field}`` templates in the sink path,
                or None to use the path as written
            force: True removes a store already at the sink path before opening
        """
        ...

    def acquisition_count(self) -> int:
        """return the number of acquisitions in one run of `iterate` without `loop`
        or `captures`."""
        ...

    def capture_index_period(self) -> int:
        """return the number of acquisitions after which `capture_index` restarts
        from 0."""
        ...

    def iterate(
        self,
        resources: Resources[SS, SP, SC, SA, PS, PC],
        *,
        always_yield: bool = False,
        yield_values: bool = True,
        loop: bool = False,
        captures: Iterable[SC] | None = None,
    ) -> Generator[xr.Dataset | compute.DelayedDataset | None]:
        """run the action over `resources`.

        An implementation runs `iterate_captures` over `resources`.

        Args:
            resources: the open resources
            always_yield: with `yield_values` False, True yields None at every step
                and False yields nothing
            yield_values: True yields the sink result of every step
            loop: True cycles through the captures from the first after the last
            captures: the captures to acquire in place of the loop expansion of the
                sweep, finite or endless; None acquires the expansion

        Yields:
            the return value of ``sink.append`` for each delivered acquisition, or
            None at the steps before the first sink write. With `yield_values`
            False, None at every step or nothing as `always_yield` selects. The
            iteration never ends when `loop` is True or `captures` is endless.

        Raises:
            ValueError: if `captures` is given with `loop` True
        """
        ...


def derive_sweep(
    spec: specs.ActionSpec[SS, SP, SA], **overrides: Any
) -> specs.Sweep[SS, SP, Any, SA]:
    """return a `Sweep` with the field values of `spec`.

    A field declared by ``type(spec).sweep_cls`` is copied from the attribute with
    the same name on `spec`, other than the fields named in `overrides`. A field
    without such an attribute is set to the default.

    Args:
        spec: an action spec of a class bound by `bind_action`
        **overrides: values of `Sweep` fields, keyed by field name

    Returns:
        a `Sweep` of the type ``type(spec).sweep_cls``

    Raises:
        TypeError: if the class of `spec` is not bound by `bind_action`, or if
            `spec` is a `DeployedCapturePlan`
        SpecValidationError: if the `sweep_cls` rejects the derived sweep
    """
    sweep_cls = type(spec).sweep_cls
    if sweep_cls is None:
        raise TypeError(f'{type(spec).__name__} is not bound by bind_action')
    if isinstance(spec, specs.DeployedCapturePlan):
        raise TypeError(
            f'{type(spec).__name__} has no captures until '
            'specs.action.resolve_source_entry returns the plan for a source'
        )
    return sa.specs.helpers.convert_spec(spec, sweep_cls, **overrides)


def open_capture_sink(
    sweep: specs.Sweep[SS, SP, SC, SA],
    action_spec: specs.ActionSpec[Any, SP, SA],
    format_path: specs.paths.PathFormatter | None,
    *,
    force: bool = False,
) -> SinkBase[SC]:
    """return a `ZarrCaptureSink` at ``sweep.sink.path``, or a `NoSink` for a None
    path, not yet entered.

    Args:
        sweep: the sweep with the `sink` block that the sink reads
        action_spec: the spec written into the attrs of the store
        format_path: the formatter of the ``{field}`` templates in the sink path, or
            None to use the path as written
        force: True removes a store already at the sink path before opening
    """
    if sweep.sink.path is None:
        return NoSink(sweep)
    return ZarrCaptureSink(sweep, format_path, force=force, action_spec=action_spec)


def output_path(
    spec: specs.ActionSpec[Any, Any, Any],
    format_path: specs.paths.PathFormatter | None,
    *,
    root: Path | None = None,
) -> Optional[str]:
    """return the path that a run of `spec` writes, or None when ``spec.sink.path`` is
    None.

    A `ManualYFactorCalibration` writes the netCDF corrections file at
    `corrections_path`; a spec with a `ZarrSink` writes the store at
    `resolve_store_path`; any other spec writes ``sink.path`` formatted. A template
    that `format_path` cannot fill is returned as written.

    Args:
        spec: the action spec
        format_path: the formatter of the ``{field}`` templates in the sink path, or
            None to use the path as written
        root: the directory against which a relative result is resolved, or None to
            return the relative path
    """
    from . import yfactor

    if spec.sink.path is None:
        return None

    result: str = spec.sink.path
    try:
        if isinstance(spec, specs.ManualYFactorCalibration):
            runner = yfactor.ManualYFactorRunner(spec)
            result = str(yfactor.corrections_path(runner.sweep, format_path))
        elif isinstance(spec.sink, specs.ZarrSink):
            result = str(io.resolve_store_path(spec.sink, format_path=format_path))
        elif format_path is not None:
            result = format_path(result)
    except (KeyError, ValueError):
        result = spec.sink.path

    if root is not None and not Path(result).is_absolute():
        result = str(Path(root) / result)
    return result


def iterate_sweep(
    resources: Resources[SS, SP, SC, SA, PS, PC],
    *,
    always_yield: bool = False,
    yield_values: bool = True,
    loop: bool = False,
    captures: Iterable[SC] | None = None,
    **replace: Unpack[AnyResources[SS, SP, SC, SA, PS, PC]],
) -> Generator[xr.Dataset | compute.DelayedDataset | None]:
    """run the `iterate` of ``resources['runner']`` over `resources`.

    Args:
        resources: the open resources of `open_resources`
        always_yield: with `yield_values` False, True yields None at every step and
            False yields nothing
        yield_values: True yields the sink result of every step
        loop: True cycles through the captures from the first after the last
        captures: the captures to acquire in place of the loop expansion of the
            sweep, finite or endless; None acquires the expansion
        **replace: entries that replace those of `resources` for this run

    Yields:
        the return value of ``sink.append`` for each delivered acquisition, or None
        at the steps before the first sink write. With `yield_values` False, None at
        every step or nothing as `always_yield` selects. The iteration never ends
        when `loop` is True or `captures` is endless.

    Raises:
        ValueError: if `captures` is given with `loop` True, or if the runner
            rejects `captures`
    """
    runner = resources['runner']
    return runner.iterate(
        Resources(resources, **replace),
        always_yield=always_yield,
        yield_values=yield_values,
        loop=loop,
        captures=captures,
    )


def _log_stage_times(capture_index: int, capture_count: float) -> None:
    """remove the `stage` records of `capture_index` from the collector and log the
    totals at `PERFORMANCE_INFO` on the ``sweep`` logger; nothing without records."""
    records = sa.util.collector.drain(capture_index)
    logger = sa.util.get_logger('sweep')
    if not records or not logger.isEnabledFor(sa.util.PERFORMANCE_INFO):
        return
    totals = sa.util.summarize(records)
    text = ', '.join(f'{name} {1e3 * s:.1f} ms' for name, s in totals.items())
    with util.log_capture_context(
        'sweep', capture_index=capture_index, capture_count=capture_count
    ):
        logger.log(
            sa.util.PERFORMANCE_INFO,
            f'stage times: {text}',
            {'capture_index': capture_index, 'stage_s': totals},
        )


def iterate_captures(
    resources: Resources[SS, SP, SC, SA, PS, PC],
    *,
    always_yield: bool = False,
    yield_values: bool = True,
    loop: bool = False,
    captures: Iterable[SC] | None = None,
    extra_data: Mapping[str, Any] | None = None,
    indexer: AcquisitionIndexer | None = None,
    **replace: Unpack[AnyResources[SS, SP, SC, SA, PS, PC]],
) -> Generator[xr.Dataset | compute.DelayedDataset | None]:
    """acquire, analyze, and store the captures of ``resources['sweep_spec']``.

    An acquisition thread arms each capture and acquires the `burst` segments of the
    capture into a queue with ``source.bursts.buffers`` slots. The calling thread
    takes one acquisition per step, and runs N + 2 steps for N delivered
    acquisitions. With `yield_values` or `always_yield` set, each step ends at
    one yield, in this order:

    ```
    0. `(Take 0)` ➔ yield `None`
    1. `Concurrent (Take 1, Analyze 0)` ➔ yield `None`
    2. `Concurrent (Take 2, Analyze 1, Sink 0)` ➔ yield `(Result 0)`
    (...)
    N. `Concurrent (Analyze N-1, Sink N-2)` ➔ yield `(Result N-2)`
    N+1. `(Sink N-1)` ➔ yield `(Result N-1)`
    ```

    `Result i` is the return value of ``sink.append`` for acquisition `i`.

    A segment of a capture with `burst` above 1 is dropped under
    ``source.bursts.on_gap='skip'`` when the queue is full. Under
    ``source.bursts.trigger_on='first'``, the signal trigger runs on the first
    delivered segment of each burst, then the alignment shifts from that segment are
    set on every segment of the burst.

    Without a `captures` argument, the acquired captures are the loop expansion of
    the sweep for the open source. With a
    `Repeat` first in `loops`, the expanded captures run `count` times. A `captures`
    iterable is advanced in the acquisition thread between captures. The generator
    joins that thread when closed or exhausted, so an iterable that waits between
    items must return once the run ends.

    After the sink step of each acquisition, one record at `PERFORMANCE_INFO` on the
    ``sweep`` logger carries the total time (in s) of each `stage` of that
    acquisition in its ``stage_s`` field. The stages of the acquisition thread are
    attributed to the first segment of a burst.

    The `on_analyzed`, `on_sink_cached`, and `select_analysis` hooks of
    ``resources['callbacks']`` run in the calling thread. An exception from a hook
    ends the run. The dataset given to `on_analyzed` has the `extra_data` entries
    from the source and from the `extra_data` argument. The peripheral entries are
    added when the sink resolves `pending_extra_data`.

    The attrs of the dataset analyzed from each acquisition are the fields of
    ``resources['action_spec']``.

    Args:
        resources: the resources opened by `open_resources`
        always_yield: with `yield_values` False, True yields None at every step and
            False yields nothing
        yield_values: True yields the sink result of every step
        loop: True restarts from the first capture after the last, without end
        captures: the captures to acquire in place of the loop expansion of the
            sweep, finite or endless; None acquires the expansion
        extra_data: entries merged into the `extra_data` of every acquisition, in
            place of the source and peripheral entries with the same key
        indexer: the counter that stamps `capture_index` and `sweep_index` on each
            acquisition, numbering the captures of every call that receives the
            same counter consecutively; None starts a counter over the captures of
            this sweep
        **replace: entries that replace those of `resources` for this run

    Yields:
        None at steps 0 and 1 and then `Result i` at step ``i + 2``, or None at every
        step, or nothing, as `yield_values` and `always_yield` select. The iteration
        ends after step N + 1, or never when `loop` is True or `captures` is
        endless.

    Raises:
        ValueError: if `captures` is given with `loop` True
        AcquisitionOverrunError: if the queue is full when a segment of a capture
            with `burst` above 1 is acquired under ``source.bursts.on_gap='except'``
    """

    if loop and captures is not None:
        raise ValueError('captures sets the acquisition order, so loop must be False')

    resources = Resources(resources, **replace)

    callbacks = resources.get('callbacks')
    on_analyzed = None if callbacks is None else callbacks.on_analyzed
    on_sink_cached = None if callbacks is None else callbacks.on_sink_cached
    select_analysis = None if callbacks is None else callbacks.select_analysis

    if on_sink_cached is None:
        cache_callback = None
    else:

        def cache_callback(cache: Any, capture: SC, result: Any, **kws: Any) -> None:
            assert on_sink_cached is not None
            on_sink_cached(resources, cache, capture, result, **kws)

    spec = resources['sweep_spec']
    sink = resources['sink']

    compute_opts = compute.EvaluationOptions(
        sweep_spec=spec,
        extra_attrs=resources['action_spec'].to_dict(frozen=False),
        cache_callback=cache_callback,
        select_analysis=select_analysis,
        as_xarray='delayed',
        # a measurement launched before the previous result reached the host has
        # produced wrong data on the Tegra X2
        block_each=True,
    )

    if indexer is None:
        # `sweep_index` advances once per pass of a leading Repeat
        plan = specs.sequencing.loop_captures(spec)
        indexer = AcquisitionIndexer(len(plan))

    capture_iter: Iterable[SC]
    count: float
    if captures is not None:
        capture_iter = captures
        if isinstance(captures, Sized):
            capture_iter = tuple(captures)
            if len(capture_iter) == 0:
                return
            count = sum(c.burst for c in capture_iter)
        else:
            count = float('inf')
    else:
        expanded = specs.sequencing.repeat_captures(spec)
        if len(expanded) == 0:
            return
        if loop:
            capture_iter = itertools.cycle(expanded)
            count = float('inf')
        else:
            capture_iter = expanded
            count = specs.sequencing.count_acquisitions(spec)

    queue = AcquisitionQueue(spec.source.bursts.buffers)
    stop = threading.Event()
    worker = threading.Thread(
        target=acquisition_worker,
        args=(resources, capture_iter, queue, indexer, extra_data, stop),
        kwargs={'acquisition_count': count},
        name='striqt-acquire',
        daemon=True,
    )

    def sink_append(analysis: compute.DelayedDataset, index: int) -> Any:
        with util.log_capture_context('sink', capture_index=index, capture_count=count):
            return sink.append(analysis)

    shifts = _BurstShifts(spec.source.bursts.trigger_on)
    exc = util.ExceptionStack('threaded failure')
    iq: specs.AcquiredIQ | None = None
    analysis: compute.DelayedDataset | None = None
    ended = False

    with sa.util.collector.collecting():
        worker.start()
        try:
            for i in itertools.count():
                with exc:
                    if analysis is None:
                        sink_future = None  # first 2 iterations
                    else:
                        sink_future = util.threadpool.submit(
                            sink_append, analysis, i - 2
                        )

                    with exc.defer():
                        if iq is None:
                            analysis = None  # first and last iterations
                        else:
                            # cupy/cuda analysis must run in the foreground thread
                            with util.log_capture_context(
                                'analysis', capture_index=i - 1, capture_count=count
                            ):
                                analysis = compute.analyze(iq, compute_opts)
                                assert isinstance(analysis, compute.DelayedDataset)
                                if on_analyzed is not None:
                                    on_analyzed(analysis)

                    with exc.defer():
                        if ended:
                            iq = None
                        else:
                            iq = _take(queue)
                            if iq is None:
                                ended = True
                            else:
                                shifts.apply(iq)

                    sink_result = None
                    with exc.defer():
                        if sink_future is not None:
                            sink_result = sink_future.result()
                            _log_stage_times(i - 2, count)

                if yield_values:
                    yield sink_result
                elif always_yield:
                    yield None

                util.propagate_thread_interrupts()

                if ended and iq is None and analysis is None:
                    break
        finally:
            stop.set()
            while worker.is_alive():
                _drain(queue)
                worker.join(timeout=0.05)


class _End:
    """the item that the acquisition thread puts after the last acquisition"""


END = _End()


def _take(queue: AcquisitionQueue) -> specs.AcquiredIQ | None:
    """return the next acquisition, or None at the end of the acquisitions.

    Raises:
        BaseException: the exception that ended the acquisition thread
    """
    item = queue.get()
    if isinstance(item, _End):
        return None
    if isinstance(item, BaseException):
        raise item
    assert isinstance(item, specs.AcquiredIQ)
    return item


def _drain(queue: AcquisitionQueue) -> None:
    while True:
        try:
            queue.get_nowait()
        except Empty:
            return


class _BurstShifts:
    """the alignment shifts shared by the segments of one burst."""

    def __init__(self, trigger_on: str):
        self.trigger_on = trigger_on
        self.key: tuple[int, int] | None = None
        self.shifts: Array | None = None

    def apply(self, iq: specs.AcquiredIQ) -> None:
        """set ``iq.trigger_shifts`` in place from the first delivered segment of its
        burst.

        Under ``trigger_on='first'``, the trigger runs on the first delivered segment
        of a capture with `burst` above 1, then the shifts are set on every segment of
        that burst. `iq.trigger_shifts` is not changed under ``'all'``, on a capture
        with `burst` 1, or without a signal trigger.
        """
        if self.trigger_on != 'first':
            return
        if not isinstance(iq.capture, specs.SensorCapture) or iq.capture.burst == 1:
            return
        if iq.signal_trigger is None:
            return
        key = (iq.info.sweep_index, iq.info.capture_index)
        if key != self.key or iq.info.burst_index == 0:
            self.key = key
            self.shifts = corrections.trigger_shifts(iq)
        iq.trigger_shifts = self.shifts


def acquisition_worker(
    resources: Resources[SS, SP, SC, SA, PS, PC],
    captures: Iterable[SC],
    queue: AcquisitionQueue,
    indexer: AcquisitionIndexer,
    extra_data: Mapping[str, Any] | None,
    stop: threading.Event,
    *,
    acquisition_count: float = float('inf'),
) -> None:
    """arm and acquire `captures` in order into `queue`.

    Each capture is armed on the source and the peripherals, then the `burst` segments
    are acquired with `Controller.acquire_burst`. The peripherals acquire once per
    capture, from segment 0 until the end of the burst. The read by the peripherals is
    awaited before the next capture is armed. Each segment refers to the read through
    `pending_extra_data`, with the entries of `extra_data` as the `override`.
    `acquisition_worker` disarms the
    source and puts `END` after the last capture, or after the burst segment during
    which `stop` is set. An exception ends the acquisitions and is put in place of
    `END`.

    Args:
        resources: the mapping with the open `source` and `peripherals` entries
        captures: the captures to acquire, finite or endless
        queue: the queue that receives the segments, `END`, or the exception
        indexer: the counter applied to the `info` of each segment
        extra_data: entries merged into the `extra_data` of every segment; None
            selects an empty set of entries
        stop: set by the consumer to end the acquisitions after the current burst
            segment
        acquisition_count: the total number of acquisitions in the progress fields
            of the ``source`` logger, or ``inf`` for endless captures
    """
    ordinal = 0
    try:
        for capture in captures:
            if stop.is_set():
                break
            util.propagate_thread_interrupts()
            ordinal = _acquire_capture(
                resources,
                capture,
                queue,
                indexer,
                extra_data,
                ordinal,
                acquisition_count,
                stop,
            )
        resources['source'].disarm()
        queue.put(END)
    except BaseException as ex:
        queue.put(ex)


def _acquire_capture(
    resources: Resources[SS, SP, SC, SA, PS, PC],
    capture: SC,
    queue: AcquisitionQueue,
    indexer: AcquisitionIndexer,
    extra_data: Mapping[str, Any] | None,
    ordinal: int,
    acquisition_count: float,
    stop: threading.Event,
) -> int:
    """arm `capture` and acquire its burst into `queue`.

    The burst policy is the `bursts` of the source of ``resources['sweep_spec']``.
    The burst ends after the segment during which `stop` is set.

    Returns:
        `ordinal` advanced once per finalized segment
    """
    source = resources['source']
    peripherals = resources['peripherals']

    def log_context() -> contextlib.AbstractContextManager[None]:
        return util.log_capture_context(
            'source', capture_index=ordinal, capture_count=acquisition_count
        )

    with contextlib.ExitStack() as stack:
        stack.enter_context(log_context())
        # a copied context carries `capture_index_var` into the pool threads
        arm = [
            util.threadpool.submit(
                contextvars.copy_context().run, lambda: source._arm_spec(capture)
            ),
            util.threadpool.submit(
                contextvars.copy_context().run, peripherals.arm, capture
            ),
        ]
        util.await_and_ignore(arm, 'arm sensor')
        override = {} if extra_data is None else dict(extra_data)
        pending = specs.PendingExtraData(
            util.threadpool.submit(peripherals.acquire, capture), override
        )

        def finalize(iq: specs.AcquiredIQ) -> specs.AcquiredIQ:
            nonlocal ordinal
            iq.info = indexer.apply(iq.info, capture)
            iq.extra_data = iq.extra_data | override
            iq.pending_extra_data = pending
            ordinal += 1
            stack.close()
            stack.enter_context(log_context())
            return iq

        source.acquire_burst(
            queue=queue,
            finalize=finalize,
            bursts=resources['sweep_spec'].source.bursts,
            should_stop=stop.is_set,
        )
        # the stream is idle between bursts, so the read is awaited here rather than
        # inside the burst, where the wait would overflow the receive stream
        compute.datasets.peripheral_result(pending)

    return ordinal


class AcquisitionIndexer:
    """the counter that stamps `capture_index` and `sweep_index` on the acquisitions
    of one sweep.

    `capture_index` advances after the last burst segment of a capture and wraps to
    0 at `captures_per_sweep`, where `sweep_index` advances.
    """

    def __init__(self, captures_per_sweep: int):
        """start both indexes at 0.

        Args:
            captures_per_sweep: the capture count at which `capture_index` wraps to 0
                and `sweep_index` advances
        """
        self.capture_count = captures_per_sweep
        self.sweep_index: int = 0
        self.capture_index: int = 0
        self.sweep_start_time: np.datetime64 | None = None

    def apply(
        self, info: specs.AcquisitionInfo, capture: specs.SensorCapture
    ) -> specs.AcquisitionInfo:
        """return a copy of `info` with `sweep_index` and `capture_index` set.

        The counter advances by one capture when ``info.burst_index`` is the last
        segment of `capture`. On a `SoapyAcquisitionInfo`, `sweep_start_time` is set
        to the `start_time` of the first segment of the first capture of the current
        sweep. The call is not thread-safe and must run once per acquisition, in order.
        """
        fields: dict[str, Any] = {
            'sweep_index': self.sweep_index,
            'capture_index': self.capture_index,
        }

        if isinstance(info, specs.SoapyAcquisitionInfo):
            if self.capture_index == 0 and info.burst_index == 0:
                self.sweep_start_time = info.start_time

            fields['sweep_start_time'] = self.sweep_start_time

        result = info.replace(**fields)

        if info.burst_index != capture.burst - 1:
            return result

        self.capture_index += 1

        if self.capture_index == self.capture_count:
            self.capture_index = 0
            self.sweep_index += 1

        return result
