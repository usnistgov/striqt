"""the acquisition session behind the page: one open source, preview and run in turn.

One worker thread holds the resources open for the applied spec and executes the
commands of the page in order, so a preview, a run, and a reopen never overlap.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import json
import logging
import queue
import threading
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

import striqt.analysis as sa
import striqt.sensor as ss

if TYPE_CHECKING:
    from collections.abc import Iterator

    import striqt.figures as sf
    from striqt.analysis.lib.yaml import ProvenanceTree
    from striqt.figures.backend import PlotlyBackend
    from striqt.sensor.lib.resources import Resources
    from striqt.sensor.specs.sequencing import PlanChoices

    from .logs import WebSocketLogHandler


# %% commands and run state


@dataclasses.dataclass(frozen=True)
class Apply:
    """reopen the resources for `spec`"""

    spec: ss.specs.ActionBase
    tree: Any = None
    """the merged tree of the files as decoded for `spec`, kept as `applied_tree`"""


class OpenFailed(Exception):
    """the resources for an applied spec did not open"""


@dataclasses.dataclass(frozen=True)
class StartRun:
    """run the applied spec into its sink"""

    overwrite: bool = False
    """True removes a store already at the sink path"""
    log_level: int = logging.INFO
    """the level of the log records forwarded to the page during the run"""


@dataclasses.dataclass(frozen=True)
class Reopen:
    """open the resources again for the spec passed to the latest `serve_spec` call"""


@dataclasses.dataclass(frozen=True)
class Close:
    """end the worker thread"""


Command = Union[Apply, StartRun, Reopen, Close]


@dataclasses.dataclass
class RunState:
    """the progress of one run"""

    count: int
    """the acquisitions the plan produces"""
    per_sweep: int = 0
    """the captures in one pass of the plan, the period of `capture_index`"""
    acquired: int = 0
    """the acquisitions analyzed so far"""
    capture_index: int = -1
    """the `capture_index` of the latest analyzed acquisition"""
    sweep_index: int = 0
    """the `sweep_index` of the latest analyzed acquisition"""
    started: float = dataclasses.field(default_factory=time.time)
    """the unix time (s) at which the run began"""
    finished: Optional[float] = None
    """the unix time (s) at which the run ended, or None while it runs"""
    error: Optional[str] = None
    """the traceback text of the exception that ended the run, or None"""
    stop: threading.Event = dataclasses.field(default_factory=threading.Event)
    """the event that ends the run after the acquisition in flight"""


@dataclasses.dataclass
class PendingPrompt:
    """an operator prompt waiting for an answer from the page"""

    id: int
    text: str
    answer: Optional[str] = None
    event: threading.Event = dataclasses.field(default_factory=threading.Event)


_prompt_ids = itertools.count(1)

SOURCE_LOGGER = 'striqt.source'


class DroppedSegmentCounter(logging.Handler):
    """a logging handler that sums the `dropped_segments` field of each record.

    Construction does not attach the handler to a logger. A record without an int
    `dropped_segments` field is not counted.
    """

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        dropped = getattr(record, 'dropped_segments', None)
        if isinstance(dropped, int):
            # `Handler.handle` holds the handler lock during `emit`
            self.count += dropped

    def take(self) -> int:
        """return the sum counted since the last call, and reset the sum to 0."""
        self.acquire()
        try:
            count, self.count = self.count, 0
        finally:
            self.release()
        return count


@dataclasses.dataclass(frozen=True)
class OpenSpec:
    """the facts derived from the applied spec and the open resources.

    An instance is built by `configure` once the resources open and replaced as a
    whole on the next apply.
    """

    sweep: ss.specs.Sweep
    """the sweep spec of the open resources"""
    action_spec: ss.specs.ActionSpec
    """the action spec of the open resources, with the sink of the applied spec"""
    choices: PlanChoices
    """the capture entries and loop values available for selection"""
    varying_fields: frozenset[str]
    """the capture fields that differ between the ``captures:`` entries of the spec,
    or between the ports of one entry; a field varied only by a loop is not
    included"""
    sink_path: Optional[str]
    """the resolved output path of a run, or None when the spec writes nothing"""
    available_variables: tuple[str, ...]
    """the enabled measurements of the sweep that have a registered plot"""
    variable_labels: dict[str, str]
    """the display label of each available variable"""
    plotter: PlotlyBackend
    """the backend that draws the selected variable"""
    data_select: dict[str, Any]
    """the ``plot_opts.data.select`` indexers"""
    source_id: str
    """the id of the open source"""
    source_name: Optional[str]
    """the name of the open source, or None for a source with no name"""
    prepared: dict[Any, Any] = dataclasses.field(default_factory=dict)
    """the `RefillableDataset` of each plotted variable, capture, and selection, or
    None for a selection that `refill` cannot repeat; at most 8 entries"""


@dataclasses.dataclass
class StudioSession:
    """the state shared by the worker thread and the websocket server"""

    spec_path: str = ''
    """the absolute path of the spec file"""
    mode: str = 'closed'
    """``'closed'``, ``'opening'``, ``'idle'``, ``'preview'``, ``'running'``,
    ``'prompting'``, or ``'error'``"""
    radio_error: Optional[str] = None
    """the type and text of the exception after which `worker` set mode ``'error'``;
    None before the first such exception and from the start of the next open"""
    applied_spec: Optional[ss.specs.ActionBase] = None
    """the spec the resources are open for, with the sink path as written"""
    applied_tree: Any = None
    """the merged tree of the files as decoded for `applied_spec`"""
    apply_error: Optional[str] = None
    """the traceback text of the last `Apply` that failed to open, or None"""
    edited_spec: Optional[ss.specs.ActionBase] = None
    """the spec decoded from the edited files, or None when a file fails to load or
    decode"""
    validation_errors: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    """``{'path': <JSON pointer>, 'locations': [<pointer>, ...], 'message': ...}`` for
    each decode error of the files"""
    provenance: Optional[ProvenanceTree] = None
    """the merged tree of the YAML files with the file of each value, or None for a
    JSON spec"""
    open: Optional[OpenSpec] = None
    """the facts derived from the open resources, or None before the first open and
    in mode ``'error'``"""
    selected_variable: str = 'spectrogram'
    """the variable on display"""
    selected_capture: Optional[int] = None
    """the index into ``sweep.captures`` to acquire, or None for every entry"""
    selected_loops: dict[str, Any] = dataclasses.field(default_factory=dict)
    """the loop values to acquire, keyed by field name, with every value kept
    for a loop absent from the mapping"""
    preview_enabled: bool = True
    """True while the preview acquires; False pauses before the next capture"""
    dataset: Optional[ss.lib.compute.DelayedDataset] = None
    """the latest analyzed acquisition"""
    dropped: DroppedSegmentCounter = dataclasses.field(
        default_factory=DroppedSegmentCounter
    )
    """the handler that sums the burst segments dropped since the previous `take`
    call, from the records on the ``striqt.source`` logger while the resources are
    open"""
    run: Optional[RunState] = None
    """the latest run, or None before the first"""
    prompt: Optional[PendingPrompt] = None
    """the operator prompt awaiting an answer, or None"""
    commands: queue.Queue = dataclasses.field(default_factory=queue.Queue)
    """the commands for the worker thread, executed in order"""
    stop: threading.Event = dataclasses.field(default_factory=threading.Event)
    """the event that ends the worker thread when set"""
    thread: Optional[threading.Thread] = None
    """the worker thread, or None before start"""


@dataclasses.dataclass(frozen=True)
class SessionEvents:
    """the callables through which the worker thread reaches the server.

    Each is called from the worker thread and returns at once.
    """

    state_changed: Callable[[], None]
    """called after a change to the mode, the run, the prompt, or the open resources"""
    data_ready: Callable[[], None]
    """called after `StudioSession.dataset` is replaced"""
    attach_logs: Callable[[int], WebSocketLogHandler]
    """returns a handler that forwards the ``striqt`` records at the level to the page"""
    detach_logs: Callable[[WebSocketLogHandler], None]
    """removes a handler returned by `attach_logs`"""
    closed: Callable[[], None]
    """called once when the worker thread ends"""


def _logger() -> logging.LoggerAdapter:
    return sa.util.get_logger('sweep')


# %% analysis and capture selection


def select_displayed(
    session: StudioSession, analysis: ss.specs.AnalysisGroup
) -> ss.specs.AnalysisGroup:
    """return `analysis` narrowed to the variable on display.

    The whole group is returned when the selected variable is not an enabled field
    of `analysis`.
    """
    name = session.selected_variable
    if name not in sa.specs.helpers.enabled_specs(analysis):
        return analysis
    return sa.specs.helpers.narrow_analysis_group(analysis, [name])


def current_plan(session: StudioSession) -> tuple[ss.specs.SensorCapture, ...]:
    """return the captures that match the selections of `session`, in sweep order."""
    from striqt.sensor.specs import sequencing

    assert session.open is not None
    return sequencing.select_plan(
        session.open.sweep,
        capture=session.selected_capture,
        loops=session.selected_loops,
    )


def selected_captures(session: StudioSession) -> Iterator[ss.specs.SensorCapture]:
    """yield the captures from `current_plan` in a cycle until a command is queued.

    The plan is re-read before each capture, so a selection change takes effect at
    the next acquisition. The generator polls every 0.1 s while the plan is empty or
    ``session.preview_enabled`` is False, and ends when ``session.stop`` is set or
    ``session.commands`` holds a command.

    Yields:
        the next capture in the plan, in a cycle
    """
    i = 0
    while not session.stop.is_set() and session.commands.empty():
        plan = current_plan(session)
        if len(plan) == 0 or not session.preview_enabled:
            session.stop.wait(0.1)
            continue
        yield plan[i % len(plan)]
        i += 1


def select_first(session: StudioSession) -> None:
    """select the first ``captures:`` entry and the first value of each loop.

    The capture selection is set to None when the sweep has no ``captures:`` entry.
    A loop without values is omitted from the loop selections. `session` is unchanged
    while the resources are closed.
    """
    if session.open is None:
        return
    choices = session.open.choices
    session.selected_capture = 0 if choices.captures else None
    session.selected_loops = {
        loop.field: loop.values[0] for loop in choices.loops if loop.values
    }


def apply_capture_selection(session: StudioSession, msg: dict[str, Any]) -> None:
    """set the selections of `session` from a ``select_captures`` message.

    A capture index is clamped to the ``captures:`` list and a loop index to the
    values of the loop. None keeps every entry or every value. `session` is
    unchanged while the resources are closed.

    Args:
        session: the session to update
        msg: ``{'capture': int | None, 'loops': [int | None, ...]}`` with indexes
            into the option lists, in the order of ``choices.loops``
    """
    if session.open is None:
        return
    choices = session.open.choices
    capture = msg.get('capture')
    if capture is None or not choices.captures:
        session.selected_capture = None
    else:
        session.selected_capture = min(max(int(capture), 0), len(choices.captures) - 1)
    selected: dict[str, Any] = {}
    indexes = msg.get('loops') or []
    for loop, index in zip(choices.loops, indexes):
        if index is not None and loop.values:
            selected[loop.field] = loop.values[
                min(max(int(index), 0), len(loop.values) - 1)
            ]
    session.selected_loops = selected


# %% the open resources


def _default_plot_options() -> sf.specs.PlotOptions:
    import striqt.figures as sf

    return sf.specs.PlotOptions(
        data=sf.specs.DataOptions(sweep_index=-1),
        plotter=sf.specs.SharedPlotOptions(
            col='port',
            col_label_format='Port {port}',
            style=None,
            filename_fmt='',
            suptitle_fmt='{name}',
        ),
    )


def configure(
    session: StudioSession,
    spec: ss.specs.ActionBase,
    tree: Any,
    resources: Resources,
) -> None:
    """set `session.open` from `spec` and the open `resources`.

    `spec` becomes `applied_spec` and `tree` becomes `applied_tree` together. The
    variables offered are the enabled measurements of the sweep with a plot in
    `striqt.figures.data_var_plotters`. `selected_variable` is replaced by the first
    offered variable when the current selection is not offered. The capture
    selection starts at the first entry and the first value of each loop.
    """
    import striqt.figures as sf
    from striqt.figures.backend import PlotlyBackend
    from striqt.sensor.lib import actions
    from striqt.sensor.lib.compute import summary
    from striqt.sensor.specs import sequencing

    sweep = resources['sweep_spec']
    session.applied_spec = spec
    session.applied_tree = tree

    if sweep.plot_hint is None:
        plot_opts = _default_plot_options()
    else:
        plot_opts = sf.specs.PlotOptions.from_dict(sweep.plot_hint.to_dict())

    plotters = sf.data_var_plotters()
    labels = summary.analysis_labels(sweep.analysis)
    available = tuple(name for name in labels if name in plotters)
    if session.selected_variable not in available and available:
        session.selected_variable = available[0]

    # the loop selectors show the looped values, so the table lists the fields that
    # differ between the entries themselves
    entries = sweep.replace(loops=())
    # `serve_spec` opens the resources with a None sink path
    action_spec = ss.specs.action.restore_sink(resources['action_spec'], spec)
    session.open = OpenSpec(
        sweep=sweep,
        action_spec=action_spec,
        choices=sequencing.plan_choices(sweep),
        varying_fields=summary.varying_fields(entries),
        sink_path=actions.core.output_path(action_spec, resources['format_path']),
        available_variables=available,
        variable_labels={name: labels[name] for name in available},
        plotter=PlotlyBackend(plot_opts.plotter),
        data_select=dict(plot_opts.data.select),
        source_id=resources['source'].source_id,
        source_name=resources['source'].source_name,
    )
    select_first(session)


# %% operator prompts


def ask_operator(session: StudioSession, events: SessionEvents, text: str) -> str:
    """post `text` as a prompt to the page and block until the answer arrives.

    Raises:
        EOFError: if the session or the run is stopped before an answer arrives
    """
    pending = PendingPrompt(id=next(_prompt_ids), text=text)
    previous = session.mode
    session.prompt = pending
    session.mode = 'prompting'
    events.state_changed()
    try:
        while not pending.event.wait(0.1):
            run_stopped = session.run is not None and session.run.stop.is_set()
            if session.stop.is_set() or run_stopped:
                raise EOFError('the run was stopped before the prompt was answered')
        return pending.answer or ''
    finally:
        session.prompt = None
        session.mode = previous
        events.state_changed()


def answer_prompt(session: StudioSession, prompt_id: int, text: str) -> bool:
    """deliver `text` as the answer to the pending prompt with id `prompt_id`.

    Returns:
        True when the prompt was pending, False when no prompt has that id
    """
    pending = session.prompt
    if pending is None or pending.id != prompt_id:
        return False
    pending.answer = text
    pending.event.set()
    return True


# %% the worker thread


def run_preview(
    session: StudioSession, resources: Resources, events: SessionEvents
) -> None:
    """acquire the selected captures into a `NoSink` until a command is queued.

    The analysis of each capture is narrowed to the displayed variable.
    ``session.dataset`` is set to each analyzed dataset.
    """
    from striqt.sensor.lib import actions
    from striqt.sensor.lib.resources import SweepCallbacks

    def on_analyzed(result: ss.lib.compute.DelayedDataset) -> None:
        session.dataset = result
        events.data_ready()

    session.mode = 'preview'
    events.state_changed()

    callbacks = SweepCallbacks(
        on_analyzed=on_analyzed,
        select_analysis=lambda capture, analysis: select_displayed(session, analysis),
    )
    generator = actions.iterate_preview(
        resources, selected_captures(session), callbacks=callbacks
    )
    try:
        for _ in generator:
            pass
    finally:
        generator.close()


def run_sweep(
    session: StudioSession,
    resources: Resources,
    events: SessionEvents,
    command: StartRun,
) -> None:
    """run the applied spec into the sink of its runner.

    The run ends after the plan, after the acquisition in flight when
    ``session.run.stop`` is set, or on an exception, which is kept as
    ``session.run.error``. The hooks are those of `logging_callbacks`.
    """
    from striqt.cli.sensor_sweep import logging_callbacks
    from striqt.sensor.lib import actions

    assert session.open is not None
    spec = session.open.action_spec
    runner = actions.runner_for(spec)
    sweep = runner.sweep

    run = RunState(
        count=runner.acquisition_count(),
        per_sweep=runner.capture_index_period(),
    )
    session.run = run
    session.mode = 'running'
    events.state_changed()

    def on_analyzed(result: ss.lib.compute.DelayedDataset) -> None:
        run.acquired += 1
        run.capture_index = result.extra_coords.capture_index
        run.sweep_index = result.extra_coords.sweep_index
        session.dataset = result
        events.data_ready()
        events.state_changed()

    callbacks = logging_callbacks(
        on_analyzed=on_analyzed,
        prompt=lambda text: ask_operator(session, events, text),
    )

    handler = events.attach_logs(command.log_level)
    try:
        sink = runner.open_sink(resources['format_path'], force=command.overwrite)
        with sink:
            generator = actions.iterate_sweep(
                resources,
                yield_values=False,
                always_yield=True,
                sink=sink,
                runner=runner,
                action_spec=spec,
                sweep_spec=sweep,
                callbacks=callbacks,
            )
            try:
                for _ in generator:
                    if run.stop.is_set() or session.stop.is_set():
                        break
            finally:
                generator.close()
    except Exception:
        run.error = traceback.format_exc()
        _logger().exception('the run failed')
    finally:
        events.detach_logs(handler)
        run.finished = time.time()
        session.mode = 'idle'
        events.state_changed()


def serve_spec(
    session: StudioSession,
    spec: ss.specs.ActionBase,
    tree: Any,
    events: SessionEvents,
) -> Command:
    """open the resources for `spec` and execute the queued commands until an `Apply`, a `Reopen`, or a `Close`.

    The resources are opened for ``null_sink(spec)``, so a store is not written
    until a `StartRun`. The mode of `session` is ``'opening'`` until the resources
    open. A preview runs before each command is read from ``session.commands``.
    `session.dropped` is attached to
    the ``striqt.source`` logger while the resources are open. The resources are
    closed before an exception leaves the function.

    Returns:
        the `Apply`, `Reopen`, or `Close` command read from ``session.commands``,
        or a `Close` once ``session.stop`` is set

    Raises:
        OpenFailed: if the resources do not open or `configure` raises, from the
            exception raised
    """
    session.mode = 'opening'
    session.radio_error = None
    events.state_changed()
    with contextlib.ExitStack() as stack:
        try:
            ctx = ss.open_resources(ss.specs.action.null_sink(spec), session.spec_path)
            resources = stack.enter_context(ctx)
            configure(session, spec, tree, resources)
        except Exception as ex:
            raise OpenFailed(f'{type(ex).__name__}: {ex}') from ex
        source_logger = logging.getLogger(SOURCE_LOGGER)
        source_logger.addHandler(session.dropped)
        stack.callback(source_logger.removeHandler, session.dropped)
        session.dropped.take()
        session.mode = 'idle'
        events.state_changed()
        while not session.stop.is_set():
            run_preview(session, resources, events)
            if session.stop.is_set():
                break
            command: Command = session.commands.get()
            if isinstance(command, StartRun):
                run_sweep(session, resources, events, command)
            else:
                return command
    return Close()


def _await_open_command(session: StudioSession) -> Command:
    """return the next `Apply`, `Reopen`, or `Close` command, or a `Close` once
    ``session.stop`` is set; a `StartRun` is discarded."""
    while not session.stop.is_set():
        try:
            command: Command = session.commands.get(timeout=0.1)
        except queue.Empty:
            continue
        if not isinstance(command, StartRun):
            return command
    return Close()


def worker(session: StudioSession, events: SessionEvents) -> None:
    """serve each applied spec in turn.

    The response to an exception raised by `serve_spec` is selected by 2 rules:

    - `OpenFailed` for a spec applied while the resources of another spec were
      open: the function keeps the traceback as ``session.apply_error``, then opens
      the other spec again.
    - any other exception, including `OpenFailed` for the first spec and for the
      reopened spec: the function sets the mode ``'error'``, keeps the exception
      type and text as ``session.radio_error``, sets ``session.open`` to None, and
      waits for a command. The function then opens the spec of an `Apply`
      command, or the same spec again for a `Reopen` command.

    The function logs on the ``sweep`` logger at ERROR under both rules. The
    function returns on a `Close` command or when ``session.stop`` is set, and
    calls ``events.closed`` before the return.
    """
    spec = session.applied_spec
    tree = session.applied_tree
    assert spec is not None
    fallback: Optional[tuple[ss.specs.ActionBase, Any]] = None
    try:
        while not session.stop.is_set():
            was_open = True
            try:
                command = serve_spec(session, spec, tree, events)
            except Exception as ex:
                if isinstance(ex, OpenFailed) and fallback is not None:
                    session.apply_error = traceback.format_exc()
                    _logger().exception(
                        'the applied spec did not open; reopening the previous spec'
                    )
                    spec, tree = fallback
                    fallback = None
                    continue
                _logger().exception('the source is closed after a failure')
                is_open_failure = isinstance(ex, OpenFailed)
                text = str(ex) if is_open_failure else f'{type(ex).__name__}: {ex}'
                session.radio_error = text
                session.open = None
                session.mode = 'error'
                events.state_changed()
                was_open = False
                command = _await_open_command(session)
            if isinstance(command, Apply):
                fallback = (spec, tree) if was_open else None
                spec, tree = command.spec, command.tree
                session.apply_error = None
            elif isinstance(command, Reopen):
                fallback = None
            else:
                break
    except Exception:
        _logger().exception('the acquisition thread failed')
    finally:
        session.mode = 'closed'
        events.state_changed()
        events.closed()


def start(session: StudioSession, events: SessionEvents) -> threading.Thread:
    """start the worker thread for ``session.applied_spec`` and return it."""
    session.thread = threading.Thread(
        target=worker, args=(session, events), name='striqt-studio', daemon=True
    )
    session.thread.start()
    return session.thread


# %% the spec files


def _load_failure(ex: Exception) -> dict[str, Any]:
    """return the `validation_errors` entry for a spec file that fails to load."""
    return {'path': '', 'message': f'{type(ex).__name__}: {ex}'}


def error_pointer(
    loc: tuple[Union[str, int], ...], tree: Any, *, missing: bool = False
) -> str:
    """return the JSON pointer (RFC 6901) to the node of `tree` at the `loc` of a line error.

    A part of `loc` gives one reference token when the part is a key or an index
    in `tree` at the position of the part. Any other part gives a token only as
    the last part of `loc` with `missing` set. pydantic writes the name of a union
    member or of a tag as a part of `loc`.

    Args:
        loc: the `loc` of a line error of a `pydantic.ValidationError`
        tree: the validated mappings, sequences, and scalars; None keeps every
            part of `loc`
        missing: whether the line error has the type ``missing``, for which the
            last part of `loc` is a field name that is not a key in `tree`; True
            keeps that part

    References:
        P. Bryan, K. Zyp, and M. Nottingham, "JavaScript Object Notation (JSON)
        Pointer," RFC 6901, IETF, 2013. https://www.rfc-editor.org/rfc/rfc6901
    """
    import jsonpointer

    if tree is None:
        return jsonpointer.JsonPointer.from_parts([str(p) for p in loc]).path
    tokens = []
    node = tree
    for position, part in enumerate(loc):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        elif isinstance(node, (list, tuple)) and isinstance(part, int):
            if part >= len(node):
                break
            node = node[part]
        elif not (missing and position == len(loc) - 1):
            continue
        tokens.append(str(part))
    return jsonpointer.JsonPointer.from_parts(tokens).path


def _extension_change(spec_path: str) -> Optional[str]:
    """return how the `extensions` block of the file at `spec_path` differs from the
    loaded extension, or None for no difference."""
    from striqt.sensor.lib import extensions

    path = Path(spec_path)
    if path.suffix.lower() == '.json':
        tree = json.loads(path.read_bytes())
    else:
        tree = sa.lib.io.decode_from_yaml_file(path)
    if 'extensions' not in tree:
        return None
    block = ss.specs.Extension.from_dict(tree['extensions'])
    return extensions.pending_change(block, path.resolve().parent)


def revalidate(session: StudioSession) -> None:
    """reload the file at `spec_path` and set `edited_spec` and `validation_errors`.

    `provenance` is set only for a YAML spec. `edited_spec` is None after a
    failure. `validation_errors` has one entry for a file that fails to load, and
    one entry for each line error of a file that fails to validate. The entry for a
    line error has the JSON pointer of the `loc` in ``'path'`` and the message of
    the line error in ``'message'``.

    A loaded extension is not reloaded. The file fails to validate, with one entry
    at ``/extensions``, when the `extensions` block names a directory other than the
    directory of the loaded extension, or when a source file of the loaded extension
    differs from its content at the import.
    """

    from striqt.analysis.lib import yaml as spec_yaml

    if session.spec_path.endswith(('.yaml', '.yml')):
        try:
            session.provenance = spec_yaml.load_yaml_provenance(session.spec_path)
        except Exception as ex:
            session.edited_spec = None
            session.validation_errors = [_load_failure(ex)]
            return
    try:
        change = _extension_change(session.spec_path)
        if change is not None:
            raise sa.specs.helpers.error_at(
                f'{change}; restart striqt-studio to load the extension',
                ('extensions',),
            )
        session.edited_spec = ss.read_spec(session.spec_path, extensions='keep')
    except sa.specs.ValidationError as ex:
        session.edited_spec = None
        tree = None if session.provenance is None else session.provenance.tree
        session.validation_errors = [
            {
                'path': error_pointer(
                    line['loc'], tree, missing=line['type'] == 'missing'
                ),
                'message': line['msg'],
            }
            for line in ex.errors(include_url=False)
        ]
    except Exception as ex:
        session.edited_spec = None
        session.validation_errors = [_load_failure(ex)]
    else:
        session.validation_errors = []


def spec_schema_json(session: StudioSession) -> dict[str, Any]:
    """return the editor schema of the edited spec class, or of the applied one."""
    from striqt.sensor.specs import frontend

    spec = current_spec(session)
    assert spec is not None
    return frontend.schema_json(type(spec))


def current_spec(session: StudioSession) -> Optional[ss.specs.ActionBase]:
    """return the latest valid spec of the files, or the applied spec when none decodes."""
    return session.edited_spec or session.applied_spec


def spec_dir(session: StudioSession) -> Path:
    """return the directory of the spec file."""
    return Path(session.spec_path).parent


# %% reverting a section to the applied tree


ENTRY_SECTIONS = ('captures', 'ports', 'peripherals', 'sensor')
"""the fields that each entry of a ``by_source`` mapping sets for one source"""


def _source_entries(tree: Any) -> dict[Any, Any]:
    """return the ``by_source`` mapping of `tree`, or an empty dict for a tree without the mapping."""
    entries = tree.get('by_source') if isinstance(tree, dict) else None
    return entries if isinstance(entries, dict) else {}


def _shared_entries(current: Any, applied: Any) -> list[tuple[Any, Any, Any]]:
    """return ``(key, current entry, applied entry)`` for each ``by_source`` key with a mapping in both trees, in the key order of `current`."""
    now, then = _source_entries(current), _source_entries(applied)
    return [
        (key, now[key], then[key])
        for key in now
        if isinstance(now[key], dict) and isinstance(then.get(key), dict)
    ]


def _without_entry_sections(entries: Any) -> Any:
    """return `entries` without the `ENTRY_SECTIONS` keys of each entry that is a mapping."""
    if not isinstance(entries, dict):
        return entries
    return {
        key: {k: v for k, v in entry.items() if k not in ENTRY_SECTIONS}
        if isinstance(entry, dict)
        else entry
        for key, entry in entries.items()
    }


def changed_sections(session: StudioSession) -> list[str]:
    """return the sections with a file value that differs from `applied_tree`.

    A section is listed by one of 3 rules:

    - a top-level key other than ``by_source``: the values at the key differ
      between the 2 trees.
    - a name in `ENTRY_SECTIONS`: the values at ``/by_source/<key>/<name>`` differ
      for a key with an entry in both trees.
    - ``by_source``: the 2 trees differ under ``/by_source`` at a pointer that the
      second rule does not compare, e.g., at a key with an entry in only one tree.

    The names from the second and third rules take the position of the
    ``by_source`` key. The return value is empty for a JSON spec.

    Returns:
        the section names, each listed once, in the key order of the files
    """
    prov = session.provenance
    if prov is None or session.applied_tree is None:
        return []
    current = prov.tree if isinstance(prov.tree, dict) else {}
    applied = session.applied_tree if isinstance(session.applied_tree, dict) else {}
    shared = _shared_entries(current, applied)
    changed: list[str] = []
    for key in list(current) + [k for k in applied if k not in current]:
        if current.get(key) == applied.get(key):
            continue
        if key != 'by_source':
            changed.append(str(key))
            continue
        changed.extend(
            name
            for name in ENTRY_SECTIONS
            if any(now.get(name) != then.get(name) for _, now, then in shared)
        )
        rest = _without_entry_sections(current.get(key))
        if rest != _without_entry_sections(applied.get(key)):
            changed.append('by_source')
    return list(dict.fromkeys(changed))


def _node_edits(current: Any, applied: Any, key: Any, pointer: str) -> list[Any]:
    """return the edits that restore the value at `key` of the mapping `current` to its value in the mapping `applied`.

    Args:
        current: a mapping in `StudioSession.provenance.tree`
        applied: the mapping in `StudioSession.applied_tree` at the JSON pointer to
            `current`
        key: a key of either mapping, or of neither for an empty return value
        pointer: the JSON pointer to `key` of `current`, from the root of
            `StudioSession.provenance.tree`
    """
    from striqt.analysis.lib import yaml as spec_yaml
    from striqt.analysis.lib.yaml import YAMLEdit

    if key not in applied:
        return [YAMLEdit(pointer, 'delete', None)] if key in current else []
    if key not in current:
        return [YAMLEdit(pointer, 'set', spec_yaml.yaml_flow_text(applied[key]))]
    return spec_yaml.tree_edits(current[key], applied[key], pointer)


def revert_edits(session: StudioSession, section: str) -> list[Any]:
    """return the edits that restore `section` of the files to `applied_tree`.

    The edits restore the top-level key `section`. For a `section` in
    `ENTRY_SECTIONS`, the edits also restore ``/by_source/<key>/<section>`` for
    each key with an entry in both trees, so the return value restores each
    difference for which `changed_sections` lists `section`.

    Raises:
        KeyError: if `section` is a key of neither tree, and either `section` is
            not in `ENTRY_SECTIONS` or no ``by_source`` key has an entry in both
            trees
    """
    import jsonpointer

    prov = session.provenance
    assert prov is not None and session.applied_tree is not None
    current = prov.tree
    applied = session.applied_tree
    shared = _shared_entries(current, applied) if section in ENTRY_SECTIONS else []
    if section not in current and section not in applied and not shared:
        raise KeyError(section)
    pointer = jsonpointer.JsonPointer.from_parts([section]).path
    edits = _node_edits(current, applied, section, pointer)
    for key, now, then in shared:
        pointer = jsonpointer.JsonPointer.from_parts(['by_source', str(key), section])
        edits.extend(_node_edits(now, then, section, pointer.path))
    return edits
