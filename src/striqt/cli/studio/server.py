"""serve the studio page and stream its updates over a websocket.

Every message to the page is built from the `StudioSession` that the worker thread
of `session` updates; the static files of the page are served from the ``static``
directory beside this module, and ``plotly.min.js`` from the `plotly` package.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import functools
import json
import logging
import os
import socket
import struct
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import striqt.analysis as sa

from .._spec import binding_name
from . import logs, session as session_
from .session import StudioSession

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    import numpy as np
    import plotly.graph_objects as go
    import xarray as xr

    import striqt.sensor as ss
    from striqt.figures.backend import PlotlyBackend


_STATIC_DIR = Path(__file__).parent / 'static'

SESSION = StudioSession()
"""the session of the running server"""


@dataclasses.dataclass
class Clients:
    """the connected websockets and the state of the plot broadcast"""

    websockets: set[WebSocket] = dataclasses.field(default_factory=set)
    broadcast_pending: bool = False
    """True while a plot broadcast is in progress"""
    data_updated: bool = False
    """True when a dataset arrived during a broadcast"""
    log_handler: Optional[logs.WebSocketLogHandler] = None
    """the handler forwarding the records of the run in progress, or None"""


CLIENTS = Clients()


# %% messages to the page


def capture_options(choices: ss.specs.sequencing.PlanChoices | None) -> dict[str, Any]:
    """return the capture and loop choices as the ``capture_options`` message field."""
    if choices is None:
        return {'captures': [], 'loops': []}
    return {
        'captures': list(choices.captures),
        'loops': [
            {'field': loop.field, 'labels': list(loop.labels)} for loop in choices.loops
        ],
    }


def capture_selection(session: StudioSession) -> dict[str, Any]:
    """return the selections of `session` as indexes into `capture_options`."""
    loops: list[int | None] = []
    for loop in () if session.open is None else session.open.choices.loops:
        key = loop.field
        if key in session.selected_loops:
            loops.append(loop.values.index(session.selected_loops[key]))
        else:
            loops.append(None)
    return {'capture': session.selected_capture, 'loops': loops}


def coordinates_message(
    dd: ss.lib.compute.DelayedDataset, varying: frozenset[str] | None = None
) -> dict[str, Any]:
    """return the ``coordinates`` message field for `dd`.

    Args:
        dd: the analyzed acquisition
        varying: the field names to keep, or None to keep every field

    Returns:
        a dict with ``num_ports``, ``port_labels`` (the return value of
        `port_labels`), and ``fields`` (the kept capture fields in declaration
        order, one value per port)
    """
    import striqt.sensor as ss
    from striqt.sensor.lib.compute import summary

    fields = [
        {'name': f.name, 'values': list(f.values), 'unit': f.units}
        for group in summary.capture_fields(dd)
        for f in group.fields
        if varying is None or f.name in varying
    ]
    return {
        'num_ports': ss.specs.captures.port_count(dd.capture),
        'port_labels': port_labels(dd),
        'fields': fields,
    }


def port_labels(dd: ss.lib.compute.DelayedDataset) -> list[str]:
    """return the display label of each receiver port of `dd.capture`.

    The label of receiver port ``i`` is ``'<name> (port <i>)'`` when entry ``i`` in
    the `ports` of ``dd.config.sweep_spec`` has a non-empty `name`, and
    ``'Port <i>'`` otherwise.

    Returns:
        one label per receiver port, in `split_capture_ports` order
    """
    import striqt.sensor as ss

    sweep = dd.config.sweep_spec
    entries = () if sweep is None else getattr(sweep, 'ports', ())
    labels = []
    for capture in ss.specs.captures.split_capture_ports(dd.capture):
        port = capture.port
        assert isinstance(port, int)
        entry = entries[port] if port < len(entries) else None
        name = getattr(entry, 'name', '')
        labels.append(f'{name} (port {port})' if name else f'Port {port}')
    return labels


def flags_message(
    dd: ss.lib.compute.DelayedDataset, dropped_segments: int = 0
) -> dict[str, Any]:
    """return the ``flags`` field of the ``plot_data`` message for `dd`.

    Args:
        dd: the analyzed acquisition
        dropped_segments: the number of burst segments dropped since the previous
            ``plot_data`` message

    Returns:
        a dict with ``overload`` (one ``{'port', 'adc', 'if'}`` dict per receiver
        port in `split_capture_ports` order: the receiver port index, True for an
        ADC overload, and True for an IF overload onto 1 or more sweep captures;
        both False when `summary.overloads` does not return an entry for the
        receiver port) and ``dropped_segments``
    """
    import striqt.sensor as ss
    from striqt.sensor.lib.compute import summary

    ports = ss.specs.captures.split_capture_ports(dd.capture)
    states = summary.overloads(dd)
    overload = []
    for i, capture in enumerate(ports):
        state = states[i] if i < len(states) else None
        overload.append({
            'port': capture.port,
            'adc': state is not None and state.adc,
            'if': state is not None and len(state.im3_victims) > 0,
        })
    return {'overload': overload, 'dropped_segments': int(dropped_segments)}


def radio_message(session: StudioSession) -> dict[str, Any]:
    """return the ``radio`` field of the state message: the state of the source.

    Returns:
        a dict with ``status`` (``'opening'`` or ``'error'`` in the mode of the
        same name, ``'closed'`` in mode ``'closed'`` or when ``session.open`` is
        None, and ``'open'`` otherwise), ``source_id`` and
        ``source_name`` (from the open source; None unless ``status`` is
        ``'open'``), and ``error`` (``session.radio_error``; None unless ``status``
        is ``'error'``)
    """
    opened = session.open
    if session.mode in ('opening', 'error', 'closed') or opened is None:
        status = session.mode if session.mode in ('opening', 'error') else 'closed'
        return {
            'status': status,
            'source_id': None,
            'source_name': None,
            'error': session.radio_error if status == 'error' else None,
        }
    return {
        'status': 'open',
        'source_id': opened.source_id,
        'source_name': opened.source_name,
        'error': None,
    }


def run_message(session: StudioSession) -> dict[str, Any]:
    """return the ``run`` field of the state message: the output path and progress."""
    run = session.run
    opened = session.open
    path = None if opened is None else opened.sink_path
    message: dict[str, Any] = {
        'sink_path': path,
        'exists': path is not None and Path(path).exists(),
    }
    if run is not None:
        message.update({
            'count': run.count,
            'captures_per_sweep': run.per_sweep,
            'acquired': run.acquired,
            'capture_index': run.capture_index,
            'sweep_index': run.sweep_index,
            'started': run.started,
            'finished': run.finished,
            'error': run.error,
        })
    return message


def state_message(session: StudioSession) -> dict[str, Any]:
    """return the ``state`` message for `session`.

    ``coordinates`` is None until the first acquisition is analyzed, and while the
    source is not open. ``action_class`` is the name of the action binding for the
    spec returned by `current_spec`, and None when `current_spec` returns None.
    """
    opened = session.open
    coordinates: dict[str, Any] | None = None
    if session.dataset is not None and opened is not None:
        coordinates = coordinates_message(session.dataset, opened.varying_fields)
    spec = session_.current_spec(session)
    prompt = session.prompt
    return {
        'type': 'state',
        'mode': session.mode,
        'radio': radio_message(session),
        'spec_filename': Path(session.spec_path).name,
        'action_class': None if spec is None else binding_name(spec),
        'available_variables': []
        if opened is None
        else list(opened.available_variables),
        'variable_labels': {} if opened is None else opened.variable_labels,
        'selected_variable': session.selected_variable,
        'coordinates': coordinates,
        'capture_options': capture_options(None if opened is None else opened.choices),
        'capture_selection': capture_selection(session),
        'running': session.preview_enabled,
        'run': run_message(session),
        'prompt': None if prompt is None else {'id': prompt.id, 'text': prompt.text},
        'apply_error': session.apply_error,
        'validation': {
            'ok': not session.validation_errors,
            'errors': session.validation_errors,
        },
        'editable': session.provenance is not None,
        'changed_sections': session_.changed_sections(session),
        'applied_differs': (
            spec is not None
            and session.applied_spec is not None
            and spec != session.applied_spec
        ),
    }


def spec_message(session: StudioSession) -> dict[str, Any]:
    """return the ``spec`` message: the merged tree and the file of each value.

    Returns:
        a dict with ``tree`` (mapping keys as strings), ``files`` (paths relative to
        the directory of the spec, in first-read order), ``origin`` (JSON pointer to ``[file index, pointer in
        that file]``), and ``regions`` (pointer of each include to its file indexes)
    """
    prov = session.provenance
    if prov is None:
        return {'type': 'spec', 'tree': None, 'files': [], 'origin': {}, 'regions': {}}
    paths = list(prov.files)
    index = {path: i for i, path in enumerate(paths)}
    root = session_.spec_dir(session)

    return {
        'type': 'spec',
        'tree': json_tree(prov.tree),
        'files': [os.path.relpath(p, root) for p in paths],
        'origin': {
            pointer: [index[path], local]
            for pointer, (path, local) in prov.origin.items()
        },
        'regions': {
            pointer: [index[path] for path in files]
            for pointer, files in prov.regions.items()
        },
    }


def json_tree(node: Any) -> Any:
    """return a copy of `node` with string keys in each dict and a list for each tuple.

    A dict key that is not a string is replaced by `str(key)`.
    """
    if isinstance(node, dict):
        return {
            key if isinstance(key, str) else str(key): json_tree(value)
            for key, value in node.items()
        }
    if isinstance(node, (list, tuple)):
        return [json_tree(item) for item in node]
    return node


def schema_message(session: StudioSession) -> dict[str, Any]:
    """return the ``schema`` message: the editor schema of the spec class."""
    return {'type': 'schema', 'schema': session_.spec_schema_json(session)}


def _encode(message: dict[str, Any]) -> str:
    builtins = sa.specs.helpers.to_builtins(message)
    return json.dumps(sa.specs.helpers.to_jsonable(builtins), allow_nan=False)


# %% FastAPI application


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """end the worker thread when the server shuts down."""
    yield  # noqa: RUF075
    SESSION.stop.set()
    CLIENTS.websockets.clear()
    if SESSION.thread is not None:
        await asyncio.to_thread(SESSION.thread.join)


app = FastAPI(
    title='striqt studio',
    description='edit, preview, and run a sweep specification',
    lifespan=lifespan,
)


class _RevalidatedFiles(StaticFiles):
    """static files that a browser checks against the server at each load."""

    def file_response(self, *args: Any, **kwargs: Any) -> Any:
        response = super().file_response(*args, **kwargs)
        # a module cached from another striqt version does not decode the messages
        # from this server
        response.headers['Cache-Control'] = 'no-cache'
        return response


app.mount('/static', _RevalidatedFiles(directory=str(_STATIC_DIR)), name='static')


@app.get('/')
async def get_index() -> FileResponse:
    return FileResponse(_STATIC_DIR / 'index.html')


@app.get('/vendor/plotly.min.js')
async def get_plotly_js() -> FileResponse:
    """serve the plotly.js bundle of the installed `plotly` package."""
    import plotly

    path = Path(plotly.__file__).parent / 'package_data' / 'plotly.min.js'
    return FileResponse(path, media_type='application/javascript')


async def _send_all(message: str | bytes) -> None:
    """send `message` to every client.

    A client with a failed send is removed from `CLIENTS.websockets`.

    Args:
        message: the text of a text frame, or the payload of a binary frame
    """
    disconnected = set()
    # the loop iterates a copy, because `CLIENTS.websockets` changes when a client
    # connects or disconnects during the await of a send
    for ws in list(CLIENTS.websockets):
        try:
            if isinstance(message, str):
                await ws.send_text(message)
            else:
                await ws.send_bytes(message)
        except Exception:
            disconnected.add(ws)
    CLIENTS.websockets -= disconnected


async def send_message(message: dict[str, Any]) -> None:
    """encode `message` and send it to every client."""
    await _send_all(_encode(message))


async def broadcast_state() -> None:
    await send_message(state_message(SESSION))


async def broadcast_spec() -> None:
    await send_message(spec_message(SESSION))


def log_level(name: Any) -> int:
    """return the logging level named by `name`, or INFO for an unknown name."""
    from striqt.sensor.lib.util import _LOG_LEVEL_NAMES

    return _LOG_LEVEL_NAMES.get(str(name).lower(), logging.INFO)


async def _error(websocket: WebSocket, text: str, command: str | None = None) -> None:
    """send an ``error`` message naming the refused `command`, then the state."""
    message: dict[str, Any] = {'type': 'error', 'message': text}
    if command is not None:
        message['command'] = command
    await websocket.send_text(_encode(message))
    if command is not None:
        await websocket.send_text(_encode(state_message(SESSION)))


async def handle_edit(websocket: WebSocket, msg: dict[str, Any]) -> None:
    """write the edits of an ``edit`` message, then send the spec and the validation.

    Args:
        websocket: the client that sent the message
        msg: ``{'edits': [{'pointer', 'op', 'value_text'}, ...]}``
    """
    from striqt.analysis.lib import yaml as spec_yaml

    prov = SESSION.provenance
    if prov is None:
        await _error(websocket, 'a JSON spec is not editable in the page', 'edit')
        return
    edits = [
        spec_yaml.YAMLEdit(e['pointer'], e['op'], e.get('value_text'))
        for e in msg['edits']
    ]
    try:
        await asyncio.to_thread(spec_yaml.apply_yaml_edits, prov, edits)
    except (KeyError, ValueError) as ex:
        await _error(websocket, f'{type(ex).__name__}: {ex}', 'edit')
        return
    await asyncio.to_thread(session_.revalidate, SESSION)
    await broadcast_spec()
    await broadcast_state()


async def handle_revert(websocket: WebSocket, msg: dict[str, Any]) -> None:
    """restore one section of the files to the applied values.

    Args:
        websocket: the client that sent the message
        msg: ``{'section': <name>}``, with a name from `changed_sections`
    """
    from striqt.analysis.lib import yaml as spec_yaml

    prov = SESSION.provenance
    if prov is None or SESSION.applied_tree is None:
        await _error(websocket, 'a JSON spec is not editable in the page', 'revert')
        return
    try:
        edits = session_.revert_edits(SESSION, str(msg['section']))
        if edits:
            await asyncio.to_thread(spec_yaml.apply_yaml_edits, prov, edits)
    except (KeyError, ValueError, TypeError) as ex:
        await _error(websocket, f'{type(ex).__name__}: {ex}', 'revert')
        return
    await asyncio.to_thread(session_.revalidate, SESSION)
    await broadcast_spec()
    await broadcast_state()


async def handle_message(websocket: WebSocket, msg: Any) -> None:
    """run the command named by the ``type`` key of one client message.

    A message with a missing or malformed key is answered with an ``error`` message.
    """
    try:
        await _dispatch(websocket, msg)
    except (KeyError, ValueError, TypeError) as ex:
        kind = msg.get('type') if isinstance(msg, dict) else None
        command = kind if isinstance(kind, str) else None
        await _error(
            websocket, f'malformed message: {type(ex).__name__}: {ex}', command
        )


async def _dispatch(websocket: WebSocket, msg: dict[str, Any]) -> None:
    kind = msg['type']
    if kind == 'get_state':
        await websocket.send_text(_encode(state_message(SESSION)))
        await websocket.send_text(_encode(schema_message(SESSION)))
        await websocket.send_text(_encode(spec_message(SESSION)))
        if SESSION.dataset is not None:
            await broadcast_plot_update()
    elif kind == 'select_variable':
        SESSION.selected_variable = msg['variable']
        await asyncio.to_thread(_reset_plotter)
        await broadcast_plot_update()
    elif kind == 'reset_limits':
        await asyncio.to_thread(_reset_plotter)
        if SESSION.dataset is not None:
            await broadcast_plot_update()
    elif kind == 'select_captures':
        session_.apply_capture_selection(SESSION, msg)
        await broadcast_state()
    elif kind == 'set_running':
        SESSION.preview_enabled = bool(msg['running'])
        await broadcast_state()
    elif kind == 'edit':
        await handle_edit(websocket, msg)
    elif kind == 'revert':
        await handle_revert(websocket, msg)
    elif kind == 'apply':
        if SESSION.mode in ('running', 'prompting'):
            await _error(websocket, 'stop the run before applying the spec', kind)
        elif SESSION.edited_spec is None:
            await _error(websocket, 'the spec files do not validate', kind)
        else:
            tree = None
            if SESSION.provenance is not None:
                tree = copy.deepcopy(SESSION.provenance.tree)
            SESSION.commands.put(session_.Apply(SESSION.edited_spec, tree))
    elif kind == 'reopen':
        if SESSION.mode in ('running', 'prompting'):
            await _error(websocket, 'stop the run before reopening the source', kind)
        else:
            SESSION.commands.put(session_.Reopen())
    elif kind == 'run_start':
        if SESSION.mode != 'preview':
            await _error(
                websocket, f'a run cannot start in mode {SESSION.mode!r}', kind
            )
        else:
            SESSION.commands.put(
                session_.StartRun(
                    overwrite=bool(msg.get('overwrite')),
                    log_level=log_level(msg.get('log_level')),
                )
            )
    elif kind == 'run_stop':
        if SESSION.run is not None:
            SESSION.run.stop.set()
    elif kind == 'prompt_answer':
        if not session_.answer_prompt(SESSION, int(msg['id']), str(msg['text'])):
            await _error(websocket, 'no prompt is waiting for that answer', kind)
    elif kind == 'set_log_level':
        if CLIENTS.log_handler is not None:
            CLIENTS.log_handler.setLevel(log_level(msg.get('level')))
    else:
        await _error(websocket, f'unknown message type {kind!r}', kind)


@app.websocket('/ws')
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    CLIENTS.websockets.add(websocket)

    try:
        while True:
            msg = json.loads(await websocket.receive_text())
            await handle_message(websocket, msg)
    except WebSocketDisconnect:
        CLIENTS.websockets.discard(websocket)
    except Exception:
        session_._logger().exception('websocket handler failed')
        CLIENTS.websockets.discard(websocket)


# %% the plot broadcast


async def broadcast_plot_update() -> None:
    """send the current plot to every connected websocket.

    During a broadcast in progress, the function sets `data_updated` and returns,
    so one more broadcast follows the current one.
    """
    if CLIENTS.broadcast_pending:
        CLIENTS.data_updated = True
        return

    CLIENTS.broadcast_pending = True

    try:
        await _do_broadcast()
    finally:
        CLIENTS.broadcast_pending = False
        if CLIENTS.data_updated:
            CLIENTS.data_updated = False
            _schedule_follow_up_broadcast()


def _schedule_follow_up_broadcast() -> None:
    """schedule one more broadcast as a task, unless the server has stopped."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # the server stopped during the broadcast
        return
    # a task rather than recursion, which would grow with the backlog
    loop.create_task(_do_broadcast_if_needed())


async def _do_broadcast_if_needed() -> None:
    if SESSION.dataset is not None and not CLIENTS.broadcast_pending:
        await broadcast_plot_update()


def _select_delayed_variable(
    result: ss.lib.compute.DelayedDataset, name: str
) -> ss.lib.compute.DelayedDataset:
    return dataclasses.replace(result, delayed={name: result.delayed[name]})


_PLOT_LOCK = threading.Lock()
"""serializes the draws and resets of the plotter between the server threads"""


def _reset_plotter() -> None:
    with _PLOT_LOCK:
        if SESSION.open is not None:
            SESSION.open.plotter.reset(limits=True)


_PREPARED_LIMIT = 8


def _plot_selection(ds: xr.Dataset, data_select: dict[str, Any]) -> xr.Dataset:
    """return `ds` indexed on ``port`` and limited to `data_select`.

    A ``capture`` dimension with 1 entry is dropped from a dataset with a ``port``
    dimension.

    Args:
        ds: the return value of `from_delayed`
        data_select: the `PlotOptions.data.select` selection; keys that are not
            indexes of `ds` are dropped
    """
    from striqt.sensor.lib import compute

    ds = compute.index_dataset(ds, ['port'])

    # `select` may name indexes of other variables
    if data_select:
        valid_indexes = set(ds.indexes.keys())
        filtered_select = {k: v for k, v in data_select.items() if k in valid_indexes}
        if filtered_select:
            ds = ds.sel(filtered_select)

    # the capture fields of a multi-port dataset are coordinates along `capture`, but
    # `label_by_coord` formats a capture field only from a coordinate along `port` or
    # from a scalar coordinate
    if 'port' in ds.dims and ds.sizes.get('capture') == 1:
        ds = ds.isel(capture=0)
    return ds


def _plot_dataset(
    result: ss.lib.compute.DelayedDataset,
    variable: str,
    data_select: dict[str, Any],
    prepared: dict[Any, Any],
) -> xr.Dataset:
    """return `_plot_selection` of the dataset of `variable` in `result`.

    The dataset of an earlier call with the same `variable`, capture, and
    `data_select` is refilled with the values of `result` and returned, so the
    return value is valid until the next call. The function blocks until the
    delayed dataset is materialized.

    Args:
        result: the delayed dataset of the analyzed capture
        variable: the name of the data variable to plot
        data_select: the `PlotOptions.data.select` selection
        prepared: the `RefillableDataset` of each earlier call, modified in place
            and limited to 8 entries
    """
    from striqt.sensor.lib import compute

    delayed = _select_delayed_variable(result, variable)
    selection = tuple(sorted((k, repr(v)) for k, v in data_select.items()))
    key = (variable, result.capture, selection)

    target = prepared.get(key)
    if target is not None:
        ds = compute.refill(target, delayed)
        if ds is not None:
            return ds

    select = functools.partial(_plot_selection, data_select=data_select)
    if key in prepared and target is None:
        return select(compute.from_delayed(delayed))

    target = compute.refillable(delayed, select)
    # the assignment after `pop` moves the key behind the other keys
    prepared.pop(key, None)
    prepared[key] = target
    while len(prepared) > _PREPARED_LIMIT:
        del prepared[next(iter(prepared))]
    if target is None:
        return select(compute.from_delayed(delayed))
    return target.dataset


def _prepare_plot_data_sync(
    result: ss.lib.compute.DelayedDataset,
    plotter: PlotlyBackend,
    variable: str,
    data_select: dict[str, Any],
    prepared: Optional[dict[Any, Any]] = None,
) -> list[go.Figure]:
    """return the figures of `variable` in `result`.

    The function blocks until the delayed dataset is materialized, and holds the
    plotter lock from the preparation of the dataset to the end of the drawing.

    Args:
        result: the delayed dataset of the analyzed capture
        plotter: the backend that produces the figures, reset before drawing
        variable: the name of the data variable to plot
        data_select: the `PlotOptions.data.select` selection; keys that are not
            indexes of the dataset are dropped
        prepared: the `prepared` mapping of the `OpenSpec`; None prepares the
            dataset without reuse

    Returns:
        the figures from `plotter` in drawing order
    """
    import striqt.figures as sf
    from striqt.sensor.lib import compute

    plot_func = sf.data_var_plotters()[variable]

    with _PLOT_LOCK:
        if prepared is None:
            delayed = _select_delayed_variable(result, variable)
            ds = _plot_selection(compute.from_delayed(delayed), data_select)
        else:
            ds = _plot_dataset(result, variable, data_select, prepared)
        plotter.reset()
        plot_func(ds, plotter)
        return plotter.get_plot_data()


# the dtype code in a typed array spec for each numpy dtype sent as array bytes.
# plotly.js has no ``f2``, so `static/frames.js` widens an ``f2`` array to ``f4``.
_TYPED_ARRAY_CODES = {
    'float16': 'f2',
    'int8': 'i1',
    'uint8': 'u1',
    'int16': 'i2',
    'uint16': 'u2',
    'int32': 'i4',
    'uint32': 'u4',
    'float32': 'f4',
    'float64': 'f8',
}
_NARROW_INTS = {
    'int64': ('int8', 'int16', 'int32'),
    'uint64': ('uint8', 'uint16', 'uint32'),
}
# plotly does not convert an array under one of these keys to a typed array
_LIST_KEYS = frozenset({'geojson', 'layer', 'layers', 'range'})
_FRAME_ALIGNMENT = 8


def _typed_array(values: np.ndarray) -> np.ndarray | None:
    """return `values` in a dtype that the page reads as a typed array, or None.

    An ``int64`` or ``uint64`` array is narrowed to the smallest of the 8, 16, and
    32-bit types that holds its values, as in `Figure.to_dict`.

    Returns:
        a C-contiguous array with a dtype in `_TYPED_ARRAY_CODES`; None for an empty
        array and for a dtype with no code
    """
    import numpy as np

    if values.size == 0:
        return None
    name = str(values.dtype)
    if name in _NARROW_INTS:
        low, high = values.min(), values.max()
        for narrow in _NARROW_INTS[name]:
            info = np.iinfo(narrow)
            if info.min <= low and high <= info.max:
                values = values.astype(narrow)
                break
        else:
            return None
    if str(values.dtype) not in _TYPED_ARRAY_CODES:
        return None
    return np.ascontiguousarray(values)


def _detach_arrays(obj: Any, arrays: list[np.ndarray]) -> Any:
    """return a copy of `obj` with each typed array replaced by a typed array spec.

    The ``bdata`` of the spec is the index of the array in `arrays`.

    Args:
        obj: a value in the return value of `_figure_tree`
        arrays: the list to which each typed array is appended
    """
    import numpy as np

    if isinstance(obj, np.ndarray):
        values = _typed_array(obj)
        if values is None:
            return obj
        spec: dict[str, Any] = {
            'dtype': _TYPED_ARRAY_CODES[str(values.dtype)],
            'bdata': len(arrays),
        }
        if values.ndim > 1:
            spec['shape'] = str(values.shape)[1:-1]
        arrays.append(values)
        return spec
    if isinstance(obj, dict):
        return {
            key: value if key in _LIST_KEYS else _detach_arrays(value, arrays)
            for key, value in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_detach_arrays(value, arrays) for value in obj]
    return obj


def _figure_tree(fig: go.Figure) -> dict[str, Any]:
    """return the trace dicts and the layout dict of `fig`, with a numpy array left
    as an array.

    Returns:
        keyed ``'data'`` and ``'layout'``, as in `Figure.to_dict`, without the
        ``uid`` of each trace
    """
    # `to_plotly_json` returns a copy of `fig._data` and `fig._layout`. A numpy copy
    # releases the GIL, so beside a thread that holds the GIL, the thread that calls
    # `_figure_tree` waits up to 5 ms for the GIL after the copy of each array.
    traces = getattr(fig, '_data', None)
    layout = getattr(fig, '_layout', None)
    if not isinstance(traces, list) or not isinstance(layout, dict):
        traces = [trace.to_plotly_json() for trace in fig.data]
        layout = fig.layout.to_plotly_json()
    traces = [{k: v for k, v in trace.items() if k != 'uid'} for trace in traces]
    return {'data': traces, 'layout': layout}


def _serialize_plot_message(
    plot_data: list[go.Figure],
    coordinates: dict[str, Any],
    session: StudioSession,
    flags: Optional[dict[str, Any]] = None,
) -> bytes:
    """return the ``plot_data`` message as the payload of one binary frame.

    The payload has 4 parts:

    - the byte length of the header, as a little-endian ``uint32``;
    - the header, the message as UTF-8 JSON;
    - zero bytes up to a multiple of 8 bytes;
    - the bytes of the arrays, each at a multiple of 8 bytes after the first.

    ``data`` in the header lists the figures in the form of `Figure.to_json`. The
    typed array spec of a ``float16`` array has the dtype ``f2``. The
    ``bdata`` of each typed array spec is an index into ``buffers`` of the header.
    Each entry of ``buffers`` is the offset from the first array byte and the byte
    length of one array. A nan or inf float outside an array is encoded as null.
    ``selected_variable`` names the variable shown by the figures. ``flags`` is
    `flags`, or ``{'overload': [], 'dropped_segments': 0}`` when `flags` is None or empty.
    """
    from plotly.utils import PlotlyJSONEncoder

    arrays: list[np.ndarray] = []
    message = {
        'type': 'plot_data',
        'data': [_detach_arrays(_figure_tree(fig), arrays) for fig in plot_data],
        'coordinates': sa.specs.helpers.to_jsonable(
            sa.specs.helpers.to_builtins(coordinates)
        ),
        'selected_variable': session.selected_variable,
        'flags': flags or {'overload': [], 'dropped_segments': 0},
        'buffers': [],
    }

    # each part is a memoryview, because `bytes.join` of `bytes` parts over 1 MiB
    # releases the GIL and then waits up to the switch interval to take it again
    parts: list[memoryview] = []
    offset = 0
    for values in arrays:
        message['buffers'].append([offset, values.nbytes])
        padding = -values.nbytes % _FRAME_ALIGNMENT
        parts += [values.data.cast('B'), memoryview(bytes(padding))]
        offset += values.nbytes + padding

    header = json.dumps(message, cls=PlotlyJSONEncoder, separators=(',', ':')).encode()
    padding = -(4 + len(header)) % _FRAME_ALIGNMENT
    head = struct.pack('<I', len(header)) + header + bytes(padding)
    return b''.join([memoryview(head), *parts])


async def _do_broadcast() -> None:
    result = SESSION.dataset
    opened = SESSION.open
    if result is None or opened is None or not CLIENTS.websockets:
        return
    plotter = opened.plotter

    variable = SESSION.selected_variable
    if variable not in result.delayed:
        # the acquisition in flight was analyzed under the previous selection
        return

    try:
        plot_data = await asyncio.to_thread(
            _prepare_plot_data_sync,
            result,
            plotter,
            variable,
            opened.data_select,
            opened.prepared,
        )

        if not plot_data:
            await send_message({
                'type': 'error',
                'message': f"'{variable}' produced no plot data for the web view",
            })
            return

        coordinates = await asyncio.to_thread(
            coordinates_message, result, opened.varying_fields
        )
        flags = flags_message(result, SESSION.dropped.take())
        message = await asyncio.to_thread(
            _serialize_plot_message, plot_data, coordinates, SESSION, flags
        )
        await _send_all(message)

    except Exception as e:
        session_._logger().exception(f"plotting '{variable}' failed")
        await send_message({
            'type': 'error',
            'message': f"Error plotting '{variable}': {e!s}",
        })


# %% the server


WILDCARD_HOSTS = ('', '0.0.0.0', '::')


def serving_urls(host: str, port: int) -> list[str]:
    """return the URLs at which a server bound to `host` answers.

    A wildcard `host` (``''``, ``'0.0.0.0'``, or ``'::'``) expands to the loopback
    address, the host name, the fully qualified host name when it differs, and the
    IPv4 address of every network interface other than loopback. For any other
    `host`, the list holds the one URL at that host.
    """
    if host not in WILDCARD_HOSTS:
        return [f'http://{host}:{port}']

    import psutil

    names = ['127.0.0.1', socket.gethostname()]
    fqdn = socket.getfqdn()
    if fqdn not in names:
        names.append(fqdn)
    for addresses in psutil.net_if_addrs().values():
        for address in addresses:
            if address.family != socket.AF_INET:
                continue
            if address.address.startswith('127.') or address.address in names:
                continue
            names.append(address.address)
    return [f'http://{name}:{port}' for name in names]


def session_events(
    loop: asyncio.AbstractEventLoop, server: Any
) -> session_.SessionEvents:
    """return the `SessionEvents` that schedule the broadcasts on `loop`.

    The `closed` event sets `should_exit` on `server`.
    """

    def schedule(coro: Any) -> None:
        if loop.is_running() and not SESSION.stop.is_set():
            asyncio.run_coroutine_threadsafe(coro, loop)
        else:
            coro.close()

    def attach_logs(level: int) -> logs.WebSocketLogHandler:
        handler = logs.WebSocketLogHandler(send_message, loop, level)
        logging.getLogger(logs.PARENT_LOGGER).addHandler(handler)
        CLIENTS.log_handler = handler
        return handler

    def detach_logs(handler: logs.WebSocketLogHandler) -> None:
        logging.getLogger(logs.PARENT_LOGGER).removeHandler(handler)
        if CLIENTS.log_handler is handler:
            CLIENTS.log_handler = None

    return session_.SessionEvents(
        state_changed=lambda: schedule(broadcast_state()),
        data_ready=lambda: schedule(broadcast_plot_update()),
        attach_logs=attach_logs,
        detach_logs=detach_logs,
        closed=lambda: setattr(server, 'should_exit', True),
    )


def _server_config(host: str, port: int) -> Any:
    """return the `uvicorn.Config` of the studio server at `host` and `port`."""
    import uvicorn

    # permessage-deflate of one 20 MB plot message takes 470 to 620 ms on the event
    # loop thread (zlib level 6, Python 3.9 and 3.15)
    return uvicorn.Config(
        app, host=host, port=port, loop='asyncio', ws_per_message_deflate=False
    )


def run_server(path: str, host: str = '0.0.0.0', port: int = 8000) -> None:
    """run the web server and the worker thread for the spec at `path`.

    The server keeps running after the source fails to open or the preview raises.
    The worker thread ends after the capture in progress when the server exits. The URLs returned by `serving_urls`
    for `host` and `port` are logged at INFO on the ``sweep`` logger once the server
    starts. The level of the ``uvicorn.error`` logger is set to WARNING.

    Raises:
        click.ClickException: if `read_spec` raises a `ValueError`, an `OSError`,
            an `ImportError`, or a `TypeError` for `path`, e.g., for a file that
            does not exist or does not validate
    """
    import uvicorn

    from .._spec import read_spec_or_exit

    SESSION.spec_path = str(Path(path).resolve())
    spec = read_spec_or_exit(SESSION.spec_path)
    SESSION.applied_spec = spec
    session_.revalidate(SESSION)
    if SESSION.provenance is not None:
        SESSION.applied_tree = copy.deepcopy(SESSION.provenance.tree)

    loop = asyncio.new_event_loop()
    server = uvicorn.Server(_server_config(host, port))
    # the uvicorn startup line names only the bind address, 0.0.0.0 by default.
    # serve() logs the reachable URLs instead, and WARNING still passes uvicorn errors
    logging.getLogger('uvicorn.error').setLevel(logging.WARNING)

    async def serve() -> None:
        task = asyncio.ensure_future(server.serve())
        while not server.started and not task.done():
            await asyncio.sleep(0.05)
        if server.started:
            urls = ', '.join(serving_urls(host, port))
            session_._logger().info(f'serving the studio at {urls}')
        await task

    session_.start(SESSION, session_events(loop, server))

    try:
        loop.run_until_complete(serve())
    finally:
        SESSION.stop.set()
