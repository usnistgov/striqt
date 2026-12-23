"""striqt.cli.studio.server: the messages built from an analyzed capture and the
websocket endpoint
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest
from soapy_factories import soapy_capture
from studio_helpers import (
    SNR_LOOP,
    decode_frame,
    figure_with_array_bytes,
    looped_sweep,
    preview_session,
)
from sweep_strategies import air_sweep, make_delayed
from synthetic_sources import (
    ONE_PORT,
    SPECTROGRAM,
    TONE_OFFSETS,
    preset_sweep,
    run_in_memory,
    tone_capture,
    tone_captures,
)

import striqt.sensor as ss
from striqt.cli.studio import server, session


@pytest.fixture(scope='module')
def analyzed():
    """the `DelayedDataset` of one spectrogram capture"""
    sweep = preset_sweep(
        'single_tone', tone_captures(TONE_OFFSETS[:1]), analysis=SPECTROGRAM
    )
    return run_in_memory(sweep, take=1, delayed=True)[0]


# %% capture selection messages


def test_capture_options_list_one_entry_per_loop_and_capture():
    state = preview_session(looped_sweep())
    options = server.capture_options(state.open.choices)
    assert len(options['captures']) == len(TONE_OFFSETS)
    assert [loop['field'] for loop in options['loops']] == ['snr']
    assert options['loops'][0]['labels'] == list(state.open.choices.loops[0].labels)


def test_capture_selection_round_trips():
    state = preview_session(looped_sweep())
    assert server.capture_selection(state) == {'capture': 0, 'loops': [0]}
    session.apply_capture_selection(state, {'capture': 1, 'loops': [1]})
    assert server.capture_selection(state) == {'capture': 1, 'loops': [1]}
    session.apply_capture_selection(state, {'capture': None, 'loops': [None]})
    assert server.capture_selection(state) == {'capture': None, 'loops': [None]}


# %% plot and coordinate messages


def test_coordinates_message_has_one_value_per_port(analyzed):
    message = server.coordinates_message(analyzed)
    ports = len(ss.specs.captures.split_capture_ports(analyzed.capture))
    assert message['num_ports'] == ports
    names = {f['name'] for f in message['fields']}
    assert {'frequency_offset', 'sample_rate', 'duration'} <= names
    for field in message['fields']:
        assert len(field['values']) == ports
    assert 'extra_coords' not in message


def test_coordinates_message_keeps_the_varying_fields_only(analyzed):
    message = server.coordinates_message(analyzed, frozenset({'frequency_offset'}))
    assert [f['name'] for f in message['fields']] == ['frequency_offset']


def test_state_message_encodes_to_json_text(analyzed):
    state = preview_session(looped_sweep(), available_variables=('spectrogram',))
    state.dataset = analyzed
    status = json.loads(server._encode(server.state_message(state)))
    assert status['type'] == 'state'
    assert status['coordinates']['num_ports'] == 1
    assert status['coordinates']['port_labels'] == ['Port 0']
    assert status['radio'] == server.radio_message(state)
    assert status['run']['sink_path'] is None
    assert status['validation'] == {'ok': True, 'errors': []}


TWO_PORTS = soapy_capture(port=(0, 1), center_frequency=(1e9, 2e9), gain=0.0)


@pytest.mark.parametrize(
    ('ports', 'labels'),
    [
        ((), ['Port 0', 'Port 1']),
        (
            (ss.specs.AntennaInfo(name='Reference'), None),
            ['Reference (port 0)', 'Port 1'],
        ),
        (
            (ss.specs.AntennaInfo(), ss.specs.MeasurementInfo(name='DUT')),
            ['Port 0', 'DUT (port 1)'],
        ),
    ],
    ids=['no_entries', 'null_entry', 'empty_name'],
)
def test_port_labels_name_each_port_with_a_named_entry(ports, labels):
    sweep = air_sweep(TWO_PORTS).replace(ports=ports)
    dd = make_delayed({}, sweep=sweep, capture=TWO_PORTS)
    assert server.port_labels(dd) == labels
    assert server.coordinates_message(dd)['port_labels'] == labels


def test_port_labels_follow_the_port_order_of_the_capture():
    capture = soapy_capture(port=(1, 0), center_frequency=(1e9, 2e9), gain=0.0)
    ports = (ss.specs.AntennaInfo(name='Reference'), None)
    dd = make_delayed(
        {}, sweep=air_sweep(capture).replace(ports=ports), capture=capture
    )
    assert server.port_labels(dd) == ['Port 1', 'Reference (port 0)']


# %% radio_message


@pytest.mark.parametrize(
    ('mode', 'status'),
    [
        ('opening', 'opening'),
        ('idle', 'open'),
        ('preview', 'open'),
        ('running', 'open'),
        ('prompting', 'open'),
        ('closed', 'closed'),
    ],
)
def test_radio_message_names_the_open_source_only_while_it_is_open(mode, status):
    state = preview_session(looped_sweep(), source_id='a1b2', source_name='bench')
    state.mode = mode
    is_open = status == 'open'
    assert server.radio_message(state) == {
        'status': status,
        'source_id': 'a1b2' if is_open else None,
        'source_name': 'bench' if is_open else None,
        'error': None,
    }


def test_radio_message_in_the_error_mode_has_the_error_text():
    state = session.StudioSession(mode='error', radio_error='OSError: unplugged')
    assert server.radio_message(state) == {
        'status': 'error',
        'source_id': None,
        'source_name': None,
        'error': state.radio_error,
    }


# %% flags_message


def test_flags_message_marks_the_adc_and_if_overload_of_each_port():
    extra = {'adc_headroom': (-1.0, 3.0), 'if_headroom': (5.0, -1.0)}
    dd = make_delayed(extra, sweep=air_sweep(TWO_PORTS), capture=TWO_PORTS)
    assert server.flags_message(dd, dropped_segments=2) == {
        'overload': [
            {'port': 0, 'adc': True, 'if': False},
            {'port': 1, 'adc': False, 'if': True},
        ],
        'dropped_segments': 2,
    }


def test_flags_message_of_a_capture_within_the_headroom_has_no_overload():
    extra = {'adc_headroom': (4.0, 3.0), 'if_headroom': (5.0, 6.0)}
    dd = make_delayed(extra, sweep=air_sweep(TWO_PORTS), capture=TWO_PORTS)
    assert server.flags_message(dd) == {
        'overload': [
            {'port': 0, 'adc': False, 'if': False},
            {'port': 1, 'adc': False, 'if': False},
        ],
        'dropped_segments': 0,
    }


def test_flags_message_of_a_source_without_overload_data_has_one_entry_per_port(
    analyzed,
):
    assert server.flags_message(analyzed)['overload'] == [
        {'port': 0, 'adc': False, 'if': False}
    ]


def test_plot_message_holds_the_figures_in_drawing_order():
    import numpy as np
    import plotly.graph_objects as go

    z = np.array([[np.nan, 1.0], [np.inf, 2.0]], dtype='float32')
    figures = [
        go.Figure(go.Heatmap(z=z, zmin=float('nan'), uid='first')),
        go.Figure(go.Scatter(x=[0.0, float('nan')], y=[float('-inf'), 1.0])),
    ]
    coordinates = {'num_ports': 1, 'fields': [{'name': 'gain', 'values': [3.0]}]}
    state = session.StudioSession(selected_variable='spectrogram')

    payload = server._serialize_plot_message(figures, coordinates, state)

    assert decode_frame(payload) == {
        'type': 'plot_data',
        'data': [figure_with_array_bytes(fig) for fig in figures],
        'coordinates': coordinates,
        'selected_variable': 'spectrogram',
        'flags': {'overload': [], 'dropped_segments': 0},
    }
    empty = server._serialize_plot_message([], coordinates, state)
    assert decode_frame(empty)['data'] == []


def _array_cases():
    import numpy as np

    return {
        'float32_2d': np.arange(6, dtype='float32').reshape(2, 3),
        'float64': np.linspace(0, 1, 5),
        'int64_in_int8': np.array([-3, 100]),
        'int64_in_int32': np.array([-70000, 3]),
        'int64_wide': np.array([2**40, 1]),
        'uint64_in_uint16': np.array([0, 60000], dtype='uint64'),
        'float16': np.array([0.5, np.nan, -np.inf, 3.0], dtype='float16'),
        'float16_2d': np.arange(6, dtype='float16').reshape(2, 3),
        'big_endian': np.arange(3, dtype='>f4'),
        'strided': np.arange(10, dtype='float32')[::3],
        'empty': np.array([], dtype='float32'),
        '3d': np.arange(12, dtype='float64').reshape(2, 3, 2),
        'odd_byte_count': np.arange(5, dtype='uint8'),
    }


@pytest.mark.parametrize('name', sorted(_array_cases()))
def test_plot_message_encodes_an_array_as_figure_to_json_does(name):
    import numpy as np
    import plotly.graph_objects as go

    def figure_of(values):
        figure = go.Figure([
            go.Scatter(x=np.arange(3, dtype='float32'), y=[1, 2, 3], customdata=values),
            go.Scatter(x=[0, 1], y=np.array([0.5, np.nan])),
        ])
        figure.update_layout(xaxis={'range': np.array([0.0, 2.0]), 'tickvals': values})
        return figure

    values = _array_cases()[name]
    state = session.StudioSession(selected_variable='spectrogram')

    payload = server._serialize_plot_message([figure_of(values)], {}, state)

    # `Figure.to_json` writes a float16 array as a list, but the page reads the
    # same values as a float32 array
    as_sent = values.astype('float32') if values.dtype == 'float16' else values
    assert decode_frame(payload)['data'] == [
        figure_with_array_bytes(figure_of(as_sent))
    ]


def test_plot_message_of_a_figure_without_the_private_dicts_is_the_same():
    from types import SimpleNamespace

    import numpy as np
    import plotly.graph_objects as go

    z = np.arange(6, dtype='float32').reshape(2, 3)
    figure = go.Figure(go.Heatmap(z=z, x=np.arange(3.0), uid='first'))
    figure.update_layout(title={'text': 'title'})
    public_only = SimpleNamespace(data=figure.data, layout=figure.layout)
    state = session.StudioSession(selected_variable='spectrogram')

    payload = server._serialize_plot_message([public_only], {}, state)

    assert payload == server._serialize_plot_message([figure], {}, state)


def test_plot_message_holds_a_float16_array_in_2_bytes_per_value():
    import numpy as np
    import plotly.graph_objects as go

    z = np.array([[0.5, np.nan, -np.inf], [1e-7, -0.0, 65504.0]], dtype='float16')
    figure = go.Figure(go.Heatmap(z=z))
    state = session.StudioSession(selected_variable='spectrogram')

    payload = server._serialize_plot_message([figure], {}, state)

    sent = decode_frame(payload, widen=False)['data'][0]['data'][0]['z']
    assert sent == {'dtype': 'f2', 'shape': '2, 3', 'bdata': z.tobytes()}


@pytest.mark.parametrize('extra', range(8))
def test_plot_message_arrays_start_at_a_multiple_of_8_bytes(extra):
    import struct

    import numpy as np
    import plotly.graph_objects as go

    arrays = [np.arange(5, dtype='uint8'), np.arange(3, dtype='float64')]
    figure = go.Figure(go.Scatter(x=arrays[0], y=arrays[1]))
    state = session.StudioSession(selected_variable='v' * extra)

    payload = server._serialize_plot_message([figure], {}, state)

    (length,) = struct.unpack_from('<I', payload)
    header = json.loads(payload[4 : 4 + length])
    start = len(payload) - 8 - 24
    assert start % 8 == 0
    assert 0 <= start - (4 + length) < 8
    assert header['buffers'] == [[0, 5], [8, 24]]
    assert payload[start : start + 5] == arrays[0].tobytes()
    assert payload[start + 8 :] == arrays[1].tobytes()


# %% the dataset prepared for a plot


def repeated_acquisitions(ports=(0, 1), offset=250e3, count=3):
    """return `count` acquisitions of one noisy single-tone capture at `ports`."""
    capture = tone_capture({**ONE_PORT, 'port': ports}, frequency_offset=offset, snr=20)
    sweep = preset_sweep(
        'single_tone',
        (capture,),
        analysis=PLOTTED,
        loops=(ss.specs.Repeat(count=count),),
    )
    return run_in_memory(sweep, delayed=True)


PLOTTED = ss.specs.BundledAnalysis.from_dict({
    'spectrogram': {'window': 'hann', 'frequency_resolution': 15e3},
    'channel_power_time_series': {'detector_period': 1 / 8000},
})
WINDOW = {'spectrogram_time': slice(0, 5e-4)}


def plot_payload(acquisition, variable, data_select, prepared) -> bytes:
    from striqt.figures.backend import PlotlyBackend

    plotter = PlotlyBackend(session._default_plot_options().plotter)
    figures = server._prepare_plot_data_sync(
        acquisition, plotter, variable, data_select, prepared
    )
    state = session.StudioSession(selected_variable=variable)
    return server._serialize_plot_message(figures, {}, state)


@pytest.mark.parametrize('variable', sorted(PLOTTED.to_dict()))
@pytest.mark.parametrize('ports', [0, (0, 1)], ids=['1_port', '2_ports'])
def test_a_refilled_dataset_draws_the_plot_of_each_acquisition(ports, variable):
    prepared = {}
    payloads = []
    for acquisition in repeated_acquisitions(ports):
        reused = plot_payload(acquisition, variable, WINDOW, prepared)
        assert reused == plot_payload(acquisition, variable, WINDOW, None)
        payloads.append(reused)

    assert len(set(payloads)) == 3
    assert len(prepared) == 1
    assert all(target is not None for target in prepared.values())


def test_plot_dataset_keeps_one_entry_per_variable_capture_and_selection():
    first = repeated_acquisitions(count=1)[0]
    other_capture = repeated_acquisitions(offset=500e3, count=1)[0]
    prepared = {}

    kept = server._plot_dataset(first, 'spectrogram', WINDOW, prepared)
    assert server._plot_dataset(first, 'spectrogram', WINDOW, prepared) is kept
    assert len(prepared) == 1

    server._plot_dataset(first, 'channel_power_time_series', WINDOW, prepared)
    server._plot_dataset(first, 'spectrogram', {}, prepared)
    server._plot_dataset(other_capture, 'spectrogram', WINDOW, prepared)
    assert len(prepared) == 4
    assert kept.sizes['spectrogram_time'] < next(
        target.dataset.sizes['spectrogram_time']
        for key, target in prepared.items()
        if key[0] == 'spectrogram' and not key[2]
    )


def test_plot_dataset_drops_the_entry_of_the_least_recent_key():
    first = repeated_acquisitions(count=1)[0]
    prepared = {}
    windows = [{'spectrogram_time': slice(0, 1e-4 * (1 + i))} for i in range(9)]

    for window in windows[:8]:
        server._plot_dataset(first, 'spectrogram', window, prepared)
    oldest, second = list(prepared)[:2]
    server._plot_dataset(first, 'spectrogram', windows[8], prepared)

    assert len(prepared) == 8
    assert oldest not in prepared
    assert second in prepared


def test_plot_dataset_draws_a_selection_that_refill_cannot_repeat(monkeypatch):
    import xarray as xr

    from striqt.sensor.lib import compute

    calls = []

    def unrepeatable(dd, select=None):
        calls.append(dd)

    monkeypatch.setattr(compute, 'refillable', unrepeatable)
    prepared = {}
    for acquisition in repeated_acquisitions():
        ds = server._plot_dataset(acquisition, 'spectrogram', WINDOW, prepared)
        delayed = server._select_delayed_variable(acquisition, 'spectrogram')
        expected = server._plot_selection(compute.from_delayed(delayed), WINDOW)
        xr.testing.assert_identical(ds, expected)

    assert len(calls) == 1
    assert list(prepared.values()) == [None]


@pytest.mark.parametrize('title', ['NaN', 'Infinity', '\x00', '"\\u0000'])
def test_plot_message_keeps_a_title_with_reserved_text(title):
    import plotly.graph_objects as go

    figure = go.Figure(go.Scatter(y=[1.0]), layout={'title': {'text': title}})
    state = session.StudioSession(selected_variable='spectrogram')

    payload = server._serialize_plot_message([figure], {}, state)

    assert decode_frame(payload)['data'] == [figure_with_array_bytes(figure)]


FRAMES_JS = server._STATIC_DIR / 'frames.js'

DECODE_WITH_NODE = """
import { readFileSync } from 'node:fs';
import { decodeFrame } from '%s';

const bytes = readFileSync(0);
const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
const toHex = (b) => Buffer.from(b).toString('hex');
const replacer = (key, value) => (value instanceof ArrayBuffer ? toHex(value) : value);
try {
    console.log(JSON.stringify(decodeFrame(buffer), replacer));
} catch (e) {
    console.log(JSON.stringify({ error: e.message }));
}
"""


def decode_with_node(payload: bytes) -> dict:
    node = shutil.which('node')
    if node is None:
        pytest.skip('node is not installed')
    script = DECODE_WITH_NODE % FRAMES_JS.as_uri()
    done = subprocess.run(
        [node, '--input-type=module', '-e', script],
        input=payload,
        capture_output=True,
        check=True,
        timeout=60,
    )
    return json.loads(done.stdout)


@pytest.mark.parametrize('extra', [0, 3])
def test_frames_js_decodes_the_plot_message(extra):
    import numpy as np
    import plotly.graph_objects as go

    z = np.array([[np.nan, 1.0, -2.5], [np.inf, 2.0, 0.0]], dtype='float32')
    figures = [
        go.Figure([
            go.Heatmap(z=z, x=np.arange(3.0)),
            go.Heatmap(z=(z + 1).astype('float16')),
        ]),
        go.Figure(go.Scatter(x=np.arange(5, dtype='uint8'), y=[0.0, float('nan')])),
    ]
    state = session.StudioSession(selected_variable='v' * extra)
    payload = server._serialize_plot_message(figures, {'num_ports': 2}, state)

    decoded = decode_with_node(payload)

    expected = decode_frame(payload)
    for figure in expected['data']:
        for trace in figure['data']:
            for value in trace.values():
                if isinstance(value, dict) and 'bdata' in value:
                    value['bdata'] = value['bdata'].hex()
    assert decoded == expected


WIDEN_WITH_NODE = """
import { readFileSync } from 'node:fs';
import { widenFloat16 } from '%s';

const bytes = readFileSync(0);
const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
process.stdout.write(Buffer.from(widenFloat16(buffer)));
"""


def test_frames_js_widens_every_float16_value_as_numpy_does():
    import numpy as np

    node = shutil.which('node')
    if node is None:
        pytest.skip('node is not installed')
    half = np.arange(65536, dtype='<u2').view('<f2')

    done = subprocess.run(
        [node, '--input-type=module', '-e', WIDEN_WITH_NODE % FRAMES_JS.as_uri()],
        input=half.tobytes(),
        capture_output=True,
        check=True,
        timeout=60,
    )

    wide = np.frombuffer(done.stdout, dtype='<f4')
    expected = half.astype('<f4')
    assert np.array_equal(wide, expected, equal_nan=True)
    finite = ~np.isnan(expected)
    assert np.array_equal(np.signbit(wide[finite]), np.signbit(expected[finite]))


@pytest.mark.parametrize('cut', [2, 40, -1])
def test_frames_js_rejects_a_truncated_message(cut):
    import numpy as np
    import plotly.graph_objects as go

    figure = go.Figure(go.Scatter(y=np.arange(4.0)))
    state = session.StudioSession(selected_variable='spectrogram')
    payload = server._serialize_plot_message([figure], {}, state)

    assert set(decode_with_node(payload[:cut])) == {'error'}


SPEC_GRID_JS = server._STATIC_DIR / 'spec_grid.js'

ERROR_TEXT_WITH_NODE = """
import { readFileSync } from 'node:fs';
import { errorText } from '%s';

const cases = JSON.parse(readFileSync(0, 'utf8'));
console.log(JSON.stringify(cases.map(({ error, ctx }) => errorText(error, ctx))));
"""


def error_texts_with_node(cases: list[dict[str, Any]]) -> list[str]:
    """return the string that `errorText` in ``static/spec_grid.js`` returns for each case."""
    node = shutil.which('node')
    if node is None:
        pytest.skip('node is not installed')
    done = subprocess.run(
        [
            node,
            '--input-type=module',
            '-e',
            ERROR_TEXT_WITH_NODE % SPEC_GRID_JS.as_uri(),
        ],
        input=json.dumps(cases).encode(),
        capture_output=True,
        check=True,
        timeout=60,
    )
    return json.loads(done.stdout)


def test_spec_grid_js_names_the_file_of_an_error_in_a_spec_with_included_files() -> (
    None
):
    error = {'path': '/captures/0/duration', 'message': 'not a number'}
    one_file = {'files': ['sweep.yaml'], 'origin': {'': [0, '']}, 'regions': {}}
    included = {
        'files': ['sweep.yaml', 'fragments/tone.yaml'],
        'origin': {
            '': [0, ''],
            '/captures': [0, '/captures'],
            '/captures/0': [1, '/0'],
        },
        'regions': {},
    }

    texts = error_texts_with_node([
        {'error': error, 'ctx': one_file},
        {'error': error, 'ctx': included},
        {'error': {'path': '', 'message': 'not a mapping'}, 'ctx': included},
    ])

    assert texts == [
        '/captures/0/duration: not a number',
        '/captures/0/duration: not a number (fragments/tone.yaml)',
        'not a mapping',
    ]


def test_facet_titles_of_a_two_port_capture_read_the_capture_fields():
    import striqt.figures as sf
    from striqt.figures.backend import PlotlyBackend

    capture = tone_capture({**ONE_PORT, 'port': (0, 1)}, frequency_offset=250e3)
    sweep = preset_sweep('single_tone', (capture,), analysis=SPECTROGRAM)
    delayed = run_in_memory(sweep, take=1, delayed=True)[0]
    options = sf.specs.SharedPlotOptions(
        col='port', col_label_format='port {port} at {frequency_offset:.0f}'
    )

    figures = server._prepare_plot_data_sync(
        delayed, PlotlyBackend(options), 'spectrogram', {}
    )

    titles = {annotation.text for annotation in figures[0].layout.annotations}
    assert {'port 0 at 250000', 'port 1 at 250000'} <= titles


# %% websocket endpoint


def test_websocket_serves_the_state_the_plot_and_a_selection(analyzed, monkeypatch):
    """the handler answers ``get_state`` with the state and then the plot of the
    stored dataset, and answers ``select_captures`` with the updated state"""
    from fastapi.testclient import TestClient

    state = server.SESSION
    configured = preview_session(looped_sweep(), available_variables=('spectrogram',))
    monkeypatch.setattr(state, 'open', configured.open)
    monkeypatch.setattr(state, 'applied_spec', configured.open.sweep)
    monkeypatch.setattr(state, 'dataset', analyzed)
    monkeypatch.setattr(state, 'selected_variable', 'spectrogram')
    monkeypatch.setattr(state, 'selected_capture', configured.selected_capture)
    monkeypatch.setattr(state, 'selected_loops', configured.selected_loops)
    monkeypatch.setattr(server.CLIENTS, 'websockets', set())
    monkeypatch.setattr(state, 'preview_enabled', True)
    monkeypatch.setattr(state, 'stop', threading.Event())

    with TestClient(server.app) as client, client.websocket_connect('/ws') as ws:
        ws.send_json({'type': 'get_state'})
        status = ws.receive_json()
        schema = ws.receive_json()
        spec = ws.receive_json()
        plot = decode_frame(ws.receive_bytes())
        ws.send_json({'type': 'select_captures', 'capture': 1, 'loops': [0]})
        updated = ws.receive_json()
        ws.send_json({'type': 'set_running', 'running': False})
        paused = ws.receive_json()

    assert status['type'] == 'state'
    assert status['capture_options']['loops'][0]['field'] == 'snr'
    assert schema['type'] == 'schema'
    assert [s['name'] for s in schema['schema']['sections']][:2] == [
        'description',
        'source',
    ]
    assert spec == {
        'type': 'spec',
        'tree': None,
        'files': [],
        'origin': {},
        'regions': {},
    }
    assert plot['type'] == 'plot_data'
    assert plot['selected_variable'] == 'spectrogram'
    assert len(plot['data']) >= 1
    assert updated['type'] == 'state'
    assert updated['capture_selection'] == {'capture': 1, 'loops': [0]}
    assert updated['running'] is True
    assert state.selected_loops == {'snr': SNR_LOOP.values[0]}
    assert paused['type'] == 'state'
    assert paused['running'] is False
    assert state.preview_enabled is False


def test_index_route_serves_the_page_as_html():
    from fastapi.testclient import TestClient

    with TestClient(server.app) as client:
        response = client.get('/')

    assert response.status_code == 200
    assert response.headers['content-type'].split(';')[0] == 'text/html'
    assert response.content == (server._STATIC_DIR / 'index.html').read_bytes()


def test_a_static_file_is_checked_against_the_server_at_each_load():
    from fastapi.testclient import TestClient

    with TestClient(server.app) as client:
        response = client.get('/static/frames.js')

    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-cache'


def test_send_all_reaches_a_client_set_that_changes_during_a_send(monkeypatch):
    import asyncio

    class LeavingSocket(RecordingSocket):
        async def send_text(self, message):
            await super().send_text(message)
            server.CLIENTS.websockets.discard(self)
            server.CLIENTS.websockets.add(RecordingSocket())

    sockets = [LeavingSocket(), LeavingSocket()]
    monkeypatch.setattr(server.CLIENTS, 'websockets', set(sockets))

    asyncio.run(server._send_all('text'))
    asyncio.run(server._send_all(b'bytes'))

    assert [s.messages for s in sockets] == [['text'], ['text']]
    assert len(server.CLIENTS.websockets) == 2
    assert all(s.messages == [b'bytes'] for s in server.CLIENTS.websockets)


# %% cli


@pytest.mark.parametrize(('port', 'accepted'), [(1, True), (65535, True), (0, False)])
def test_cli_accepts_a_port_from_1_to_65535(port, accepted, tmp_path, monkeypatch):
    import click
    from click.testing import CliRunner

    from striqt.cli import studio

    calls = []
    monkeypatch.setattr(
        server, 'run_server', lambda path, **kwargs: calls.append((path, kwargs))
    )
    path = tmp_path / 'sweep.yaml'
    path.touch()

    result = CliRunner().invoke(studio.cli, [str(path), '-p', str(port)])

    if accepted:
        assert result.exit_code == 0
        assert [called for called, _ in calls] == [str(path)]
        assert calls[0][1]['port'] == port
    else:
        assert result.exit_code == click.UsageError.exit_code
        assert calls == []


# %% serving_urls


def test_serving_urls_of_a_wildcard_bind_start_with_loopback_and_the_host_name():
    import socket

    urls = server.serving_urls('0.0.0.0', 8000)
    assert urls[:2] == ['http://127.0.0.1:8000', f'http://{socket.gethostname()}:8000']
    assert len(urls) == len(set(urls))
    assert all(url.endswith(':8000') for url in urls)


def test_serving_urls_of_an_explicit_host_is_that_host():
    assert server.serving_urls('192.0.2.7', 8001) == ['http://192.0.2.7:8001']


# %% edits over the websocket


def test_edit_writes_the_file_and_reports_the_validation(sweeps_copy, monkeypatch):
    from fastapi.testclient import TestClient

    from striqt.analysis.lib import yaml as spec_yaml

    path = sweeps_copy / 'synthetic.yaml'
    spec = ss.read_yaml_spec(str(path))
    state = server.SESSION
    monkeypatch.setattr(state, 'spec_path', str(path))
    monkeypatch.setattr(state, 'applied_spec', spec)
    monkeypatch.setattr(state, 'edited_spec', spec)
    monkeypatch.setattr(state, 'provenance', spec_yaml.load_yaml_provenance(path))
    monkeypatch.setattr(state, 'validation_errors', [])
    monkeypatch.setattr(server.CLIENTS, 'websockets', set())

    with TestClient(server.app) as client, client.websocket_connect('/ws') as ws:
        ws.send_json({
            'type': 'edit',
            'edits': [
                {'pointer': '/captures/0/duration', 'op': 'set', 'value_text': '3e-3'}
            ],
        })
        spec_msg = ws.receive_json()
        status = ws.receive_json()
        reread = ss.read_yaml_spec(str(path))
        ws.send_json({
            'type': 'edit',
            'edits': [
                {'pointer': '/captures/0/duration', 'op': 'set', 'value_text': '-1'}
            ],
        })
        bad_spec = ws.receive_json()
        bad_status = ws.receive_json()
        ws.send_json({'type': 'apply'})
        refused = ws.receive_json()
        after_refusal = ws.receive_json()

    assert spec_msg['type'] == 'spec'
    # a YAML 1.1 loader reads `3e-3` as text
    assert spec_msg['tree']['captures'][0]['duration'] == '3e-3'
    assert spec_msg['files'][0] == 'synthetic.yaml'
    assert spec_msg['origin']['/captures/0/duration'][0] == 0
    assert status['validation'] == {'ok': True, 'errors': []}
    assert status['applied_differs'] is True
    assert reread.captures[0].duration == 3e-3

    assert bad_spec['tree']['captures'][0]['duration'] == -1
    assert bad_status['validation']['ok'] is False
    paths = [error['path'] for error in bad_status['validation']['errors']]
    assert paths == ['/analysis/spectrogram', '/captures/0']
    assert (refused['type'], refused['command']) == ('error', 'apply')
    assert after_refusal['type'] == 'state'


# %% spec message


def test_spec_message_of_a_site_sweep_encodes_with_relative_paths():
    from conftest import SITE_DIR

    from striqt.analysis.lib import yaml as spec_yaml

    path = SITE_DIR / 'site-cpu.yaml'
    state = session.StudioSession(spec_path=str(path))
    state.provenance = spec_yaml.load_yaml_provenance(path)

    message = json.loads(server._encode(server.spec_message(state)))

    assert message['files'][0] == 'site-cpu.yaml'
    assert '../fragments/source/tone.yaml' in message['files']
    assert message['regions']['/source'] == [
        message['files'].index('../fragments/source/tone.yaml'),
        message['files'].index('../fragments/source/tone_unsync.yaml'),
    ]


def test_spec_and_schema_messages_of_a_sweep_with_source_entries():
    from conftest import SITE_DIR

    path = SITE_DIR / 'site-captures.yaml'
    state = session.StudioSession(spec_path=str(path))
    session.revalidate(state)
    assert state.validation_errors == []

    message = json.loads(server._encode(server.spec_message(state)))
    by_source = message['tree']['by_source']
    assert {key: len(entry['captures']) for key, entry in by_source.items()} == {
        '48b02d17a587': 2,
        'bench-jetson': 1,
    }
    assert 'captures' not in message['tree']
    assert sorted(message['files'][i] for i in message['regions']['/by_source']) == [
        '../site_entries/bench.yaml',
        '../site_entries/radio02.yaml',
    ]

    schema = json.loads(server._encode(server.schema_message(state)))
    sections = {s['name']: s for s in schema['schema']['sections']}
    assert 'by_source' not in sections
    assert {name for name, s in sections.items() if s['per_source']} == set(
        session.ENTRY_SECTIONS
    )
    assert sections['captures']['kind'] == 'struct_list'
    assert (sections['plot_hint']['kind'], sections['plot_hint']['per_source']) == (
        'struct',
        False,
    )

    state.applied_spec = state.edited_spec
    status = json.loads(server._encode(server.state_message(state)))
    assert status['action_class'] == message['tree']['binding'] == 'site_single_tone'
    assert status['validation'] == {'ok': True, 'errors': []}
    assert status['applied_differs'] is False


def test_a_failure_in_an_included_file_is_reported_at_a_pointer_into_that_file(
    sweeps_copy: Path,
) -> None:
    fragment = sweeps_copy / 'fragments' / 'captures' / 'tone.yaml'
    fragment.write_text(
        fragment.read_text().replace('duration: 2e-3', 'duration: abc', 1)
    )
    state = session.StudioSession(spec_path=str(sweeps_copy / 'site' / 'site-cpu.yaml'))
    session.revalidate(state)

    message = json.loads(server._encode(server.spec_message(state)))
    status = json.loads(server._encode(server.state_message(state)))

    assert status['validation']['ok'] is False
    paths = [error['path'] for error in status['validation']['errors']]
    assert paths == ['/captures/0/duration']
    file_index, local = message['origin'][paths[0]]
    assert message['files'][file_index] == '../fragments/captures/tone.yaml'
    assert local == '/0/duration'


@pytest.mark.parametrize('loaded', [False, True], ids=['no_dataset', 'dataset'])
def test_reset_limits_clears_the_plotter_limits_and_redraws_a_loaded_dataset(
    loaded, monkeypatch
):
    import asyncio

    state = server.SESSION
    configured = preview_session(looped_sweep(), available_variables=('spectrogram',))
    plotter = configured.open.plotter
    plotter._widen_y(-120.0, -30.0)
    redraws = []

    async def record_redraw():
        redraws.append(plotter._y_range(None))

    monkeypatch.setattr(state, 'open', configured.open)
    monkeypatch.setattr(state, 'dataset', object() if loaded else None)
    monkeypatch.setattr(server, 'broadcast_plot_update', record_redraw)

    asyncio.run(server.handle_message(RecordingSocket(), {'type': 'reset_limits'}))

    assert plotter._y_range(None) == [None, None]
    assert redraws == ([[None, None]] if loaded else [])


# %% revert over the websocket


def test_revert_restores_the_applied_section(sweeps_copy, monkeypatch):
    import copy

    from fastapi.testclient import TestClient

    from striqt.analysis.lib import yaml as spec_yaml

    path = sweeps_copy / 'synthetic.yaml'
    original = path.read_text()
    spec = ss.read_yaml_spec(str(path))
    state = server.SESSION
    monkeypatch.setattr(state, 'spec_path', str(path))
    monkeypatch.setattr(state, 'applied_spec', spec)
    monkeypatch.setattr(state, 'edited_spec', spec)
    monkeypatch.setattr(state, 'provenance', spec_yaml.load_yaml_provenance(path))
    monkeypatch.setattr(state, 'applied_tree', copy.deepcopy(state.provenance.tree))
    monkeypatch.setattr(state, 'validation_errors', [])
    monkeypatch.setattr(server.CLIENTS, 'websockets', set())

    with TestClient(server.app) as client, client.websocket_connect('/ws') as ws:
        ws.send_json({
            'type': 'edit',
            'edits': [
                {'pointer': '/captures/0/duration', 'op': 'set', 'value_text': '3e-3'}
            ],
        })
        ws.receive_json()
        edited = ws.receive_json()
        ws.send_json({'type': 'revert', 'section': 'captures'})
        ws.receive_json()
        reverted = ws.receive_json()

    assert edited['changed_sections'] == ['captures']
    assert reverted['changed_sections'] == []
    assert reverted['applied_differs'] is False
    assert path.read_text() == original


def test_revert_of_an_entry_section_restores_it_for_every_source(
    sweeps_copy, monkeypatch
):
    import copy

    from fastapi.testclient import TestClient

    path = sweeps_copy / 'site' / 'site-captures.yaml'
    state = server.SESSION
    monkeypatch.setattr(state, 'spec_path', str(path))
    monkeypatch.setattr(state, 'edited_spec', None)
    monkeypatch.setattr(state, 'provenance', None)
    monkeypatch.setattr(state, 'validation_errors', [])
    session.revalidate(state)
    monkeypatch.setattr(state, 'applied_spec', state.edited_spec)
    monkeypatch.setattr(state, 'applied_tree', copy.deepcopy(state.provenance.tree))
    monkeypatch.setattr(server.CLIENTS, 'websockets', set())
    pointers = [
        '/by_source/48b02d17a587/captures/0/gain',
        '/by_source/bench-jetson/captures/0/gain',
    ]

    with TestClient(server.app) as client, client.websocket_connect('/ws') as ws:
        ws.send_json({
            'type': 'edit',
            'edits': [
                {'pointer': p, 'op': 'set', 'value_text': '-3'} for p in pointers
            ],
        })
        edited_spec = ws.receive_json()
        edited = ws.receive_json()
        ws.send_json({'type': 'revert', 'section': 'captures'})
        reverted_spec = ws.receive_json()
        reverted = ws.receive_json()

    def gains(message):
        entries = message['tree']['by_source']
        return {key: entry['captures'][0]['gain'] for key, entry in entries.items()}

    assert gains(edited_spec) == {'48b02d17a587': -3, 'bench-jetson': -3}
    assert edited['validation'] == {'ok': True, 'errors': []}
    assert edited['changed_sections'] == ['captures']
    assert edited['applied_differs'] is True
    assert gains(reverted_spec) == {'48b02d17a587': 0, 'bench-jetson': -10}
    assert reverted['changed_sections'] == []
    assert reverted['applied_differs'] is False


# %% session_events


class RecordingSocket:
    """a websocket double that records each message"""

    def __init__(self):
        self.messages = []

    async def send_text(self, message):
        self.messages.append(message)

    async def send_bytes(self, message):
        self.messages.append(message)


def test_data_ready_returns_during_a_draw_and_the_latest_dataset_is_drawn_next(
    analyzed, monkeypatch
):
    """`data_ready` schedules `broadcast_plot_update` on the loop and returns. The
    test stores 4 datasets during the draw of the first dataset. After that draw,
    `broadcast_plot_update` draws only the last of the 4 datasets."""
    import asyncio
    import dataclasses
    from types import SimpleNamespace

    datasets = [dataclasses.replace(analyzed) for _ in range(5)]
    draws = []
    started = threading.Event()
    release = threading.Event()
    redrawn = threading.Event()

    def blocked_draw(result, plotter, variable, data_select, prepared):
        draws.append(result)
        started.set()
        if len(draws) == 2:
            redrawn.set()
        if not release.wait(timeout=30):
            raise TimeoutError('the draw was never released')
        return []

    state = server.SESSION
    configured = preview_session(looped_sweep(), available_variables=('spectrogram',))
    monkeypatch.setattr(state, 'open', configured.open)
    monkeypatch.setattr(state, 'selected_variable', 'spectrogram')
    monkeypatch.setattr(state, 'stop', threading.Event())
    monkeypatch.setattr(state, 'dataset', datasets[0])
    monkeypatch.setattr(server.CLIENTS, 'websockets', {RecordingSocket()})
    monkeypatch.setattr(server.CLIENTS, 'broadcast_pending', False)
    monkeypatch.setattr(server.CLIENTS, 'data_updated', False)
    monkeypatch.setattr(server, '_prepare_plot_data_sync', blocked_draw)

    async def idle():
        while server.CLIENTS.broadcast_pending or server.CLIENTS.data_updated:
            await asyncio.sleep(0.01)

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        events = server.session_events(loop, SimpleNamespace())
        events.data_ready()
        assert started.wait(timeout=30)
        for dataset in datasets[1:]:
            state.dataset = dataset
            events.data_ready()
        # the loop runs coroutines in the order scheduled, so the 4 broadcasts have
        # returned when the `asyncio.sleep(0)` coroutine returns
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=30)
        assert len(draws) == 1
        release.set()
        assert redrawn.wait(timeout=30)
        asyncio.run_coroutine_threadsafe(idle(), loop).result(timeout=30)
    finally:
        release.set()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=30)
        loop.close()

    assert len(draws) == 2
    assert draws[0] is datasets[0]
    assert draws[1] is datasets[-1]


# %% the flags of a plot broadcast


def test_a_plot_broadcast_reports_the_dropped_segments_since_the_last_frame(
    analyzed, monkeypatch
):
    import asyncio

    state = server.SESSION
    configured = preview_session(looped_sweep(), available_variables=('spectrogram',))
    socket = RecordingSocket()
    counter = session.DroppedSegmentCounter()
    counter.count = 3
    monkeypatch.setattr(state, 'open', configured.open)
    monkeypatch.setattr(state, 'selected_variable', 'spectrogram')
    monkeypatch.setattr(state, 'dataset', analyzed)
    monkeypatch.setattr(state, 'dropped', counter)
    monkeypatch.setattr(server.CLIENTS, 'websockets', {socket})

    async def two_frames():
        await server._do_broadcast()
        counter.count = 1
        await server._do_broadcast()
        await server._do_broadcast()

    asyncio.run(two_frames())

    flags = [decode_frame(payload)['flags'] for payload in socket.messages]
    assert [f['dropped_segments'] for f in flags] == [3, 1, 0]
    assert [f['overload'] for f in flags] == [
        server.flags_message(analyzed)['overload']
    ] * 3


# %% reopen


@pytest.mark.parametrize(
    ('mode', 'accepted'),
    [('error', True), ('preview', True), ('running', False), ('prompting', False)],
)
def test_reopen_queues_the_command_outside_a_run(mode, accepted, monkeypatch):
    import asyncio
    import queue

    state = server.SESSION
    socket = RecordingSocket()
    monkeypatch.setattr(state, 'mode', mode)
    monkeypatch.setattr(state, 'commands', queue.Queue())

    asyncio.run(server.handle_message(socket, {'type': 'reopen'}))

    replies = [json.loads(m) for m in socket.messages]
    if accepted:
        assert state.commands.get_nowait() == session.Reopen()
        assert replies == []
    else:
        assert state.commands.empty()
        assert [m['type'] for m in replies] == ['error', 'state']
        assert replies[0]['command'] == 'reopen'


# %% handle_message


@pytest.mark.parametrize(
    ('malformed', 'command'),
    [
        ({'type': 'prompt_answer', 'id': 'first', 'text': 'yes'}, 'prompt_answer'),
        ({'type': 'prompt_answer', 'text': 'yes'}, 'prompt_answer'),
        ({'type': 'select_variable'}, 'select_variable'),
        ({'type': 'set_running'}, 'set_running'),
        ({'type': 'select_captures', 'capture': 'first'}, 'select_captures'),
        ({'type': 'select_captures', 'capture': 0, 'loops': 3}, 'select_captures'),
        ({'type': 'edit'}, 'edit'),
        ({'type': 'edit', 'edits': [{'op': 'set'}]}, 'edit'),
        ({'type': 'edit', 'edits': 3}, 'edit'),
        ({'running': False}, None),
        (['set_running'], None),
    ],
)
def test_handle_message_answers_a_malformed_message_with_an_error(
    malformed, command, sweeps_copy, monkeypatch
):
    import asyncio

    from striqt.analysis.lib import yaml as spec_yaml

    state = server.SESSION
    configured = preview_session(looped_sweep(), available_variables=('spectrogram',))
    path = sweeps_copy / 'synthetic.yaml'
    socket = RecordingSocket()
    monkeypatch.setattr(state, 'spec_path', str(path))
    monkeypatch.setattr(state, 'provenance', spec_yaml.load_yaml_provenance(path))
    monkeypatch.setattr(state, 'open', configured.open)
    monkeypatch.setattr(state, 'applied_spec', configured.open.sweep)
    monkeypatch.setattr(state, 'selected_variable', 'spectrogram')
    monkeypatch.setattr(state, 'selected_capture', configured.selected_capture)
    monkeypatch.setattr(state, 'selected_loops', configured.selected_loops)
    monkeypatch.setattr(state, 'preview_enabled', True)
    monkeypatch.setattr(state, 'dataset', None)
    monkeypatch.setattr(server.CLIENTS, 'websockets', {socket})

    async def exchange():
        await server.handle_message(socket, malformed)
        await server.handle_message(socket, {'type': 'set_running', 'running': False})

    asyncio.run(exchange())

    refused, *after_refusal, paused = [json.loads(m) for m in socket.messages]
    assert refused['type'] == 'error'
    assert refused.get('command') == command
    assert [m['type'] for m in after_refusal] == ([] if command is None else ['state'])
    assert all(m['running'] is True for m in after_refusal)
    assert (paused['type'], paused['running']) == ('state', False)
    assert state.selected_variable == 'spectrogram'
    assert state.selected_capture == configured.selected_capture
    assert state.selected_loops == configured.selected_loops
