"""shared setup of the `striqt.cli.studio` tests: a looped single-tone sweep and a
session over it"""

from __future__ import annotations

import base64
import json
import logging
import struct
import threading

from synthetic_sources import SPECTROGRAM, TONE_OFFSETS, preset_sweep, tone_captures

import striqt.sensor as ss
from striqt.cli.studio import session
from striqt.sensor.specs import sequencing

SNR_LOOP = ss.specs.List(field='snr', values=(10.0, 20.0))


def looped_sweep(analysis=SPECTROGRAM):
    """return a single-tone sweep with a `Repeat` and the `snr` loop"""
    return preset_sweep(
        'single_tone',
        tone_captures(TONE_OFFSETS),
        analysis=analysis,
        loops=(ss.specs.Repeat(count=2), SNR_LOOP),
    )


def open_spec(sweep, **overrides) -> session.OpenSpec:
    """return the `OpenSpec` of `sweep` with no source, for tests without resources"""
    from striqt.figures.backend import PlotlyBackend

    fields = {
        'sweep': sweep,
        'action_spec': sweep,
        'choices': sequencing.plan_choices(sweep),
        'varying_fields': frozenset(),
        'sink_path': None,
        'available_variables': (),
        'variable_labels': {},
        'plotter': PlotlyBackend(session._default_plot_options().plotter),
        'data_select': {},
        'source_id': 'studio-test',
        'source_name': None,
    }
    fields.update(overrides)
    return session.OpenSpec(**fields)


def preview_session(sweep, **overrides) -> session.StudioSession:
    """return a session over `sweep` with the first entry of every choice selected"""
    state = session.StudioSession(open=open_spec(sweep, **overrides))
    session.select_first(state)
    return state


def recording_events(state, on_data=None):
    """return `SessionEvents` that record each mode change and each dataset of `state`,
    with the lists and the close event the events fill; `on_data` is called after
    each dataset is recorded"""
    modes = []
    datasets = []
    closed = threading.Event()

    def data_ready():
        datasets.append((state.mode, state.dataset))
        if on_data is not None:
            on_data()

    events = session.SessionEvents(
        state_changed=lambda: modes.append(state.mode),
        data_ready=data_ready,
        attach_logs=logging.NullHandler,
        detach_logs=lambda handler: None,
        closed=closed.set,
    )
    return events, modes, datasets, closed


class HookedStop(threading.Event):
    """an Event with a `wait` that calls ``on_wait(self)`` and returns without
    blocking"""

    def __init__(self, on_wait):
        super().__init__()
        self.on_wait = on_wait
        self.waits = 0

    def wait(self, timeout=None):
        self.waits += 1
        self.on_wait(self)
        return self.is_set()


def _reject_constant(token):
    raise AssertionError(f'{token} is not strict JSON')


def _map_specs(node, convert):
    """apply `convert` to the ``bdata`` of every typed array spec under `node`."""
    for value in node if isinstance(node, list) else node.values():
        if isinstance(value, dict) and 'dtype' in value and 'bdata' in value:
            value['bdata'] = convert(value['bdata'])
        elif isinstance(value, (dict, list)):
            _map_specs(value, convert)
    return node


def _widen_float16(node):
    """change every ``f2`` typed array spec under `node` to ``f4``, in place."""
    import numpy as np

    for value in node if isinstance(node, list) else node.values():
        if isinstance(value, dict) and 'dtype' in value and 'bdata' in value:
            if value['dtype'] == 'f2':
                half = np.frombuffer(value['bdata'], dtype='<f2')
                value.update(dtype='f4', bdata=half.astype('<f4').tobytes())
        elif isinstance(value, (dict, list)):
            _widen_float16(value)
    return node


def decode_frame(payload: bytes, *, widen: bool = True) -> dict:
    """return the message in the payload of a binary frame, with the bytes of each
    array as the ``bdata`` of its typed array spec.

    With `widen`, an ``f2`` spec is changed to ``f4`` as in ``static/frames.js``.

    The function asserts 4 properties of the payload:

    - the header is strict JSON;
    - the padding bytes are zero;
    - each array starts at a multiple of 8 bytes;
    - each array ends inside the payload.
    """
    (length,) = struct.unpack_from('<I', payload)
    message = json.loads(payload[4 : 4 + length], parse_constant=_reject_constant)
    start = -(-(4 + length) // 8) * 8
    assert not any(payload[4 + length : start])
    arrays = []
    for offset, nbytes in message.pop('buffers'):
        assert offset % 8 == 0
        assert start + offset + nbytes <= len(payload)
        arrays.append(bytes(payload[start + offset : start + offset + nbytes]))
    message = _map_specs(message, arrays.__getitem__)
    return _widen_float16(message) if widen else message


def figure_with_array_bytes(fig) -> dict:
    """return ``json.loads(fig.to_json())`` with each ``bdata`` decoded to bytes."""
    return _map_specs(json.loads(fig.to_json()), base64.b64decode)
