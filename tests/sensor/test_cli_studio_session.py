"""striqt.cli.studio.session: the analysis and capture selections of the preview, the
operator prompts, and the validation of the spec files
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import pytest
from studio_helpers import (
    SNR_LOOP,
    HookedStop,
    looped_sweep,
    preview_session,
    recording_events,
)
from synthetic_sources import ANALYSIS, BINDINGS, TONE_OFFSETS, LiveStreamSource

from striqt.cli.studio import session
from striqt.sensor.specs import sequencing

# %% select_displayed


def test_select_displayed_narrows_to_the_selected_variable():
    state = session.StudioSession(selected_variable='iq_waveform')
    narrowed = session.select_displayed(state, ANALYSIS)
    assert type(narrowed) is type(ANALYSIS)
    assert list(narrowed.to_dict()) == ['iq_waveform']
    assert narrowed.iq_waveform == ANALYSIS.iq_waveform


def test_select_displayed_passes_an_unknown_selection_through():
    state = session.StudioSession(selected_variable='spectrogram')
    assert session.select_displayed(state, ANALYSIS) is ANALYSIS


# %% selected_captures


def test_select_first_picks_the_first_entry_and_loop_value():
    state = preview_session(looped_sweep())
    assert state.selected_capture == 0
    assert state.selected_loops == {'snr': SNR_LOOP.values[0]}


def test_selected_captures_follows_the_selection_at_the_next_item():
    sweep = looped_sweep()
    state = preview_session(sweep)
    (first,) = sequencing.select_plan(
        sweep, capture=0, loops={'snr': SNR_LOOP.values[0]}
    )
    items = session.selected_captures(state)

    assert next(items) == first
    assert next(items) == first

    state.selected_capture = None
    state.selected_loops = {}
    plan = sequencing.loop_captures(sweep)
    assert next(items) in plan
    assert len({next(items) for _ in range(len(plan))}) > 1

    state.selected_capture = 2
    only_third = sequencing.select_plan(sweep, capture=2)
    assert len(only_third) == len(SNR_LOOP.values)
    assert next(items) in only_third

    state.stop.set()
    with pytest.raises(StopIteration):
        next(items)


def test_selected_captures_ends_when_a_command_is_queued():
    state = preview_session(looped_sweep())
    items = session.selected_captures(state)
    next(items)
    state.commands.put(session.StartRun())
    with pytest.raises(StopIteration):
        next(items)


def test_selected_captures_waits_while_not_running():
    """a paused generator polls `stop` and yields nothing until `running` is set"""
    sweep = looped_sweep()
    state = preview_session(sweep)
    state.stop = HookedStop(lambda stop: setattr(state, 'preview_enabled', True))
    items = session.selected_captures(state)
    first = next(items)
    assert state.stop.waits == 0

    state.preview_enabled = False
    assert next(items) == first
    assert state.stop.waits == 1
    state.stop.set()


def test_selected_captures_waits_through_an_empty_selection():
    sweep = looped_sweep()
    state = preview_session(sweep)
    state.selected_loops = {'snr': 5}
    state.stop = HookedStop(threading.Event.set)
    assert list(session.selected_captures(state)) == []
    assert state.stop.waits == 1


# %% apply_capture_selection


def test_apply_capture_selection_clamps_indexes_to_the_choices():
    state = preview_session(looped_sweep())
    session.apply_capture_selection(state, {'capture': 99, 'loops': [-3]})
    assert state.selected_capture == len(TONE_OFFSETS) - 1
    assert state.selected_loops == {'snr': SNR_LOOP.values[0]}


# %% operator prompts


def test_ask_operator_blocks_until_the_answer_arrives():
    state = session.StudioSession(mode='running')
    events, changes, _, _ = recording_events(state)
    answers = []

    def ask():
        answers.append(session.ask_operator(state, events, 'enable the diode'))

    thread = threading.Thread(target=ask)
    thread.start()
    for _ in range(100):
        if state.prompt is not None:
            break
        threading.Event().wait(0.01)
    assert state.prompt is not None
    assert state.mode == 'prompting'
    assert state.prompt.text == 'enable the diode'

    assert not session.answer_prompt(state, state.prompt.id + 1, 'wrong id')
    assert session.answer_prompt(state, state.prompt.id, 'y')
    thread.join(5)
    assert answers == ['y']
    assert state.prompt is None
    assert state.mode == 'running'
    assert changes == ['prompting', 'running']


def test_ask_operator_raises_when_the_run_stops():
    state = session.StudioSession(mode='running', run=session.RunState(count=1))
    events, _, _, _ = recording_events(state)
    state.run.stop.set()
    with pytest.raises(EOFError):
        session.ask_operator(state, events, 'confirm')
    assert state.prompt is None


# %% validation


def test_revalidate_reports_the_path_of_a_bad_value(sweeps_copy):
    path = sweeps_copy / 'synthetic.yaml'
    state = session.StudioSession(spec_path=str(path))

    session.revalidate(state)
    assert state.validation_errors == []
    assert state.edited_spec is not None

    text = path.read_text().replace('duration: 2e-3 # s', 'duration: -1 # s', 1)
    path.write_text(text)
    session.revalidate(state)
    assert state.edited_spec is None
    paths = [error['path'] for error in state.validation_errors]
    assert paths == ['/analysis/spectrogram', '/captures/0']


EXTENSION_SPEC = """
binding: single_tone
extensions:
  import_path: {import_path}
  import_name: studio_ext
source:
  master_clock_rate: 125e6
  num_rx_ports: 2
captures:
  - port: 0
    duration: 1e-3
    sample_rate: 1e6
"""


@pytest.mark.parametrize('change', ['directory', 'source_file'])
def test_revalidate_rejects_a_changed_extension_without_a_reload(
    write_yaml, isolated_extension_import, change
):
    import sys

    module = write_yaml('a/ext/studio_ext.py', "MARKER = 'a'\n")
    write_yaml('b/ext/studio_ext.py', "MARKER = 'b'\n")
    path = write_yaml('a/sub/spec.yaml', EXTENSION_SPEC.format(import_path='../ext'))
    state = session.StudioSession(spec_path=str(path))

    session.revalidate(state)
    session.revalidate(state)
    assert state.validation_errors == []
    assert state.edited_spec is not None

    if change == 'directory':
        path.write_text(EXTENSION_SPEC.format(import_path='../../b/ext'))
    else:
        module.write_text("MARKER = 'edited'\n")
    session.revalidate(state)

    assert state.edited_spec is None
    (error,) = state.validation_errors
    assert error['path'] == '/extensions'
    assert sys.modules['studio_ext'].MARKER == 'a'


def test_revalidate_reports_every_bad_value(sweeps_copy):
    path = sweeps_copy / 'synthetic.yaml'
    state = session.StudioSession(spec_path=str(path))

    text = path.read_text().replace('duration: 2e-3 # s', 'duration: abc # s', 1)
    path.write_text(text + 'bogus_section: 1\n')
    session.revalidate(state)
    assert state.edited_spec is None
    paths = [error['path'] for error in state.validation_errors]
    assert paths == ['/captures/0/duration', '/bogus_section']


# %% error_pointer

# each case is the `loc` of a line error, the validated tree, and the JSON pointer
# (RFC 6901 §3: `~` is written `~0` and `/` is written `~1` in a reference token)
ERROR_POINTERS: dict[str, tuple[tuple[Any, ...], Any, str]] = {
    'field_at_a_list_index': (
        ('captures', 1, 'duration'),
        {'captures': [{'duration': 1}, {'duration': -1}]},
        '/captures/1/duration',
    ),
    'field_at_a_mapping_key': (
        ('by_source', 'bench', 'captures', 0, 'gain'),
        {'by_source': {'bench': {'captures': [{'gain': 'x'}]}}},
        '/by_source/bench/captures/0/gain',
    ),
    'mapping_key_with_reserved_characters': (
        ('by_source', 'rack/1~a', 'gain'),
        {'by_source': {'rack/1~a': {'gain': 'x'}}},
        '/by_source/rack~11~0a/gain',
    ),
    'unknown_field_at_the_root': (
        ('bogus_section',),
        {'captures': [], 'bogus_section': 1},
        '/bogus_section',
    ),
    'tag_of_a_tagged_union': (
        ('loops', 0, 'range', 'start'),
        {'loops': [{'kind': 'range', 'field': 'gain', 'start': 'x'}]},
        '/loops/0/start',
    ),
    'union_member_before_an_index': (
        ('captures', 0, 'gain', 'tuple[float, ...]', 1),
        {'captures': [{'gain': [0, 'x']}]},
        '/captures/0/gain/1',
    ),
    'union_member_at_a_mapping': (
        ('captures', 0, 'gain', 'float'),
        {'captures': [{'gain': {'a': 1}}]},
        '/captures/0/gain',
    ),
    'union_member_at_a_scalar': (
        ('captures', 0, 'gain', 'float'),
        {'captures': [{'gain': 'x'}]},
        '/captures/0/gain',
    ),
    'index_beyond_the_list': (
        ('captures', 3, 'duration'),
        {'captures': [{'duration': 1}]},
        '/captures',
    ),
    'root': ((), {'captures': []}, ''),
    'no_tree': (('loops', 0, 'range', 'a/b'), None, '/loops/0/range/a~1b'),
}


@pytest.mark.parametrize('case', list(ERROR_POINTERS), ids=list(ERROR_POINTERS))
def test_error_pointer_keeps_the_parts_that_address_the_tree(case: str) -> None:
    loc, tree, pointer = ERROR_POINTERS[case]
    assert session.error_pointer(loc, tree) == pointer


def test_error_pointer_keeps_the_name_of_a_missing_field() -> None:
    loc = ('source', 'master_clock_rate')
    tree = {'source': {'num_rx_ports': 2}}

    assert session.error_pointer(loc, tree, missing=True) == '/source/master_clock_rate'
    assert session.error_pointer(loc, tree) == '/source'


# %% the worker thread


@pytest.mark.parametrize('live_stream', [True, False], ids=['live', 'not_live'])
def test_worker_previews_a_burst_under_on_gap_except_with_a_slow_consumer(
    live_stream, monkeypatch
):
    """check that the preview continues when each dataset callback takes 50 ms"""
    import time

    import striqt.sensor as ss

    if live_stream:
        monkeypatch.setattr(
            BINDINGS['single_tone'].implementation, 'source_cls', LiveStreamSource
        )
    base = looped_sweep()
    bursts = ss.specs.BurstOptions(buffers=1, on_gap='except')
    spec = base.replace(
        source=base.source.replace(bursts=bursts),
        captures=tuple(c.replace(burst=4) for c in base.captures),
    )
    state = session.StudioSession(applied_spec=spec)
    events, _modes, datasets, closed = recording_events(state, lambda: time.sleep(0.05))
    source_logger = logging.getLogger(session.SOURCE_LOGGER)

    thread = session.start(state, events)
    try:
        wait_for(lambda: len(datasets) >= 6, what='6 preview datasets')
        assert state.mode == 'preview'
        assert thread.is_alive()
        if live_stream:
            # `derive_preview_sweep` sets ``on_gap='skip'``, so `acquire_burst` skips
            # the put of a segment while the acquisition queue is full
            wait_for(lambda: state.dropped.count > 0, what='a dropped segment')
        assert state.dropped in source_logger.handlers
        state.commands.put(session.Close())
        wait_for(closed.is_set, what='the close')
    finally:
        state.stop.set()
        thread.join(60)
    assert not thread.is_alive()
    assert state.dropped not in source_logger.handlers
    if not live_stream:
        assert state.dropped.count == 0


def wait_for(condition, timeout=60.0, what='the condition'):
    """block until `condition()` is true, failing after `timeout` s"""
    import time

    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail(f'{what} did not hold within {timeout} s')
        time.sleep(0.02)


def test_worker_previews_runs_and_applies_in_turn(tmp_path):
    """the worker opens the looped sweep, previews, writes one store for a run, ends a
    second run after two acquisitions, reopens for an applied spec with one
    capture, and ends on Close"""
    import striqt.sensor as ss

    base = looped_sweep()
    spec = base.replace(sink=base.sink.replace(path=str(tmp_path / 'out' / 'run')))
    state = session.StudioSession(applied_spec=spec)
    stop_after_two = []

    def stop_second_run():
        # the captures are 2 ms long, so the stop is set from the data callback
        run = state.run
        if stop_after_two and run is stop_after_two[0] and run.acquired >= 2:
            run.stop.set()

    events, modes, datasets, closed = recording_events(state, stop_second_run)

    thread = session.start(state, events)
    try:
        wait_for(lambda: state.mode == 'preview', what='the preview')
        wait_for(lambda: len(datasets) >= 1, what='the first preview dataset')
        opened = state.open
        assert opened is not None
        assert opened.sink_path is not None
        assert opened.sink_path.endswith('.zarr')
        # the two entries differ in the tone offset; snr is looped and equal
        assert opened.varying_fields == {'frequency_offset'}
        assert len(opened.choices.captures) == len(spec.captures)
        # the preview analyzes the displayed variable only
        assert datasets[0][0] == 'preview'
        assert list(datasets[0][1].delayed) == [state.selected_variable]

        state.commands.put(session.StartRun())
        wait_for(lambda: state.run is not None and state.run.finished is not None)
        run = state.run
        assert run.error is None, run.error
        assert run.count == ss.specs.sequencing.count_acquisitions(spec)
        assert run.acquired == run.count
        assert len(list((tmp_path / 'out').glob('*.zarr'))) == 1
        # the run analyzes the whole group
        run_sets = [set(dd.delayed) for mode, dd in datasets if mode == 'running']
        assert len(run_sets) == run.count
        assert run_sets[-1] == set(spec.analysis.to_dict())
        wait_for(lambda: state.mode == 'preview', what='the preview after the run')

        # a second run, stopped after two acquisitions, overwrites the store
        state.commands.put(session.StartRun(overwrite=True))
        wait_for(lambda: state.run is not run and state.run is not None)
        second = state.run
        stop_after_two.append(second)
        wait_for(lambda: second.finished is not None, what='the stopped run')
        assert second.error is None
        assert 2 <= second.acquired < second.count
        assert len(list((tmp_path / 'out').glob('*.zarr'))) == 1
        wait_for(lambda: state.mode == 'preview', what='the preview after the stop')

        one_capture = spec.replace(captures=spec.captures[:1])
        state.commands.put(session.Apply(one_capture))
        wait_for(
            lambda: state.applied_spec is one_capture and state.mode == 'preview',
            what='the applied spec',
        )
        assert len(state.open.choices.captures) == 1

        state.commands.put(session.Close())
        wait_for(closed.is_set, what='the close')
    finally:
        state.stop.set()
        thread.join(60)
    assert not thread.is_alive()
    assert state.mode == 'closed'
    assert modes[:3] == ['opening', 'idle', 'preview']
    assert 'running' in modes


def test_configure_and_run_use_the_source_entry_of_the_open_source(sweeps_copy):
    import striqt.analysis as sa
    import striqt.sensor as ss

    path = sweeps_copy / 'site' / 'site-captures.yaml'
    spec = ss.read_yaml_spec(path)
    radio_id = '48b02d17a587'
    entry = spec.by_source[radio_id].captures
    state = session.StudioSession(spec_path=str(path))
    events, _, _, _ = recording_events(state)

    with ss.open_resources(ss.specs.action.null_sink(spec), path) as resources:
        session.configure(state, spec, None, resources)
        opened = state.open
        assert state.applied_spec is spec
        assert opened.action_spec.captures == entry
        assert opened.action_spec.sink == spec.sink
        assert len(opened.choices.captures) == len(entry)
        assert {'center_frequency', 'port'} <= opened.varying_fields
        assert radio_id in opened.sink_path

        session.run_sweep(state, resources, events, session.StartRun())

    run = state.run
    assert run.error is None, run.error
    assert (run.count, run.per_sweep, run.acquired) == (2, 2, 2)
    (store,) = (sweeps_copy / 'outputs' / radio_id).glob('*.zarr.zip')
    ds = sa.load(store)
    assert ds.center_frequency.values.tolist() == [c.center_frequency for c in entry]


def test_configure_reads_the_plot_hint_of_the_sweep(sweeps_copy):
    import yaml

    import striqt.sensor as ss

    path = sweeps_copy / 'synthetic.yaml'
    hint = yaml.safe_load((sweeps_copy / 'fragments/plot/synthetic.yaml').read_text())
    spec = ss.read_yaml_spec(path)
    state = session.StudioSession(spec_path=str(path))

    with ss.open_resources(ss.specs.action.null_sink(spec), path) as resources:
        session.configure(state, spec, None, resources)

    opened = state.open
    assert hint['data']['select'] == {'spectrogram_time': 'slice(0, 2e-3)'}
    assert opened.data_select == {'spectrogram_time': slice(0, 2e-3)}
    plotter = opened.plotter.opts.to_dict()
    assert {name: plotter[name] for name in hint['plotter']} == hint['plotter']


def test_configure_of_a_sweep_without_a_plot_hint_selects_the_whole_capture(
    sweeps_copy,
):
    import striqt.sensor as ss

    path = sweeps_copy / 'synthetic.yaml'
    spec = ss.read_yaml_spec(path).replace(plot_hint=None)
    state = session.StudioSession(spec_path=str(path))

    with ss.open_resources(ss.specs.action.null_sink(spec), path) as resources:
        session.configure(state, spec, None, resources)

    assert state.open.data_select == {}


def test_failed_apply_keeps_the_previous_spec(monkeypatch):
    """an applied spec that does not open is recorded as `apply_error` and the worker
    reopens the previous spec"""
    import striqt.sensor as ss

    spec = looped_sweep()
    bad = spec.replace(captures=spec.captures[:1])
    state = session.StudioSession(applied_spec=spec, applied_tree={'spec': 'old'})
    opened = []
    real_open = ss.open_resources

    def open_resources(target, *args, **kwargs):
        opened.append(target)
        if target.captures == bad.captures:
            raise RuntimeError('the radio is unplugged')
        return real_open(target, *args, **kwargs)

    monkeypatch.setattr(session.ss, 'open_resources', open_resources)
    events, _, _, _ = recording_events(state)
    thread = session.start(state, events)
    try:
        wait_for(lambda: state.mode == 'preview')
        state.commands.put(session.Apply(bad, {'spec': 'new'}))
        wait_for(lambda: state.apply_error is not None, what='the apply error')
        wait_for(lambda: state.mode == 'preview', what='the preview after the failure')
        assert 'the radio is unplugged' in state.apply_error
        assert state.applied_spec is spec
        assert state.applied_tree == {'spec': 'old'}
        assert len(opened) == 3
        assert thread.is_alive()
    finally:
        state.stop.set()
        thread.join(60)


def failing_opens(monkeypatch, failures):
    """replace `open_resources` in `session` by a function that fails on chosen calls.

    Args:
        failures: the indexes of the calls that raise `OSError`

    Returns:
        the list that receives the spec of each call
    """
    import striqt.sensor as ss

    opened = []
    real_open = ss.open_resources

    def open_resources(target, *args, **kwargs):
        opened.append(target)
        if len(opened) - 1 in failures:
            raise OSError('the radio is unplugged')
        return real_open(target, *args, **kwargs)

    monkeypatch.setattr(session.ss, 'open_resources', open_resources)
    return opened


@pytest.mark.parametrize('recovery', ['reopen', 'apply'])
def test_a_failed_first_open_waits_in_the_error_mode_for_a_command(
    recovery, monkeypatch
):
    from striqt.cli.studio import server

    spec = looped_sweep()
    one_capture = spec.replace(captures=spec.captures[:1])
    state = session.StudioSession(applied_spec=spec)
    opened = failing_opens(monkeypatch, failures={0})
    events, modes, datasets, closed = recording_events(state)

    thread = session.start(state, events)
    try:
        wait_for(lambda: state.mode == 'error', what='the error mode')
        assert modes == ['opening', 'error']
        assert thread.is_alive()
        assert not closed.is_set()
        assert state.open is None
        assert isinstance(state.radio_error, str)
        assert state.apply_error is None
        radio = server.state_message(state)['radio']
        assert radio['status'] == 'error'
        assert radio['error'] == state.radio_error
        assert (radio['source_id'], radio['source_name']) == (None, None)

        # a run does not start while the source is closed
        state.commands.put(session.StartRun())
        if recovery == 'reopen':
            state.commands.put(session.Reopen())
            expected = spec
        else:
            state.commands.put(session.Apply(one_capture))
            expected = one_capture
        wait_for(lambda: len(datasets) >= 1, what='a preview dataset')
        assert state.mode == 'preview'
        assert state.run is None
        assert state.applied_spec is expected
        assert state.radio_error is None
        assert len(opened) == 2
        radio = server.state_message(state)['radio']
        assert (radio['status'], radio['error']) == ('open', None)
        assert radio['source_id'] == state.open.source_id
        assert isinstance(radio['source_id'], str)
        assert not closed.is_set()
    finally:
        state.stop.set()
        thread.join(60)
    assert closed.is_set()


def test_a_failed_reopen_of_the_previous_spec_waits_in_the_error_mode(monkeypatch):
    # calls 1 and 2 of `open_resources` are the open of `other` and the reopen of
    # `spec`
    spec = looped_sweep()
    other = spec.replace(captures=spec.captures[:1])
    state = session.StudioSession(applied_spec=spec)
    opened = failing_opens(monkeypatch, failures={1, 2})
    events, _, _, closed = recording_events(state)

    thread = session.start(state, events)
    try:
        wait_for(lambda: state.mode == 'preview', what='the first preview')
        state.commands.put(session.Apply(other))
        wait_for(lambda: state.mode == 'error', what='the error mode')
        assert state.apply_error is not None
        assert state.radio_error is not None
        assert state.open is None
        assert thread.is_alive()
        assert not closed.is_set()

        state.commands.put(session.Reopen())
        wait_for(lambda: state.mode == 'preview', what='the preview after the reopen')
        assert state.applied_spec is spec
        assert [target.captures for target in opened] == [
            spec.captures,
            other.captures,
            spec.captures,
            spec.captures,
        ]
    finally:
        state.stop.set()
        thread.join(60)


def test_an_exception_in_the_preview_closes_the_source_and_waits(monkeypatch):
    spec = looped_sweep()
    state = session.StudioSession(applied_spec=spec)
    opened = failing_opens(monkeypatch, failures=set())
    run_preview = session.run_preview
    previews = []
    closes = []

    def failing_preview(state, resources, events):
        previews.append(resources)
        if len(previews) == 1:
            close = resources['source'].close
            monkeypatch.setattr(
                resources['source'], 'close', lambda: (closes.append(1), close())[1]
            )
            raise OSError('the stream stopped')
        run_preview(state, resources, events)

    monkeypatch.setattr(session, 'run_preview', failing_preview)
    events, _, datasets, closed = recording_events(state)

    thread = session.start(state, events)
    try:
        wait_for(lambda: state.mode == 'error', what='the error mode')
        assert thread.is_alive()
        assert not closed.is_set()
        assert closes == [1]
        assert isinstance(state.radio_error, str)
        assert state.dropped not in logging.getLogger(session.SOURCE_LOGGER).handlers

        state.commands.put(session.Reopen())
        wait_for(lambda: len(datasets) >= 1, what='a preview dataset')
        assert state.mode == 'preview'
        assert len(opened) == 2
    finally:
        state.stop.set()
        thread.join(60)


# %% DroppedSegmentCounter


def test_dropped_segment_counter_sums_the_field_until_it_is_taken():
    from striqt.sensor.lib import util

    counter = session.DroppedSegmentCounter()
    logger = logging.getLogger(session.SOURCE_LOGGER)
    logger.addHandler(counter)
    try:
        util.log_record('source', logging.WARNING, 'burst', dropped_segments=2)
        util.log_record('source', logging.WARNING, 'burst', dropped_segments=3)
        util.log_record('source', logging.WARNING, 'retry', retry_count=4)
        logger.warning('no field')
    finally:
        logger.removeHandler(counter)

    assert counter.take() == 5
    assert counter.take() == 0


# %% reverting a section


def test_changed_sections_and_revert_edits(sweeps_copy):
    from striqt.analysis.lib import yaml as spec_yaml

    path = sweeps_copy / 'synthetic.yaml'
    state = session.StudioSession(spec_path=str(path))
    state.provenance = spec_yaml.load_yaml_provenance(path)
    state.applied_tree = spec_yaml.load_yaml_provenance(path).tree
    assert session.changed_sections(state) == []

    spec_yaml.apply_yaml_edits(
        state.provenance,
        [
            spec_yaml.YAMLEdit('/captures/0/snr', 'set', '70'),
            spec_yaml.YAMLEdit('/loops/0/count', 'set', '3'),
        ],
    )
    state.provenance = spec_yaml.load_yaml_provenance(path)
    assert session.changed_sections(state) == ['captures', 'loops']

    edits = session.revert_edits(state, 'captures')
    assert [(e.pointer, e.op, e.value_text) for e in edits] == [
        ('/captures/0/snr', 'set', '80')
    ]
    spec_yaml.apply_yaml_edits(state.provenance, edits)
    state.provenance = spec_yaml.load_yaml_provenance(path)
    assert session.changed_sections(state) == ['loops']
    with pytest.raises(KeyError):
        session.revert_edits(state, 'nonexistent')
    with pytest.raises(KeyError):
        # a tree without `by_source` has no `sensor` of a source to restore
        session.revert_edits(state, 'sensor')


RADIO_ID = '48b02d17a587'


def site_session(sweeps_copy):
    """return a session with the deployed site sweep applied from `sweeps_copy`."""
    from striqt.analysis.lib import yaml as spec_yaml

    path = sweeps_copy / 'site' / 'site-captures.yaml'
    state = session.StudioSession(spec_path=str(path))
    session.revalidate(state)
    assert state.validation_errors == []
    state.applied_spec = state.edited_spec
    state.applied_tree = spec_yaml.load_yaml_provenance(path).tree
    return state


def test_revalidate_decodes_the_deployed_class_of_a_file_with_source_entries(
    sweeps_copy,
):
    import striqt.sensor as ss

    state = site_session(sweeps_copy)
    spec = session.current_spec(state)

    assert isinstance(spec, ss.specs.DeployedCapturePlan)
    assert type(spec) is ss.specs.deployed(type(spec).plan_cls)
    names = [s['name'] for s in session.spec_schema_json(state)['sections']]
    assert 'by_source' not in names
    assert set(session.ENTRY_SECTIONS) <= set(names)


def test_changed_sections_names_the_entry_fields_edited_under_by_source(sweeps_copy):
    from striqt.analysis.lib import yaml as spec_yaml

    state = site_session(sweeps_copy)
    assert session.changed_sections(state) == []

    spec_yaml.apply_yaml_edits(
        state.provenance,
        [
            spec_yaml.YAMLEdit(f'/by_source/{RADIO_ID}/captures/1/gain', 'set', '-5'),
            spec_yaml.YAMLEdit('/by_source/bench-jetson/captures/0/gain', 'set', '-5'),
            spec_yaml.YAMLEdit('/by_source/bench-jetson/sensor', 'set', '{}'),
            spec_yaml.YAMLEdit(f'/by_source/{RADIO_ID}/ports/0', 'delete', None),
            spec_yaml.YAMLEdit('/loops/0/count', 'set', '3'),
        ],
    )
    session.revalidate(state)
    # the names from `by_source` are at the position of that key, before `loops`
    assert session.changed_sections(state) == ['captures', 'ports', 'sensor', 'loops']

    edits = session.revert_edits(state, 'captures')
    assert sorted((e.pointer, e.op, e.value_text) for e in edits) == [
        (f'/by_source/{RADIO_ID}/captures/1/gain', 'set', '0'),
        ('/by_source/bench-jetson/captures/0/gain', 'set', '-10'),
    ]
    spec_yaml.apply_yaml_edits(state.provenance, edits)
    session.revalidate(state)
    assert session.changed_sections(state) == ['ports', 'sensor', 'loops']

    for section in ('ports', 'sensor', 'loops'):
        spec_yaml.apply_yaml_edits(
            state.provenance, session.revert_edits(state, section)
        )
        session.revalidate(state)
    assert session.changed_sections(state) == []
    assert state.provenance.tree == state.applied_tree
    assert state.edited_spec == state.applied_spec


def test_changed_sections_names_by_source_for_a_key_in_one_tree(sweeps_copy):
    from striqt.analysis.lib import yaml as spec_yaml

    state = site_session(sweeps_copy)
    spec_yaml.apply_yaml_edits(
        state.provenance,
        [spec_yaml.YAMLEdit('/by_source/bench-jetson', 'delete', None)],
    )
    session.revalidate(state)

    assert session.changed_sections(state) == ['by_source']
    assert session.revert_edits(state, 'captures') == []
    spec_yaml.apply_yaml_edits(
        state.provenance, session.revert_edits(state, 'by_source')
    )
    session.revalidate(state)
    assert session.changed_sections(state) == []
    assert state.edited_spec == state.applied_spec
