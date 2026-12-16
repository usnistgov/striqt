"""striqt.sensor.lib.resources: the open_resources lifecycle"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import fake_soapy
import pytest
from conftest import FAKE_SOAPY_SPEC, assert_source_released
from sweep_strategies import RECORDING_SOURCE, RecordingSource, make_cellular_sweep
from synthetic_sources import (
    SCALE_ONLY,
    preset_capture,
    preset_sweep,
    tone_captures,
    tone_sweep,
)

import striqt.sensor as ss
from striqt.analysis.specs.helpers import SpecValidationError

OFFSETS = (1e6, 2e6)


# %% working directory


def test_cwd_is_unchanged_without_a_spec_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with ss.open_resources(tone_sweep(OFFSETS), None):
        assert Path.cwd().resolve() == tmp_path.resolve()


def test_cwd_follows_the_spec_directory_until_exit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec_dir = tmp_path / 'sub'
    spec_dir.mkdir()
    with ss.open_resources(tone_sweep(OFFSETS), spec_dir / 'sweep.yaml'):
        assert Path.cwd().resolve() == spec_dir.resolve()
    assert Path.cwd().resolve() == tmp_path.resolve()


def test_cwd_is_restored_when_a_resource_fails_to_open(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec_dir = tmp_path / 'sub'
    spec_dir.mkdir()

    def fail(self, fmt):
        raise RuntimeError('simulated sink failure')

    monkeypatch.setattr(ss.lib.actions.SweepRunner, 'open_sink', fail)
    with (
        pytest.raises(RuntimeError, match='simulated sink failure'),
        ss.open_resources(tone_sweep(OFFSETS), spec_dir / 'sweep.yaml'),
    ):
        pass
    assert Path.cwd().resolve() == tmp_path.resolve()


# %% test_only


class BindingPeripherals(ss.peripherals.NoPeripherals):
    def open(self):
        raise RuntimeError("the binding's peripherals were opened")


def test_test_only_substitutes_no_peripherals(monkeypatch):
    """`test_only` substitutes the no-op `NoPeripherals` for the peripherals of the
    binding"""
    sweep = tone_sweep(OFFSETS)
    binding = ss.lib.bindings.get_controller(sweep).sensor
    monkeypatch.setattr(binding, 'peripherals_cls', BindingPeripherals)
    with ss.open_resources(sweep, None, test_only=True) as res:
        assert type(res['peripherals']) is ss.peripherals.NoPeripherals


# %% the sweep derived by an action


def test_the_sweep_derived_by_an_action_opens_with_the_controller_of_the_action():
    spec = make_cellular_sweep()
    sweep = ss.lib.actions.registry.lookup(spec)(spec).sweep
    with ss.open_resources(sweep, None, test_only=True) as res:
        assert res['sweep_spec'] is sweep
        assert isinstance(res['source'], type(spec).controller)


# %% sink failure


class FailingInitSink(ss.sinks.NoSink):
    def __init__(self, *args, **kws):
        raise RuntimeError('simulated sink failure')


class FailingOpenSink(ss.sinks.NoSink):
    def open(self):
        raise RuntimeError('simulated sink failure')


@pytest.mark.parametrize(
    'cls', [FailingInitSink, FailingOpenSink], ids=['init', 'open']
)
def test_sink_failure_surfaces_and_closes_the_source(cls, isolated_lookup, monkeypatch):
    """a sink that fails in `open_sink` of the runner or on entry propagates out of
    `open_resources`. The source opened in parallel is released."""
    monkeypatch.setattr(
        ss.lib.actions.SweepRunner, 'open_sink', lambda self, fmt: cls(self.sweep)
    )
    sweep = tone_sweep(OFFSETS)

    with (
        pytest.raises(RuntimeError, match='simulated sink failure'),
        ss.open_resources(sweep, None),
    ):
        pass

    assert_source_released(isolated_lookup, sweep)


# %% calibration


def test_calibration_is_loaded_from_the_source_spec(fake_soapy_ext, calibration_nc):
    import xarray as xr

    spec = ss.read_yaml_spec(FAKE_SOAPY_SPEC)
    spec = spec.replace(
        source=spec.source.replace(calibration=calibration_nc),
        sink=spec.sink.replace(path=None),
    )
    with ss.open_resources(spec, None) as res:
        assert res['calibration'].equals(xr.load_dataset(calibration_nc))


# %% log file


def test_log_path_installs_a_file_handler_at_the_log_level(tmp_path):
    """a sink with `log_path` installs a file handler for that path on the ``striqt``
    logger at the `log_level` of the sink"""
    log_path = tmp_path / 'logs' / 'sweep.log'
    sweep = tone_sweep(OFFSETS)
    sink = sweep.sink.replace(log_path=str(log_path), log_level='warning')
    sweep = sweep.replace(sink=sink)

    with ss.open_resources(sweep, None):
        handlers = [
            h
            for h in logging.getLogger('striqt').handlers
            if getattr(h, 'baseFilename', None) == str(log_path)
        ]

    assert len(handlers) == 1
    assert handlers[0].level == logging.WARNING
    assert log_path.exists()


# %% resident_bytes_bound


def two_port_sweep(buffers: int):
    """return a sweep of 2 scale-only 2-port captures of 1 ms and 2 ms with `buffers`
    acquisitions queued ahead of analysis"""
    captures = (
        preset_capture('single_tone', **SCALE_ONLY),
        preset_capture('single_tone', **{**SCALE_ONLY, 'duration': 2e-3}),
    )
    sweep = preset_sweep('single_tone', captures)
    bursts = sweep.source.bursts.replace(buffers=buffers)
    return sweep.replace(source=sweep.source.replace(bursts=bursts))


def test_resident_bytes_bound_counts_queued_analyzed_and_written_segments():
    """`buffers + 2` copies of the largest read: 2 ports of complex64 over the
    record of the 2 ms capture and its correction overlaps"""
    buffers = 3
    sweep = two_port_sweep(buffers)
    longest = sweep.captures[1]
    overlaps = ss.lib.compute.get_correction_overlaps(
        longest, sweep.source, sweep.analysis
    )
    samples = round(longest.sample_rate * longest.duration) + sum(overlaps)
    expected = (buffers + 2) * 2 * 8 * samples

    assert ss.lib.resources.resident_bytes_bound(sweep, None) == expected
    one = ss.lib.resources.resident_bytes_bound(two_port_sweep(1), None)
    assert one == 3 * 2 * 8 * samples


def test_resident_bytes_bound_includes_the_holdoff_of_a_first_segment():
    """a strobe pads the read of a first segment by 2 strobe periods per port"""
    buffers = 1
    strobe = 0.25e-3
    sweep = two_port_sweep(buffers)
    strobed = sweep.replace(source=sweep.source.replace(trigger_strobe=strobe))
    longest = sweep.captures[1]
    fs = ss.lib.compute.design_resampler(longest, sweep.source.master_clock_rate)[
        'fs_sdr'
    ]
    pad = math.ceil(fs * 2 * strobe)
    plain = ss.lib.resources.resident_bytes_bound(sweep, None)
    assert (
        ss.lib.resources.resident_bytes_bound(strobed, None) == plain + 3 * 2 * 8 * pad
    )


def test_open_resources_logs_the_resident_bound_once(caplog):
    sweep = two_port_sweep(2)
    bound = ss.lib.resources.resident_bytes_bound(sweep, None)
    with (
        caplog.at_level(logging.INFO, logger='striqt.sweep'),
        ss.open_resources(sweep, None),
    ):
        pass
    records = [
        r
        for r in caplog.records
        if r.levelno == logging.INFO and str(bound) in r.getMessage()
    ]
    assert len(records) == 1


# %% callbacks


def test_on_source_opened_is_called_once_with_the_spec_and_id():
    calls = []
    sweep = tone_sweep(OFFSETS)
    on_opened = lambda *a: calls.append(a)
    with ss.open_resources(sweep, None).set_callbacks(
        on_source_opened=on_opened
    ) as res:
        source_id = ss.lib.controller.lookup.id(sweep.source)
        assert res['callbacks'].on_source_opened is on_opened
    assert calls == [(sweep, source_id)]


# %% validation with the source id


def test_open_validates_the_sweep_with_the_source_id():
    sweep = tone_sweep(OFFSETS, source=RECORDING_SOURCE)
    RecordingSource.calls.clear()
    with ss.open_resources(sweep, None):
        source_id = ss.lib.controller.lookup.id(sweep.source)
    assert RecordingSource.calls == [(sweep, source_id, None)]


def test_an_adjustment_for_the_open_source_is_validated_at_open(
    fake_soapy_ext, isolated_lookup, monkeypatch
):
    # an `adjust_captures` block is keyed by a hex source id
    monkeypatch.setattr(fake_soapy, 'HARDWARE_KEY', 'beef')
    spec = ss.read_yaml_spec(FAKE_SOAPY_SPEC)
    spec = spec.replace(
        adjust_captures={'beef': {'lo_shift': 'left'}},
        sink=spec.sink.replace(path=None),
    )

    with (
        pytest.raises(SpecValidationError, match='lo_shift requires host_resample'),
        ss.open_resources(spec, None),
    ):
        pass

    assert_source_released(isolated_lookup, spec)


# %% site_captures


SOURCE_CLS = ss.lib.sources.SingleToneSource
ELSEWHERE = tone_captures((3e6,))


def deployed_sweep(key: str):
    """return a tone sweep with the `OFFSETS` captures deployed under `key`, and
    another capture list under ``'elsewhere'``."""
    deployed = {'elsewhere': ELSEWHERE, key: tone_captures(OFFSETS)}
    return tone_sweep((), site_captures=deployed)


def patch_identity(monkeypatch, source_id, source_name):
    monkeypatch.setattr(SOURCE_CLS, 'get_id', lambda self: source_id)
    monkeypatch.setattr(SOURCE_CLS, 'get_name', lambda self: source_name)


@pytest.mark.parametrize(
    'identity, key',
    [(None, ''), (('a1b2', None), 'a1b2'), (('a1b2', 'radio03'), 'radio03')],
    ids=['class id', 'id', 'name'],
)
def test_open_selects_the_site_captures_of_the_source(
    identity, key, isolated_lookup, monkeypatch
):
    if identity is not None:
        patch_identity(monkeypatch, *identity)
    sweep = deployed_sweep(key)

    with ss.open_resources(sweep, None, test_only=True) as res:
        for name in ('action_spec', 'sweep_spec'):
            assert res[name].captures == tone_captures(OFFSETS)
            assert res[name].site_captures == {}
        assert res['runner'].sweep is res['sweep_spec']
        assert res['runner'].spec is res['action_spec']
        assert type(res['action_spec']) is type(sweep)


def test_the_source_id_is_selected_before_the_source_name(monkeypatch):
    patch_identity(monkeypatch, 'elsewhere', 'radio03')
    with ss.open_resources(deployed_sweep('radio03'), None, test_only=True) as res:
        assert res['sweep_spec'].captures == ELSEWHERE


def test_the_stream_opens_on_the_ports_of_every_site_key(monkeypatch):
    patch_identity(monkeypatch, 'a1b2', None)
    setups = []
    setup = SOURCE_CLS.setup
    monkeypatch.setattr(
        SOURCE_CLS,
        'setup',
        lambda self, *, rx_ports=None: (
            setups.append(rx_ports),
            setup(self, rx_ports=rx_ports),
        )[1],
    )
    here = tone_captures(OFFSETS)
    there = tuple(c.replace(port=1) for c in ELSEWHERE)
    sweep = tone_sweep(
        (),
        site_captures={'elsewhere': there, 'a1b2': here},
        source=tone_sweep(OFFSETS).source.replace(num_rx_ports=2),
    )

    with ss.open_resources(sweep, None, test_only=True) as res:
        assert res['sweep_spec'].captures == here
    assert setups == [(0, 1)]


def test_a_source_without_a_site_key_raises_on_entry_and_closes_the_source(
    isolated_lookup, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    patch_identity(monkeypatch, 'a1b2', 'radio03')
    sweep = deployed_sweep('other')
    opened = []
    monkeypatch.setattr(
        ss.lib.actions.SweepRunner, 'open_sink', lambda *a: opened.append(a)
    )
    (tmp_path / 'sub').mkdir()

    with (
        pytest.raises(SpecValidationError, match=r"'a1b2'.*'radio03'") as info,
        ss.open_resources(sweep, tmp_path / 'sub' / 'sweep.yaml'),
    ):
        pass

    assert info.value.path == ('.site_captures',)
    assert opened == []
    assert Path.cwd().resolve() == tmp_path.resolve()
    assert_source_released(isolated_lookup, sweep)


def test_open_selects_the_site_port_info_of_the_source(monkeypatch):
    patch_identity(monkeypatch, 'a1b2', 'radio03')
    here = (ss.specs.AntennaInfo(name='Omni'),)
    there = (ss.specs.AntennaInfo(name='Panel'),)
    sweep = tone_sweep(OFFSETS, site_port_info={'radio03': here, 'elsewhere': there})

    with ss.open_resources(sweep, None, test_only=True) as res:
        for name in ('action_spec', 'sweep_spec'):
            assert res[name].port_info == here
            assert res[name].site_port_info == {}


# %% callbacks (bundle)


def test_resources_carry_empty_callbacks_by_default():
    with ss.open_resources(tone_sweep(OFFSETS), None) as res:
        assert res['callbacks'] == ss.lib.resources.SweepCallbacks()


def test_prompt_hook_is_bundled_into_the_callbacks():
    answer = lambda text: 'y'
    with ss.open_resources(tone_sweep(OFFSETS), None).set_callbacks(
        prompt=answer
    ) as res:
        assert res['callbacks'].prompt is answer


def test_set_callbacks_replaces_the_named_hooks_of_a_bundle():
    seen = lambda dd: None
    answer = lambda text: 'y'
    bundle = ss.lib.resources.SweepCallbacks(on_analyzed=seen)
    manager = ss.open_resources(tone_sweep(OFFSETS), None)
    assert manager.set_callbacks(bundle, prompt=answer) is manager
    with manager as res:
        assert res['callbacks'] == ss.lib.resources.SweepCallbacks(
            on_analyzed=seen, prompt=answer
        )
        with pytest.raises(RuntimeError, match='before entering'):
            manager.set_callbacks(prompt=None)


def test_nothing_opens_before_entry():
    manager = ss.open_resources(tone_sweep(OFFSETS), None)
    assert 'source' not in manager._resources
    with manager as res:
        assert res['source'].is_open()


def test_prompt_hook_returns_the_callback_or_stdin(scripted_input):
    """the hook of `resources['callbacks']` when set; otherwise `blocking_input`,
    looked up when `prompt_hook` is called"""
    answer = lambda text: 'y'
    callbacks = ss.lib.resources.SweepCallbacks(prompt=answer)
    assert ss.lib.resources.prompt_hook({'callbacks': callbacks}) is answer

    scripted_input['answers'] += ['a', 'b']
    assert ss.lib.resources.prompt_hook({})('first?') == 'a'
    unset = ss.lib.resources.SweepCallbacks()
    assert ss.lib.resources.prompt_hook({'callbacks': unset})('second?') == 'b'
    assert scripted_input['prompts'] == ['first?', 'second?']
