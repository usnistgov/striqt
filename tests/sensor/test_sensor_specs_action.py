"""striqt.sensor.specs.action: sweep validation and the selection of a `by_source` entry"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from conftest import SWEEP_DIR, error_locs
from soapy_factories import MCR, soapy_capture
from sweep_strategies import (
    AIR,
    PORT_LOOP,
    RECORDING_SOURCE,
    SOURCE,
    SPG,
    AirSourceIndependentLO,
    RecordingSource,
    SweepCls,
    as_sweep,
    make_capture,
    make_capture_kws,
    make_cellular_capture,
    make_cellular_sweep,
    make_deployed_sweep,
    make_plan,
    make_sweep,
    make_sweep_kws,
    site_entries,
)

import striqt.analysis as sa
import striqt.sensor as ss
from striqt.analysis.lib import register as sa_register
from striqt.analysis.specs.helpers import SpecValidationError

List = ss.specs.List
Repeat = ss.specs.Repeat

# %% validate_sweep

IN_TREE_SWEEPS = sorted([
    SWEEP_DIR / 'synthetic.yaml',
    *SWEEP_DIR.glob('air7101b*.yaml'),
    *SWEEP_DIR.glob('fake_soapy-*.yaml'),
    *SWEEP_DIR.glob('site/*.yaml'),
])
DOWNSTREAM_SWEEP = (
    Path(__file__).parents[2]
    / '_training_material'
    / 'downstream test acquisition'
    / 'basic.yaml'
)


def test_validate_sweep_passes_the_radio_context_of_each_capture(monkeypatch):
    # the 2 captures convert to the same `sa.specs.Capture`
    captures = (
        make_cellular_capture(),
        make_cellular_capture(ssb_frequency_offset=-10.08e6),
    )
    analysis = sa.specs.Cellular5GNRAnalysis(iq_waveform=sa.specs.IQWaveform())
    sweep = as_sweep(make_cellular_sweep(captures=captures, analysis=analysis))

    seen = []
    monkeypatch.setattr(
        sa_register,
        'validate_group',
        lambda capture, analysis, radio=None: seen.append((capture, radio)),
    )

    ss.specs.action.validate_sweep(sweep)

    assert seen == [(c, sweep.source.radio_context(c)) for c in captures]
    offsets = [radio.ssb_frequency_offset for _, radio in seen]
    assert offsets == [-40.08e6, -10.08e6]


def test_fir_band_errors_name_the_analysis_bandwidth():
    capture = make_capture(sample_rate=1e6, analysis_bandwidth=0.9e6)
    with pytest.raises(SpecValidationError) as info:
        make_sweep(captures=(capture,))
    assert error_locs(info) == [('captures', 0, 'analysis_bandwidth')]


def test_a_cellular_measurement_is_rejected_for_a_capture_that_is_no_cell_capture():
    analysis = ss.specs.BundledAnalysis.from_dict({'cellular_5g_pss_sync': {}})
    capture = make_capture(sample_rate=30.72e6, duration=20e-3)
    assert not isinstance(capture, ss.specs.CellCapture)
    with pytest.raises(SpecValidationError) as info:
        make_sweep(captures=(capture,), analysis=analysis)
    assert error_locs(info) == [
        ('analysis', 'cellular_5g_pss_sync'),
        ('captures', 0),
    ]


def function_sweep_above_the_clock_rate():
    capture = make_capture(
        host_resample=False, sample_rate=2 * SOURCE.master_clock_rate
    )
    return make_sweep(captures=(capture,))


def shared_lo_sweep_above_the_clock_rate():
    capture = soapy_capture(port=(0, 1), sample_rate=2 * MCR)
    return AIR.implementation.action_cls(
        source=AIR.schema.source(), captures=(capture,)
    )


@pytest.mark.parametrize(
    'build',
    [function_sweep_above_the_clock_rate, shared_lo_sweep_above_the_clock_rate],
    ids=['function_source', 'shared_lo_soapy_source'],
)
def test_design_resampler_errors_name_the_sample_rate(build):
    with pytest.raises(SpecValidationError) as info:
        build()
    assert error_locs(info) == [('captures', 0, 'sample_rate')]


def test_design_resampler_errors_from_an_lo_shift_name_the_lo_shift():
    capture = make_capture(analysis_bandwidth=math.inf, lo_shift='left')
    with pytest.raises(SpecValidationError) as info:
        make_sweep(captures=(capture,))
    assert error_locs(info) == [('captures', 0, 'lo_shift')]


def test_a_looped_capture_is_located_at_its_entry_and_its_loop_point():
    loops = (ss.specs.List(field='lo_shift', values=('none', 'left')),)
    capture = make_capture(analysis_bandwidth=math.inf)
    with pytest.raises(SpecValidationError) as info:
        make_sweep(captures=(capture,), loops=loops)
    assert error_locs(info) == [('captures', 0, 'lo_shift')]

    plan = make_plan(captures=(capture,), loops=loops)
    _, rejected = ss.specs.sequencing.located_captures(plan)
    assert rejected == (
        capture.replace(lo_shift='left'),
        ss.specs.sequencing.CaptureLocation(0, {'lo_shift': 'left'}),
    )


def test_reuse_iq_rejects_a_capture_burst():
    """the reuse cache holds one acquisition, so a burst is located at the capture
    that asks for several"""
    loops = (ss.specs.List(field='burst', values=(1, 3)),)
    with pytest.raises(SpecValidationError) as info:
        make_sweep(
            captures=(make_capture(),),
            loops=loops,
            options=ss.specs.SweepOptions(reuse_iq=True),
        )
    assert error_locs(info) == [('options', 'reuse_iq'), ('captures', 0, 'burst')]
    assert make_sweep(captures=(make_capture(),), loops=loops)


@pytest.mark.parametrize(
    ('source_cls', 'center_frequency', 'external_lo_frequency', 'accepted'),
    [
        (AIR.schema.source, (7.35e9, 4.03e9), (11.38e9, None), True),
        (AIR.schema.source, (3.5e9, 3.75e9), None, False),
        (AIR.schema.source, (7.35e9, 3.75e9), (10.85e9, None), False),
        (AIR.schema.source, (3.7e9, 3.7e9), None, True),
        (AIR.schema.source, 3.7e9, None, True),
        (AirSourceIndependentLO, (3.5e9, 3.75e9), None, True),
    ],
    ids=[
        'converted_to_the_other_port',
        'different',
        'converted_to_another_frequency',
        'equal_tuple',
        'scalar',
        'no_shared_lo',
    ],
)
def test_shared_internal_rx_lo_requires_one_radio_frequency(
    source_cls, center_frequency, external_lo_frequency, accepted
):
    capture = soapy_capture(
        port=(0, 1),
        center_frequency=center_frequency,
        external_lo_frequency=external_lo_frequency,
    )

    def build():
        return AIR.implementation.action_cls(source=source_cls(), captures=(capture,))

    if accepted:
        assert build()
    else:
        with pytest.raises(SpecValidationError) as info:
            build()
        assert error_locs(info) == [('captures', 0, 'center_frequency')]


def test_shared_internal_rx_lo_skips_a_capture_without_a_center_frequency():
    capture = make_capture(port=(0, 1))
    assert 'center_frequency' not in sa.specs.helpers.field_names(type(capture))
    assert AIR.schema.source.tweaks.shared_internal_rx_lo
    sweep = ss.specs.Sweep(source=AIR.schema.source(), captures=(capture,))
    assert sweep.captures == (capture,)


ACCEPTED_PORTS = [
    pytest.param((0, 1), (), id='single_ports_cycling'),
    pytest.param(((0, 1), (0, 1)), (), id='one_tuple_in_every_capture'),
    pytest.param(((0,), 1), (), id='tuple_of_1_port_is_single'),
    pytest.param((0,), (PORT_LOOP,), id='port_loop_over_scalars'),
]
REJECTED_PORTS = [
    pytest.param(((0, 1), 0), (), 1, id='tuple_then_single'),
    pytest.param((0, (0, 1)), (), 1, id='single_then_tuple'),
    pytest.param(((0, 1), (1, 0)), (), 1, id='2_different_tuples'),
    pytest.param((0, 1, (0, 1)), (), 2, id='tuple_after_cycling_single_ports'),
    pytest.param(
        (0,),
        (ss.specs.List(field='port', values=(0, (0, 1))),),
        0,
        id='port_loop_over_a_single_and_a_tuple',
    ),
]


def port_sweep(ports: tuple, loops: tuple) -> ss.specs.Sweep:
    captures = [make_capture(port=p, frequency_offset=i) for i, p in enumerate(ports)]
    return make_sweep(captures=captures, loops=loops)


@pytest.mark.parametrize(('ports', 'loops'), ACCEPTED_PORTS)
def test_single_ports_or_one_port_tuple_are_accepted(ports, loops):
    sweep = port_sweep(ports, loops)
    expanded = ss.specs.sequencing.loop_captures(sweep)
    assert len(expanded) == len(ports) * (2 if loops else 1)


@pytest.mark.parametrize(('ports', 'loops', 'entry'), REJECTED_PORTS)
def test_a_change_of_port_count_or_port_tuple_is_rejected(ports, loops, entry):
    with pytest.raises(SpecValidationError) as info:
        port_sweep(ports, loops)
    assert error_locs(info) == [('captures', entry, 'port')]


def test_validate_sweep_calls_the_source_hook_last_with_its_arguments():
    RecordingSource.calls.clear()
    sweep = make_sweep(captures=(make_capture(),), source=RECORDING_SOURCE)
    assert RecordingSource.calls == [(sweep, None)]

    info = ss.specs.SourceInfo(num_rx_ports=2)
    ss.specs.action.validate_sweep(sweep, info)
    assert RecordingSource.calls[1:] == [(sweep, info)]

    RecordingSource.calls.clear()
    with pytest.raises(SpecValidationError) as info:
        make_sweep(
            captures=(make_capture(port=(0, 1)), make_capture()),
            source=RECORDING_SOURCE,
        )
    assert error_locs(info) == [('captures', 1, 'port')]
    assert RecordingSource.calls == []


@pytest.mark.parametrize(
    'strobe, accepted',
    [(0.5e-3, True), (0.3e-3, False), (None, True)],
    ids=['divides', 'remainder', 'no_strobe'],
)
def test_a_burst_capture_duration_is_a_whole_number_of_strobe_periods(strobe, accepted):
    source = SOURCE.replace(trigger_strobe=strobe)
    burst = make_capture(burst=3, duration=1e-3)
    if accepted:
        assert make_sweep(captures=(burst,), source=source)
        return
    with pytest.raises(SpecValidationError) as info:
        make_sweep(captures=(burst,), source=source)
    assert error_locs(info) == [('captures', 0, 'duration')]
    assert make_sweep(captures=(make_capture(),), source=source)


def test_a_trigger_without_its_measurement_is_rejected_at_the_source():
    source = SOURCE.replace(signal_trigger='cellular_5g_pss_sync')
    with pytest.raises(SpecValidationError) as info:
        make_sweep(captures=(make_capture(),), source=source)
    assert error_locs(info) == [('source', 'signal_trigger')]


def test_file_sources_skip_the_resampler_design_but_not_the_filter():
    """the sample rate of the file, not `master_clock_rate`, is the input rate of the
    resampler design"""
    source = ss.specs.MATSource(path='absent.mat', master_clock_rate=1e6)
    capture = ss.specs.FileCapture(
        port=0, sample_rate=2e6, duration=1e-3, host_resample=False
    )
    with pytest.raises(ValueError):
        ss.lib.compute.design_resampler(capture, source.master_clock_rate)

    cls = ss.bindings.mat_file.implementation.action_cls
    assert cls(source=source, captures=(capture,)).captures == (capture,)

    filtered = capture.replace(analysis_bandwidth=capture.sample_rate - 1e3)
    with pytest.raises(SpecValidationError) as info:
        cls(source=source, captures=(filtered,))
    assert error_locs(info) == [('captures', 0, 'analysis_bandwidth')]


@pytest.mark.parametrize('path', IN_TREE_SWEEPS, ids=lambda p: p.name)
def test_in_tree_sweeps_still_load(path):
    spec = ss.read_yaml_spec(path)
    for site_spec in ss.specs.action.source_entry_specs(spec):
        sweep = as_sweep(site_spec)
        assert len(ss.specs.sequencing.loop_captures(sweep)) > 0


@pytest.mark.skipif(not DOWNSTREAM_SWEEP.exists(), reason='not checked in')
def test_downstream_sweep_still_loads():
    sweep = ss.read_yaml_spec(DOWNSTREAM_SWEEP)
    assert len(ss.specs.sequencing.loop_captures(as_sweep(sweep))) > 0


# %% resolve_source_entry

SOURCE_ID = '48b02d17a587'
SOURCE_NAME = 'radio-03'
BY_ID = (make_capture(port=0),)
BY_NAME = (make_capture(port=1),)


@pytest.mark.parametrize(
    ('keys', 'source_id', 'source_name', 'expected'),
    [
        ((SOURCE_ID, SOURCE_NAME), SOURCE_ID, SOURCE_NAME, BY_ID),
        ((SOURCE_NAME, SOURCE_ID), SOURCE_ID, SOURCE_NAME, BY_ID),
        ((SOURCE_ID, SOURCE_NAME), 'ffff', SOURCE_NAME, BY_NAME),
        ((SOURCE_ID, SOURCE_NAME), None, SOURCE_NAME, BY_NAME),
        ((SOURCE_ID, SOURCE_NAME), SOURCE_ID, None, BY_ID),
        ((SOURCE_ID,), SOURCE_ID, SOURCE_NAME, BY_ID),
        ((SOURCE_NAME,), SOURCE_ID, SOURCE_NAME, BY_NAME),
    ],
    ids=[
        'id_before_name',
        'id_before_name_in_either_key_order',
        'name_when_the_id_misses',
        'name_when_the_id_is_none',
        'id_when_the_name_is_none',
        'id_without_a_name_key',
        'name_without_an_id_key',
    ],
)
def test_the_entry_is_selected_by_the_id_and_then_by_the_name(
    keys, source_id, source_name, expected
):
    entries = {SOURCE_ID: BY_ID, SOURCE_NAME: BY_NAME}
    sweep = make_deployed_sweep(site_entries({key: entries[key] for key in keys}))

    resolved = ss.specs.action.resolve_source_entry(sweep, source_id, source_name)

    assert resolved.captures == expected
    assert ss.specs.sequencing.loop_captures(resolved) == expected
    assert resolved == make_sweep(captures=expected)


@pytest.mark.parametrize(
    ('source_id', 'source_name'),
    [('ffff', 'radio-04'), (None, 'radio-04'), ('ffff', None), (None, None)],
)
def test_a_source_without_an_entry_is_rejected_at_sites(source_id, source_name):
    sweep = make_deployed_sweep(site_entries({SOURCE_ID: BY_ID, SOURCE_NAME: BY_NAME}))

    with pytest.raises(SpecValidationError) as info:
        ss.specs.action.resolve_source_entry(sweep, source_id, source_name)

    assert error_locs(info) == [('by_source',)]


def test_a_spec_without_sites_is_returned_unchanged():
    sweep = make_sweep(captures=BY_ID)
    assert ss.specs.action.resolve_source_entry(sweep, SOURCE_ID, None) is sweep

    no_plan = ss.specs.ActionSpec(source=SOURCE)
    assert ss.specs.action.resolve_source_entry(no_plan, SOURCE_ID, None) is no_plan


def test_the_resolved_spec_is_the_plan_class_with_the_fields_of_the_entry():
    ridge = ss.specs.SensorInfo(latitude=40.0)
    entry = {'captures': BY_ID, 'ports': ANTENNAS[:1], 'sensor': ridge}
    shared = {
        'loops': (Repeat(count=2),),
        'analysis': SPG,
        'sink': ss.specs.ZarrSink(path='out/run', store='zip'),
        'description': ss.specs.Description(summary='deployed'),
    }
    sweep = make_deployed_sweep({SOURCE_ID: entry}, **shared)

    resolved = ss.specs.action.resolve_source_entry(sweep, SOURCE_ID, None)

    assert type(resolved) is SweepCls
    assert type(sweep).plan_cls is SweepCls
    assert resolved == make_sweep(**entry, **shared)
    assert not ss.specs.action.has_source_entries(resolved)
    assert ss.specs.action.has_source_entries(sweep)


def test_source_entry_specs_has_one_resolved_copy_per_source_key():
    sweep = make_deployed_sweep(site_entries({SOURCE_ID: BY_ID, SOURCE_NAME: BY_NAME}))

    by_id, by_name = ss.specs.action.source_entry_specs(sweep)

    assert by_id == ss.specs.action.resolve_source_entry(sweep, SOURCE_ID, None)
    assert by_name == ss.specs.action.resolve_source_entry(sweep, None, SOURCE_NAME)
    plain = make_sweep(captures=BY_ID)
    assert ss.specs.action.source_entry_specs(plain) == (plain,)


# %% deployed


@pytest.mark.parametrize(
    'plan_cls',
    [SweepCls, ss.specs.Sweep, ss.specs.CapturePlan],
    ids=['bound', 'unbound_sweep', 'unbound_plan'],
)
def test_deployed_returns_one_class_for_each_plan_class(plan_cls):
    deployed_cls = ss.specs.deployed(plan_cls)

    assert ss.specs.deployed(plan_cls) is deployed_cls
    assert issubclass(deployed_cls, ss.specs.DeployedCapturePlan)
    assert deployed_cls.plan_cls is plan_cls
    entry_fields = {'captures', 'ports', 'peripherals', 'sensor'}
    assert set(deployed_cls.model_fields) == (
        set(plan_cls.model_fields) - entry_fields
    ) | {'by_source'}


@pytest.mark.parametrize(
    'cls',
    [ss.specs.ActionSpec, ss.specs.deployed(SweepCls), ss.specs.SourceEntry, int],
    ids=['action_spec', 'deployed_class', 'source_entry', 'int'],
)
def test_deployed_rejects_a_class_that_is_not_a_capture_plan(cls):
    with pytest.raises(TypeError):
        ss.specs.deployed(cls)


# %% _replace_source_entry


def rejected_burst_entries() -> dict:
    """return 2 `by_source` entries with a capture burst at `SOURCE_NAME`."""
    return site_entries({
        SOURCE_ID: BY_ID,
        SOURCE_NAME: (make_capture(), make_capture(burst=3, frequency_offset=1.0)),
    })


REUSE_IQ = ss.specs.SweepOptions(reuse_iq=True)
REJECTED_BURST_LOCS = [
    ('options', 'reuse_iq'),
    ('by_source', SOURCE_NAME, 'captures', 1, 'burst'),
]


def test_a_failure_in_a_capture_of_an_entry_is_located_in_the_entry():
    with pytest.raises(SpecValidationError) as info:
        make_deployed_sweep(rejected_burst_entries(), options=REUSE_IQ)
    assert error_locs(info) == REJECTED_BURST_LOCS


@pytest.mark.parametrize(
    'resolve',
    [
        lambda spec: ss.specs.action.resolve_source_entry(spec, None, SOURCE_NAME),
        ss.specs.action.source_entry_specs,
    ],
    ids=['resolve_source_entry', 'source_entry_specs'],
)
def test_a_rejected_entry_is_located_in_the_entry_when_resolved(resolve):
    accepted = make_deployed_sweep(rejected_burst_entries())
    # `model_construct` skips the validation of the entries
    spec = type(accepted).model_construct(**{
        **{name: getattr(accepted, name) for name in type(accepted).model_fields},
        'options': REUSE_IQ,
    })
    with pytest.raises(SpecValidationError) as info:
        resolve(spec)
    assert error_locs(info) == REJECTED_BURST_LOCS


def test_a_failure_at_the_ports_of_an_entry_is_located_in_the_entry():
    entries = site_entries(
        {SOURCE_ID: BY_ID, SOURCE_NAME: BY_NAME},
        {SOURCE_ID: ANTENNAS, SOURCE_NAME: ANTENNAS[:1]},
    )
    with pytest.raises(SpecValidationError) as info:
        make_deployed_sweep(entries)
    assert error_locs(info) == [
        ('by_source', SOURCE_NAME, 'ports'),
        ('by_source', SOURCE_NAME, 'captures', 0, 'port'),
    ]


def test_a_failure_outside_the_entry_fields_keeps_its_location():
    loops = (Repeat(count=2), SNR_LOOP, Repeat(count=3))
    with pytest.raises(SpecValidationError) as info:
        make_deployed_sweep(site_entries({SOURCE_ID: BY_ID}), loops=loops)
    assert error_locs(info) == [('loops', 2)]


# %% null_sink


def test_null_sink_clears_the_path_and_keeps_the_rest_of_the_spec():
    spec = make_sweep(
        captures=(make_capture(),),
        sink=ss.specs.ZarrSink(path='out/run', store='zip'),
    )
    nulled = ss.specs.action.null_sink(spec)
    assert nulled.sink.path is None
    assert nulled.sink.store == 'zip'
    assert nulled.replace(sink=spec.sink) == spec


# %% restore_sink


def test_restore_sink_sets_the_sink_and_keeps_the_rest_of_the_resolved_spec():
    spec = make_deployed_sweep(
        site_entries({SOURCE_ID: BY_ID}),
        sink=ss.specs.ZarrSink(path='out/run', store='zip'),
    )
    nulled = ss.specs.action.null_sink(spec)
    assert ss.specs.action.restore_sink(nulled, spec) == spec

    resolved = ss.specs.action.resolve_source_entry(nulled, SOURCE_ID, None)
    restored = ss.specs.action.restore_sink(resolved, spec)
    assert restored == resolved.replace(sink=spec.sink)
    assert restored.captures == BY_ID


# %% _validate_ports

ANTENNAS = (ss.specs.AntennaInfo(name='Omni'), ss.specs.AntennaInfo(name='Panel'))


@pytest.mark.parametrize(
    ('ports', 'count', 'accepted'),
    [
        ((0,), 0, True),
        ((0,), 1, True),
        ((0, 1), 2, True),
        ((1,), 1, False),
        (((0, 1),), 1, False),
        (((1, 0),), 2, True),
    ],
)
def test_port_info_has_an_entry_at_each_port_index_of_the_captures(
    ports, count, accepted
):
    kws = {
        'captures': tuple(make_capture(port=p) for p in ports),
        'ports': (ANTENNAS * 2)[:count],
    }
    if accepted:
        make_sweep(**kws)
        return
    with pytest.raises(SpecValidationError) as info:
        make_sweep(**kws)
    assert error_locs(info) == [('ports',), ('captures', 0, 'port')]


def test_port_info_is_checked_at_the_ports_of_a_loop():
    loops = (ss.specs.List(field='port', values=(0, 2)),)
    with pytest.raises(SpecValidationError) as info:
        make_sweep(captures=(make_capture(),), loops=loops, ports=ANTENNAS)
    assert error_locs(info) == [('ports',), ('captures', 0, 'port')]


class _AntennaCapture(type(make_capture())):
    antenna_name: str = ''


def test_a_port_coordinate_named_like_a_capture_field_is_rejected():
    captures = (_AntennaCapture(**make_capture_kws()),)
    with pytest.raises(SpecValidationError) as info:
        ss.specs.Sweep(source=SOURCE, captures=captures, ports=ANTENNAS)
    assert error_locs(info) == [('ports',)]
    diode = ss.specs.NoiseDiodeInfo(enr=15.0, ambient_temperature=290.0)
    ss.specs.Sweep(source=SOURCE, captures=captures, ports=(diode,))


# %% _validate_sensor


class _SensorLatitudeCapture(type(make_capture())):
    sensor_latitude: float = 0.0


def test_a_sensor_coordinate_named_like_a_capture_field_is_rejected():
    captures = (_SensorLatitudeCapture(**make_capture_kws()),)
    ss.specs.Sweep(source=SOURCE, captures=captures)
    with pytest.raises(SpecValidationError) as info:
        ss.specs.Sweep(
            source=SOURCE, captures=captures, sensor=ss.specs.SensorInfo(latitude=40.0)
        )
    assert error_locs(info) == [('sensor',)]


# %% resolve_source_entry with ports in the entries

ELSEWHERE_INFO = (ss.specs.MeasurementInfo(name='generator'),)


def test_the_ports_of_the_entry_for_the_source_replace_ports():
    sweep = make_deployed_sweep(
        site_entries(
            {SOURCE_NAME: BY_ID, SOURCE_ID: BY_ID},
            {SOURCE_NAME: ELSEWHERE_INFO, SOURCE_ID: ANTENNAS},
        ),
    )
    resolved = ss.specs.action.resolve_source_entry(sweep, SOURCE_ID, SOURCE_NAME)
    assert resolved.ports == ANTENNAS
    assert resolved.captures == BY_ID


def test_one_key_selects_the_captures_and_the_ports_of_an_entry():
    sweep = make_deployed_sweep(
        site_entries(
            {SOURCE_ID: BY_ID, SOURCE_NAME: BY_NAME},
            {SOURCE_ID: ANTENNAS, SOURCE_NAME: (None, *ELSEWHERE_INFO)},
        )
    )
    resolved = ss.specs.action.resolve_source_entry(sweep, SOURCE_ID, SOURCE_NAME)
    assert (resolved.captures, resolved.ports) == (BY_ID, ANTENNAS)


def test_an_entry_without_ports_resolves_to_a_spec_without_port_descriptions():
    sweep = make_deployed_sweep(site_entries({SOURCE_ID: BY_ID}))
    resolved = ss.specs.action.resolve_source_entry(sweep, SOURCE_ID, None)
    assert (resolved.captures, resolved.ports) == (BY_ID, ())


# %% _validate_loops, _validate_loop_capture_collisions


class _ConflictingCapture(ss.specs.SingleToneCapture):
    spectrogram: int = 0


class _TimeElapsedCapture(ss.specs.SingleToneCapture):
    time_elapsed: float = 0.0


class _PowerDetectorCapture(ss.specs.SingleToneCapture):
    power_detector: str = 'rms'


SNR_LOOP = List(field='snr', values=(0.0, 1.0))
OFFSET_LOOP = List(field='frequency_offset', values=(0.0, 1e3))
DURATION_LOOP = List(field='duration', values=(1e-3,))


class TestSweepLoops:
    @pytest.mark.parametrize(
        'loops, index',
        [
            ((SNR_LOOP, Repeat(count=2)), 1),
            ((SNR_LOOP, Repeat(count=2), DURATION_LOOP), 1),
            ((SNR_LOOP, OFFSET_LOOP, DURATION_LOOP, Repeat(count=2)), 3),
            ((Repeat(count=2), Repeat(count=3)), 1),
        ],
        ids=['second_of_two', 'between_loops', 'last_of_four', 'after_a_repeat'],
    )
    def test_repeat_must_be_first(self, loops, index):
        kws = make_sweep_kws(captures=(make_capture(),), loops=loops)
        with pytest.raises(SpecValidationError) as info:
            SweepCls(**kws)
        assert error_locs(info) == [('loops', index)]

    @pytest.mark.parametrize(
        'loops, first, second',
        [
            ((SNR_LOOP, List(field='snr', values=(2.0, 3.0))), 0, 1),
            ((SNR_LOOP, DURATION_LOOP, List(field='snr', values=(2.0, 3.0))), 0, 2),
            ((Repeat(count=1), SNR_LOOP, List(field='snr', values=(2.0,))), 1, 2),
            (
                (OFFSET_LOOP, SNR_LOOP, List(field='frequency_offset', values=(5.0,))),
                0,
                2,
            ),
        ],
        ids=['adjacent', 'after_another_loop', 'after_a_repeat', 'other_field'],
    )
    def test_duplicate_loop_field_is_rejected_at_the_second_and_first_occurrence(
        self, loops, first, second
    ):
        with pytest.raises(SpecValidationError) as info:
            SweepCls(**make_sweep_kws(loops=loops))
        assert error_locs(info) == [('loops', second), ('loops', first)]

    @pytest.mark.parametrize('lead_repeat', [False, True])
    def test_loop_over_a_field_that_captures_disagree_on_rejected(self, lead_repeat):
        captures = (
            make_capture(frequency_offset=-1e6),
            make_capture(frequency_offset=1e6),
        )
        loops = [List(field='frequency_offset', values=(0.0, 5e5, 1e6))]
        if lead_repeat:
            loops.insert(0, Repeat(count=2))
        index = 1 if lead_repeat else 0
        kws = make_sweep_kws(captures=captures, loops=tuple(loops))
        with pytest.raises(SpecValidationError) as info:
            SweepCls(**kws)
        assert error_locs(info) == [
            ('loops', index),
            ('captures', 0, 'frequency_offset'),
            ('captures', 1, 'frequency_offset'),
        ]

    @pytest.mark.parametrize(
        'captures, loops',
        [
            (
                (make_capture(frequency_offset=-1e6),),
                (List(field='frequency_offset', values=(0.0, 1e6)),),
            ),
            (
                (
                    make_capture(frequency_offset=-1e6, snr=3.0),
                    make_capture(frequency_offset=-1e6, snr=10.0),
                ),
                (List(field='frequency_offset', values=(0.0, 1e6)),),
            ),
        ],
        ids=['single_capture_sets_the_field', 'captures_agree'],
    )
    def test_non_colliding_loops_accepted(self, captures, loops):
        sweep = SweepCls(**make_sweep_kws(captures=captures, loops=loops))
        assert sweep.captures == captures


# %% _validate_measurement_names


class TestSweepCaptures:
    def test_capture_field_conflicting_with_measurement_name(self):
        capture = _ConflictingCapture(port=0, sample_rate=1e6, duration=1e-3)
        with pytest.raises(SpecValidationError) as info:
            make_sweep(captures=(capture,))
        assert error_locs(info) == [('analysis', 'spectrogram')]

    @pytest.mark.parametrize('cls', [_TimeElapsedCapture, _PowerDetectorCapture])
    def test_capture_field_conflicting_with_a_dimension_of_a_measurement(self, cls):
        # each capture field is a coordinate along `capture`, in the dataset that has
        # the dimensions and the coordinates of each enabled measurement
        capture = cls(port=0, sample_rate=1e6, duration=1e-3)
        analysis = ss.specs.BuiltinAnalyses.from_dict({
            'channel_power_time_series': {'detector_period': 1e-4}
        })
        with pytest.raises(SpecValidationError) as info:
            make_sweep(captures=(capture,), analysis=analysis)
        assert error_locs(info) == [('analysis', 'channel_power_time_series')]
        other = ss.specs.BuiltinAnalyses.from_dict({'iq_waveform': {}})
        assert make_sweep(captures=(capture,), analysis=other).captures == (capture,)


# %% _validate_sweep_analysis

INVALID_RESOLUTION_ORIGINS = {
    'looped_capture': (
        (make_capture(),),
        (List(field='sample_rate', values=(1e6, 1.005e6)),),
        0,
    ),
    'capture_entry': (
        (make_capture(sample_rate=1.005e6),),
        (),
        0,
    ),
    'second_entry_under_a_loop': (
        (make_capture(), make_capture(sample_rate=1.005e6)),
        (List(field='snr', values=(10.0, 20.0)),),
        1,
    ),
}


class TestSweepAnalysisValidation:
    @pytest.mark.parametrize(
        'origin', list(INVALID_RESOLUTION_ORIGINS), ids=list(INVALID_RESOLUTION_ORIGINS)
    )
    def test_an_invalid_combination_names_its_origin(self, origin):
        captures, loops, entry = INVALID_RESOLUTION_ORIGINS[origin]
        kws = make_sweep_kws(captures=captures, loops=loops, analysis=SPG)
        with pytest.raises(SpecValidationError) as info:
            SweepCls(**kws)
        assert error_locs(info) == [('analysis', 'spectrogram'), ('captures', entry)]


# %% resolve_source_entry with peripherals and site in the entries


def test_the_sensor_of_the_entry_for_the_source_replaces_sensor():
    ridge = ss.specs.SensorInfo(latitude=40.0)
    entries = {
        SOURCE_ID: {'captures': BY_ID, 'sensor': ridge},
        SOURCE_NAME: {'captures': BY_NAME},
    }
    sweep = make_deployed_sweep(entries)

    assert ss.specs.action.resolve_source_entry(sweep, SOURCE_ID, None).sensor == ridge
    by_name = ss.specs.action.resolve_source_entry(sweep, None, SOURCE_NAME)
    assert by_name.sensor == ss.specs.SensorInfo()


def test_the_peripherals_of_the_entry_for_the_source_replace_peripherals():
    from site_strategies import SiteSweepCls, make_site_capture

    captures = (make_site_capture(),)
    entries = {
        SOURCE_ID: {'captures': captures, 'peripherals': {'control_orientation': True}},
        SOURCE_NAME: {'captures': captures},
    }
    sweep = make_deployed_sweep(entries, cls=SiteSweepCls)

    by_id = ss.specs.action.resolve_source_entry(sweep, SOURCE_ID, None)
    assert by_id.peripherals.control_orientation is True
    assert type(by_id.peripherals) is SiteSweepCls.schema.peripherals
    by_name = ss.specs.action.resolve_source_entry(sweep, None, SOURCE_NAME)
    assert by_name.peripherals == SiteSweepCls.schema.peripherals()


def test_an_unknown_peripherals_field_in_an_entry_is_located_in_the_entry():
    from site_strategies import SiteSweepCls, make_site_capture

    entries = {
        SOURCE_ID: {
            'captures': (make_site_capture().to_dict(),),
            'peripherals': {'control_orientation': 'x'},
        }
    }
    deployed_cls = ss.specs.deployed(SiteSweepCls)
    with pytest.raises(SpecValidationError) as info:
        deployed_cls.from_dict({'source': SOURCE.to_dict(), 'by_source': entries})
    assert error_locs(info) == [
        ('by_source', SOURCE_ID, 'peripherals', 'control_orientation')
    ]
