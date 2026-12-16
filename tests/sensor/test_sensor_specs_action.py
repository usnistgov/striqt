"""striqt.sensor.specs.action: the located errors validate_sweep raises from
Sweep.__post_init__
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
from conftest import SWEEP_DIR
from soapy_factories import MCR, soapy_capture
from sweep_strategies import (
    AIR,
    PORT_LOOP,
    RECORDING_SOURCE,
    SOURCE,
    SPG,
    AirSourceIndependentLO,
    RecordingSource,
    air_sweep,
    as_sweep,
    make_capture,
    make_capture_kws,
    make_cellular_capture,
    make_cellular_sweep,
    make_sweep,
    site_entries,
)

import striqt.analysis as sa
import striqt.sensor as ss
from striqt.analysis.lib import register as sa_register
from striqt.analysis.specs.helpers import SpecValidationError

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


def test_validate_sweep_ignores_loops_over_sensor_only_fields(monkeypatch):
    """`sa.specs.Capture` has no `snr` field, so the 2 looped captures convert to the
    same `sa.specs.Capture`, and `validate_sweep` calls `validate_group` once."""
    # the sweep is built before the patch because `Sweep.__post_init__` also calls
    # `validate_group`, and the patch would count that call
    sweep = make_sweep(
        captures=(make_capture(),),
        loops=(ss.specs.List(field='snr', values=(10.0, 20.0)),),
        analysis=SPG,
    )
    assert len(ss.specs.sequencing.loop_captures(sweep)) == 2

    seen = []
    monkeypatch.setattr(
        sa_register,
        'validate_group',
        lambda capture, analysis, radio=None: seen.append(capture),
    )

    ss.specs.action.validate_sweep(sweep)

    assert len(seen) == 1


def test_validate_sweep_skips_an_empty_analysis(monkeypatch):
    sweep = make_sweep(captures=(make_capture(),))

    seen = []
    monkeypatch.setattr(
        sa_register,
        'validate_group',
        lambda capture, analysis, radio=None: seen.append(capture),
    )

    ss.specs.action.validate_sweep(sweep)

    assert seen == []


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
    match = re.escape('$.captures[0].analysis_bandwidth: analysis_bandwidth')
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(captures=(capture,))


WINDOW = ('kaiser', 11.884)
CELLULAR_MEASUREMENTS = {
    'cellular_5g_pss_sync': {'subcarrier_spacing': 30e3},
    'cellular_5g_pss_correlation': {'subcarrier_spacing': 30e3},
    'cellular_5g_ssb_spectrogram': {'subcarrier_spacing': 30e3, 'window': WINDOW},
    'cellular_cyclic_autocorrelation': {'subcarrier_spacings': (30e3,)},
    'cellular_resource_power_histogram': {
        'subcarrier_spacing': 30e3,
        'window': WINDOW,
        'power_low': -150,
        'power_high': 0,
        'power_resolution': 0.1,
    },
}


@pytest.mark.parametrize('name', list(CELLULAR_MEASUREMENTS))
def test_a_cellular_measurement_is_rejected_for_a_capture_that_is_no_cell_capture(name):
    analysis = ss.specs.BundledAnalysis.from_dict({name: CELLULAR_MEASUREMENTS[name]})
    capture = make_capture(sample_rate=30.72e6, duration=20e-3)
    assert not isinstance(capture, ss.specs.CellCapture)
    with pytest.raises(SpecValidationError) as info:
        make_sweep(captures=(capture,), analysis=analysis)
    message = str(info.value)
    assert message.startswith(f'$.analysis.{name}: ')
    assert 'CellularContext' in message or 'CellCapture' in message
    assert message.endswith('at $.captures[0]')


def function_sweep_above_the_clock_rate():
    capture = make_capture(
        host_resample=False, sample_rate=2 * SOURCE.master_clock_rate
    )
    return make_sweep(captures=(capture,))


def shared_lo_sweep_above_the_clock_rate():
    capture = soapy_capture(port=(0, 1), sample_rate=2 * MCR)
    return AIR.sensor.sweep_spec_cls(source=AIR.schema.source(), captures=(capture,))


@pytest.mark.parametrize(
    'build',
    [function_sweep_above_the_clock_rate, shared_lo_sweep_above_the_clock_rate],
    ids=['function_source', 'shared_lo_soapy_source'],
)
def test_design_resampler_errors_name_the_sample_rate(build):
    match = re.escape('$.captures[0].sample_rate: upsampling requires host_resample')
    with pytest.raises(SpecValidationError, match=match):
        build()


def test_design_resampler_errors_from_an_lo_shift_name_the_lo_shift():
    capture = make_capture(analysis_bandwidth=math.inf, lo_shift='left')
    match = re.escape('$.captures[0].lo_shift: frequency shifting may only be applied')
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(captures=(capture,))


def test_a_looped_capture_is_located_by_its_loop_point():
    loops = (ss.specs.List(field='lo_shift', values=('none', 'left')),)
    capture = make_capture(analysis_bandwidth=math.inf)
    match = (
        re.escape('frequency shifting may only be applied')
        + '.*'
        + re.escape("at $.loops: {'lo_shift': 'left'} on $.captures[0]")
    )
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(captures=(capture,), loops=loops)


def test_reuse_iq_rejects_a_capture_burst():
    """the reuse cache holds one acquisition, so a burst is located at the capture
    that asks for several"""
    loops = (ss.specs.List(field='burst', values=(1, 3)),)
    match = (
        re.escape('$.options.reuse_iq: Expected false')
        + '.*'
        + re.escape("at $.loops: {'burst': 3} on $.captures[0]")
    )
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(
            captures=(make_capture(),),
            loops=loops,
            options=ss.specs.SweepOptions(reuse_iq=True),
        )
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
        return AIR.sensor.sweep_spec_cls(source=source_cls(), captures=(capture,))

    if accepted:
        assert build()
    else:
        match = (
            re.escape('$.center_frequency: Expected one frequency requested')
            + '.*'
            + re.escape('at $.captures[0]')
        )
        with pytest.raises(SpecValidationError, match=match):
            build()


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
    pytest.param(((0, 1), 0), (), '$.captures[1]', id='tuple_then_single'),
    pytest.param((0, (0, 1)), (), '$.captures[1]', id='single_then_tuple'),
    pytest.param(((0, 1), (1, 0)), (), '$.captures[1]', id='2_different_tuples'),
    pytest.param(
        (0, 1, (0, 1)), (), '$.captures[2]', id='tuple_after_cycling_single_ports'
    ),
    pytest.param(
        (0,),
        (ss.specs.List(field='port', values=(0, (0, 1))),),
        "$.loops: {'port': (0, 1)} on $.captures[0]",
        id='port_loop_over_a_single_and_a_tuple',
    ),
]


def function_port_sweep(ports, loops):
    captures = [make_capture(port=p, frequency_offset=i) for i, p in enumerate(ports)]
    return make_sweep(captures=captures, loops=loops)


def soapy_port_sweep(ports, loops):
    captures = [soapy_capture(port=p, gain=float(i)) for i, p in enumerate(ports)]
    return air_sweep(*captures, loops=loops)


PORT_SWEEPS = pytest.mark.parametrize(
    'build', [function_port_sweep, soapy_port_sweep], ids=['function', 'soapy']
)


@PORT_SWEEPS
@pytest.mark.parametrize(('ports', 'loops'), ACCEPTED_PORTS)
def test_single_ports_or_one_port_tuple_are_accepted(build, ports, loops):
    sweep = build(ports, loops)
    expanded = ss.specs.sequencing.loop_captures(sweep)
    assert len(expanded) == len(ports) * (2 if loops else 1)


@PORT_SWEEPS
@pytest.mark.parametrize(('ports', 'loops', 'location'), REJECTED_PORTS)
def test_a_change_of_port_count_or_port_tuple_is_rejected(
    build, ports, loops, location
):
    match = re.escape('$.port: Expected') + '.*' + re.escape(f'at {location}')
    with pytest.raises(SpecValidationError, match=match):
        build(ports, loops)


def test_validate_sweep_calls_the_source_hook_last_with_its_arguments():
    RecordingSource.calls.clear()
    sweep = make_sweep(captures=(make_capture(),), source=RECORDING_SOURCE)
    assert RecordingSource.calls == [(sweep, None)]

    info = ss.specs.SourceInfo(num_rx_ports=2)
    ss.specs.action.validate_sweep(sweep, info)
    assert RecordingSource.calls[1:] == [(sweep, info)]

    RecordingSource.calls.clear()
    with pytest.raises(SpecValidationError, match=re.escape('$.port')):
        make_sweep(
            captures=(make_capture(port=(0, 1)), make_capture()),
            source=RECORDING_SOURCE,
        )
    assert RecordingSource.calls == []


@pytest.mark.parametrize(
    'strobe, accepted',
    [(0.5e-3, True), (0.3e-3, False), (None, True)],
    ids=['divides', 'remainder', 'no_strobe'],
)
def test_a_burst_capture_duration_is_a_whole_number_of_strobe_periods(strobe, accepted):
    """a burst capture with a 1 ms duration is accepted with a 0.5 ms strobe and
    rejected with a 0.3 ms strobe, located at the capture. A capture with burst 1 is
    not checked."""
    source = SOURCE.replace(trigger_strobe=strobe)
    burst = make_capture(burst=3)
    if accepted:
        assert make_sweep(captures=(burst,), source=source)
        return
    match = (
        re.escape('$.duration: Expected a whole number of `trigger_strobe` periods')
        + '.*'
        + re.escape('at $.captures[0]')
    )
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(captures=(burst,), source=source)
    assert make_sweep(captures=(make_capture(),), source=source)


def test_a_trigger_without_its_measurement_is_rejected_at_the_source():
    source = SOURCE.replace(signal_trigger='cellular_5g_pss_sync')
    match = re.escape('$.source.signal_trigger: signal_trigger')
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(captures=(make_capture(),), source=source)


def test_file_sources_skip_the_resampler_design_but_not_the_filter():
    """the sample rate of the file, not `master_clock_rate`, is the input rate of the
    resampler design"""
    source = ss.specs.MATSource(path='absent.mat', master_clock_rate=1e6)
    capture = ss.specs.FileCapture(
        port=0, sample_rate=2e6, duration=1e-3, host_resample=False
    )
    with pytest.raises(ValueError, match='upsampling requires host_resample'):
        ss.lib.compute.design_resampler(capture, source.master_clock_rate)

    cls = ss.bindings.mat_file.sensor.sweep_spec_cls
    assert cls(source=source, captures=(capture,)).captures == (capture,)

    filtered = capture.replace(analysis_bandwidth=capture.sample_rate - 1e3)
    with pytest.raises(SpecValidationError, match='analysis_bandwidth'):
        cls(source=source, captures=(filtered,))


@pytest.mark.parametrize('path', IN_TREE_SWEEPS, ids=lambda p: p.name)
def test_in_tree_sweeps_still_load(path):
    spec = ss.read_yaml_spec(path)
    for site_spec in ss.specs.action.site_specs(spec):
        sweep = as_sweep(site_spec)
        assert len(ss.specs.sequencing.loop_captures(sweep)) > 0


@pytest.mark.skipif(not DOWNSTREAM_SWEEP.exists(), reason='not checked in')
def test_downstream_sweep_still_loads():
    sweep = ss.read_yaml_spec(DOWNSTREAM_SWEEP)
    assert len(ss.specs.sequencing.loop_captures(as_sweep(sweep))) > 0


# %% resolve_site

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
    sweep = make_sweep(sites=site_entries({key: entries[key] for key in keys}))

    resolved = ss.specs.action.resolve_site(sweep, source_id, source_name)

    assert resolved.captures == expected
    assert resolved.sites == {}
    assert ss.specs.sequencing.loop_captures(resolved) == expected
    assert resolved == make_sweep(captures=expected)


@pytest.mark.parametrize(
    ('source_id', 'source_name'),
    [('ffff', 'radio-04'), (None, 'radio-04'), ('ffff', None), (None, None)],
)
def test_a_source_without_an_entry_is_rejected_at_sites(source_id, source_name):
    sweep = make_sweep(sites=site_entries({SOURCE_ID: BY_ID, SOURCE_NAME: BY_NAME}))

    with pytest.raises(SpecValidationError) as info:
        ss.specs.action.resolve_site(sweep, source_id, source_name)

    assert info.value.path == ('.sites',)
    assert sa.specs.helpers.pointers_of(info.value) == ('/sites', [])


def test_a_spec_without_sites_is_returned_unchanged():
    sweep = make_sweep(captures=BY_ID)
    assert ss.specs.action.resolve_site(sweep, SOURCE_ID, None) is sweep

    no_plan = ss.specs.ActionSpec(source=SOURCE)
    assert ss.specs.action.resolve_site(no_plan, SOURCE_ID, None) is no_plan


def test_site_specs_has_one_resolved_copy_per_site_key():
    sweep = make_sweep(sites=site_entries({SOURCE_ID: BY_ID, SOURCE_NAME: BY_NAME}))

    by_id, by_name = ss.specs.action.site_specs(sweep)

    assert by_id == ss.specs.action.resolve_site(sweep, SOURCE_ID, None)
    assert by_name == ss.specs.action.resolve_site(sweep, None, SOURCE_NAME)
    plain = make_sweep(captures=BY_ID)
    assert ss.specs.action.site_specs(plain) == (plain,)


def test_the_loops_of_the_spec_expand_over_the_selected_entry():
    sweep = make_sweep(
        sites=site_entries({SOURCE_ID: BY_ID, SOURCE_NAME: BY_NAME}),
        loops=(ss.specs.List(field='frequency_offset', values=(-1e5, 1e5)),),
    )

    resolved = ss.specs.action.resolve_site(sweep, None, SOURCE_NAME)

    expanded = ss.specs.sequencing.loop_captures(resolved)
    assert [(c.port, c.frequency_offset) for c in expanded] == [(1, -1e5), (1, 1e5)]


@pytest.mark.parametrize(
    ('error', 'path', 'locations'),
    [
        (
            SpecValidationError('m', ('.captures', '[2]', '.gain'), ('.captures[2]',)),
            ('.sites', "['radio-03']", '.captures', '[2]', '.gain'),
            (".sites['radio-03'].captures[2]",),
        ),
        (
            SpecValidationError(
                'm', ('.loops', '[0]'), (".loops: {'port': 0}", '.captures[0]')
            ),
            ('.loops', '[0]'),
            (".loops: {'port': 0}", ".sites['radio-03'].captures[0]"),
        ),
        (
            SpecValidationError('m', ('.captures',)),
            ('.sites', "['radio-03']", '.captures'),
            (),
        ),
        (
            SpecValidationError('m', ('.ports',), ('.ports[1]',)),
            ('.ports',),
            ('.ports[1]',),
        ),
        (
            SpecValidationError('m', ('.captures_extra',), ('.captures_extra[0]',)),
            ('.captures_extra',),
            ('.captures_extra[0]',),
        ),
        (SpecValidationError('m'), (), ()),
    ],
    ids=[
        'path_and_location',
        'location_only',
        'whole_list',
        'field_unset_in_the_entry',
        'longer_name',
        'bare',
    ],
)
def test_a_failure_under_captures_is_relocated_to_the_site_entry(
    error, path, locations
):
    wrapped = SpecValidationError('first', (), (), (error,))
    relocated = ss.specs.action._at_site_entry(wrapped, 'radio-03', ('captures',))

    assert (relocated.message, relocated.path) == ('first', ())
    (other,) = relocated.others
    assert (other.message, other.path, other.locations) == ('m', path, locations)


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
    largest = max(max(ss.specs.captures.ensure_tuple(p)) for p in ports)
    match = re.escape(f'$.ports: Expected at least {largest + 1} entries')
    with pytest.raises(SpecValidationError, match=match) as info:
        make_sweep(**kws)
    assert info.value.locations == ('.captures[0]',)


def test_port_info_is_checked_at_the_ports_of_a_loop():
    loops = (ss.specs.List(field='port', values=(0, 2)),)
    with pytest.raises(SpecValidationError, match='at least 3 entries'):
        make_sweep(captures=(make_capture(),), loops=loops, ports=ANTENNAS)


class _AntennaCapture(type(make_capture())):
    antenna_name: str = ''


def test_a_port_coordinate_named_like_a_capture_field_is_rejected():
    captures = (_AntennaCapture(**make_capture_kws()),)
    match = re.escape('$.ports: Object sets the port coordinate `antenna_name`')
    with pytest.raises(SpecValidationError, match=match):
        ss.specs.Sweep(source=SOURCE, captures=captures, ports=ANTENNAS)
    diode = ss.specs.NoiseDiodeInfo(enr=15.0, ambient_temperature=290.0)
    ss.specs.Sweep(source=SOURCE, captures=captures, ports=(diode,))


# %% resolve_site with ports in the entries

ELSEWHERE_INFO = (ss.specs.MeasurementInfo(name='generator'),)


@pytest.mark.parametrize(
    ('source_id', 'source_name', 'expected'),
    [
        (SOURCE_ID, SOURCE_NAME, ANTENNAS),
        ('ffff', SOURCE_NAME, ELSEWHERE_INFO),
        (None, SOURCE_NAME, ELSEWHERE_INFO),
    ],
    ids=['id first', 'name', 'name only'],
)
def test_the_ports_of_the_entry_for_the_source_replace_ports(
    source_id, source_name, expected
):
    sweep = make_sweep(
        captures=BY_ID,
        sites=site_entries(ports={SOURCE_NAME: ELSEWHERE_INFO, SOURCE_ID: ANTENNAS}),
    )
    resolved = ss.specs.action.resolve_site(sweep, source_id, source_name)
    assert resolved.ports == expected
    assert resolved.sites == {}
    assert resolved.captures == BY_ID
    assert not ss.specs.action.has_site_entries(resolved)


def test_one_key_selects_the_captures_and_the_ports_of_an_entry():
    sweep = make_sweep(
        sites=site_entries(
            {SOURCE_ID: BY_ID, SOURCE_NAME: BY_NAME},
            {SOURCE_ID: ANTENNAS, SOURCE_NAME: (None, *ELSEWHERE_INFO)},
        )
    )
    resolved = ss.specs.action.resolve_site(sweep, SOURCE_ID, SOURCE_NAME)
    assert (resolved.captures, resolved.ports) == (BY_ID, ANTENNAS)


def test_an_entry_without_ports_keeps_the_ports_of_the_spec():
    sweep = make_sweep(ports=ANTENNAS, sites=site_entries({SOURCE_ID: BY_ID}))
    resolved = ss.specs.action.resolve_site(sweep, SOURCE_ID, None)
    assert (resolved.captures, resolved.ports) == (BY_ID, ANTENNAS)


def test_a_spec_with_ports_in_a_site_entry_is_not_expanded():
    sweep = make_sweep(captures=BY_ID, sites=site_entries(ports={SOURCE_ID: ANTENNAS}))
    with pytest.raises(SpecValidationError) as info:
        ss.specs.sequencing.loop_captures(sweep)
    assert info.value.path == ('.sites',)
