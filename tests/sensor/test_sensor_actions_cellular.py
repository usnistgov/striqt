"""striqt.sensor.lib.actions.cellular: the channel table of a `Cellular5GNRSweep`
resolved into radio settings and analysis adjustments, the generated analysis, and
the runner that builds and runs the plain `Sweep`
"""

from __future__ import annotations

import typing
from fractions import Fraction

import msgspec
import pytest
from sweep_strategies import (
    CELL_CHANNEL,
    CELL_LABEL,
    SOURCE,
    CellularAnalyses,
    make_cell_channel,
    make_cellular_capture,
    make_cellular_runner,
    make_cellular_sweep,
    make_cellular_sweep_kws,
    restricted_cellular_binding,
)
from synthetic_sources import run_in_memory

import striqt.analysis as sa
import striqt.sensor as ss
from striqt.sensor.lib.actions import (
    Cellular5GNRSweepRunner,
    cellular,
    registry,
)

H = ss.specs.sequencing
SCS = 30e3
# TS 38.211 §4.3.2: 14 symbols per slot with a normal cyclic prefix, 2**mu slots per
# 1 ms subframe, so 280 symbols per 10 ms frame at 30 kHz (mu = 1)
SYMBOL_30K = Fraction(1, 28000)
FRAME = 10e-3
PSS_TRIGGER = 'cellular_5g_pss_sync'
GAIN_LOOP = ss.specs.List(field='gain', values=(0, -10))
FC_LOOP = ss.specs.List(field='center_frequency', values=(3750e6, 3900e6))

# every block enabled, with the free parameters of sweeps/site/site-cellular.yaml
BLOCKS = {
    'spectrogram': sa.specs.SpectrogramSettings(
        window=('kaiser', 11.884), lo_bandstop=120e3
    ),
    'power_spectral_density': sa.specs.PowerSpectralDensitySettings(
        window=('kaiser', 11.884), time_statistic=('mean', 0.5, 'max')
    ),
    'cellular_resource_power_histogram': sa.specs.CellularResourcePowerHistogramSettings(
        window=('kaiser', 11.884),
        power_low=-150,
        power_high=0,
        power_resolution=0.1,
        average_rbs=True,
    ),
    'cellular_5g_pss_correlation': sa.specs.Cellular5GNRSSBCorrelatorSettings(),
    'cellular_5g_pss_sync': sa.specs.Cellular5GNRSSBSyncSettings(
        per_port=True, max_beams=4
    ),
    'cellular_5g_ssb_spectrogram': sa.specs.Cellular5GNRSSBSpectrogramSettings(
        lo_bandstop=120e3
    ),
    'cyclic_channel_power': sa.specs.CyclicChannelPowerSettings(),
    'channel_power_time_series': sa.specs.CellularChannelPowerTimeSeriesSettings(),
    'channel_power_histogram': sa.specs.CellularChannelPowerHistogramSettings(
        power_low=-150, power_high=0, power_resolution=0.1
    ),
    'cellular_cyclic_autocorrelation': sa.specs.CellularCyclicAutocorrelatorSettings(),
    'iq_waveform': sa.specs.IQWaveform(),
}

# the OFDM symbol grid
GRID = {
    'frequency_resolution': SCS / 2,
    'fractional_overlap': Fraction(13, 28),
    'window_fill': Fraction(15, 28),
}

# block field -> (measurement name, the parameters filled from the spacing). A resource
# block is 12 subcarriers (TS 38.211 §4.4.4.1)
MEASUREMENTS = {
    'spectrogram': ('spectrogram', {**GRID, 'integration_bandwidth': 12 * SCS}),
    'power_spectral_density': (
        'power_spectral_density',
        {**GRID, 'integration_bandwidth': SCS},
    ),
    'cellular_resource_power_histogram': (
        'cellular_resource_power_histogram',
        {'subcarrier_spacing': SCS},
    ),
    'cellular_5g_pss_correlation': (
        'cellular_5g_pss_correlation',
        {'subcarrier_spacing': SCS},
    ),
    'cellular_5g_pss_sync': (PSS_TRIGGER, {'subcarrier_spacing': SCS}),
    'cellular_5g_ssb_spectrogram': (
        'cellular_5g_ssb_spectrogram',
        {'subcarrier_spacing': SCS},
    ),
    'cyclic_channel_power': (
        'cyclic_channel_power',
        {'cyclic_period': FRAME, 'detector_period': SYMBOL_30K},
    ),
    'channel_power_time_series': (
        'channel_power_time_series',
        {'detector_period': SYMBOL_30K},
    ),
    'channel_power_histogram': (
        'channel_power_histogram',
        {'detector_period': SYMBOL_30K},
    ),
    'cellular_cyclic_autocorrelation': (
        'cellular_cyclic_autocorrelation',
        {'subcarrier_spacings': (SCS,)},
    ),
    'iq_waveform': ('iq_waveform', {}),
}


def enabled(analysis: ss.specs.BundledAnalysis) -> dict:
    """return the enabled measurement specs of `analysis` keyed by field name"""
    specs = {k: getattr(analysis, k) for k in analysis.__struct_fields__}
    return {k: v for k, v in specs.items() if v is not None}


def one_block_sweep(field: str, block=None, **kws):
    """return a cellular sweep over one 10 ms frame with only `field` enabled in the
    analysis"""
    block = BLOCKS[field] if block is None else block
    analysis = sa.specs.Cellular5GNRAnalysis(**{field: block})
    kws.setdefault('captures', (make_cellular_capture(duration=FRAME),))
    return make_cellular_sweep(analysis=analysis, **kws)


# %% ssb_symbol_indexes


@pytest.mark.parametrize(
    'ssb_case, expected', [(None, 'c'), ('b', 'b')], ids=['default_30khz', 'explicit']
)
def test_ssb_symbol_indexes_default_to_the_case_of_the_spacing(ssb_case, expected):
    assert cellular.ssb_symbol_indexes(make_cell_channel(ssb_case=ssb_case)) == expected


# %% match_channel

OTHER_CHANNEL = make_cell_channel(center_frequency=3900e6)
CHANNELS = {'3900 MHz': OTHER_CHANNEL, CELL_LABEL: CELL_CHANNEL}


@pytest.mark.parametrize(
    'center_frequency', [3750e6, (3750e6, 3750e6)], ids=['scalar', 'per_port']
)
def test_match_channel_selects_by_center_frequency(center_frequency):
    port = 0 if isinstance(center_frequency, float) else (0, 1)
    capture = make_cellular_capture(port=port, center_frequency=center_frequency)
    assert cellular.match_channel(capture, CHANNELS, 0) is CELL_CHANNEL


def test_match_channel_rejects_a_frequency_without_a_channel():
    capture = make_cellular_capture(center_frequency=3800e6)
    with pytest.raises(
        msgspec.ValidationError, match=r'captures\[3\]\.center_frequency'
    ):
        cellular.match_channel(capture, CHANNELS, 3)


def test_match_channel_rejects_ports_at_different_frequencies():
    capture = make_cellular_capture(port=(0, 1), center_frequency=(3750e6, 3900e6))
    with pytest.raises(
        msgspec.ValidationError, match=r'captures\[0\]\.center_frequency'
    ):
        cellular.match_channel(capture, CHANNELS, 0)


# %% resolve_capture
#
# nr_sample_rate is the smallest multiple of 896 x 30 kHz = 26.88 MS/s at or above the
# channel bandwidth plus a 250 kHz transition band


@pytest.mark.parametrize(
    'channel_kws, sample_rate',
    [
        ({'channel_bandwidth': 100e6}, 107.52e6),
        ({'channel_bandwidth': 40e6}, 53.76e6),
        ({'channel_bandwidth': 60e6}, 80.64e6),
        ({'channel_bandwidth': 60e6, 'min_sample_rate': 107.52e6}, 107.52e6),
    ],
    ids=['100MHz', '40MHz', '60MHz', '60MHz_min_rate'],
)
def test_resolve_capture_derives_the_radio_settings(channel_kws, sample_rate):
    channel = make_cell_channel(**channel_kws)
    resolved = cellular.resolve_capture(make_cellular_capture(), channel, 0)
    assert (resolved.sample_rate, resolved.analysis_bandwidth) == (
        sample_rate,
        channel.channel_bandwidth,
    )


def test_resolve_capture_merges_the_adjustments_under_those_of_the_capture():
    capture = make_cellular_capture(
        adjust_analysis={'max_beams': 2, 'frequency_offset': -1e6}
    )
    given = {'frequency_offset': 3e6, 'symbol_indexes': 'b'}
    resolved = cellular.resolve_capture(capture, CELL_CHANNEL, 0, given)
    assert dict(resolved.adjust_analysis) == {
        'max_beams': 2,
        'frequency_offset': -1e6,
        'symbol_indexes': 'b',
    }


def test_resolve_capture_without_adjustments_keeps_those_of_the_capture():
    capture = make_cellular_capture(adjust_analysis={'max_beams': 2})
    resolved = cellular.resolve_capture(capture, CELL_CHANNEL, 0)
    assert dict(resolved.adjust_analysis) == {'max_beams': 2}


def test_resolve_capture_accepts_the_derived_sample_rate():
    capture = make_cellular_capture(sample_rate=107.52e6)
    resolved = cellular.resolve_capture(capture, CELL_CHANNEL, 0)
    assert (resolved.sample_rate, resolved.analysis_bandwidth) == (107.52e6, 100e6)


@pytest.mark.parametrize(
    'field, value', [('sample_rate', 53.76e6), ('analysis_bandwidth', 40e6)]
)
def test_resolve_capture_rejects_another_derived_value(field, value):
    capture = make_cellular_capture(**{field: value})
    with pytest.raises(msgspec.ValidationError) as info:
        cellular.resolve_capture(capture, CELL_CHANNEL, 1)
    assert f'captures[1].{field}' in str(info.value)
    assert 'min_sample_rate' in str(info.value)


# %% channel_analysis and check_signal_trigger


@pytest.mark.parametrize('field', list(MEASUREMENTS), ids=list(MEASUREMENTS))
def test_each_block_enables_its_measurement_with_the_spacing_filled(field):
    """the free parameters of the block are copied, the spacing-dependent parameters
    are filled, and no other measurement is enabled"""
    name, derived = MEASUREMENTS[field]
    spec = one_block_sweep(field)
    analysis = enabled(cellular.channel_analysis(spec, CELL_CHANNEL))
    assert list(analysis) == [name]
    measurement = analysis[name]
    assert {k: getattr(measurement, k) for k in derived} == derived
    block = BLOCKS[field]
    free = [k for k in block.__struct_fields__ if k not in derived]
    assert [getattr(measurement, k) for k in free] == [getattr(block, k) for k in free]


@pytest.mark.parametrize(
    'detector_period, expected',
    [(None, SYMBOL_30K), (Fraction(1, 4000), Fraction(1, 4000))],
    ids=['default_symbol', 'explicit'],
)
def test_time_series_detector_period_defaults_to_one_symbol(detector_period, expected):
    block = sa.specs.CellularChannelPowerTimeSeriesSettings(
        detector_period=detector_period
    )
    spec = one_block_sweep('channel_power_time_series', block)
    analysis = cellular.channel_analysis(spec, CELL_CHANNEL)
    assert analysis.channel_power_time_series.detector_period == expected


def test_channel_analysis_sets_the_channel_parameters_of_each_measurement():
    spec = make_cellular_sweep(
        captures=(make_cellular_capture(duration=FRAME),),
        analysis=sa.specs.Cellular5GNRAnalysis(**BLOCKS),
    )
    analysis = cellular.channel_analysis(spec, CELL_CHANNEL)

    ssb = {'frequency_offset': -40.08e6, 'subcarrier_spacing': SCS}
    expected = {
        'cellular_5g_pss_correlation': {**ssb, 'symbol_indexes': 'c'},
        'cellular_5g_pss_sync': {**ssb, 'symbol_indexes': 'c'},
        'cellular_5g_ssb_spectrogram': ssb,
        'cellular_resource_power_histogram': {
            'guard_bandwidths': (875e3, 575e3),
            'frame_slots': 'dddsuudddddddsuudddd',
            'special_symbols': 'ddddddfffffffu',
        },
        'cellular_cyclic_autocorrelation': {'frame_slots': 'dddsuudddddddsuudddd'},
    }
    for name, fields in expected.items():
        measurement = getattr(analysis, name)
        assert {k: getattr(measurement, k) for k in fields} == fields, name


def test_channel_analysis_is_the_group_of_the_binding():
    """the generated analysis is an instance of the `schema.analysis` of the binding,
    here a group restricted to the cellular measurements"""
    cls = restricted_cellular_binding().sensor.sweep_spec_cls
    block = sa.specs.Cellular5GNRAnalysis(
        channel_power_time_series=BLOCKS['channel_power_time_series']
    )
    spec = cls(**make_cellular_sweep_kws(analysis=block))
    assert type(cellular.channel_analysis(spec, CELL_CHANNEL)) is CellularAnalyses
    assert type(cellular.build_cellular_sweep(spec).analysis) is CellularAnalyses


def test_pss_trigger_requires_the_pss_sync_block():
    source = SOURCE.replace(signal_trigger=PSS_TRIGGER)
    with pytest.raises(
        msgspec.ValidationError, match=r'analysis\.cellular_5g_pss_sync'
    ):
        one_block_sweep('iq_waveform', source=source)


def test_pss_trigger_runs_with_the_pss_sync_block():
    source = SOURCE.replace(signal_trigger=PSS_TRIGGER)
    spec = one_block_sweep('cellular_5g_pss_sync', source=source)
    assert PSS_TRIGGER in enabled(cellular.build_cellular_sweep(spec).analysis)


def test_struct_trigger_needs_no_pss_sync_block():
    """the struct form of `signal_trigger` includes the trigger spec. The derived sweep
    triggers without the `cellular_5g_pss_sync` measurement in the analysis."""
    bundle = ss.specs.BuiltinTriggers(
        cellular_5g_pss_sync=sa.specs.Cellular5GNPSSSync(subcarrier_spacing=SCS)
    )
    spec = one_block_sweep('iq_waveform', source=SOURCE.replace(signal_trigger=bundle))
    sweep = cellular.build_cellular_sweep(spec)
    assert PSS_TRIGGER not in enabled(sweep.analysis)
    trigger = ss.lib.compute.get_trigger_from_spec(sweep.source, sweep.analysis)
    assert trigger is not None and trigger.info.name == PSS_TRIGGER


def test_other_string_trigger_is_rejected():
    source = SOURCE.replace(signal_trigger='cellular_5g_sss_sync')
    with pytest.raises(msgspec.ValidationError, match=r'source\.signal_trigger'):
        one_block_sweep('iq_waveform', source=source)


def test_measurement_name_trigger_with_its_block_is_rejected_at_the_trigger_field():
    """``spectrogram`` is a measurement and not a registered trigger. With the block
    of that name enabled, the spec is rejected at ``$.source.signal_trigger``."""
    source = SOURCE.replace(signal_trigger='spectrogram')
    with pytest.raises(msgspec.ValidationError, match=r'source\.signal_trigger'):
        one_block_sweep('spectrogram', source=source)


# %% the settings parts


def _optional_inner(field: msgspec.structs.FieldInfo) -> type[msgspec.Struct]:
    (inner,) = set(typing.get_args(field.type)) - {type(None)}
    return inner


MEASUREMENT_TYPES = {
    f.name: _optional_inner(f) for f in msgspec.structs.fields(sa.specs.BuiltinAnalyses)
}
SETTINGS_TYPES = {
    f.name: _optional_inner(f)
    for f in msgspec.structs.fields(sa.specs.Cellular5GNRAnalysis)
}
# the settings fields that are Optional where the measurement field is required
WIDENED = {
    'channel_power_time_series': {'detector_period'},
    'channel_power_histogram': {'detector_period'},
}


@pytest.mark.parametrize('name', list(SETTINGS_TYPES))
def test_cellular_settings_fields_are_those_of_the_measurement(name):
    spec_fields = {f.name: f for f in msgspec.structs.fields(MEASUREMENT_TYPES[name])}
    settings = {f.name: f for f in msgspec.structs.fields(SETTINGS_TYPES[name])}

    assert set(settings) <= set(spec_fields)
    for key, field in settings.items():
        ref = spec_fields[key]
        if key in WIDENED.get(name, ()):
            assert field.default is None
            assert set(typing.get_args(field.type)) == {ref.type, type(None)}
        else:
            assert (field.type, field.default) == (ref.type, ref.default)


# %% build_cellular_sweep and validate


def test_build_sweep_is_cached_on_the_spec():
    runner = make_cellular_runner()
    assert cellular.build_cellular_sweep(runner.spec) is runner.sweep


def test_build_sweep_is_the_bound_sweep_class():
    runner = make_cellular_runner()
    assert type(runner.sweep) is type(runner.spec).sweep_cls
    assert isinstance(runner.sweep, ss.specs.Sweep)
    assert not isinstance(runner.sweep, ss.specs.Cellular5GNRSweep)


def test_build_sweep_copies_the_document_fields():
    plot_hint = ss.specs.PlotOptions.from_dict({
        'data': {'sweep_index': 0},
        'plotter': {},
    })
    runner = make_cellular_runner(
        description=ss.specs.Description(summary='cellular'),
        extensions=ss.specs.Extension(import_name='extensions'),
        sink=ss.specs.ZarrSink(path='out.zarr', log_path='log.json'),
        plot_hint=plot_hint,
        options=ss.specs.SweepOptions(reuse_iq=True),
        loops=(GAIN_LOOP,),
    )
    doc, sweep = runner.spec, runner.sweep
    copied = set(type(doc).__struct_fields__) & set(type(sweep).__struct_fields__)
    copied -= {'captures', 'analysis'}
    assert {'description', 'extensions', 'sink', 'plot_hint', 'options', 'loops'} <= (
        copied
    )
    assert {f: getattr(sweep, f) for f in copied} == {
        f: getattr(doc, f) for f in copied
    }


def test_build_sweep_resolves_every_capture():
    captures = (make_cellular_capture(), make_cellular_capture(port=1))
    runner = make_cellular_runner(captures=captures)
    assert [c.port for c in runner.sweep.captures] == [0, 1]
    assert {(c.sample_rate, c.analysis_bandwidth) for c in runner.sweep.captures} == {
        (107.52e6, 100e6)
    }


def test_build_sweep_analysis_is_that_of_the_first_channel():
    analysis = sa.specs.Cellular5GNRAnalysis(**BLOCKS)
    captures = (make_cellular_capture(duration=FRAME),) * 2
    runner = make_cellular_runner(captures=captures, analysis=analysis)

    assert runner.sweep.analysis == cellular.channel_analysis(runner.spec, CELL_CHANNEL)
    assert [dict(c.adjust_analysis) for c in runner.sweep.captures] == [{}, {}]


# a channel at 3900 MHz that also differs from `CELL_CHANNEL` in the SSB frequency
# offset, the SSB case, and the guard bandwidths
SSB_CHANNEL = make_cell_channel(
    center_frequency=3900e6,
    ssb_frequency_offset=10.08e6,
    ssb_case='b',
    channel_guard_bandwidths=(0.0, 0.0),
)


@pytest.mark.parametrize(
    'fields, keys',
    [
        (
            tuple(BLOCKS),
            {'frequency_offset', 'symbol_indexes', 'guard_bandwidths'},
        ),
        (('cellular_5g_ssb_spectrogram',), {'frequency_offset'}),
        (('iq_waveform',), set()),
    ],
    ids=['every_block', 'cellular_5g_ssb_spectrogram', 'iq_waveform'],
)
def test_build_sweep_adjusts_the_parameters_that_differ_at_a_channel(fields, keys):
    captures = (
        make_cellular_capture(duration=FRAME),
        make_cellular_capture(duration=FRAME, center_frequency=3900e6),
    )
    runner = make_cellular_runner(
        captures=captures,
        cell_channels={CELL_LABEL: CELL_CHANNEL, '3900 MHz': SSB_CHANNEL},
        analysis=sa.specs.Cellular5GNRAnalysis(**{f: BLOCKS[f] for f in fields}),
    )
    first, second = runner.sweep.captures

    assert dict(first.adjust_analysis) == {}
    assert set(second.adjust_analysis) == keys
    adjusted = H.adjust_analysis(runner.sweep.analysis, second.adjust_analysis)
    assert adjusted == cellular.channel_analysis(runner.spec, SSB_CHANNEL)


def test_center_frequency_loop_is_rejected_at_construction():
    with pytest.raises(msgspec.ValidationError, match=r'loops\[0\]\.field'):
        make_cellular_sweep(loops=(FC_LOOP,))


# %% runner protocol


def test_registry_runs_the_cellular_sweep_with_its_runner():
    assert registry.lookup(make_cellular_sweep()) is Cellular5GNRSweepRunner


def test_in_memory_run_yields_one_dataset_per_capture_at_the_derived_rate():
    """the sample rate of a 20 MHz channel is 26.88 MS/s, and 1 ms of the time series
    at 30 kHz spacing is 28 symbols"""
    channel = make_cell_channel(channel_bandwidth=20e6)
    captures = (make_cellular_capture(), make_cellular_capture(gain=0))
    spec = make_cellular_sweep(
        captures=captures,
        cell_channels={CELL_LABEL: channel},
        analysis=sa.specs.Cellular5GNRAnalysis(
            channel_power_time_series=BLOCKS['channel_power_time_series']
        ),
    )
    datasets = run_in_memory(spec)
    assert [ds.gain.item() for ds in datasets] == [-10, 0]
    for ds in datasets:
        assert (ds.sample_rate.item(), ds.analysis_bandwidth.item()) == (26.88e6, 20e6)
        assert ds.channel_power_time_series.sizes['time_elapsed'] == 28
        assert ds.attrs['cell_channels'] == {CELL_LABEL: channel.to_dict()}
