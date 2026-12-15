"""the cellular action: the generated analysis, the sample rate check, and the runner."""

from __future__ import annotations

import functools
import typing
from fractions import Fraction

import numpy as np
import pytest
from numeric_checks import COLA_LEVEL_DB, level_error_dB
from sweep_strategies import (
    CELL_FIELDS,
    SOURCE,
    CellularAnalyses,
    make_cellular_capture,
    make_cellular_runner,
    make_cellular_sweep,
    make_cellular_sweep_kws,
    restricted_cellular_binding,
)
from synthetic_sources import fs_sdr, run_in_memory

import striqt.analysis as sa
import striqt.sensor as ss
import striqt.waveform as sw
from striqt.sensor.lib.actions import (
    Cellular5GNRSweepRunner,
    cellular,
    registry,
)

S = ss.specs.sequencing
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
    specs = {k: getattr(analysis, k) for k in sa.specs.helpers.field_names(analysis)}
    return {k: v for k, v in specs.items() if v is not None}


def one_block_sweep(field: str, block=None, **kws):
    """return a cellular sweep over one 10 ms frame with only `field` enabled in the
    analysis"""
    block = BLOCKS[field] if block is None else block
    analysis = sa.specs.Cellular5GNRAnalysis(**{field: block})
    kws.setdefault('captures', (make_cellular_capture(duration=FRAME),))
    return make_cellular_sweep(analysis=analysis, **kws)


# a 40 MHz channel at 3900 MHz that also differs from `CELL_FIELDS` in the SSB
# frequency offset, the SSB case, and the guard bandwidths. The minimum sample rate
# is 53.76 MS/s (2 x 896 x 30 kHz).
OTHER_CELL_FIELDS = {
    'center_frequency': 3900e6,
    'sample_rate': 53.76e6,
    'analysis_bandwidth': 40e6,
    'ssb_frequency_offset': 10.08e6,
    'ssb_case': 'b',
    'guard_bandwidth_lower': 0.0,
    'guard_bandwidth_upper': 0.0,
}

# %% cellular_analysis and check_signal_trigger


@pytest.mark.parametrize('field', list(MEASUREMENTS), ids=list(MEASUREMENTS))
def test_each_block_enables_its_measurement_with_the_spacing_filled(field):
    """the free parameters of the block are copied, the spacing-dependent parameters
    are filled, and no other measurement is enabled"""
    name, filled = MEASUREMENTS[field]
    spec = one_block_sweep(field)
    analysis = enabled(cellular.cellular_analysis(spec))
    assert list(analysis) == [name]
    measurement = analysis[name]
    assert {k: getattr(measurement, k) for k in filled} == filled
    block = BLOCKS[field]
    free = [k for k in sa.specs.helpers.field_names(block) if k not in filled]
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
    analysis = cellular.cellular_analysis(spec)
    assert analysis.channel_power_time_series.detector_period == expected


def test_cellular_analysis_is_the_same_for_every_channel():
    analysis = sa.specs.Cellular5GNRAnalysis(**BLOCKS)
    first = make_cellular_capture(duration=FRAME)
    other = make_cellular_capture(duration=FRAME, **OTHER_CELL_FIELDS)
    generated = [
        cellular.cellular_analysis(
            make_cellular_sweep(captures=captures, analysis=analysis)
        )
        for captures in ((first,), (other,), (first, other))
    ]
    assert generated[0] == generated[1] == generated[2]


def test_cellular_analysis_is_the_group_of_the_binding():
    """the generated analysis is an instance of the `schema.analysis` of the binding,
    here a group restricted to the cellular measurements"""
    cls = restricted_cellular_binding().sensor.sweep_spec_cls
    block = sa.specs.Cellular5GNRAnalysis(
        channel_power_time_series=BLOCKS['channel_power_time_series']
    )
    spec = cls(**make_cellular_sweep_kws(analysis=block))
    assert type(cellular.cellular_analysis(spec)) is CellularAnalyses
    assert type(cellular.build_cellular_sweep(spec).analysis) is CellularAnalyses


def test_pss_trigger_requires_the_pss_sync_block():
    source = SOURCE.replace(signal_trigger=PSS_TRIGGER)
    with pytest.raises(
        sa.specs.ValidationError, match=r'analysis\.cellular_5g_pss_sync'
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
    source = SOURCE.replace(signal_trigger='cellular_5g_pss_correlation')
    with pytest.raises(sa.specs.ValidationError, match=r'source\.signal_trigger'):
        one_block_sweep('iq_waveform', source=source)


def test_measurement_name_trigger_with_its_block_is_rejected_at_the_trigger_field():
    """``spectrogram`` is a measurement and not a registered trigger. With the block
    of that name enabled, the spec is rejected at ``$.source.signal_trigger``."""
    source = SOURCE.replace(signal_trigger='spectrogram')
    with pytest.raises(sa.specs.ValidationError, match=r'source\.signal_trigger'):
        one_block_sweep('spectrogram', source=source)


# %% the settings parts


def _optional_inner(field: sa.specs.helpers.SpecField) -> type:
    (inner,) = set(typing.get_args(field.type)) - {type(None)}
    return inner


MEASUREMENT_TYPES = {
    f.name: _optional_inner(f)
    for f in sa.specs.helpers.spec_fields(sa.specs.BuiltinAnalyses)
}
SETTINGS_TYPES = {
    f.name: _optional_inner(f)
    for f in sa.specs.helpers.spec_fields(sa.specs.Cellular5GNRAnalysis)
}
# the settings fields that are Optional where the measurement field is required
WIDENED = {
    'channel_power_time_series': {'detector_period'},
    'channel_power_histogram': {'detector_period'},
}


@pytest.mark.parametrize('name', list(SETTINGS_TYPES))
def test_cellular_settings_fields_are_those_of_the_measurement(name):
    spec_fields = {
        f.name: f for f in sa.specs.helpers.spec_fields(MEASUREMENT_TYPES[name])
    }
    settings = {f.name: f for f in sa.specs.helpers.spec_fields(SETTINGS_TYPES[name])}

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
    copied = set(sa.specs.helpers.field_names(type(doc))) & set(
        sa.specs.helpers.field_names(type(sweep))
    )
    copied -= {'analysis'}
    assert {
        'description',
        'extensions',
        'sink',
        'plot_hint',
        'options',
        'loops',
        'captures',
    } <= copied
    assert {f: getattr(sweep, f) for f in copied} == {
        f: getattr(doc, f) for f in copied
    }


def test_build_sweep_analysis_is_the_generated_analysis_for_every_capture():
    captures = (
        make_cellular_capture(duration=FRAME),
        make_cellular_capture(duration=FRAME, **OTHER_CELL_FIELDS),
    )
    runner = make_cellular_runner(
        captures=captures, analysis=sa.specs.Cellular5GNRAnalysis(**BLOCKS)
    )

    assert runner.sweep.captures == captures
    assert runner.sweep.analysis == cellular.cellular_analysis(runner.spec)
    assert S.loop_captures(runner.sweep) == captures


def test_center_frequency_loop_expands_the_capture():
    runner = make_cellular_runner(loops=(FC_LOOP,))
    expanded = S.loop_captures(runner.sweep)
    assert [c.center_frequency for c in expanded] == list(FC_LOOP.values)


# %% check_sample_rates
#
# nr_sample_rate is the smallest multiple of 896 x 30 kHz = 26.88 MS/s at or above the
# channel bandwidth plus a 250 kHz transition band

MINIMUM_RATES = {100e6: 107.52e6, 60e6: 80.64e6, 40e6: 53.76e6, 20e6: 26.88e6}


@pytest.mark.parametrize('bandwidth', list(MINIMUM_RATES))
def test_sample_rate_at_the_minimum_is_accepted(bandwidth):
    rate = MINIMUM_RATES[bandwidth]
    capture = make_cellular_capture(analysis_bandwidth=bandwidth, sample_rate=rate)
    runner = make_cellular_runner(captures=(capture,))
    assert runner.sweep.captures == (capture,)


def test_sample_rate_above_the_minimum_is_accepted():
    capture = make_cellular_capture(analysis_bandwidth=60e6, sample_rate=107.52e6)
    runner = make_cellular_runner(captures=(capture,))
    assert runner.sweep.captures == (capture,)


@pytest.mark.parametrize('bandwidth', list(MINIMUM_RATES))
def test_sample_rate_below_the_minimum_is_rejected_at_the_capture(bandwidth):
    minimum = MINIMUM_RATES[bandwidth]
    captures = (
        make_cellular_capture(),
        make_cellular_capture(analysis_bandwidth=bandwidth, sample_rate=minimum / 2),
    )
    with pytest.raises(sa.specs.ValidationError) as info:
        make_cellular_sweep(captures=captures)
    message = str(info.value)
    assert message.startswith('$.sample_rate: ')
    assert repr(minimum) in message
    assert message.endswith('at $.captures[1]')


def test_looped_sample_rate_below_the_minimum_is_rejected_at_the_loop_point():
    loop = ss.specs.List(field='sample_rate', values=(107.52e6, 53.76e6))
    with pytest.raises(sa.specs.ValidationError) as info:
        make_cellular_sweep(loops=(loop,))
    message = str(info.value)
    assert repr(107.52e6) in message
    assert message.endswith("at $.loops: {'sample_rate': 53760000.0} on $.captures[0]")


def test_analysis_bandwidth_that_is_no_channel_bandwidth_is_rejected():
    fields = {k: v for k, v in CELL_FIELDS.items() if k != 'analysis_bandwidth'}
    capture = ss.specs.captures.get_capture_type(make_cellular_sweep())(
        port=0, gain=-10, duration=1e-3, **fields
    )
    with pytest.raises(
        sa.specs.ValidationError, match=r'^\$\.analysis_bandwidth: .*captures\[0\]'
    ):
        make_cellular_sweep(captures=(capture,))


def test_check_sample_rates_accepts_the_captures_of_a_valid_spec():
    assert cellular.check_sample_rates(make_cellular_sweep()) is None


# %% check_ssb_cases

PSS_SOURCES = {
    'string': SOURCE.replace(signal_trigger=PSS_TRIGGER),
    'struct': SOURCE.replace(
        signal_trigger=ss.specs.BuiltinTriggers(
            cellular_5g_pss_sync=sa.specs.Cellular5GNPSSSync(subcarrier_spacing=SCS)
        )
    ),
}


@pytest.mark.parametrize('case', ['auto', 'b', 'c'])
@pytest.mark.parametrize('field', ['cellular_5g_pss_correlation', PSS_TRIGGER])
def test_ssb_case_at_30_khz_is_accepted(field, case):
    capture = make_cellular_capture(duration=FRAME, ssb_case=case)
    spec = one_block_sweep(field, captures=(capture,))
    assert cellular.build_cellular_sweep(spec).captures == (capture,)


@pytest.mark.parametrize('field', ['cellular_5g_pss_correlation', PSS_TRIGGER])
def test_ssb_case_of_another_spacing_is_rejected_at_the_capture(field):
    captures = (
        make_cellular_capture(duration=FRAME),
        make_cellular_capture(duration=FRAME, ssb_case='a'),
    )
    with pytest.raises(sa.specs.ValidationError) as info:
        one_block_sweep(field, captures=captures)
    message = str(info.value)
    assert message.startswith('$.ssb_case: ')
    assert message.endswith('at $.captures[1]')


def test_looped_ssb_case_is_rejected_at_the_loop_point():
    loop = ss.specs.List(field='ssb_case', values=('c', 'a'))
    with pytest.raises(sa.specs.ValidationError) as info:
        one_block_sweep(PSS_TRIGGER, loops=(loop,))
    message = str(info.value)
    assert message.startswith('$.ssb_case: ')
    assert message.endswith("at $.loops: {'ssb_case': 'a'} on $.captures[0]")


@pytest.mark.parametrize('trigger', list(PSS_SOURCES))
def test_ssb_case_is_checked_for_a_pss_trigger(trigger):
    blocks = {
        'string': sa.specs.Cellular5GNRAnalysis(
            cellular_5g_pss_sync=BLOCKS[PSS_TRIGGER]
        ),
        'struct': sa.specs.Cellular5GNRAnalysis(iq_waveform=BLOCKS['iq_waveform']),
    }
    captures = (make_cellular_capture(duration=FRAME, ssb_case='a'),)
    with pytest.raises(sa.specs.ValidationError, match=r'^\$\.ssb_case: '):
        make_cellular_sweep(
            captures=captures, analysis=blocks[trigger], source=PSS_SOURCES[trigger]
        )


def test_shared_spectrum_is_rejected_with_ssb_case_b():
    block = BLOCKS['cellular_5g_pss_correlation'].replace(shared_spectrum=True)
    captures = (make_cellular_capture(duration=FRAME, ssb_case='b'),)
    with pytest.raises(sa.specs.ValidationError, match=r'^\$\.ssb_case: .*shared'):
        one_block_sweep('cellular_5g_pss_correlation', block, captures=captures)


def test_ssb_case_is_checked_at_the_center_frequency_of_the_radio_context(
    monkeypatch,
):
    spec = one_block_sweep('cellular_5g_pss_correlation')
    radio = sa.specs.CellularContext(center_frequency=881e6)
    monkeypatch.setattr(type(spec.source), 'radio_context', lambda self, c: radio)
    seen = []

    def select(spacing, center_frequency, shared_spectrum, case):
        seen.append(center_frequency)
        return 'b'

    monkeypatch.setattr(sw.comms_5gnr, 'select_ssb_case', select)
    cellular.check_ssb_cases(spec)
    assert seen == [881e6]


def test_ssb_case_is_not_checked_without_a_sync_measurement():
    capture = make_cellular_capture(ssb_case='auto')
    spec = one_block_sweep('spectrogram', captures=(capture,))
    assert cellular.build_cellular_sweep(spec).captures == (capture,)


# %% check_frame_slots

TDD = CELL_FIELDS['frame_slots']
# a row is (capture fields, message start, message fragment)
FRAME_SLOTS_REJECTED = {
    'wrong_length': (
        {'frame_slots': 'dddsuuddd'},
        '$.frame_slots: Expected 1 or 20 slot characters',
        ', got 9',
    ),
    'unknown_character': (
        {'frame_slots': TDD[:-1] + 'x'},
        "$.frame_slots: Expected only 'd', 'u', or 's' slot characters",
        ", got 'x'",
    ),
    'unknown_single_character': (
        {'frame_slots': 'X', 'special_symbols': None},
        "$.frame_slots: Expected only 'd', 'u', or 's' slot characters",
        ", got 'x'",
    ),
    'special_slot_without_symbols': (
        {'special_symbols': None},
        '$.special_symbols: Expected `special_symbols`',
        "'s' slot",
    ),
    'uppercase_special_slot_without_symbols': (
        {'frame_slots': TDD.upper(), 'special_symbols': None},
        '$.special_symbols: Expected `special_symbols`',
        "'s' slot",
    ),
}
FRAME_SLOTS_ACCEPTED = {
    'unset': {'frame_slots': None, 'special_symbols': None},
    'one_character': {'frame_slots': 'd', 'special_symbols': None},
    'uppercase_one_character': {'frame_slots': 'D', 'special_symbols': None},
    'whole_frame': {},
    'uppercase_whole_frame': {'frame_slots': TDD.upper()},
}


@pytest.mark.parametrize(
    'case', list(FRAME_SLOTS_REJECTED), ids=list(FRAME_SLOTS_REJECTED)
)
def test_frame_slots_are_rejected_at_the_capture(case):
    fields, start, fragment = FRAME_SLOTS_REJECTED[case]
    captures = (make_cellular_capture(), make_cellular_capture(**fields))
    with pytest.raises(sa.specs.ValidationError) as info:
        make_cellular_sweep(captures=captures)
    message = str(info.value)
    assert message.startswith(start)
    assert fragment in message
    assert message.endswith('at $.captures[1]')


@pytest.mark.parametrize(
    'case', list(FRAME_SLOTS_ACCEPTED), ids=list(FRAME_SLOTS_ACCEPTED)
)
def test_frame_slots_of_a_whole_frame_are_accepted(case):
    capture = make_cellular_capture(**FRAME_SLOTS_ACCEPTED[case])
    runner = make_cellular_runner(captures=(capture,))
    assert runner.sweep.captures == (capture,)


def test_looped_frame_slots_are_rejected_at_the_loop_point():
    loop = ss.specs.List(field='frame_slots', values=('d', 'dddsuuddd'))
    with pytest.raises(sa.specs.ValidationError) as info:
        make_cellular_sweep(loops=(loop,))
    message = str(info.value)
    assert message.startswith('$.frame_slots: Expected 1 or 20 slot characters')
    assert message.endswith("at $.loops: {'frame_slots': 'dddsuuddd'} on $.captures[0]")


# %% runner protocol


def test_registry_runs_the_cellular_sweep_with_its_runner():
    assert registry.lookup(make_cellular_sweep()) is Cellular5GNRSweepRunner


def test_in_memory_run_yields_one_dataset_per_capture():
    channel = {'analysis_bandwidth': 20e6, 'sample_rate': 26.88e6}
    captures = (
        make_cellular_capture(**channel),
        make_cellular_capture(gain=0, ssb_frequency_offset=-5.04e6, **channel),
    )
    spec = make_cellular_sweep(
        captures=captures,
        analysis=sa.specs.Cellular5GNRAnalysis(
            channel_power_time_series=BLOCKS['channel_power_time_series']
        ),
    )
    datasets = run_in_memory(spec)
    assert [ds.gain.item() for ds in datasets] == [-10, 0]
    assert [ds.ssb_frequency_offset.item() for ds in datasets] == [-40.08e6, -5.04e6]
    for ds in datasets:
        assert (ds.sample_rate.item(), ds.analysis_bandwidth.item()) == (26.88e6, 20e6)
        assert ds.channel_power_time_series.sizes['time_elapsed'] == 28
        assert ds.guard_bandwidth_lower.item() == CELL_FIELDS['guard_bandwidth_lower']
        assert ds.frame_slots.item() == CELL_FIELDS['frame_slots']
        assert ds.attrs['subcarrier_spacing'] == SCS


# %% the cellular context of each capture, through a sweep

NARROW = {
    'analysis_bandwidth': 20e6,
    'sample_rate': 26.88e6,
    'ssb_frequency_offset': 0.0,
    'guard_bandwidth_lower': 0.0,
    'guard_bandwidth_upper': 0.0,
}


def narrow_captures(*fields: dict) -> tuple:
    return tuple(
        make_cellular_capture(**{**NARROW, 'duration': FRAME, **kws}) for kws in fields
    )


def run_block(field: str, *fields: dict) -> list:
    spec = one_block_sweep(field, captures=narrow_captures(*fields))
    name, _ = MEASUREMENTS[field]
    return [ds[name] for ds in run_in_memory(spec)]


SSB_GRIDS = {'b': (4, 4 * 274), 'c': (8, 5 * 274)}


def test_pss_correlation_grid_follows_the_ssb_case_of_each_capture():
    fields = [{'center_frequency': 2.5e9, 'ssb_case': case} for case in SSB_GRIDS]
    results = run_block('cellular_5g_pss_correlation', *fields)
    sizes = [
        (da.sizes['cellular_ssb_beam_index'], da.sizes['cellular_ssb_lag'])
        for da in results
    ]
    assert sizes == list(SSB_GRIDS.values())


def test_pss_correlation_band_is_centered_at_the_ssb_frequency_offset():
    tone = 10 * SCS
    fields = [
        {'frequency_offset': tone, 'ssb_frequency_offset': offset}
        for offset in (0.0, -90 * SCS)
    ]
    results = run_block('cellular_5g_pss_correlation', *fields)
    in_band, out_of_band = (np.abs(da.values).max() for da in results)
    assert abs(level_error_dB(in_band, 127**-0.5)) < COLA_LEVEL_DB
    assert out_of_band < 1e-3 * in_band


def test_autocorrelation_has_no_uplink_without_an_uplink_slot():
    fields = [{'frame_slots': 'd', 'special_symbols': None}, {'frame_slots': TDD}]
    downlink_only, tdd = run_block('cellular_cyclic_autocorrelation', *fields)
    assert downlink_only.link_direction.values.tolist() == ['downlink', 'uplink']
    assert np.isfinite(downlink_only.sel(link_direction='downlink').values).all()
    assert np.isnan(downlink_only.sel(link_direction='uplink').values).all()
    assert np.isfinite(tdd.values).all()


TDD_DOWNLINK_SYMBOLS = 14 * 14 + 2 * 6 - 1
TDD_UPLINK_SYMBOLS = 4 * 14 + 2 * 1


def test_resource_histogram_splits_the_fraction_by_the_frame_slots():
    fields = [{'frame_slots': 'd', 'special_symbols': None}, {'frame_slots': TDD}]
    downlink_only, tdd = run_block('cellular_resource_power_histogram', *fields)
    assigned = TDD_DOWNLINK_SYMBOLS + TDD_UPLINK_SYMBOLS
    expected = [TDD_DOWNLINK_SYMBOLS / assigned, TDD_UPLINK_SYMBOLS / assigned]
    bins = 'cellular_resource_power_bin'
    assert downlink_only.sum(bins).values.ravel().tolist() == [1.0, 0.0]
    assert tdd.sum(bins).values.ravel() == pytest.approx(expected, rel=1e-6)


@pytest.fixture
def trigger_calls(monkeypatch):
    calls = []
    call = sa.Trigger.__call__

    def spy(self, iq, capture, radio=None):
        calls.append((self.info.name, capture, radio))
        return call(self, iq, capture, radio)

    monkeypatch.setattr(sa.Trigger, '__call__', spy)
    return calls


# a row is (source, enabled blocks, trigger measurement). `iq_waveform` reads the
# aligned IQ, so the trigger runs once for each capture.
TRIGGER_SWEEPS = {
    'pss_string': (PSS_SOURCES['string'], ('iq_waveform', PSS_TRIGGER), PSS_TRIGGER),
    'pss_struct': (PSS_SOURCES['struct'], ('iq_waveform',), PSS_TRIGGER),
}


@pytest.mark.parametrize('case', list(TRIGGER_SWEEPS), ids=list(TRIGGER_SWEEPS))
def test_trigger_receives_the_cellular_context_of_each_capture(trigger_calls, case):
    source, fields, name = TRIGGER_SWEEPS[case]
    analysis = sa.specs.Cellular5GNRAnalysis(**{f: BLOCKS[f] for f in fields})
    captures = narrow_captures(
        {'ssb_case': 'b'}, {'ssb_case': 'c', 'ssb_frequency_offset': -48 * SCS}
    )
    spec = make_cellular_sweep(captures=captures, analysis=analysis, source=source)

    run_in_memory(spec)

    assert [call[:2] for call in trigger_calls] == [(name, c) for c in captures]
    radios = [radio for _, _, radio in trigger_calls]
    assert radios == [spec.source.radio_context(c) for c in captures]
    assert [type(radio) for radio in radios] == [sa.specs.CellularContext] * 2
    assert [(r.ssb_case, r.ssb_frequency_offset) for r in radios] == [
        ('b', 0.0),
        ('c', -48 * SCS),
    ]


# %% the delay of a planted SSB, through a sweep

SYNC_RATE = 7.68e6
PLANTED_DELAY = 1001
# the first candidate SSB starts at OFDM symbol 4 in case B and at OFDM symbol 2 in
# case C (3GPP TS 38.213 §4.1)
FIRST_SSB_SYMBOL = {'b': 4, 'c': 2}
PLANTED = {'ssb_frequency_offset': -48 * SCS}


@functools.lru_cache
def ssb_symbols(capture) -> tuple:
    """return a (start index, IQ samples) pair for the PSS and one for the SSS."""
    args = (capture.sample_rate, SCS, capture.ssb_frequency_offset)
    nfft = round(capture.sample_rate / SCS)
    symbols = []
    # the cyclic prefix of the first OFDM symbol in a 30 kHz slot is 16 samples
    # longer than the other prefixes, at an FFT size of 1024 (3GPP TS 38.211 §5.3.1)
    for i, build in enumerate((sw.comms_5gnr.pss_5g_nr, sw.comms_5gnr.sss_5g_nr)):
        symbol = build(*args)[0].copy()
        cp = symbol.size - nfft
        symbol[:cp] = symbol[-cp:]
        index = FIRST_SSB_SYMBOL[capture.ssb_case] + 2 * i
        symbols.append((16 * nfft // 1024 + index * symbol.size, symbol))
    return tuple(symbols)


@functools.lru_cache
def ssb_record(capture) -> np.ndarray:
    """return 2 radio frames of IQ samples at the source sample rate."""
    record = np.zeros(2 * round(FRAME * capture.sample_rate), dtype='complex64')
    for start, symbol in ssb_symbols(capture):
        first = PLANTED_DELAY + start
        record[first : first + symbol.size] = symbol
    return sw.fourier.resample(record, round(2 * FRAME * fs_sdr(capture)))


@pytest.fixture
def planted_ssb(monkeypatch):
    def get_waveform(self, count, start_index, *, port=0, xp=np, dtype='complex64'):
        record = ssb_record(self._capture)
        return record[np.arange(start_index, start_index + count) % record.size]

    source_cls = restricted_cellular_binding().sensor.source_cls
    monkeypatch.setattr(source_cls, 'get_waveform', get_waveform)


def test_pss_sync_is_the_delay_of_the_planted_ssb(planted_ssb):
    fields = [{**PLANTED, 'ssb_case': case} for case in FIRST_SSB_SYMBOL]
    delays = [da.item() for da in run_block(PSS_TRIGGER, *fields)]
    planted = PLANTED_DELAY / NARROW['sample_rate']
    assert delays == pytest.approx([planted, planted], abs=0.5 / SYNC_RATE)


@pytest.mark.parametrize('case', list(TRIGGER_SWEEPS))
def test_trigger_shifts_the_planted_ssb_to_the_frame_start(planted_ssb, case):
    source, fields, _ = TRIGGER_SWEEPS[case]
    analysis = sa.specs.Cellular5GNRAnalysis(**{f: BLOCKS[f] for f in fields})
    (capture,) = narrow_captures(PLANTED)
    spec = make_cellular_sweep(captures=(capture,), analysis=analysis, source=source)

    (ds,) = run_in_memory(spec)

    (start, pss), _ = ssb_symbols(capture)
    correlation = np.abs(np.correlate(ds.iq_waveform.values.ravel()[:4096], pss))
    half_lag = capture.sample_rate / SYNC_RATE / 2
    assert abs(correlation.argmax() - start) <= half_lag
    energy = np.vdot(pss, pss).real
    assert abs(level_error_dB(correlation.max(), energy)) < COLA_LEVEL_DB
