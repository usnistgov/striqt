"""Test the cellular action."""

from __future__ import annotations

import functools
from fractions import Fraction

import numpy as np
import pytest
import xarray as xr
from numeric_checks import COLA_LEVEL_DB, level_error_dB
from sweep_strategies import (
    CELL_FIELDS,
    SOURCE,
    cellular_sweep_cls,
    make_cellular_capture,
    make_cellular_runner,
    make_cellular_sweep,
)
from synthetic_sources import fs_sdr, outer_join, run_in_memory

import striqt.analysis as sa
import striqt.sensor as ss
import striqt.waveform as sw
from striqt.sensor.lib import compute
from striqt.sensor.lib.actions import cellular

SCS = 30e3
FRAME = 10e-3
PSS_TRIGGER = 'cellular_5g_pss_sync'

# every block enabled, with the free parameters of sweeps/site/site-cellular.yaml
BLOCKS = {
    'spectrogram': sa.specs.CellularSpectrogram(
        window=('kaiser', 11.884), lo_bandstop=120e3
    ),
    'power_spectral_density': sa.specs.CellularPowerSpectralDensity(
        window=('kaiser', 11.884), time_statistic=('mean', 0.5, 'max')
    ),
    'cellular_resource_power_histogram': sa.specs.CellularResourcePowerHistogram(
        window=('kaiser', 11.884),
        power_low=-150,
        power_high=0,
        power_resolution=0.1,
        average_rbs=True,
    ),
    'cellular_5g_pss_correlation': sa.specs.Cellular5GNRPSSCorrelator(),
    'cellular_5g_pss_sync': sa.specs.Cellular5GNPSSSync(per_port=True, max_beams=4),
    'cellular_5g_ssb_spectrogram': sa.specs.Cellular5GNRSSBSpectrogram(
        lo_bandstop=120e3
    ),
    'cyclic_channel_power': sa.specs.CellularCyclicChannelPower(),
    'channel_power_time_series': sa.specs.CellularChannelPowerTimeSeries(),
    'channel_power_histogram': sa.specs.CellularChannelPowerHistogram(
        power_low=-150, power_high=0, power_resolution=0.1
    ),
    'cellular_cyclic_autocorrelation': sa.specs.CellularCyclicAutocorrelator(),
    'iq_waveform': sa.specs.IQWaveform(),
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

# a 20 MHz channel. The minimum sample rate is 26.88 MS/s at a subcarrier spacing of
# 15 kHz or 30 kHz (2 x 896 x 15 kHz), and 53.76 MS/s at 60 kHz (896 x 60 kHz).
NARROW = {
    'analysis_bandwidth': 20e6,
    'sample_rate': 26.88e6,
    'ssb_frequency_offset': 0.0,
    'guard_bandwidth_lower': 0.0,
    'guard_bandwidth_upper': 0.0,
}
# a `frame_slots` of 1 character is accepted at each subcarrier spacing
ONE_SLOT = {'frame_slots': 'd', 'special_symbols': None}
NARROW_15K = {'subcarrier_spacing': 15e3, **ONE_SLOT}
NARROW_60K = {'subcarrier_spacing': 60e3, 'sample_rate': 53.76e6, **ONE_SLOT}


def narrow_captures(*fields: dict) -> tuple:
    return tuple(
        make_cellular_capture(**{**NARROW, 'duration': FRAME, **kws}) for kws in fields
    )


# %% build_cellular_sweep and check_signal_trigger


def test_derived_sweep_has_the_analysis_group_of_the_spec():
    spec = one_block_sweep('spectrogram')
    sweep = cellular.build_cellular_sweep(spec)
    assert type(sweep) is type(spec).sweep_cls
    assert type(sweep.analysis) is sa.specs.Cellular5GNRAnalysis
    assert sweep.analysis == spec.analysis


def test_build_sweep_is_cached_on_the_spec() -> None:
    runner = make_cellular_runner()
    assert cellular.build_cellular_sweep(runner.spec) is runner.sweep


def test_pss_trigger_requires_the_pss_sync_block():
    source = SOURCE.replace(signal_trigger=PSS_TRIGGER)
    with pytest.raises(sa.specs.ValidationError) as info:
        one_block_sweep('iq_waveform', source=source)
    assert info.value.path == ('.analysis', '.cellular_5g_pss_sync')


def test_struct_trigger_needs_no_pss_sync_block():
    """the struct form of `signal_trigger` includes the trigger spec. The derived sweep
    triggers without the `cellular_5g_pss_sync` measurement in the analysis."""
    bundle = ss.specs.BuiltinTriggers(
        cellular_5g_pss_sync=sa.specs.Cellular5GNPSSSync()
    )
    spec = one_block_sweep('iq_waveform', source=SOURCE.replace(signal_trigger=bundle))
    sweep = cellular.build_cellular_sweep(spec)
    assert PSS_TRIGGER not in enabled(sweep.analysis)
    trigger = ss.lib.compute.get_trigger_from_spec(sweep.source, sweep.analysis)
    assert trigger is not None and trigger.info.name == PSS_TRIGGER


@pytest.mark.parametrize(
    ('trigger', 'field'),
    [('cellular_5g_pss_correlation', 'iq_waveform'), ('spectrogram', 'spectrogram')],
    ids=['measurement_name', 'measurement_name_with_its_block'],
)
def test_a_string_trigger_that_is_not_registered_is_rejected(
    trigger: str, field: str
) -> None:
    source = SOURCE.replace(signal_trigger=trigger)
    with pytest.raises(sa.specs.ValidationError) as info:
        one_block_sweep(field, source=source)
    assert info.value.path == ('.source', '.signal_trigger')


# %% check_sample_rates
#
# nr_sample_rate is the smallest multiple of 896 x 30 kHz = 26.88 MS/s at or above the
# channel bandwidth plus a 250 kHz transition band

MINIMUM_RATES = {100e6: 107.52e6, 20e6: 26.88e6}


@pytest.mark.parametrize(
    ('bandwidth', 'rate'),
    [(60e6, 80.64e6), (60e6, 107.52e6)],
    ids=['at_the_minimum', 'above_the_minimum'],
)
def test_sample_rate_at_or_above_the_minimum_is_accepted(
    bandwidth: float, rate: float
) -> None:
    capture = make_cellular_capture(analysis_bandwidth=bandwidth, sample_rate=rate)
    runner = make_cellular_runner(captures=(capture,))
    assert runner.sweep.captures == (capture,)


@pytest.mark.parametrize(
    'bandwidth', list(MINIMUM_RATES), ids=lambda b: f'{b / 1e6:g}MHz'
)
def test_sample_rate_below_the_minimum_is_rejected_at_the_capture(
    bandwidth: float,
) -> None:
    minimum = MINIMUM_RATES[bandwidth]
    captures = (
        make_cellular_capture(),
        make_cellular_capture(analysis_bandwidth=bandwidth, sample_rate=minimum / 2),
    )
    with pytest.raises(sa.specs.ValidationError) as info:
        make_cellular_sweep(captures=captures)
    assert info.value.path == ('.sample_rate',)
    assert info.value.locations == ('.captures[1]',)


def test_looped_sample_rate_below_the_minimum_is_rejected_at_the_loop_point() -> None:
    loop = ss.specs.List(field='sample_rate', values=(107.52e6, 53.76e6))
    with pytest.raises(sa.specs.ValidationError) as info:
        make_cellular_sweep(loops=(loop,))
    assert info.value.path == ('.sample_rate',)
    assert info.value.locations == (
        ".loops: {'sample_rate': 53760000.0}",
        '.captures[0]',
    )


def test_analysis_bandwidth_that_is_no_channel_bandwidth_is_rejected():
    fields = {k: v for k, v in CELL_FIELDS.items() if k != 'analysis_bandwidth'}
    capture = ss.specs.captures.get_capture_type(make_cellular_sweep())(
        port=0, gain=-10, duration=1e-3, **fields
    )
    with pytest.raises(sa.specs.ValidationError) as info:
        make_cellular_sweep(captures=(capture,))
    assert info.value.path == ('.analysis_bandwidth',)
    assert info.value.locations == ('.captures[0]',)


# %% check_ssb_cases

PSS_SOURCES = {
    'string': SOURCE.replace(signal_trigger=PSS_TRIGGER),
    'struct': SOURCE.replace(
        signal_trigger=ss.specs.BuiltinTriggers(
            cellular_5g_pss_sync=sa.specs.Cellular5GNPSSSync()
        )
    ),
}


@pytest.mark.parametrize('case', ['b', 'c'])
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
    assert info.value.path == ('.ssb_case',)
    assert info.value.locations == ('.captures[1]',)


@pytest.mark.parametrize('trigger', list(PSS_SOURCES))
def test_ssb_case_is_checked_for_a_pss_trigger(trigger):
    blocks = {
        'string': sa.specs.Cellular5GNRAnalysis(
            cellular_5g_pss_sync=BLOCKS[PSS_TRIGGER]
        ),
        'struct': sa.specs.Cellular5GNRAnalysis(iq_waveform=BLOCKS['iq_waveform']),
    }
    captures = (make_cellular_capture(duration=FRAME, ssb_case='a'),)
    with pytest.raises(sa.specs.ValidationError) as info:
        make_cellular_sweep(
            captures=captures, analysis=blocks[trigger], source=PSS_SOURCES[trigger]
        )
    assert info.value.path == ('.ssb_case',)


def test_shared_spectrum_is_rejected_with_ssb_case_b():
    block = BLOCKS['cellular_5g_pss_correlation'].replace(shared_spectrum=True)
    captures = (make_cellular_capture(duration=FRAME, ssb_case='b'),)
    with pytest.raises(sa.specs.ValidationError) as info:
        one_block_sweep('cellular_5g_pss_correlation', block, captures=captures)
    assert info.value.path == ('.ssb_case',)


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


@pytest.mark.parametrize('trigger', [None, *PSS_SOURCES])
def test_ssb_case_is_checked_at_the_spacing_of_each_capture(trigger):
    # case A is a 15 kHz case, and cases B and C are 30 kHz cases (3GPP TS 38.213 §4.1)
    captures = narrow_captures({'ssb_case': 'c'}, {**NARROW_15K, 'ssb_case': 'a'})
    fields = {
        None: ('cellular_5g_pss_correlation',),
        'string': ('iq_waveform', PSS_TRIGGER),
        'struct': ('iq_waveform',),
    }
    spec = make_cellular_sweep(
        captures=captures,
        analysis=sa.specs.Cellular5GNRAnalysis(**{
            f: BLOCKS[f] for f in fields[trigger]
        }),
        source=SOURCE if trigger is None else PSS_SOURCES[trigger],
    )
    assert cellular.build_cellular_sweep(spec).captures == captures


@pytest.mark.parametrize(
    'fields',
    [{**NARROW_15K, 'ssb_case': 'b'}, {**NARROW_60K, 'ssb_case': 'auto'}],
    ids=['30_khz_case_at_15_khz', 'no_case_at_60_khz'],
)
@pytest.mark.parametrize('field', ['cellular_5g_pss_correlation', PSS_TRIGGER])
def test_ssb_case_without_candidates_at_the_spacing_of_the_capture_is_rejected(
    field, fields
):
    captures = narrow_captures({}, fields)
    with pytest.raises(sa.specs.ValidationError) as info:
        one_block_sweep(field, captures=captures)
    assert info.value.path == ('.ssb_case',)
    assert info.value.locations == ('.captures[1]',)


def test_looped_spacing_without_candidates_is_rejected_at_the_loop_point():
    loop = ss.specs.List(field='subcarrier_spacing', values=(30e3, 15e3))
    captures = narrow_captures({'ssb_case': 'c', **ONE_SLOT})
    with pytest.raises(sa.specs.ValidationError) as info:
        one_block_sweep('cellular_5g_pss_correlation', captures=captures, loops=(loop,))
    assert info.value.path == ('.ssb_case',)
    assert info.value.locations == (
        ".loops: {'subcarrier_spacing': 15000.0}",
        '.captures[0]',
    )


def test_ssb_case_is_not_checked_without_a_sync_measurement():
    capture = make_cellular_capture(ssb_case='a')
    spec = one_block_sweep('spectrogram', captures=(capture,))
    assert cellular.build_cellular_sweep(spec).captures == (capture,)


TDD = CELL_FIELDS['frame_slots']

# %% the frame rules of the capture, through a sweep

FRAME_SLOTS_ACCEPTED = {
    'unset': {'frame_slots': None, 'special_symbols': None},
    'one_character': {'frame_slots': 'd', 'special_symbols': None},
    'uppercase_one_character': {'frame_slots': 'D', 'special_symbols': None},
    'whole_frame': {},
    'uppercase_whole_frame': {'frame_slots': TDD.upper()},
}


def test_frame_slots_have_the_slot_count_of_the_spacing_of_each_capture():
    # a 10 ms radio frame has 10, 20, and 40 slots at 15, 30, and 60 kHz (3GPP TS 38.211
    # Table 4.3.2-1)
    captures = mixed_captures()
    assert [len(c.frame_slots) for c in captures] == [10, 20, 40]
    runner = make_cellular_runner(captures=captures)
    assert runner.sweep.captures == captures


def test_looped_spacing_is_rejected_for_frame_slots_of_another_spacing():
    loop = ss.specs.List(field='subcarrier_spacing', values=(30e3, 15e3))
    with pytest.raises(sa.specs.ValidationError) as info:
        make_cellular_sweep(loops=(loop,))
    assert info.value.path == ('.frame_slots',)
    assert info.value.locations == (
        ".loops: {'subcarrier_spacing': 15000.0}",
        '.captures[0]',
    )


def test_looped_frame_slots_are_rejected_at_the_loop_point():
    loop = ss.specs.List(field='frame_slots', values=(TDD, TDD[:-1]))
    with pytest.raises(sa.specs.ValidationError) as info:
        make_cellular_sweep(loops=(loop,))
    assert info.value.path == ('.frame_slots',)
    assert info.value.locations == (
        f".loops: {{'frame_slots': {TDD[:-1]!r}}}",
        '.captures[0]',
    )


@pytest.mark.parametrize(
    'case', list(FRAME_SLOTS_ACCEPTED), ids=list(FRAME_SLOTS_ACCEPTED)
)
def test_frame_slots_of_a_whole_frame_are_accepted(case):
    capture = make_cellular_capture(**FRAME_SLOTS_ACCEPTED[case])
    runner = make_cellular_runner(captures=(capture,))
    assert runner.sweep.captures == (capture,)


# %% the cellular context of each capture, through a sweep


def run_block(field: str, *fields: dict) -> list:
    spec = one_block_sweep(field, captures=narrow_captures(*fields))
    return [ds[field] for ds in run_in_memory(spec)]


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


SOAPY_TIMING = {
    'pps_utc': {'time_source': 'external'},
    'elapsed': {'time_epoch': 'elapsed', 'time_sync_at': 'open'},
}


@pytest.mark.parametrize('timebase', list(SOAPY_TIMING))
def test_cellular_context_has_the_timebase_of_a_soapy_source(timebase):
    binding = ss.bindings.air7101b_cellular
    source = binding.schema.source(**SOAPY_TIMING[timebase])
    captures = tuple(
        make_cellular_capture(binding.schema.capture, port=(0, 1), ssb_case=case)
        for case in ('b', 'c')
    )
    loop = ss.specs.List(field='gain', values=(-10, 0))
    spec = binding.implementation.action_cls(
        source=source, captures=captures, loops=(loop,)
    )
    sweep = cellular.build_cellular_sweep(spec)
    expanded = ss.specs.sequencing.loop_captures(sweep)

    assert len(expanded) == 4
    assert ss.specs.structs.soapy_timebase(spec.source) == timebase
    contexts = [spec.source.radio_context(c) for c in expanded]
    assert [type(c) for c in contexts] == [sa.specs.CellularContext] * 4
    assert [c.timebase for c in contexts] == [timebase] * 4
    assert [sweep.source.radio_context(c) for c in expanded] == contexts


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
        {'ssb_case': 'b'},
        {'ssb_case': 'c', 'ssb_frequency_offset': -48 * SCS},
        {'ssb_case': 'a', **NARROW_15K},
    )
    spec = make_cellular_sweep(captures=captures, analysis=analysis, source=source)

    run_in_memory(spec)

    assert [call[:2] for call in trigger_calls] == [(name, c) for c in captures]
    radios = [radio for _, _, radio in trigger_calls]
    assert radios == [spec.source.radio_context(c) for c in captures]
    assert [type(radio) for radio in radios] == [sa.specs.CellularContext] * 3
    contexts = [
        (r.ssb_case, r.ssb_frequency_offset, r.subcarrier_spacing) for r in radios
    ]
    assert contexts == [('b', 0.0, 30e3), ('c', -48 * SCS, 30e3), ('a', 0.0, 15e3)]


@pytest.fixture
def read_counts(monkeypatch):
    """return a 1-item list with the count of `Controller.read_iq` calls."""
    counts = [0]
    read_iq = ss.lib.controller.Controller.read_iq

    def spy(self, *args, **kws):
        counts[0] += 1
        return read_iq(self, *args, **kws)

    monkeypatch.setattr(ss.lib.controller.Controller, 'read_iq', spy)
    return counts


@pytest.mark.parametrize('case', [None, *TRIGGER_SWEEPS], ids=str)
def test_reuse_iq_reads_again_for_the_longer_trigger_lag_of_another_spacing(
    read_counts, case
):
    # the PSS lags of the trigger span OFDM symbols, so the tail overlap of the 15 kHz
    # capture exceeds the tail overlap of the 30 kHz capture
    source, fields, _ = TRIGGER_SWEEPS.get(case, (SOURCE, ('iq_waveform',), None))
    analysis = sa.specs.Cellular5GNRAnalysis(**{f: BLOCKS[f] for f in fields})
    captures = narrow_captures({'ssb_case': 'b'}, {'ssb_case': 'a', **NARROW_15K})
    spec = make_cellular_sweep(
        captures=captures,
        analysis=analysis,
        source=source,
        options=ss.specs.SweepOptions(reuse_iq=True),
    )
    sweep = cellular.build_cellular_sweep(spec)
    overlaps = [
        compute.get_correction_overlaps(c, sweep.source, sweep.analysis)
        for c in captures
    ]

    results = run_in_memory(spec)

    size = round(FRAME * NARROW['sample_rate'])
    assert [ds.sizes['iq_index'] for ds in results] == [size, size]
    if case is None:
        assert overlaps[0] == overlaps[1]
        assert read_counts == [1]
    else:
        assert overlaps[0][0] == overlaps[1][0]
        assert overlaps[0][1] < overlaps[1][1]
        assert read_counts == [2]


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

    source_cls = cellular_sweep_cls().implementation.source_cls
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


# %% captures with different subcarrier spacings, through a sweep

SPACINGS = (15e3, 30e3, 60e3)
KAISER = ('kaiser', 11.884)
# the OFDM symbol count of a 10 ms radio frame at each subcarrier spacing in Hz, with
# a normal cyclic prefix (3GPP TS 38.211 Table 4.3.2-1)
FRAME_SYMBOLS = {15e3: 140, 30e3: 280, 60e3: 560}
FRAME_SLOTS = {15e3: 'dddsudddsu', 30e3: TDD, 60e3: 2 * TDD}
MIXED_ANALYSIS = sa.specs.Cellular5GNRAnalysis(
    spectrogram=sa.specs.CellularSpectrogram(window=KAISER),
    power_spectral_density=sa.specs.CellularPowerSpectralDensity(window=KAISER),
    cellular_5g_ssb_spectrogram=sa.specs.Cellular5GNRSSBSpectrogram(),
    cyclic_channel_power=sa.specs.CellularCyclicChannelPower(),
    channel_power_time_series=sa.specs.CellularChannelPowerTimeSeries(),
    cellular_cyclic_autocorrelation=sa.specs.CellularCyclicAutocorrelator(),
)
# the dimensions with a coordinate set by the subcarrier spacing, by measurement
MIXED_DIMS = {
    'spectrogram': ('spectrogram_time', 'spectrogram_baseband_frequency'),
    'power_spectral_density': ('baseband_frequency',),
    'cellular_5g_ssb_spectrogram': (
        'cellular_ssb_symbol_index',
        'cellular_ssb_baseband_frequency',
    ),
    'cyclic_channel_power': ('cyclic_lag',),
    'channel_power_time_series': ('time_elapsed',),
    'cellular_cyclic_autocorrelation': (
        'candidate_subcarrier_spacing',
        'cyclic_sample_lag',
    ),
}


def mixed_captures(**kws) -> tuple:
    """return one capture of a 20 MHz channel over 10 ms at each of `SPACINGS`.

    Each capture has the `frame_slots` of a whole radio frame at its spacing.
    """
    kws = {**NARROW, 'sample_rate': 107.52e6, 'duration': FRAME, **kws}
    return tuple(
        make_cellular_capture(
            subcarrier_spacing=spacing,
            frame_slots=FRAME_SLOTS[spacing],
            ssb_case='auto',
            **kws,
        )
        for spacing in SPACINGS
    )


def run_to_store(spec) -> tuple[list, xr.Dataset]:
    """return the dataset of each capture and the dataset loaded from the store"""
    with ss.open_resources(spec, None) as resources:
        delayed = [dd for dd in ss.iterate_sweep(resources) if dd is not None]
    return [compute.from_delayed(dd) for dd in delayed], sa.load(spec.sink.path)


@pytest.fixture(scope='module')
def mixed_run(tmp_path_factory) -> tuple[list, xr.Dataset]:
    path = tmp_path_factory.mktemp('mixed') / 'mixed.zarr'
    spec = make_cellular_sweep(
        captures=mixed_captures(),
        analysis=MIXED_ANALYSIS,
        sink=ss.specs.ZarrSink(path=str(path)),
    )
    return run_to_store(spec)


def test_output_sizes_follow_the_spacing_of_each_capture(mixed_run):
    # an STFT window spans 2 hops of one OFDM symbol period, so the spectrogram has 1
    # time step fewer than the OFDM symbol count
    results, _ = mixed_run
    sizes = {
        dim: [ds.sizes[dim] for ds in results]
        for dim in ('time_elapsed', 'cyclic_lag', 'spectrogram_time')
    }
    symbols = list(FRAME_SYMBOLS.values())
    assert sizes == {
        'time_elapsed': symbols,
        'cyclic_lag': symbols,
        'spectrogram_time': [n - 1 for n in symbols],
    }


def test_frequency_steps_follow_the_spacing_of_each_capture(mixed_run):
    # a spectrogram bin spans the 12 subcarriers of a resource block, and a power
    # spectral density bin spans 1 subcarrier
    results, _ = mixed_run
    for spacing, ds in zip(SPACINGS, results):
        assert np.diff(ds.spectrogram_baseband_frequency).tolist() == pytest.approx(
            [12 * spacing] * (ds.sizes['spectrogram_baseband_frequency'] - 1)
        )
        assert np.diff(ds.baseband_frequency).tolist() == pytest.approx(
            [spacing] * (ds.sizes['baseband_frequency'] - 1)
        )


def test_candidate_spacing_dimension_is_stored_with_the_capture_coordinate(mixed_run):
    results, stored = mixed_run
    for spacing, ds in zip(SPACINGS, results):
        assert ds.subcarrier_spacing.dims == ('capture',)
        assert ds.subcarrier_spacing.values.tolist() == [spacing]
        assert ds.candidate_subcarrier_spacing.values.tolist() == [spacing]
    assert stored.subcarrier_spacing.dims == ('capture',)
    assert stored.subcarrier_spacing.values.tolist() == list(SPACINGS)
    assert stored.candidate_subcarrier_spacing.values.tolist() == list(SPACINGS)
    assert 'candidate_subcarrier_spacing' in stored.cellular_cyclic_autocorrelation.dims


def test_stored_coordinates_are_the_union_over_the_captures(mixed_run):
    results, stored = mixed_run
    for dims in MIXED_DIMS.values():
        for dim in dims:
            union = np.unique(np.concatenate([ds[dim].values for ds in results]))
            assert stored[dim].values.tolist() == union.tolist(), dim
            assert stored[dim].dtype == results[0][dim].dtype, dim
    nested = {
        dim: stored.sizes[dim] == max(ds.sizes[dim] for ds in results)
        for dims in MIXED_DIMS.values()
        for dim in dims
    }
    assert nested == {dim: dim != 'candidate_subcarrier_spacing' for dim in nested}


def test_stored_values_are_nan_where_a_capture_has_no_value(mixed_run):
    results, stored = mixed_run
    expected = outer_join(results)
    for name, dims in MIXED_DIMS.items():
        assert stored[name].dtype == results[0][name].dtype, name
        xr.testing.assert_equal(stored[name], expected[name])
        for index, ds in enumerate(results):
            row = stored[name].isel(capture=index)
            own = row.sel({dim: ds[dim].values for dim in dims})
            assert not np.isnan(own.values).any(), name
            missing = row.size - own.size
            assert int(np.isnan(row.values).sum()) == missing, name


VALUE_BLOCKS = ('power_spectral_density', 'channel_power_time_series', 'iq_waveform')


@pytest.mark.parametrize('spacing', SPACINGS)
def test_measurement_values_equal_the_general_measurement_at_the_spacing(spacing):
    fields = {**NARROW_60K, 'subcarrier_spacing': spacing, 'frequency_offset': 1e6}
    (capture,) = narrow_captures(fields)
    analysis = sa.specs.Cellular5GNRAnalysis(
        power_spectral_density=sa.specs.CellularPowerSpectralDensity(window=KAISER),
        channel_power_time_series=sa.specs.CellularChannelPowerTimeSeries(),
        iq_waveform=sa.specs.IQWaveform(),
    )
    (ds,) = run_in_memory(make_cellular_sweep(captures=(capture,), analysis=analysis))

    iq = ds.iq_waveform.values
    psd = sa.power_spectral_density(
        iq,
        capture,
        window=KAISER,
        frequency_resolution=spacing / 2,
        fractional_overlap=Fraction(13, 28),
        window_fill=Fraction(15, 28),
        integration_bandwidth=spacing,
    )
    power = sa.channel_power_time_series(
        iq, capture, detector_period=Fraction(1, 100 * FRAME_SYMBOLS[spacing])
    )

    assert np.array_equal(ds.power_spectral_density.values, psd.values)
    assert np.array_equal(ds.baseband_frequency.values, psd.baseband_frequency.values)
    assert np.array_equal(ds.channel_power_time_series.values, power.values)
    assert np.array_equal(ds.time_elapsed.values, power.time_elapsed.values)


def test_looped_spacing_is_stored_at_each_capture(tmp_path):
    loop = ss.specs.List(field='subcarrier_spacing', values=SPACINGS)
    spec = make_cellular_sweep(
        captures=narrow_captures({**NARROW_60K, 'subcarrier_spacing': 30e3}),
        loops=(loop,),
        analysis=sa.specs.Cellular5GNRAnalysis(
            channel_power_time_series=sa.specs.CellularChannelPowerTimeSeries()
        ),
        sink=ss.specs.ZarrSink(path=str(tmp_path / 'looped.zarr')),
    )

    results, stored = run_to_store(spec)

    symbols = list(FRAME_SYMBOLS.values())
    assert [ds.sizes['time_elapsed'] for ds in results] == symbols
    assert stored.subcarrier_spacing.values.tolist() == list(SPACINGS)
    assert stored.sizes['time_elapsed'] == symbols[-1]
    filled = (~np.isnan(stored.channel_power_time_series)).sum('time_elapsed')
    assert filled.values.tolist() == [[n] * 2 for n in symbols]
