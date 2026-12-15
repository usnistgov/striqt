"""striqt.sensor.specs.structs: validation and freezing of the sensor specs"""

from __future__ import annotations

import math
import re
from typing import Optional

import msgspec
import pytest
from conftest import construct_both, raises_on_both_paths
from site_strategies import SiteCaptureCls, make_site_capture_kws
from sweep_strategies import (
    RESOLUTION_MSG,
    SPG,
    YFACTOR_ENR_DB,
    CalSourceCls,
    CalSweepCls,
    PlanCls,
    SweepCls,
    make_calibration_capture,
    make_calibration_sweep,
    make_calibration_sweep_kws,
    make_capture,
    make_sweep,
    make_sweep_kws,
)

import striqt.analysis as sa
import striqt.sensor as ss
from striqt.analysis.lib.register import registry as analysis_registry
from striqt.sensor.specs.types import PerPort

SoapyCapture = ss.specs.SoapyCapture
FileCapture = ss.specs.FileCapture
SoapySource = ss.specs.SoapySource
Air7101BSource = ss.bindings.air7101b.schema.source
List = ss.specs.List
Repeat = ss.specs.Repeat

BASE = {'center_frequency': 1e9, 'duration': 1e-3, 'sample_rate': 1e6}
MCR = {'master_clock_rate': 1e6}
TRIGGERS = ('cellular_5g_pss_sync', 'cellular_5g_sss_sync')

SCALAR_GAIN_MSG = 'gain must be a single value'
GAIN_COUNT_MSG = 'must match port count'
PORT_UNIQUE_MSG = 'port indices must be unique'
FILE_RATE_MSG = 'fixed by the file source'
TRIGGER_MSG = 'signal_trigger must be one of'
REPEAT_MSG = re.escape('Expected a `repeat` loop only as the outermost')
DUPLICATE_MSG = 'Expected at most one loop over field'
COLLISION_MSG = 'looped or set per capture, not both'
IMPLIED_MSG = re.escape('$.captures:') + '.*implied_loops'
SOURCE_CAL_MSG = re.escape('$.source.calibration:')


# %% Capture specs


class _LabeledCapture(SoapyCapture, frozen=True, kw_only=True):
    """a downstream capture with a `PerPort[str]` label, as the site extensions declare"""

    label: Optional[PerPort[str]] = None


class TestSoapyCapture:
    @pytest.mark.parametrize(
        'port, gain',
        [(0, 1.0), ((0, 1), 1.0), ((0, 1), (1.0, 2.0))],
        ids=['scalar_port', 'shared_gain', 'gain_per_port'],
    )
    def test_consistent_port_gain_accepted(self, port, gain):
        for capture in construct_both(SoapyCapture, port=port, gain=gain, **BASE):
            assert (capture.port, capture.gain) == (port, gain)

    @pytest.mark.parametrize(
        'gain', [(1.0,), (1.0, 2.0)], ids=['one_element', 'two_elements']
    )
    def test_tuple_gain_with_scalar_port_rejected(self, gain):
        raises_on_both_paths(
            SoapyCapture, ValueError, SCALAR_GAIN_MSG, port=0, gain=gain, **BASE
        )

    @pytest.mark.parametrize(
        'gain', [(1.0,), (1.0, 2.0, 3.0)], ids=['shorter', 'longer']
    )
    def test_gain_tuple_length_must_match_ports(self, gain):
        raises_on_both_paths(
            SoapyCapture, ValueError, GAIN_COUNT_MSG, port=(0, 1), gain=gain, **BASE
        )

    def test_replace_revalidates_gain(self):
        capture = SoapyCapture(port=(0, 1), gain=0.0, **BASE)
        with pytest.raises(ValueError, match=GAIN_COUNT_MSG):
            capture.replace(gain=(1.0,))

    @pytest.mark.parametrize('port', [(0, 0), (1, 0, 1)], ids=['pair', 'triple'])
    def test_repeated_port_index_rejected(self, port):
        raises_on_both_paths(
            SoapyCapture, ValueError, PORT_UNIQUE_MSG, port=port, gain=0.0, **BASE
        )

    def test_unordered_distinct_ports_accepted(self):
        for capture in construct_both(SoapyCapture, port=(1, 0), gain=0.0, **BASE):
            assert capture.port == (1, 0)

    def test_center_frequency_tuple_length_must_match_ports(self):
        kws = dict(BASE, center_frequency=(1e9, 2e9, 3e9))
        raises_on_both_paths(
            SoapyCapture,
            ValueError,
            'center_frequency, when specified as a tuple, must match port count',
            port=(0, 1),
            gain=0.0,
            **kws,
        )

    @pytest.mark.parametrize('lo', [(1e9,), (1e9, 2e9, 3e9)], ids=['shorter', 'longer'])
    def test_external_lo_frequency_tuple_length_must_match_ports(self, lo):
        raises_on_both_paths(
            SoapyCapture,
            ValueError,
            'external_lo_frequency, when specified as a tuple, must match port count',
            port=(0, 1),
            gain=0.0,
            external_lo_frequency=lo,
            **BASE,
        )

    def test_external_lo_frequency_tuple_per_port_accepted(self):
        lo = (1e9, 2e9)
        for capture in construct_both(
            SoapyCapture, port=(0, 1), gain=0.0, external_lo_frequency=lo, **BASE
        ):
            assert capture.external_lo_frequency == lo

    def test_external_lo_frequency_tuple_with_scalar_port_rejected(self):
        raises_on_both_paths(
            SoapyCapture,
            ValueError,
            'external_lo_frequency must be a single value',
            port=0,
            gain=0.0,
            external_lo_frequency=(1e9,),
            **BASE,
        )

    @pytest.mark.parametrize(
        'port, label',
        [((0, 1), ('omni', 'panel', 'dish')), (0, ('omni',))],
        ids=['wrong_length', 'scalar_port'],
    )
    def test_downstream_per_port_str_field_rejected(self, port, label):
        raises_on_both_paths(
            _LabeledCapture,
            ValueError,
            'label',
            port=port,
            gain=0.0,
            label=label,
            **BASE,
        )

    def test_downstream_per_port_str_field_accepted(self):
        label = ('omni', 'panel')
        for capture in construct_both(
            _LabeledCapture, port=(0, 1), gain=0.0, label=label, **BASE
        ):
            assert capture.label == label

    def test_list_port_direct_is_frozen(self):
        capture = SoapyCapture(port=[0, 1], gain=0.0, **BASE)
        assert capture.port == (0, 1)


class TestFileCapture:
    def test_backend_sample_rate_rejected(self):
        raises_on_both_paths(
            FileCapture,
            TypeError,
            FILE_RATE_MSG,
            port=0,
            duration=1e-3,
            sample_rate=1e6,
            backend_sample_rate=1e6,
        )


class TestExtensionCapture:
    """Meta bounds and field types on a capture subclass defined out of tree"""

    def test_nan_fails_a_lower_bound(self):
        with pytest.raises(msgspec.ValidationError, match='mast_height'):
            SiteCaptureCls.from_dict(make_site_capture_kws(mast_height=math.nan))

    def test_null_analysis_bandwidth_is_rejected(self):
        # documented as current: inf, not null, disables the analysis filter
        with pytest.raises(
            msgspec.ValidationError, match='Expected `float`, got `null`'
        ):
            SiteCaptureCls.from_dict(make_site_capture_kws(analysis_bandwidth=None))


# %% Bursts


class TestBursts:
    def test_capture_burst_defaults_to_one_acquisition(self):
        for capture in construct_both(SoapyCapture, port=0, gain=0, **BASE):
            assert capture.burst == 1

    @pytest.mark.parametrize('burst', [0, -1])
    def test_capture_burst_below_one_is_rejected_on_convert(self, burst):
        kws = {'port': 0, 'gain': 0, **BASE}
        with pytest.raises(msgspec.ValidationError, match=r'\$\.burst'):
            SoapyCapture.from_dict({**kws, 'burst': burst})
        with pytest.raises(msgspec.ValidationError, match=r'\$\.burst'):
            SoapyCapture(**kws).replace(burst=burst)

    def test_source_bursts_block_defaults(self):
        """the defaults tolerate a gap, hold one acquisition ahead of analysis, and
        run the signal trigger once per burst"""
        for source in construct_both(SoapySource, **MCR):
            assert source.bursts == ss.specs.BurstOptions(
                on_gap='skip', buffers=1, trigger_on='first'
            )

    @pytest.mark.parametrize(
        'field, value',
        [('on_gap', 'drop'), ('buffers', 0), ('trigger_on', 'last')],
        ids=['on_gap', 'buffers', 'trigger_on'],
    )
    def test_source_bursts_block_rejects_values_outside_the_contract(
        self, field, value
    ):
        match = re.escape(f'$.{field}')
        with pytest.raises(msgspec.ValidationError, match=match):
            ss.specs.BurstOptions.from_dict({field: value})
        with pytest.raises(msgspec.ValidationError, match=match):
            ss.specs.BurstOptions().replace(**{field: value})

    def test_source_accepts_the_bursts_block_as_a_dict(self):
        """the binding call form of a controller passes the fields of `to_dict`"""
        source = SoapySource(bursts={'buffers': 2}, **MCR)
        assert source.bursts == ss.specs.BurstOptions(buffers=2)
        assert hash(source) == hash(SoapySource(**source.to_dict()))

    def test_calibration_rejects_a_capture_burst(self):
        match = re.escape('$.captures[0].burst: Expected 1')
        with pytest.raises(msgspec.ValidationError, match=match):
            make_calibration_sweep(captures=(make_calibration_capture(burst=2),))


class TestSignalTrigger:
    @pytest.mark.parametrize('name', TRIGGERS, ids=list(TRIGGERS))
    def test_registered_names_accepted(self, name):
        assert SoapySource(signal_trigger=name, **MCR).signal_trigger == name

    def test_unregistered_name_rejected(self):
        name = 'cellular_5g_nope'
        assert name not in analysis_registry.signal_trigger
        raises_on_both_paths(
            SoapySource, ValueError, TRIGGER_MSG, signal_trigger=name, **MCR
        )

    def test_trigger_bundle_accepted(self, construct):
        bundle = sa.specs.BuiltinTriggers(
            cellular_5g_pss_sync=sa.specs.Cellular5GNPSSSync(subcarrier_spacing=30e3)
        )
        source = construct(SoapySource, signal_trigger=bundle, **MCR)
        assert source.signal_trigger == bundle

    @pytest.mark.parametrize('count', [0, 2], ids=['none_enabled', 'two_enabled'])
    def test_trigger_bundle_must_enable_exactly_one(self, count):
        kws = {}
        if count == 2:
            kws = {
                'cellular_5g_pss_sync': sa.specs.Cellular5GNPSSSync(
                    subcarrier_spacing=30e3
                ),
                'cellular_5g_sss_sync': sa.specs.Cellular5GNSSSSync(
                    subcarrier_spacing=30e3
                ),
            }
        bundle = sa.specs.BuiltinTriggers(**kws)
        raises_on_both_paths(
            SoapySource, ValueError, 'exactly one trigger', signal_trigger=bundle, **MCR
        )


# %% Loops


def test_frequency_bin_range_endpoints_are_inclusive():
    loop = ss.specs.FrequencyBinRange(
        field='frequency_offset',
        start=-46.08e6,
        stop=46.08e6,
        step=1.44e6,
    )
    points = loop.get_points()
    assert len(points) == 65
    assert points[0] == pytest.approx(-46.08e6)
    assert points[-1] == pytest.approx(46.08e6)


# %% capture_dynamic_range and has_dynamic_range


class _Int16Source(SoapySource, frozen=True, kw_only=True):
    transport_dtype: ss.specs.types.TransportDType = 'int16'


@ss.specs.tweak_soapy(dynamic_range=76, dynamic_range_bandwidth=125e6)
class _RatedSource(SoapySource, frozen=True, kw_only=True):
    pass


class _RatedInt16Source(_RatedSource, frozen=True, kw_only=True):
    transport_dtype: ss.specs.types.TransportDType = 'int16'


def _rate_capture(analysis_bandwidth=math.inf):
    return SoapyCapture(
        port=0,
        gain=0,
        center_frequency=1e9,
        sample_rate=125e6,
        duration=1e-3,
        analysis_bandwidth=analysis_bandwidth,
    )


# 10*log10(125e6) = 80.969 and 10*log10(125) = 20.969
DYNAMIC_RANGE_CASES = {
    'class_values_at_the_rated_bandwidth': (_RatedSource(**MCR), math.inf, {}, 76.0),
    'class_values_in_1_MHz': (_RatedSource(**MCR), 1e6, {}, 76 + 20.969),
    'class_values_before_the_transport': (_RatedInt16Source(**MCR), 1e6, {}, 96.969),
    # 74 dB in 100 MHz at 125 MS/s: 74 + 10*log10(100 / 125)
    'air7101b': (Air7101BSource(), math.inf, {}, 73.031),
    # 6.02 * 16 + 1.76
    'int16_transport': (_Int16Source(**MCR), math.inf, {}, 98.08),
    'int16_transport_in_1_MHz': (_Int16Source(**MCR), 1e6, {}, 98.08),
    # 6.02 * 14 + 1.76
    'float32_transport': (SoapySource(**MCR), math.inf, {}, None),
    # 10*log10(2 * 0.1) + 160 - 80.969
    'calibrated': (
        SoapySource(**MCR),
        math.inf,
        {'power_scale': 1e-1, 'system_noise': -160.0},
        72.041,
    ),
    # 10*log10(2 * 0.1) + 160 - 60
    'calibrated_in_1_MHz': (
        SoapySource(**MCR),
        1e6,
        {'power_scale': 1e-1, 'system_noise': -160.0},
        93.010,
    ),
    'calibrated_2_ports': (
        SoapySource(**MCR),
        math.inf,
        {'power_scale': [1e-1, 1.0], 'system_noise': [-160.0, -157.0]},
        79.041,
    ),
    'calibrated_before_the_class_values': (
        _RatedInt16Source(**MCR),
        math.inf,
        {'power_scale': 1e-1, 'system_noise': -160.0},
        72.041,
    ),
    'power_scale_without_noise': (
        _RatedSource(**MCR),
        math.inf,
        {'power_scale': 1e-1},
        76.0,
    ),
}


@pytest.mark.parametrize(
    ('source', 'analysis_bandwidth', 'calibrated', 'expected'),
    DYNAMIC_RANGE_CASES.values(),
    ids=list(DYNAMIC_RANGE_CASES),
)
def test_capture_dynamic_range(source, analysis_bandwidth, calibrated, expected):
    capture = _rate_capture(analysis_bandwidth)
    result = ss.specs.structs.capture_dynamic_range(source, capture, **calibrated)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected, abs=1e-3)


HAS_DYNAMIC_RANGE_CASES = {
    'class_values': (_RatedSource(**MCR), True),
    'air7101b': (Air7101BSource(), True),
    'int16_transport': (_Int16Source(**MCR), True),
    'calibration_path': (SoapySource(**MCR, calibration='cal.nc'), True),
    'float32_transport': (SoapySource(**MCR), False),
    'function': (ss.specs.FunctionSource(**MCR, num_rx_ports=1), False),
}


@pytest.mark.parametrize(
    ('source', 'expected'),
    HAS_DYNAMIC_RANGE_CASES.values(),
    ids=list(HAS_DYNAMIC_RANGE_CASES),
)
def test_has_dynamic_range(source, expected):
    assert ss.specs.structs.has_dynamic_range(source) is expected


# %% Source.radio_context

SOAPY_CAPTURE_KWS = {'gain': 0.0, 'duration': 1e-3, 'sample_rate': 1e6}
CELL_FIELDS = {
    'ssb_frequency_offset': -40.08e6,
    'ssb_case': 'c',
    'guard_bandwidth_lower': 875e3,
    'guard_bandwidth_upper': 575e3,
    'frame_slots': 'dddsuudddddddsuudddd',
    'special_symbols': 'ddddddfffffffu',
}
RADIO_CONTEXT_CASES = {
    'function_source_without_strobe': (
        ss.specs.FunctionSource(num_rx_ports=1, **MCR),
        make_capture(),
        sa.specs.RadioContext(),
    ),
    'function_source_with_strobe': (
        ss.specs.FunctionSource(num_rx_ports=1, trigger_strobe=10e-3, **MCR),
        make_capture(),
        sa.specs.RadioContext(trigger_strobe=10e-3),
    ),
    'soapy_source': (
        ss.specs.SoapySource(trigger_strobe=20e-3, **MCR),
        ss.specs.SoapyCapture(port=0, center_frequency=3.5e9, **SOAPY_CAPTURE_KWS),
        sa.specs.RadioContext(center_frequency=3.5e9, trigger_strobe=20e-3),
    ),
    'soapy_source_cell_capture': (
        ss.specs.SoapySource(trigger_strobe=20e-3, **MCR),
        ss.specs.CellCapture(
            port=0, center_frequency=3.5e9, **SOAPY_CAPTURE_KWS, **CELL_FIELDS
        ),
        sa.specs.CellularContext(
            center_frequency=3.5e9, trigger_strobe=20e-3, **CELL_FIELDS
        ),
    ),
    'soapy_source_cell_capture_defaults': (
        ss.specs.SoapySource(**MCR),
        ss.specs.CellCapture(port=0, center_frequency=3.5e9, **SOAPY_CAPTURE_KWS),
        sa.specs.CellularContext(center_frequency=3.5e9),
    ),
    'function_source_cell_capture': (
        ss.specs.FunctionSource(num_rx_ports=1, trigger_strobe=10e-3, **MCR),
        ss.specs.CellCapture(
            port=0, center_frequency=3.5e9, **SOAPY_CAPTURE_KWS, **CELL_FIELDS
        ),
        sa.specs.CellularContext(
            center_frequency=3.5e9, trigger_strobe=10e-3, **CELL_FIELDS
        ),
    ),
    'no_source_cell_capture': (
        ss.specs.NoSource(num_rx_ports=1, **MCR),
        ss.specs.CellCapture(
            port=0,
            center_frequency=3.5e9,
            **SOAPY_CAPTURE_KWS,
            ssb_frequency_offset=1e6,
        ),
        sa.specs.CellularContext(center_frequency=3.5e9, ssb_frequency_offset=1e6),
    ),
    'soapy_source_per_port': (
        ss.specs.SoapySource(**MCR),
        ss.specs.SoapyCapture(
            port=(0, 1),
            center_frequency=(1e9, 3.5e9),
            **{**SOAPY_CAPTURE_KWS, 'gain': (0.0, 0.0)},
        ),
        sa.specs.RadioContext(center_frequency=(1e9, 3.5e9)),
    ),
    'soapy_source_with_another_capture_type': (
        ss.specs.SoapySource(**MCR),
        make_capture(),
        sa.specs.RadioContext(),
    ),
    'zarr_iq_source': (
        ss.specs.ZarrIQSource(path='iq.zarr', center_frequency=2e9, **MCR),
        ss.specs.FileCapture(port=0, duration=1e-3, sample_rate=1e6),
        sa.specs.RadioContext(center_frequency=2e9),
    ),
}


@pytest.mark.parametrize(
    'case', list(RADIO_CONTEXT_CASES), ids=list(RADIO_CONTEXT_CASES)
)
def test_radio_context_reads_the_source_and_the_capture(case):
    source, capture, expected = RADIO_CONTEXT_CASES[case]
    context = source.radio_context(capture)
    assert type(context) is type(expected)
    assert context == expected


# %% SourceTweaks, SoapyTweaks, and tweak_soapy


@ss.specs.tweak_soapy(rx_enable_delay=0.35, shared_internal_rx_lo=True)
class _TweakedSource(SoapySource, frozen=True, kw_only=True):
    pass


@ss.specs.tweak_soapy(rx_enable_delay=1.4)
class _TweakedChild(_TweakedSource, frozen=True, kw_only=True):
    pass


def test_tweak_soapy_sets_the_named_fields_and_inherits_the_others():
    defaults = SoapySource.tweaks
    assert defaults == ss.specs.SoapyTweaks()

    parent = _TweakedSource.tweaks
    assert (parent.rx_enable_delay, parent.shared_internal_rx_lo) == (0.35, True)
    assert parent.transient_holdoff_time == defaults.transient_holdoff_time

    child = _TweakedChild.tweaks
    assert (child.rx_enable_delay, child.shared_internal_rx_lo) == (1.4, True)
    assert _TweakedChild(**MCR).tweaks is child


def test_tweak_soapy_rejects_an_unknown_name_and_another_class():
    class Plain(SoapySource, frozen=True, kw_only=True):
        pass

    with pytest.raises(TypeError, match='rx_enabel_delay'):
        ss.specs.tweak_soapy(rx_enabel_delay=0.35)(Plain)  # ty: ignore[unknown-argument]
    with pytest.raises(TypeError, match='SoapySource'):
        ss.specs.tweak_soapy(rx_enable_delay=0.35)(ss.specs.FunctionSource)
    assert Plain.tweaks is SoapySource.tweaks


@pytest.mark.parametrize(
    ('base', 'name'),
    [
        (SoapySource, 'rx_enable_delay'),
        (SoapySource, 'transient_holdoff_time'),
        (ss.specs.FunctionSource, 'dynamic_range'),
    ],
    ids=['soapy_tweak', 'shared_tweak_on_soapy', 'shared_tweak_on_function'],
)
def test_a_tweak_name_as_a_class_attribute_is_rejected(base, name):
    with pytest.raises(TypeError, match=name):
        type(base)('Misplaced', (base,), {name: 0.35}, frozen=True, kw_only=True)


def test_tweaks_are_not_spec_fields():
    plain = SoapySource(**MCR)
    tweaked = _TweakedSource(**MCR)

    assert 'tweaks' not in plain.to_dict()
    assert tweaked.to_dict() == plain.to_dict()
    assert 'tweaks' not in SoapySource.__struct_fields__
    assert (
        'tweaks'
        not in msgspec.json.schema(_TweakedSource)['$defs']['_TweakedSource'][
            'properties'
        ]
    )


def test_transport_dtype_is_a_field_of_a_soapy_source_only():
    assert SoapySource(**MCR).to_dict()['transport_dtype'] == 'float32'
    assert SoapySource(**MCR, transport_dtype='int16').transport_dtype == 'int16'
    raises_on_both_paths(
        SoapySource, ValueError, 'transport_dtype', **MCR, transport_dtype='complex64'
    )

    function = ss.specs.FunctionSource(**MCR, num_rx_ports=1)
    assert function.transport_dtype == 'complex64'
    assert 'transport_dtype' not in function.to_dict()


def test_air_t_specs_declare_the_receiver_tweaks():
    from striqt.sensor.lib.sources import deepwave

    expected = {
        'Air7101BSourceSpec': 0.35,
        'Air7201BSourceSpec': 0.35,
        'Air8201BSourceSpec': 1.4,
    }
    for name, delay in expected.items():
        tweaks = getattr(deepwave, name).tweaks
        assert tweaks == ss.specs.SoapyTweaks(
            rx_enable_delay=delay,
            transient_holdoff_time=2e-3,
            shared_internal_rx_lo=True,
            share_stream_across_ports=True,
            dynamic_range=74,
            dynamic_range_bandwidth=100e6,
        )


# %% Sink and ZarrSink

Sink = ss.specs.Sink
ZarrSink = ss.specs.ZarrSink


def test_sweep_sink_is_a_zarr_sink():
    assert type(make_sweep().sink) is ZarrSink

    # direct construction keeps the base Sink until revalidation widens it
    direct = make_sweep(sink=Sink(path='x'))
    assert direct.sink == Sink(path='x')
    cls = type(direct)
    revalidated = (
        direct.validate(),
        direct.replace(loops=()),
        cls.from_dict(direct.to_dict(unfreeze=True)),
    )
    for spec in revalidated:
        assert spec.sink == ZarrSink(path='x')


def test_calibration_spec_keeps_the_base_sink():
    assert type(make_calibration_sweep().sink) is Sink

    widened = make_calibration_sweep(sink=ZarrSink())
    with pytest.raises(msgspec.ValidationError, match='store'):
        widened.validate()
    with pytest.raises(msgspec.ValidationError, match='store'):
        widened.replace(loops=())


# %% ActionSpec, CapturePlan, Sweep: the spec chain


class TestSpecChain:
    @pytest.mark.parametrize(
        'kws, match',
        [
            ({'loops': (Repeat(count=2), Repeat(count=3))}, REPEAT_MSG),
            (
                {
                    'loops': (
                        List(field='snr', values=(0.0,)),
                        List(field='snr', values=(1.0,)),
                    )
                },
                f'{DUPLICATE_MSG} `snr`',
            ),
            (
                {
                    'captures': (
                        make_capture(frequency_offset=-1e6),
                        make_capture(frequency_offset=1e6),
                    ),
                    'loops': (List(field='frequency_offset', values=(0.0,)),),
                },
                COLLISION_MSG,
            ),
        ],
        ids=['repeat_not_first', 'duplicate_field', 'capture_collision'],
    )
    def test_capture_plan_validates_its_loops(self, kws, match):
        raises_on_both_paths(
            PlanCls, msgspec.ValidationError, match, **make_sweep_kws(**kws)
        )


# %% Sweep


class _ConflictingCapture(ss.specs.SingleToneCapture, frozen=True, kw_only=True):
    spectrogram: int = 0


SNR_LOOP = List(field='snr', values=(0.0, 1.0))
OFFSET_LOOP = List(field='frequency_offset', values=(0.0, 1e3))
DURATION_LOOP = List(field='duration', values=(1e-3,))


class TestSweepLoops:
    @pytest.mark.parametrize(
        'loops',
        [
            (SNR_LOOP, Repeat(count=2)),
            (SNR_LOOP, Repeat(count=2), DURATION_LOOP),
            (SNR_LOOP, OFFSET_LOOP, DURATION_LOOP, Repeat(count=2)),
        ],
        ids=['second_of_two', 'between_loops', 'last_of_four'],
    )
    def test_repeat_must_be_first(self, loops):
        kws = make_sweep_kws(captures=(make_capture(),), loops=loops)
        raises_on_both_paths(SweepCls, msgspec.ValidationError, REPEAT_MSG, **kws)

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
    def test_duplicate_loop_field_is_rejected_at_the_second_occurrence(
        self, loops, first, second
    ):
        field = loops[second].field
        match = (
            re.escape(f'$.loops[{second}]: {DUPLICATE_MSG} `{field}`')
            + '.*'
            + re.escape(f'at $.loops[{first}]')
        )
        kws = make_sweep_kws(loops=loops)
        raises_on_both_paths(SweepCls, msgspec.ValidationError, match, **kws)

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
        match = (
            re.escape(f'$.loops[{index}]:')
            + f'.*{COLLISION_MSG}.*'
            + re.escape('$.captures[0] on $.captures[1]')
        )
        kws = make_sweep_kws(captures=captures, loops=tuple(loops))
        raises_on_both_paths(SweepCls, msgspec.ValidationError, match, **kws)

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


class TestSweepCaptures:
    def test_capture_field_conflicting_with_measurement_name(self):
        capture = _ConflictingCapture(port=0, sample_rate=1e6, duration=1e-3)
        match = re.escape('$.analysis:') + '.*`spectrogram`.*shadows'
        with pytest.raises(msgspec.ValidationError, match=match):
            make_sweep(captures=(capture,))


# %% Sweep: (capture, analysis) validation

# a row is (captures, loops, message tail)
INVALID_RESOLUTION_ORIGINS = {
    'looped_capture': (
        (make_capture(),),
        (List(field='sample_rate', values=(1e6, 1.005e6)),),
        (
            '(sample_rate: 1005000.0, frequency_resolution: 10000.0) '
            "- at $.loops: {'sample_rate': 1005000.0} on $.captures[0]"
        ),
    ),
    'capture_entry': (
        (make_capture(sample_rate=1.005e6),),
        (),
        '(sample_rate: 1005000.0, frequency_resolution: 10000.0) - at $.captures[0]',
    ),
    'second_entry_under_a_loop': (
        (make_capture(), make_capture(sample_rate=1.005e6)),
        (List(field='snr', values=(10.0, 20.0)),),
        (
            '(sample_rate: 1005000.0, frequency_resolution: 10000.0) '
            "- at $.loops: {'snr': 10.0} on $.captures[1]"
        ),
    ),
}


class TestSweepAnalysisValidation:
    @pytest.mark.parametrize(
        'origin', list(INVALID_RESOLUTION_ORIGINS), ids=list(INVALID_RESOLUTION_ORIGINS)
    )
    def test_an_invalid_combination_names_its_origin(self, origin):
        captures, loops, location = INVALID_RESOLUTION_ORIGINS[origin]
        kws = make_sweep_kws(captures=captures, loops=loops, analysis=SPG)
        match = re.escape(f'$.analysis.spectrogram: {RESOLUTION_MSG} {location}')
        raises_on_both_paths(SweepCls, msgspec.ValidationError, match, **kws)


# %% ManualYFactorCalibration


class TestManualYFactorCalibration:
    def test_multiple_captures_need_implied_loops(self):
        captures = (make_calibration_capture(), make_calibration_capture(gain=-10))
        kws = make_calibration_sweep_kws(captures=captures)
        raises_on_both_paths(CalSweepCls, msgspec.ValidationError, IMPLIED_MSG, **kws)

        peripheral = ss.specs.ManualYFactorPeripheral(
            enr=10, ambient_temperature=290, implied_loops=('gain',)
        )
        kws = make_calibration_sweep_kws(captures=captures, calibration=peripheral)
        for sweep in construct_both(CalSweepCls, **kws):
            assert len(sweep.captures) == 2

    def test_source_calibration_must_be_none(self):
        kws = make_calibration_sweep_kws(source=CalSourceCls(calibration='cal.nc'))
        raises_on_both_paths(
            CalSweepCls, msgspec.ValidationError, SOURCE_CAL_MSG, **kws
        )

    def test_legacy_analysis_block_is_ignored_with_a_warning(self):
        """a calibration file with an `analysis` block decodes with a
        `DeprecationWarning`, and the block is discarded. The runner generates the
        analysis."""
        tree = make_calibration_sweep().to_dict(unfreeze=True)
        tree['analysis'] = {
            'channel_power_time_series': {'detector_period': 0.01},
        }
        with pytest.warns(DeprecationWarning, match='analysis'):
            sweep = CalSweepCls.from_dict(tree)
        assert sweep.analysis is None, 'discarded, so the spec stays hashable'
        assert hash(sweep) == hash(CalSweepCls.from_dict(sweep.to_dict(unfreeze=True)))
        assert sweep.calibration.enr == pytest.approx(YFACTOR_ENR_DB)


# %% Cellular5GNRSweep

CellularSweepCls = ss.bindings.air7101b_cellular.sensor.sweep_spec_cls


def make_cell_capture(**kws):
    kws = {
        'center_frequency': 3750e6,
        'port': (0, 1),
        'gain': -10,
        'sample_rate': 107.52e6,
        'analysis_bandwidth': 100e6,
        **kws,
    }
    return ss.specs.CellCapture(duration=0.1, **kws)


def air_cellular_sweep_kws(**kws):
    return {
        'source': ss.bindings.air7101b.schema.source(),
        'captures': (make_cell_capture(),),
        **kws,
    }


class TestCellular5GNRSweep:
    def test_only_30khz_spacing_is_accepted(self):
        raises_on_both_paths(
            CellularSweepCls,
            msgspec.ValidationError,
            r'\$\.subcarrier_spacing',
            **air_cellular_sweep_kws(subcarrier_spacing=15e3),
        )

    def test_sample_rate_at_the_minimum_is_accepted(self):
        for sweep in construct_both(CellularSweepCls, **air_cellular_sweep_kws()):
            assert sweep.subcarrier_spacing == 30e3

    def test_sample_rate_below_the_minimum_is_rejected_at_the_capture(self):
        captures = (make_cell_capture(), make_cell_capture(sample_rate=80.64e6))
        raises_on_both_paths(
            CellularSweepCls,
            msgspec.ValidationError,
            r'\$\.sample_rate: .*107520000\.0.*\$\.captures\[1\]',
            **air_cellular_sweep_kws(captures=captures),
        )

    @pytest.mark.parametrize(
        ('fields', 'match'),
        [
            (
                {'frame_slots': 'dddsuuddd', 'special_symbols': 'ddddddfffffffu'},
                r'\$\.frame_slots: Expected 1 or 20 slot .*30000\.0 Hz, got 9.*captures\[1\]',
            ),
            (
                {'frame_slots': 'dddsuudddddddsuudddd'},
                r'\$\.special_symbols: Expected `special_symbols`.*\$\.captures\[1\]',
            ),
        ],
        ids=['wrong_length', 'special_slot_without_symbols'],
    )
    def test_frame_slots_are_checked_at_the_capture(self, fields, match):
        captures = (make_cell_capture(), make_cell_capture(**fields))
        raises_on_both_paths(
            CellularSweepCls,
            msgspec.ValidationError,
            match,
            **air_cellular_sweep_kws(captures=captures),
        )

    @pytest.mark.parametrize(
        'fields',
        [
            {},
            {'frame_slots': 'd'},
            {
                'frame_slots': 'dddsuudddddddsuudddd',
                'special_symbols': 'ddddddfffffffu',
            },
        ],
        ids=['unset', 'one_character', 'whole_frame'],
    )
    def test_frame_slots_of_a_whole_frame_are_accepted(self, fields):
        captures = (make_cell_capture(**fields),)
        for sweep in construct_both(
            CellularSweepCls, **air_cellular_sweep_kws(captures=captures)
        ):
            assert sweep.captures == captures

    def test_analysis_bandwidth_must_be_a_channel_bandwidth(self):
        captures = (make_cell_capture(analysis_bandwidth=37e6),)
        raises_on_both_paths(
            CellularSweepCls,
            msgspec.ValidationError,
            r'\$\.analysis_bandwidth: .*\$\.captures\[0\]',
            **air_cellular_sweep_kws(captures=captures),
        )


# %% ZarrSink


def test_zarr_sink_batched_write_count_is_deprecated():
    """a non-default count warns; the default is silent and the value is kept"""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        ss.specs.ZarrSink(path='x.zarr')
    with pytest.warns(DeprecationWarning, match='batched_write_count'):
        sink = ss.specs.ZarrSink(path='x.zarr', batched_write_count=24)
    assert sink.batched_write_count == 24
