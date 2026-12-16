"""striqt.sensor.specs.structs: validation and freezing of the sensor specs"""

from __future__ import annotations

import math
import re
from typing import Optional

import pydantic
import pytest
from conftest import construct_both, raises_on_both_paths
from site_strategies import SiteCaptureCls, make_site_capture_kws
from sweep_strategies import (
    CELL_CHANNEL_FIELDS,
    RESOLUTION_MSG,
    SPG,
    CalSourceCls,
    CalSweepCls,
    PlanCls,
    SweepCls,
    make_calibration_capture,
    make_calibration_sweep,
    make_calibration_sweep_kws,
    make_capture,
    make_cellular_capture,
    make_sweep,
    make_sweep_kws,
    site_entries,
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
TRIGGERS = ('cellular_5g_pss_sync',)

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


class _LabeledCapture(SoapyCapture):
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
        with pytest.raises(sa.specs.ValidationError, match='mast_height'):
            SiteCaptureCls.from_dict(make_site_capture_kws(mast_height=math.nan))

    def test_null_analysis_bandwidth_is_rejected(self):
        # documented as current: inf, not null, disables the analysis filter
        with pytest.raises(sa.specs.ValidationError, match=r'\$\.analysis_bandwidth'):
            SiteCaptureCls.from_dict(make_site_capture_kws(analysis_bandwidth=None))


# %% Bursts


class TestBursts:
    def test_capture_burst_defaults_to_one_acquisition(self):
        for capture in construct_both(SoapyCapture, port=0, gain=0, **BASE):
            assert capture.burst == 1

    @pytest.mark.parametrize('burst', [0, -1])
    def test_capture_burst_below_one_is_rejected_on_convert(self, burst):
        kws = {'port': 0, 'gain': 0, **BASE}
        with pytest.raises(sa.specs.ValidationError, match=r'\$\.burst'):
            SoapyCapture.from_dict({**kws, 'burst': burst})
        with pytest.raises(sa.specs.ValidationError, match=r'\$\.burst'):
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
        with pytest.raises(sa.specs.ValidationError, match=match):
            ss.specs.BurstOptions.from_dict({field: value})
        with pytest.raises(sa.specs.ValidationError, match=match):
            ss.specs.BurstOptions().replace(**{field: value})

    def test_source_accepts_the_bursts_block_as_a_dict(self):
        """the binding call form of a controller passes the fields of `to_dict`"""
        source = SoapySource(bursts={'buffers': 2}, **MCR)
        assert source.bursts == ss.specs.BurstOptions(buffers=2)
        assert hash(source) == hash(SoapySource(**source.to_dict()))

    def test_calibration_rejects_a_capture_burst(self):
        match = re.escape('$.captures[0].burst: Expected 1')
        with pytest.raises(sa.specs.ValidationError, match=match):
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

    def test_trigger_bundle_must_enable_a_trigger(self):
        bundle = sa.specs.BuiltinTriggers()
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


class _Int16Source(SoapySource):
    transport_dtype: ss.specs.types.TransportDType = 'int16'


@ss.specs.tweak_soapy(dynamic_range=76, dynamic_range_bandwidth=125e6)
class _RatedSource(SoapySource):
    pass


class _RatedInt16Source(_RatedSource):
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
CELL_CAPTURE = make_cellular_capture(ss.specs.CellCapture, center_frequency=3.5e9)
FILE_CAPTURE_KWS = {'port': 0, 'duration': 1e-3, 'sample_rate': 1e6}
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
        CELL_CAPTURE,
        sa.specs.CellularContext(
            center_frequency=3.5e9, trigger_strobe=20e-3, **CELL_CHANNEL_FIELDS
        ),
    ),
    'soapy_source_cell_capture_defaults': (
        ss.specs.SoapySource(**MCR),
        ss.specs.CellCapture(port=0, center_frequency=3.5e9, **SOAPY_CAPTURE_KWS),
        sa.specs.CellularContext(center_frequency=3.5e9),
    ),
    'function_source_cell_capture': (
        ss.specs.FunctionSource(num_rx_ports=1, trigger_strobe=10e-3, **MCR),
        CELL_CAPTURE,
        sa.specs.CellularContext(
            center_frequency=3.5e9, trigger_strobe=10e-3, **CELL_CHANNEL_FIELDS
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
        ss.specs.FileCapture(**FILE_CAPTURE_KWS),
        sa.specs.RadioContext(center_frequency=2e9),
    ),
    'zarr_iq_source_with_a_cell_file_capture': (
        ss.specs.ZarrIQSource(path='iq.zarr', center_frequency=2e9, **MCR),
        ss.specs.CellFileCapture(**FILE_CAPTURE_KWS, ssb_case='c'),
        sa.specs.CellularContext(center_frequency=2e9, ssb_case='c'),
    ),
    'tdms_source_with_a_center_frequency': (
        ss.specs.TDMSSource(path='iq.tdms', center_frequency=2e9, **MCR),
        ss.specs.FileCapture(**FILE_CAPTURE_KWS),
        sa.specs.RadioContext(center_frequency=2e9),
    ),
    'mat_source': (
        ss.specs.MATSource(path='iq.mat', **MCR),
        ss.specs.CellFileCapture(**FILE_CAPTURE_KWS, ssb_frequency_offset=30e3),
        sa.specs.CellularContext(ssb_frequency_offset=30e3),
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


# %% CellCapture and CellFileCapture

CHANNEL_FIELDS = (
    'ssb_frequency_offset',
    'ssb_case',
    'guard_bandwidth_lower',
    'guard_bandwidth_upper',
    'frame_slots',
    'special_symbols',
)


@pytest.mark.parametrize(
    'cls, base',
    [
        (ss.specs.CellCapture, ss.specs.SoapyCapture),
        (ss.specs.CellFileCapture, ss.specs.FileCapture),
    ],
)
def test_cell_capture_types_end_with_the_channel_fields(cls, base):
    assert issubclass(cls, base)
    assert tuple(cls.model_fields) == tuple(base.model_fields) + CHANNEL_FIELDS


@pytest.mark.parametrize('field', ['center_frequency', 'gain'])
def test_cell_file_capture_has_no_tuned_field(field):
    with pytest.raises(ValueError, match=field):
        ss.specs.CellFileCapture(**FILE_CAPTURE_KWS, **{field: 1.0})


def test_cell_file_capture_rejects_a_backend_sample_rate():
    with pytest.raises(TypeError, match='backend_sample_rate'):
        ss.specs.CellFileCapture(**FILE_CAPTURE_KWS, backend_sample_rate=1e6)


# %% SourceTweaks, SoapyTweaks, and tweak_soapy


@ss.specs.tweak_soapy(rx_enable_delay=0.35, shared_internal_rx_lo=True)
class _TweakedSource(SoapySource):
    pass


@ss.specs.tweak_soapy(rx_enable_delay=1.4)
class _TweakedChild(_TweakedSource):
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
    class Plain(SoapySource):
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
    # pydantic 2.13 rejects the unannotated attribute before `Source` reads the class
    with pytest.raises((TypeError, pydantic.errors.PydanticUserError), match=name):
        type(base)('Misplaced', (base,), {name: 0.35})


def test_tweaks_are_not_spec_fields():
    plain = SoapySource(**MCR)
    tweaked = _TweakedSource(**MCR)

    assert 'tweaks' not in plain.to_dict()
    assert tweaked.to_dict() == plain.to_dict()
    assert 'tweaks' not in sa.specs.helpers.field_names(SoapySource)
    assert 'tweaks' not in sa.specs.helpers.json_schema(_TweakedSource)['properties']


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

    # `make_sweep` converts a base `Sink` to a `ZarrSink` with the same field values
    direct = make_sweep(sink=Sink(path='x'))
    assert direct.sink == ZarrSink(path='x')
    cls = type(direct)
    revalidated = (
        direct.replace(loops=()),
        cls.from_dict(direct.to_dict(unfreeze=True)),
    )
    for spec in revalidated:
        assert spec.sink == ZarrSink(path='x')


def test_calibration_spec_keeps_the_base_sink():
    assert type(make_calibration_sweep().sink) is Sink

    # a `ZarrSink` is a `Sink`, so the instance is kept. `from_dict` rejects the
    # fields declared only by `ZarrSink`
    widened = make_calibration_sweep(sink=ZarrSink())
    assert type(widened.sink) is ZarrSink
    with pytest.raises(sa.specs.ValidationError, match='store'):
        type(widened).from_dict(widened.to_dict(unfreeze=True))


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
            PlanCls, sa.specs.ValidationError, match, **make_sweep_kws(**kws)
        )


# %% CapturePlan.sites

SOURCE_ID = '48b02d17a587'
SOURCE_NAME = 'radio-03'
AT_ID = ('.sites', f'[{SOURCE_ID!r}]', '.captures')
BOTH_MSG = re.escape('$.captures: Expected no `captures`')


class TestSites:
    def test_an_entry_is_converted_as_a_capture_list_and_round_trips(self):
        deployed = {SOURCE_ID: (make_capture(),), SOURCE_NAME: (make_capture(port=1),)}
        kws = make_sweep_kws(sites=site_entries(deployed))
        direct, decoded = construct_both(SweepCls, **kws)

        assert {k: entry.captures for k, entry in direct.sites.items()} == deployed
        assert all(entry.ports is None for entry in direct.sites.values())
        assert direct.captures == ()
        assert decoded == direct
        assert hash(decoded) == hash(direct)
        assert SweepCls.from_dict(direct.to_dict(True)) == direct
        assert direct.to_dict(True)['sites'][SOURCE_NAME]['captures'][0]['port'] == 1

    @pytest.mark.parametrize('cls', [PlanCls, SweepCls], ids=['plan', 'sweep'])
    def test_captures_with_captures_in_a_site_entry_are_rejected(self, cls):
        kws = make_sweep_kws(
            captures=(make_capture(),),
            sites=site_entries({SOURCE_ID: (make_capture(),)}),
        )
        raises_on_both_paths(cls, sa.specs.ValidationError, BOTH_MSG, **kws)

    def test_a_field_failure_in_an_entry_is_located_by_key_and_index(self):
        entry = [
            make_capture().to_dict(),
            {**make_capture().to_dict(), 'duration': 'x'},
        ]
        kws = make_sweep_kws(sites=site_entries({SOURCE_NAME: (), SOURCE_ID: entry}))

        with pytest.raises(sa.specs.ValidationError) as info:
            SweepCls.from_dict(sa.specs.helpers.to_builtins(kws))

        assert info.value.path == (*AT_ID, '[1]', '.duration')
        assert str(info.value).startswith(
            f'$.sites[{SOURCE_ID!r}].captures[1].duration: '
        )
        assert sa.specs.helpers.pointers_of(info.value) == (
            f'/sites/{SOURCE_ID}/captures/1/duration',
            [],
        )

    def test_a_loop_collision_in_an_entry_is_located_at_the_entry(self):
        deployed = {
            SOURCE_NAME: (make_capture(frequency_offset=-1e6),),
            SOURCE_ID: (
                make_capture(frequency_offset=-1e6),
                make_capture(frequency_offset=1e6),
            ),
        }
        kws = make_sweep_kws(
            sites=site_entries(deployed),
            loops=(List(field='frequency_offset', values=(0.0,)),),
        )
        for cls in (PlanCls, SweepCls):
            with pytest.raises(sa.specs.ValidationError, match=COLLISION_MSG) as info:
                cls(**kws)
            assert info.value.path == ('.loops', '[0]')
            assert info.value.locations == (
                f'.sites[{SOURCE_ID!r}].captures[0]',
                f'.sites[{SOURCE_ID!r}].captures[1]',
            )
            assert sa.specs.helpers.pointers_of(info.value)[1] == [
                f'/sites/{SOURCE_ID}/captures/0',
                f'/sites/{SOURCE_ID}/captures/1',
            ]

    def test_a_sweep_check_of_an_entry_is_located_at_the_entry(self):
        # a 5 MHz analysis bandwidth exceeds the 1 MS/s sample rate of the capture
        entry = (make_capture(), make_capture(analysis_bandwidth=5e6))
        kws = make_sweep_kws(sites=site_entries({SOURCE_ID: entry}))

        with pytest.raises(sa.specs.ValidationError) as info:
            SweepCls(**kws)

        assert info.value.path == (*AT_ID, '[1]', '.analysis_bandwidth')
        assert info.value.locations == (f'.sites[{SOURCE_ID!r}].captures[1]',)

    def test_a_failure_outside_the_captures_keeps_its_path(self):
        capture = make_cellular_capture(ss.specs.CellCapture, port=(0, 1), duration=0.1)
        raises_on_both_paths(
            ss.bindings.air7101b_cellular.sensor.sweep_spec_cls,
            sa.specs.ValidationError,
            r'\$\.subcarrier_spacing',
            source=ss.bindings.air7101b.schema.source(),
            sites=site_entries({SOURCE_ID: (capture,)}),
            subcarrier_spacing=15e3,
        )

    def test_the_calibration_rules_apply_to_each_entry(self):
        kws = make_calibration_sweep_kws(captures=())
        accepted = CalSweepCls(
            **kws, sites=site_entries({SOURCE_ID: (make_calibration_capture(),)})
        )
        assert accepted.captures == ()

        entry = (make_calibration_capture(), make_calibration_capture(gain=-10))
        with pytest.raises(sa.specs.ValidationError, match='implied_loops') as info:
            CalSweepCls(**kws, sites=site_entries({SOURCE_ID: entry}))
        assert info.value.path == AT_ID

        entry = (make_calibration_capture(burst=2),)
        with pytest.raises(sa.specs.ValidationError) as info:
            CalSweepCls(**kws, sites=site_entries({SOURCE_ID: entry}))
        assert info.value.path == (*AT_ID, '[0]', '.burst')


# %% Sweep


class _ConflictingCapture(ss.specs.SingleToneCapture):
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
        raises_on_both_paths(SweepCls, sa.specs.ValidationError, REPEAT_MSG, **kws)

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
        raises_on_both_paths(SweepCls, sa.specs.ValidationError, match, **kws)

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
        raises_on_both_paths(SweepCls, sa.specs.ValidationError, match, **kws)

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
        with pytest.raises(sa.specs.ValidationError, match=match):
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
        raises_on_both_paths(SweepCls, sa.specs.ValidationError, match, **kws)


# %% ManualYFactorCalibration


class TestManualYFactorCalibration:
    def test_multiple_captures_need_implied_loops(self):
        captures = (make_calibration_capture(), make_calibration_capture(gain=-10))
        kws = make_calibration_sweep_kws(captures=captures)
        raises_on_both_paths(CalSweepCls, sa.specs.ValidationError, IMPLIED_MSG, **kws)

        peripheral = ss.specs.ManualYFactorSpec(implied_loops=('gain',))
        kws = make_calibration_sweep_kws(captures=captures, calibration=peripheral)
        for sweep in construct_both(CalSweepCls, **kws):
            assert len(sweep.captures) == 2

    def test_source_calibration_must_be_none(self):
        kws = make_calibration_sweep_kws(source=CalSourceCls(calibration='cal.nc'))
        raises_on_both_paths(
            CalSweepCls, sa.specs.ValidationError, SOURCE_CAL_MSG, **kws
        )


# %% Cellular5GNRSweep


def test_cellular_sweep_accepts_only_30_khz_spacing():
    capture = make_cellular_capture(ss.specs.CellCapture, port=(0, 1), duration=0.1)
    raises_on_both_paths(
        ss.bindings.air7101b_cellular.sensor.sweep_spec_cls,
        sa.specs.ValidationError,
        r'\$\.subcarrier_spacing',
        source=ss.bindings.air7101b.schema.source(),
        captures=(capture,),
        subcarrier_spacing=15e3,
    )


# %% CapturePlan.ports

PORT_INFO = (
    ss.specs.AntennaInfo(name='Omni', polarization='Vertical'),
    None,
    ss.specs.NoiseDiodeInfo(enr=14.8, ambient_temperature=294.5),
)
PORT_INFO_DICTS = (
    {'kind': 'antenna', 'name': 'Omni', 'polarization': 'Vertical'},
    None,
    {'kind': 'noise_diode', 'enr': 14.8, 'ambient_temperature': 294.5},
)


class TestPortInfo:
    def test_an_entry_is_decoded_by_kind_and_round_trips(self):
        kws = make_sweep_kws(captures=(make_capture(),))
        sweep = SweepCls.from_dict(
            sa.specs.helpers.to_builtins({**kws, 'ports': PORT_INFO_DICTS})
        )
        assert sweep.ports == PORT_INFO
        assert SweepCls(**kws, ports=PORT_INFO) == sweep
        stored = sweep.to_dict(True)['ports']
        assert [e and e['kind'] for e in stored] == ['antenna', None, 'noise_diode']
        assert SweepCls.from_dict(sweep.to_dict(True)) == sweep

    @pytest.mark.parametrize(
        ('entry', 'path'),
        [
            ({'kind': 'dish'}, ('.ports', '[0]')),
            ({'name': 'Omni'}, ('.ports', '[0]')),
            ({'kind': 'antenna', 'enr': 3.0}, ('.ports', '[0]')),
            ({'kind': 'noise_diode', 'enr': 3.0}, ('.ports', '[0]')),
            (
                {'kind': 'noise_diode', 'enr': 3.0, 'ambient_temperature': 0},
                ('.ports', '[0]', '.ambient_temperature'),
            ),
        ],
        ids=['unknown kind', 'no kind', 'other field', 'missing field', 'bound'],
    )
    def test_an_invalid_entry_is_located_by_index(self, entry, path):
        kws = make_sweep_kws(captures=(make_capture(),), ports=(entry,))
        with pytest.raises(sa.specs.ValidationError) as info:
            SweepCls.from_dict(sa.specs.helpers.to_builtins(kws))
        assert info.value.path[: len(path)] == path

    def test_ports_with_ports_in_a_site_entry_are_rejected(self):
        kws = make_sweep_kws(
            captures=(make_capture(),),
            ports=PORT_INFO,
            sites=site_entries(ports={SOURCE_ID: PORT_INFO}),
        )
        match = re.escape('$.ports: Expected no `ports`')
        raises_on_both_paths(SweepCls, sa.specs.ValidationError, match, **kws)

    def test_ports_of_a_site_entry_shorter_than_the_port_indexes_are_rejected(self):
        kws = make_sweep_kws(
            captures=(make_capture(port=1),),
            sites=site_entries(
                ports={SOURCE_NAME: PORT_INFO, SOURCE_ID: PORT_INFO[:1]}
            ),
        )
        with pytest.raises(sa.specs.ValidationError) as info:
            SweepCls(**kws)
        assert info.value.path == ('.sites', f'[{SOURCE_ID!r}]', '.ports')

    def test_the_ports_of_a_site_entry_are_validated_with_the_captures_of_the_entry(
        self,
    ):
        kws = make_sweep_kws(
            sites=site_entries(
                {SOURCE_ID: (make_capture(port=2),), SOURCE_NAME: (make_capture(),)},
                {SOURCE_ID: PORT_INFO[:2], SOURCE_NAME: PORT_INFO[:1]},
            )
        )
        with pytest.raises(sa.specs.ValidationError) as info:
            SweepCls(**kws)
        assert info.value.path == ('.sites', f'[{SOURCE_ID!r}]', '.ports')
        assert info.value.locations == (f'.sites[{SOURCE_ID!r}].captures[0]',)

    @pytest.mark.parametrize('name', ['site_captures', 'site_port_info', 'port_info'])
    def test_a_field_name_replaced_by_sites_or_ports_is_rejected(self, name):
        kws = make_sweep_kws(captures=(make_capture(),), **{name: {}})
        match = re.escape(f'unknown field `{name}`')
        raises_on_both_paths(SweepCls, sa.specs.ValidationError, match, **kws)

    def test_a_calibration_requires_a_noise_diode_at_each_port(self):
        kws = make_calibration_sweep_kws(
            loops=(List(field='port', values=(0, 1)),),
            ports=(PORT_INFO[2], PORT_INFO[0]),
        )
        match = re.escape('$.ports: Expected a `noise_diode` entry at index 1')
        raises_on_both_paths(CalSweepCls, sa.specs.ValidationError, match, **kws)


def test_a_field_failure_in_a_loop_is_located_without_the_kind():
    loop = {'kind': 'range', 'field': 'gain', 'start': 'x', 'stop': 1, 'step': 1}
    kws = make_sweep_kws(captures=(make_capture(),), loops=(loop,))
    with pytest.raises(sa.specs.ValidationError) as info:
        SweepCls.from_dict(sa.specs.helpers.to_builtins(kws))
    assert info.value.path == ('.loops', '[0]', '.start')
