"""striqt.sensor.specs.structs: validation and freezing of the sensor specs"""

from __future__ import annotations

import math
from typing import Optional

import pydantic
import pytest
from sweep_strategies import (
    CELL_CHANNEL_FIELDS,
    SOURCE,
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
List = ss.specs.List
Repeat = ss.specs.Repeat

BASE = {'center_frequency': 1e9, 'duration': 1e-3, 'sample_rate': 1e6}
MCR = {'master_clock_rate': 1e6}
TRIGGERS = ('cellular_5g_pss_sync',)


# %% Capture specs


class _LabeledCapture(SoapyCapture):
    """a downstream capture with a `PerPort[str]` label, as the site extensions declare"""

    label: Optional[PerPort[str]] = None


class TestSoapyCapture:
    def test_unordered_distinct_ports_accepted(self):
        capture = SoapyCapture(port=(1, 0), gain=0.0, **BASE)
        assert capture.port == (1, 0)

    @pytest.mark.parametrize(
        'port, label',
        [((0, 1), ('omni', 'panel', 'dish')), (0, ('omni',))],
        ids=['wrong_length', 'scalar_port'],
    )
    def test_downstream_per_port_str_field_rejected(self, port, label):
        with pytest.raises(sa.specs.ValidationError) as info:
            _LabeledCapture(port=port, gain=0.0, label=label, **BASE)
        assert info.value.path == ('.label',)

    def test_downstream_per_port_str_field_accepted(self):
        label = ('omni', 'panel')
        capture = _LabeledCapture(port=(0, 1), gain=0.0, label=label, **BASE)
        assert capture.label == label


@pytest.mark.parametrize(
    'cls', [FileCapture, ss.specs.CellFileCapture], ids=['file', 'cell_file']
)
def test_a_file_capture_rejects_a_backend_sample_rate(cls: type) -> None:
    with pytest.raises(TypeError):
        cls(**FILE_CAPTURE_KWS, backend_sample_rate=1e6)


# %% Bursts


class TestBursts:
    def test_capture_burst_below_one_is_rejected(self):
        kws = {'port': 0, 'gain': 0, **BASE}
        with pytest.raises(sa.specs.ValidationError) as info:
            SoapyCapture(**kws, burst=0)
        assert info.value.path == ('.burst',)
        with pytest.raises(sa.specs.ValidationError) as info:
            SoapyCapture(**kws).replace(burst=0)
        assert info.value.path == ('.burst',)

    def test_source_bursts_block_rejects_values_outside_the_contract(self):
        with pytest.raises(sa.specs.ValidationError) as info:
            ss.specs.BurstOptions(buffers=0)
        assert info.value.path == ('.buffers',)
        with pytest.raises(sa.specs.ValidationError) as info:
            ss.specs.BurstOptions().replace(buffers=0)
        assert info.value.path == ('.buffers',)


class TestSignalTrigger:
    @pytest.mark.parametrize('name', TRIGGERS, ids=list(TRIGGERS))
    def test_registered_names_accepted(self, name):
        assert SoapySource(signal_trigger=name, **MCR).signal_trigger == name

    def test_unregistered_name_rejected(self):
        name = 'cellular_5g_nope'
        assert name not in analysis_registry.signal_trigger
        with pytest.raises(sa.specs.ValidationError):
            SoapySource(signal_trigger=name, **MCR)

    def test_trigger_bundle_accepted(self):
        bundle = sa.specs.BuiltinTriggers(
            cellular_5g_pss_sync=sa.specs.Cellular5GNPSSSync(subcarrier_spacing=30e3)
        )
        source = SoapySource(signal_trigger=bundle, **MCR)
        assert source.signal_trigger == bundle

    def test_trigger_bundle_must_enable_a_trigger(self):
        with pytest.raises(sa.specs.ValidationError):
            SoapySource(signal_trigger=sa.specs.BuiltinTriggers(), **MCR)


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
    # 6.02 * 16 + 1.76
    'int16_transport': (_Int16Source(**MCR), math.inf, {}, 98.08),
    'int16_transport_in_1_MHz': (_Int16Source(**MCR), 1e6, {}, 98.08),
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
FILE_CAPTURE_KWS = {'port': 0, 'duration': 1e-3, 'sample_rate': 1e6}
RADIO_CONTEXT_CASES = {
    'function_source_without_strobe': (
        ss.specs.FunctionSource(num_rx_ports=1, **MCR),
        make_capture(),
        sa.specs.RadioContext(),
    ),
    'function_source_with_a_zero_strobe': (
        ss.specs.FunctionSource(num_rx_ports=1, trigger_strobe=0, **MCR),
        make_capture(),
        sa.specs.RadioContext(trigger_strobe=None),
    ),
    'soapy_source': (
        ss.specs.SoapySource(trigger_strobe=20e-3, **MCR),
        ss.specs.SoapyCapture(port=0, center_frequency=3.5e9, **SOAPY_CAPTURE_KWS),
        sa.specs.RadioContext(center_frequency=3.5e9, trigger_strobe=20e-3),
    ),
    'soapy_source_cell_capture': (
        ss.specs.SoapySource(trigger_strobe=20e-3, **MCR),
        make_cellular_capture(ss.specs.CellCapture, center_frequency=3.5e9),
        sa.specs.CellularContext(
            center_frequency=3.5e9, trigger_strobe=20e-3, **CELL_CHANNEL_FIELDS
        ),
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
    'zarr_iq_source_with_a_cell_file_capture': (
        ss.specs.ZarrIQSource(path='iq.zarr', center_frequency=2e9, **MCR),
        ss.specs.CellFileCapture(**FILE_CAPTURE_KWS, ssb_case='c'),
        sa.specs.CellularContext(center_frequency=2e9, ssb_case='c'),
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
    with pytest.raises(sa.specs.ValidationError, match='transport_dtype'):
        SoapySource(**MCR, transport_dtype='complex64')

    function = ss.specs.FunctionSource(**MCR, num_rx_ports=1)
    assert function.transport_dtype == 'complex64'
    assert 'transport_dtype' not in function.to_dict()


# %% Sink and ZarrSink

Sink = ss.specs.Sink
ZarrSink = ss.specs.ZarrSink


def test_sweep_sink_is_a_zarr_sink():
    assert type(make_sweep().sink) is ZarrSink

    direct = make_sweep(sink=Sink(path='x'))
    assert direct.sink == ZarrSink(path='x')
    cls = type(direct)
    revalidated = (
        direct.replace(loops=()),
        cls.from_dict(direct.to_dict(unfreeze=True)),
    )
    for spec in revalidated:
        assert spec.sink == ZarrSink(path='x')


# %% CapturePlan.by_source

SOURCE_ID = '48b02d17a587'
SOURCE_NAME = 'radio-03'
AT_ID = ('.by_source', f'[{SOURCE_ID!r}]', '.captures')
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


class TestSites:
    def test_an_entry_is_converted_as_a_capture_list_and_round_trips(self):
        deployed = {SOURCE_ID: (make_capture(),), SOURCE_NAME: (make_capture(port=1),)}
        kws = make_sweep_kws(by_source=site_entries(deployed))
        direct = SweepCls(**kws)

        assert {k: entry.captures for k, entry in direct.by_source.items()} == deployed
        assert all(entry.ports == () for entry in direct.by_source.values())
        assert direct.captures == ()
        assert SweepCls.from_dict(direct.to_dict(True)) == direct
        assert (
            direct.to_dict(True)['by_source'][SOURCE_NAME]['captures'][0]['port'] == 1
        )

    @pytest.mark.parametrize(
        ('cls', 'field', 'value'),
        [
            (PlanCls, 'captures', (make_capture(),)),
            (SweepCls, 'captures', (make_capture(),)),
            (SweepCls, 'ports', PORT_INFO),
            (SweepCls, 'sensor', ss.specs.SensorInfo(latitude=40.0)),
        ],
        ids=['plan_captures', 'sweep_captures', 'sweep_ports', 'sweep_sensor'],
    )
    def test_a_field_set_in_a_spec_with_a_source_entry_is_rejected(
        self, cls: type, field: str, value: object
    ) -> None:
        kws = make_sweep_kws(by_source=site_entries({SOURCE_ID: (make_capture(),)}))
        with pytest.raises(sa.specs.ValidationError) as info:
            cls(**{**kws, field: value})
        assert info.value.path == (f'.{field}',)

    def test_peripherals_set_in_the_spec_and_in_a_source_entry_are_rejected(self):
        from site_strategies import SiteSweepCls, make_site_capture

        block = {'control_orientation': True}
        entry = {'captures': (make_site_capture(),), 'peripherals': block}
        SiteSweepCls(source=SOURCE, by_source={SOURCE_ID: entry})
        with pytest.raises(sa.specs.ValidationError) as info:
            SiteSweepCls(source=SOURCE, peripherals=block, by_source={SOURCE_ID: entry})
        assert info.value.path == ('.peripherals',)

    def test_a_field_failure_in_an_entry_is_located_by_key_and_index(self):
        entry = [
            make_capture().to_dict(),
            {**make_capture().to_dict(), 'duration': 'x'},
        ]
        kws = make_sweep_kws(
            by_source=site_entries({SOURCE_NAME: (), SOURCE_ID: entry})
        )

        with pytest.raises(sa.specs.ValidationError) as info:
            SweepCls.from_dict(sa.specs.helpers.to_builtins(kws))

        assert info.value.path == (*AT_ID, '[1]', '.duration')
        assert str(info.value).startswith(
            f'$.by_source[{SOURCE_ID!r}].captures[1].duration: '
        )
        assert sa.specs.helpers.pointers_of(info.value) == (
            f'/by_source/{SOURCE_ID}/captures/1/duration',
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
            by_source=site_entries(deployed),
            loops=(List(field='frequency_offset', values=(0.0,)),),
        )
        for cls in (PlanCls, SweepCls):
            with pytest.raises(sa.specs.ValidationError) as info:
                cls(**kws)
            assert info.value.path == ('.loops', '[0]')
            assert info.value.locations == (
                f'.by_source[{SOURCE_ID!r}].captures[0]',
                f'.by_source[{SOURCE_ID!r}].captures[1]',
            )

    def test_a_sweep_check_of_an_entry_is_located_at_the_entry(self):
        # a 5 MHz analysis bandwidth exceeds the 1 MS/s sample rate of the capture
        entry = (make_capture(), make_capture(analysis_bandwidth=5e6))
        kws = make_sweep_kws(by_source=site_entries({SOURCE_ID: entry}))

        with pytest.raises(sa.specs.ValidationError) as info:
            SweepCls(**kws)

        assert info.value.path == (*AT_ID, '[1]', '.analysis_bandwidth')
        assert info.value.locations == (f'.by_source[{SOURCE_ID!r}].captures[1]',)

    def test_the_calibration_rules_apply_to_each_entry(self):
        kws = make_calibration_sweep_kws(captures=())
        ports = {SOURCE_ID: kws.pop('ports')}
        accepted = CalSweepCls(
            **kws,
            by_source=site_entries({SOURCE_ID: (make_calibration_capture(),)}, ports),
        )
        assert accepted.captures == ()

        entry = (make_calibration_capture(), make_calibration_capture(gain=-10))
        with pytest.raises(sa.specs.ValidationError) as info:
            CalSweepCls(**kws, by_source=site_entries({SOURCE_ID: entry}, ports))
        assert info.value.path == AT_ID

        entry = (make_calibration_capture(burst=2),)
        with pytest.raises(sa.specs.ValidationError) as info:
            CalSweepCls(**kws, by_source=site_entries({SOURCE_ID: entry}, ports))
        assert info.value.path == (*AT_ID, '[0]', '.burst')


# %% ManualYFactorCalibration


class TestManualYFactorCalibration:
    def test_multiple_captures_need_implied_loops(self):
        captures = (make_calibration_capture(), make_calibration_capture(gain=-10))
        kws = make_calibration_sweep_kws(captures=captures)
        with pytest.raises(sa.specs.ValidationError) as info:
            CalSweepCls(**kws)
        assert info.value.path == ('.captures',)

        peripheral = ss.specs.ManualYFactorSpec(implied_loops=('gain',))
        kws = make_calibration_sweep_kws(captures=captures, calibration=peripheral)
        assert len(CalSweepCls(**kws).captures) == 2

    def test_source_calibration_must_be_none(self):
        kws = make_calibration_sweep_kws(source=CalSourceCls(calibration='cal.nc'))
        with pytest.raises(sa.specs.ValidationError) as info:
            CalSweepCls(**kws)
        assert info.value.path == ('.source', '.calibration')

    def test_calibration_rejects_a_capture_burst(self):
        with pytest.raises(sa.specs.ValidationError) as info:
            make_calibration_sweep(captures=(make_calibration_capture(burst=2),))
        assert info.value.path == ('.captures', '[0]', '.burst')

    def test_a_calibration_requires_a_noise_diode_at_each_port(self):
        kws = make_calibration_sweep_kws(
            loops=(List(field='port', values=(0, 1)),),
            ports=(PORT_INFO[2], PORT_INFO[0]),
        )
        with pytest.raises(sa.specs.ValidationError) as info:
            CalSweepCls(**kws)
        assert info.value.path == ('.ports',)


# %% Cellular5GNRSweep


def test_cellular_sweep_accepts_a_15_khz_spacing_with_a_channel_of_that_spacing():
    # The minimum guard band of a 20 MHz channel is 452.5 kHz at a subcarrier spacing
    # of 15 kHz (3GPP TS 38.101-1 Table 5.3.3-1). A radio frame has 10 slots at that
    # subcarrier spacing.
    capture = make_cellular_capture(
        ss.specs.CellCapture,
        port=(0, 1),
        duration=0.1,
        analysis_bandwidth=20e6,
        sample_rate=26.88e6,
        guard_bandwidth_lower=452.5e3,
        guard_bandwidth_upper=452.5e3,
        frame_slots='dddsuuddds',
    )
    sweep = ss.bindings.air7101b_cellular.implementation.action_cls(
        source=ss.bindings.air7101b.schema.source(),
        subcarrier_spacing=15e3,
        captures=(capture,),
    )
    assert sweep.subcarrier_spacing == 15e3

    # a `frame_slots` string of 20 slots is rejected at a subcarrier spacing of 15 kHz
    with pytest.raises(sa.specs.ValidationError) as info:
        ss.bindings.air7101b_cellular.implementation.action_cls(
            source=ss.bindings.air7101b.schema.source(),
            subcarrier_spacing=15e3,
            captures=(capture.replace(frame_slots='dddsuudddddddsuudddd'),),
        )
    assert info.value.path == ('.frame_slots',)


# %% CapturePlan.ports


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
            (
                {'kind': 'noise_diode', 'enr': 3.0, 'ambient_temperature': 0},
                ('.ports', '[0]', '.ambient_temperature'),
            ),
        ],
        ids=['unknown kind', 'bound'],
    )
    def test_an_invalid_entry_is_located_by_index(self, entry, path):
        kws = make_sweep_kws(captures=(make_capture(),), ports=(entry,))
        with pytest.raises(sa.specs.ValidationError) as info:
            SweepCls.from_dict(sa.specs.helpers.to_builtins(kws))
        assert info.value.path == path

    def test_the_ports_of_a_source_entry_are_validated_with_the_captures_of_the_entry(
        self,
    ):
        kws = make_sweep_kws(
            by_source=site_entries(
                {SOURCE_ID: (make_capture(port=2),), SOURCE_NAME: (make_capture(),)},
                {SOURCE_ID: PORT_INFO[:2], SOURCE_NAME: PORT_INFO[:1]},
            )
        )
        with pytest.raises(sa.specs.ValidationError) as info:
            SweepCls(**kws)
        assert info.value.path == ('.by_source', f'[{SOURCE_ID!r}]', '.ports')
        assert info.value.locations == (f'.by_source[{SOURCE_ID!r}].captures[0]',)


def test_a_field_failure_in_a_loop_is_located_without_the_kind():
    loop = {'kind': 'range', 'field': 'gain', 'start': 'x', 'stop': 1, 'step': 1}
    kws = make_sweep_kws(captures=(make_capture(),), loops=(loop,))
    with pytest.raises(sa.specs.ValidationError) as info:
        SweepCls.from_dict(sa.specs.helpers.to_builtins(kws))
    assert info.value.path == ('.loops', '[0]', '.start')
