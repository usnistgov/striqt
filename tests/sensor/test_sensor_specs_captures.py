"""striqt.sensor.specs.captures: per-capture and per-port utilities"""

from __future__ import annotations

import math
from typing import Optional, Union

import pytest
from hypothesis import given
from sweep_strategies import (
    SweepCls,
    make_capture,
    make_capture_kws,
    make_sweep_kws,
    ports_and_lo,
)

import striqt.sensor as ss

C = ss.specs.captures


# %% split_capture_ports


def test_split_scalar_port_is_identity():
    capture = make_capture(port=1)
    assert C.split_capture_ports(capture) == (capture,)


@given(spec=ports_and_lo())
def test_split_tuple_ports(spec):
    port, lo = spec
    capture = make_capture(port=port, external_lo_frequency=lo)
    split = C.split_capture_ports(capture)
    assert [c.port for c in split] == list(port)
    for i, c in enumerate(split):
        assert c.external_lo_frequency == (lo[i] if isinstance(lo, tuple) else lo)
        assert c.replace(port=port, external_lo_frequency=lo) == capture


def test_split_soapy_capture_fields():
    capture = ss.specs.SoapyCapture(
        port=(0, 1), center_frequency=(1e9, 2e9), gain=(0.0, 5.0)
    )
    split = C.split_capture_ports(capture)
    assert [(c.port, c.center_frequency, c.gain) for c in split] == [
        (0, 1e9, 0.0),
        (1, 2e9, 5.0),
    ]


class _LabeledCapture(ss.specs.SoapyCapture):
    label: Union[str, tuple[str, ...], None] = None


def test_split_rejects_an_unmarked_tuple_field_shorter_than_port():
    """construction checks only the `PerPort` fields, and `split_capture_ports`
    rejects a wrong-length tuple in a field without the marker"""
    capture = _LabeledCapture(
        port=(0, 1, 2), center_frequency=1e9, gain=0.0, label=('omni', 'panel')
    )
    with pytest.raises(ValueError):
        C.split_capture_ports(capture)


def test_split_distributes_an_unmarked_union_field_by_length():
    """the split is by value length, not by the `PerPort` marker: a field spelled
    ``Union[str, tuple[str, ...], None]`` is distributed over the ports"""
    capture = _LabeledCapture(
        port=(0, 1), center_frequency=1e9, gain=0.0, label=('omni', 'panel')
    )
    assert not ss.specs.types.is_per_port(_LabeledCapture.__annotations__['label'])
    assert [c.label for c in C.split_capture_ports(capture)] == ['omni', 'panel']


# %% validate_ports

SOAPY_KWS = {'center_frequency': 1e9, 'duration': 1e-3, 'sample_rate': 1e6}


@pytest.mark.parametrize(
    ('kws', 'path'),
    [
        ({'port': (0, 0), 'gain': 0.0}, ('.port',)),
        ({'port': (0, 1), 'gain': (1.0,)}, ('.gain',)),
        ({'port': 0, 'gain': (1.0, 2.0)}, ('.gain',)),
        (
            {'port': (0, 1), 'gain': 0.0, 'external_lo_frequency': (1e9,)},
            ('.external_lo_frequency',),
        ),
        (
            {'port': (0, 1), 'gain': 0.0, 'center_frequency': (1e9, 2e9, 3e9)},
            ('.center_frequency',),
        ),
    ],
    ids=[
        'repeated_port',
        'short_gain',
        'gain_tuple_on_one_port',
        'short_lo',
        'long_center_frequency',
    ],
)
def test_a_per_port_failure_is_located_at_the_field(kws, path):
    with pytest.raises(ss.specs.ValidationError) as info:
        ss.specs.SoapyCapture(**{**SOAPY_KWS, **kws})
    assert info.value.path == path


def test_a_per_port_failure_in_a_sweep_is_located_at_the_capture_field():
    bad = make_capture_kws(port=(0, 1), external_lo_frequency=(1e9,))
    with pytest.raises(ss.specs.ValidationError) as info:
        SweepCls.from_dict(make_sweep_kws(captures=[make_capture_kws(), bad]))
    assert info.value.path == ('.captures', '[1]', '.external_lo_frequency')


# %% port_count


@pytest.mark.parametrize(
    ('port', 'count'), [(1, 1), ((0,), 1), ((0, 1), 2)], ids=['scalar', 'one', 'two']
)
def test_port_count_is_the_number_of_ports_named_by_the_capture(port, count) -> None:
    assert C.port_count(make_capture(port=port)) == count


# %% ensure_tuple


@pytest.mark.parametrize(
    'x, size, expected',
    [
        (3, None, (3,)),
        ('a', 3, ('a', 'a', 'a')),
        (None, 0, ()),
        ((1,), 3, (1, 1, 1)),
    ],
    ids=['scalar_unsized', 'scalar_sized', 'scalar_zero', 'singleton_broadcast'],
)
def test_ensure_tuple_wraps_scalars_and_broadcasts_singletons(x, size, expected):
    assert C.ensure_tuple(x, size) == expected


@pytest.mark.parametrize('size', [None, 3], ids=['unsized', 'sized'])
def test_ensure_tuple_passes_a_longer_tuple_through(size):
    t = (1, 2)
    assert C.ensure_tuple(t, size) is t


# %% get_capture_type


class _UnboundSweep(
    ss.specs.Sweep[
        ss.specs.FunctionSource,
        ss.specs.NoPeripherals,
        ss.specs.SingleToneCapture,
        ss.specs.BuiltinAnalyses,
    ]
):
    pass


def test_capture_type_of_a_bound_sweep():
    b = ss.bindings.single_tone
    assert C.get_capture_type(b.implementation.action_cls) is b.schema.capture


def test_capture_type_of_an_unbound_sweep():
    assert C.get_capture_type(_UnboundSweep) is ss.specs.SingleToneCapture


# %% port_info_coords, port_info_values

ANTENNA = ss.specs.AntennaInfo(name='Omni', polarization='Vertical', height=10.5)
DEVICE = ss.specs.MeasurementInfo(name='generator', model='SG-1')
DIODE = ss.specs.NoiseDiodeInfo(enr=14.8, ambient_temperature=294.5)


def test_port_info_coords_follow_the_entry_classes_in_order_of_first_use():
    names = [c.name for c in C.port_info_coords((DEVICE, None, ANTENNA, DEVICE))]
    assert names == [
        'port_kind',
        'measurement_name',
        'measurement_model',
        'antenna_name',
        'antenna_model',
        'antenna_polarization',
        'antenna_height',
    ]


@pytest.mark.parametrize('port_info', [(), (None, None)], ids=['empty', 'all null'])
def test_port_info_without_a_description_sets_no_coordinate(port_info):
    assert C.port_info_coords(port_info) == ()
    assert C.port_info_values(port_info, (0, 1)) == {}


def test_port_info_coord_attrs_are_the_meta_of_the_field():
    coords = {c.name: c for c in C.port_info_coords((DIODE, DEVICE))}
    assert coords['noise_diode_enr'].attrs['units'] == 'dB'
    assert coords['noise_diode_ambient_temperature'].attrs['units'] == 'K'
    antenna = {c.name: c for c in C.port_info_coords((ANTENNA,))}
    assert antenna['antenna_height'].attrs['units'] == 'm'
    assert coords['measurement_model'].attrs == {
        'standard_name': 'Connected device model'
    }


def test_port_info_values_are_indexed_by_port_and_filled_elsewhere():
    values = C.port_info_values((ANTENNA, None, DIODE), (2, 0, 1, 3))
    assert values['port_kind'] == ['noise_diode', 'antenna', '', '']
    assert values['antenna_name'] == ['', 'Omni', '', '']
    assert values['antenna_polarization'] == ['', 'Vertical', '', '']
    assert values['antenna_height'][1] == 10.5
    assert all(math.isnan(values['antenna_height'][i]) for i in (0, 2, 3))
    assert values['noise_diode_enr'][0] == 14.8
    assert all(math.isnan(v) for v in values['noise_diode_enr'][1:])


# %% sensor_info_coords, sensor_info_values


def test_sensor_info_coords_are_named_for_the_fields_in_order():
    coords = C.sensor_info_coords(ss.specs.SensorInfo)
    assert [c.name for c in coords] == [
        'sensor_name',
        'sensor_latitude',
        'sensor_longitude',
        'sensor_altitude',
    ]
    assert coords[1].attrs == {'standard_name': 'Sensor latitude', 'units': 'deg'}


def test_sensor_info_values_fill_a_none_field():
    values = C.sensor_info_values(ss.specs.SensorInfo(name='ridge', latitude=40.0))
    assert values['sensor_name'] == 'ridge'
    assert values['sensor_latitude'] == 40.0
    assert math.isnan(values['sensor_altitude'])


def test_a_sensor_with_every_field_at_the_default_sets_no_coordinate():
    assert C.sensor_info_values(ss.specs.SensorInfo()) == {}


class _MastSensor(ss.specs.SensorInfo):
    mast_height: float
    staffed: bool = False


def test_a_sensor_subclass_adds_coordinates_and_a_required_field_has_no_default():
    values = C.sensor_info_values(_MastSensor(mast_height=12.0))
    assert values['sensor_mast_height'] == 12.0
    assert values['sensor_staffed'] is False


class _TupleSensor(ss.specs.SensorInfo):
    offsets: tuple[float, ...] = ()


class _OptionalIntSensor(ss.specs.SensorInfo):
    count: Optional[int] = None


@pytest.mark.parametrize('sensor_cls', [_TupleSensor, _OptionalIntSensor])
def test_a_sensor_field_without_a_scalar_coordinate_value_is_rejected(sensor_cls):
    with pytest.raises(TypeError):
        C.sensor_info_coords(sensor_cls)
