"""striqt.sensor.specs.captures: per-capture and per-port utilities"""

from __future__ import annotations

from typing import Union

import pytest
from hypothesis import given
from sweep_strategies import make_capture, ports_and_lo

import striqt.sensor as ss

C = ss.specs.captures


# %% split_capture_ports


@pytest.mark.parametrize('port', [0, 1, 2, 3], ids=lambda p: f'port{p}')
def test_split_scalar_port_is_identity(port):
    capture = make_capture(port=port)
    assert C.split_capture_ports(capture) == [capture]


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


class _LabeledCapture(ss.specs.SoapyCapture, frozen=True, kw_only=True):
    label: Union[str, tuple[str, ...], None] = None


def test_split_rejects_an_unmarked_tuple_field_shorter_than_port():
    """construction checks only the `PerPort` fields, and `split_capture_ports`
    rejects a wrong-length tuple in a field without the marker"""
    capture = _LabeledCapture(
        port=(0, 1, 2), center_frequency=1e9, gain=0.0, label=('omni', 'panel')
    )
    with pytest.raises(ValueError, match='label'):
        C.split_capture_ports(capture)


def test_split_distributes_an_unmarked_union_field_by_length():
    """the split is by value length, not by the `PerPort` marker: a field spelled
    ``Union[str, tuple[str, ...], None]`` is distributed over the ports"""
    capture = _LabeledCapture(
        port=(0, 1), center_frequency=1e9, gain=0.0, label=('omni', 'panel')
    )
    assert not ss.specs.types.is_per_port(_LabeledCapture.__annotations__['label'])
    assert [c.label for c in C.split_capture_ports(capture)] == ['omni', 'panel']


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
    ],
    frozen=True,
    kw_only=True,
):
    pass


def test_capture_type_of_a_bound_sweep():
    b = ss.bindings.single_tone
    assert C.get_capture_type(b.sensor.sweep_spec_cls) is b.schema.capture


def test_capture_type_of_an_unbound_sweep():
    assert C.get_capture_type(_UnboundSweep) is ss.specs.SingleToneCapture
