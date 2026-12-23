"""striqt.sensor.lib.sources.deepwave: the Airstack source specs and bindings against
the fake SoapySDR device and, under the `hardware` marker, an attached radio
"""

from __future__ import annotations

import socket
import types

import numpy as np
import psutil
import pytest
from conftest import error_locs
from soapy_factories import soapy_capture
from synthetic_sources import build_acquired_iq

import striqt.sensor as ss
from striqt.sensor.lib.sources import deepwave, soapy

# %% _set_jesd_sysref_delay


class _Registers:
    def __init__(self, preset: int):
        self.value = preset
        self.calls = []

    def readRegister(self, name, addr):
        self.calls.append(('read', name, addr))
        return self.value

    def writeRegister(self, name, addr, value):
        self.calls.append(('write', name, addr))
        self.value = value


@pytest.mark.parametrize(
    'preset, value, expected',
    [
        (0xFFFF, 0, 0xF0FF),
        (0xFFFF, 5, 0xF5FF),
        (0x0000, 15, 0x0F00),
        # only bits 11:8 belong to the field
        (0xFFFF, 0x10, 0xF0FF),
    ],
)
def test_sysref_delay_sets_only_bits_11_to_8(preset, value, expected):
    registers = _Registers(preset)
    source = types.SimpleNamespace(device=registers)

    deepwave.Airstack1Source._set_jesd_sysref_delay(source, value)

    assert registers.value == expected
    assert registers.calls == [
        ('read', 'FPGA', 0x00040010),
        ('write', 'FPGA', 0x00040010),
    ]


# %% get_id


def _snic(address):
    if len(address) == 17:
        family = psutil.AF_LINK
    else:
        family = socket.AF_INET6 if ':' in address else socket.AF_INET
    return types.SimpleNamespace(address=address, family=family)


@pytest.fixture
def net_if_addrs(monkeypatch):
    table = {}
    monkeypatch.setattr(deepwave.psutil, 'net_if_addrs', lambda: table)
    return table


def test_get_id_is_the_eth0_mac_without_separators(net_if_addrs):
    net_if_addrs['eth0'] = [_snic('192.168.0.2'), _snic('48:b0:2d:3e:4f:50')]
    assert deepwave.Airstack1Source.get_id(None) == '48b02d3e4f50'


@pytest.mark.parametrize(
    'interfaces',
    [
        {'wlan0': ['48:b0:2d:3e:4f:50']},
        {'eth0': ['192.168.0.2', 'fe80::1']},
        {'eth0': ['fd::1']},
    ],
    ids=['no_eth0', 'no_mac_address', 'colon_at_index_2_of_an_ipv6_address'],
)
def test_get_id_without_an_eth0_mac_is_an_error(
    net_if_addrs: dict, interfaces: dict[str, list[str]]
) -> None:
    for name, addresses in interfaces.items():
        net_if_addrs[name] = [_snic(address) for address in addresses]
    with pytest.raises(OSError):
        deepwave.Airstack1Source.get_id(None)


# %% Air7101BSourceSpec, Air7201BSourceSpec, Air8201BSourceSpec

# the values of the ``time_src`` and ``clk_src`` device arguments in the Deepwave
# product guide of each model
REFERENCE_SOURCES = {
    deepwave.Air7101BSourceSpec: ('internal', 'external'),
    deepwave.Air7201BSourceSpec: ('internal', 'external'),
    deepwave.Air8201BSourceSpec: ('internal', 'external', 'gps'),
}


@pytest.mark.parametrize('cls', list(REFERENCE_SOURCES))
def test_a_source_spec_lists_the_reference_sources_of_the_model(cls):
    assert cls.tweaks.time_sources == REFERENCE_SOURCES[cls]
    assert cls.tweaks.clock_sources == REFERENCE_SOURCES[cls]
    assert cls.tweaks.pps_time_key == 'pps'
    assert cls.tweaks.time_source_names == {}
    assert cls.tweaks.clock_source_names == {}


@pytest.mark.parametrize('field', ['time_source', 'clock_source'])
@pytest.mark.parametrize('cls', list(REFERENCE_SOURCES))
def test_a_source_spec_accepts_each_reference_source_of_the_model(cls, field):
    for value in REFERENCE_SOURCES[cls]:
        assert getattr(cls(**{field: value}), field) == value


@pytest.mark.parametrize('field', ['time_source', 'clock_source'])
@pytest.mark.parametrize(
    'cls', [deepwave.Air7101BSourceSpec, deepwave.Air7201BSourceSpec]
)
def test_a_source_spec_of_a_model_without_gnss_rejects_gps(cls, field):
    with pytest.raises(ss.specs.ValidationError) as info:
        cls(**{field: 'gps'})
    assert error_locs(info) == [(field,)]


# %% Airstack1Source (fake SoapySDR device)


class TestAirstack1Source:
    def test_opens_with_the_airt_driver_and_clock_settings(self, fake_soapy):
        spec = deepwave.Air8201BSourceSpec(
            array_backend='numpy', time_source='gps', clock_source='external'
        )
        source = deepwave.Airstack1Source(spec)

        assert source.device.kwargs == {
            'driver': 'SoapyAIRT',
            'time_src': 'gps',
            'clk_src': 'external',
        }

    def test_opens_with_the_source_names_of_the_class(self, fake_soapy):
        @ss.specs.tweak_soapy(
            time_source_names={'gps': 'GPS'}, clock_source_names={'external': 'EXT'}
        )
        class NamedSourceSpec(deepwave.Air8201BSourceSpec):
            pass

        spec = NamedSourceSpec(
            array_backend='numpy', time_source='gps', clock_source='external'
        )
        source = deepwave.Airstack1Source(spec)

        assert source.device.kwargs['time_src'] == 'GPS'
        assert source.device.kwargs['clk_src'] == 'EXT'

    def test_open_clears_the_sysref_delay_field(self, fake_soapy):
        spec = deepwave.Air7101BSourceSpec(array_backend='numpy')
        source = deepwave.Airstack1Source(spec)
        device = source.device
        assert device.calls_named('writeRegister') == [
            ('writeRegister', 'FPGA', 0x00040010, 0)
        ]

    def test_acquisition_carries_the_transceiver_temperature(self, fake_soapy):
        source = deepwave.Airstack1Source(
            deepwave.Air7101BSourceSpec(array_backend='numpy')
        )
        source.device.global_sensors['xcvr_temp'] = '37.25'
        source.setup(rx_ports=(0,))
        capture = soapy_capture()
        source.arm(capture)
        source.trigger()
        samples = np.zeros((1, 64), dtype='complex64')
        _, time_ns = source.read([samples[0].view('float32')], 0, 64, 0.01)
        iq = build_acquired_iq(samples, capture, source.spec, power_units='FS')

        iq = source.package_iq(iq, samples, time_ns)

        assert iq.extra_data['transceiver'] == 37.25


# %% real hardware: an Airstack radio (Jetson, STRIQT_TEST_HARDWARE=1)

AIRSTACK_CAPTURE = {
    'port': (0, 1),
    'center_frequency': 3.75e9,
    'gain': (0, 0),
    'duration': 1e-3,
    'sample_rate': 125e6,
    'host_resample': False,
}


@pytest.fixture(scope='module')
def airstack_source_spec():
    """return the air7101b source spec, or skip unless striqt imported the real
    SoapySDR and a radio answers the enumeration"""
    pytest.importorskip('SoapySDR')
    if (
        soapy.SoapySDR is None
        or getattr(soapy.SoapySDR, '__name__', None) != 'SoapySDR'
    ):
        pytest.skip('striqt did not import SoapySDR at load time')
    if not soapy.SoapySDR.Device.enumerate({'driver': 'SoapyAIRT'}):
        pytest.skip('no SoapyAIRT device is attached')
    return ss.bindings.air7101b.schema.source(array_backend='numpy')


@pytest.mark.hardware
class TestAirstackHardware:
    def test_probe(self, airstack_source_spec):
        with ss.bindings.air7101b.from_source_spec(airstack_source_spec) as ctrl:
            info = ctrl.source_info
            assert info.driver == 'SoapyAIRT'
            assert info.num_rx_ports == 2
            assert info.has_timestamps
            assert 'FPGA' in info.registers

    def test_open_clears_the_sysref_delay_field(self, airstack_source_spec):
        with ss.bindings.air7101b.from_source_spec(airstack_source_spec) as ctrl:
            register = ctrl.backend.device.readRegister('FPGA', 0x00040010)
            assert register & 0x0F00 == 0

    def test_id_is_the_eth0_mac(self, airstack_source_spec):
        with ss.bindings.air7101b.from_source_spec(airstack_source_spec) as ctrl:
            assert len(ctrl.source_id) == 12
            int(ctrl.source_id, 16)

    def test_transceiver_temperature_is_plausible(self, airstack_source_spec):
        with ss.bindings.air7101b.from_source_spec(airstack_source_spec) as ctrl:
            temperature = ctrl.backend.read_peripherals()['transceiver']
            assert 10 < temperature < 90

    def test_host_time_sync_lands_near_the_host_clock(self, airstack_source_spec):
        spec = airstack_source_spec.replace(time_source='internal', time_epoch='host')
        with ss.bindings.air7101b.from_source_spec(spec) as ctrl:
            device = ctrl.backend.device
            ctrl.backend.sync_time(device)
            hardware = device.getHardwareTime('now') / 1e9
            assert hardware == pytest.approx(soapy.time.time(), abs=0.2)

    def test_acquire_two_ports(self, airstack_source_spec):
        capture = ss.specs.SoapyCapture(**AIRSTACK_CAPTURE)
        with ss.bindings.air7101b.from_source_spec(
            airstack_source_spec, rx_ports=(0, 1)
        ) as ctrl:
            ctrl._arm_spec(capture)
            first = ctrl.acquire()
            second = ctrl.acquire()

        overlaps = ss.lib.compute.get_correction_overlaps(capture, airstack_source_spec)
        assert first.x.shape == (2, 125_000 + sum(overlaps))
        assert first.x.dtype == np.complex64
        assert np.isfinite(first.x).all()
        assert np.abs(first.x).max() <= 1.0
        assert first.info.backend_sample_rate == pytest.approx(125e6)

        host_now = soapy.time.time()
        assert abs(first.info.start_time.astype('int64') / 1e9 - host_now) < 5
        assert second.info.start_time - first.info.start_time >= np.timedelta64(1, 'ms')
