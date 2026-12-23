"""striqt.sensor.lib.sources.soapy: the stream, time sync, and source against the fake
SoapySDR device and the null driver"""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import error_locs
from fake_soapy import (
    CONSTANTS,
    DRIVER_KEY,
    ERROR_NAMES,
    GAIN_RANGE,
    HARDWARE_KEY,
    NUM_RX_PORTS,
    RX,
    ArgInfo,
    FakeDevice,
    Range,
    StreamResult,
)
from soapy_factories import MCR, soapy_capture, source_spec
from synthetic_sources import build_acquired_iq, fs_sdr

import striqt.sensor as ss
import striqt.waveform as sw
from striqt.sensor.lib.sources import soapy
from striqt.sensor.lib.sources.base import ReceiveStreamError

OVERFLOW = CONSTANTS['SOAPY_SDR_OVERFLOW']
HAS_TIME = CONSTANTS['SOAPY_SDR_HAS_TIME']


def call_names(device: FakeDevice, *names: str) -> list[str]:
    """return the names of the recorded calls of the fake `device` that match `names`,
    in call order."""
    return [c[0] for c in device.calls_named(*names)]


# %% RxStream.validate_stream_read

validate = soapy.RxStream.validate_stream_read


@pytest.mark.parametrize(
    'result, on_overflow, sync_time_ns, expected',
    [
        pytest.param(
            StreamResult(ret=1024, timeNs=5_000),
            'except',
            None,
            (1024, 5_000),
            id='count',
        ),
        pytest.param(
            StreamResult(ret=8, timeNs=200),
            'except',
            100,
            (8, 200),
            id='timestamp-after-sync',
        ),
        pytest.param(
            StreamResult(ret=8, timeNs=350_000_000),
            'except',
            0,
            (8, 350_000_000),
            id='timestamp-after-elapsed-sync',
        ),
        pytest.param(
            StreamResult(ret=OVERFLOW, timeNs=9),
            'ignore',
            None,
            (0, 9),
            id='overflow-ignore',
        ),
    ],
)
def test_validate_stream_read_accepts(
    fake_soapy, result, on_overflow, sync_time_ns, expected
):
    assert validate(result, on_overflow, sync_time_ns=sync_time_ns) == expected


@pytest.mark.parametrize(
    'result, on_overflow, sync_time_ns, exc',
    [
        pytest.param(
            StreamResult(ret=8, timeNs=50),
            'except',
            100,
            ReceiveStreamError,
            id='timestamp-before-sync',
        ),
        pytest.param(
            StreamResult(ret=OVERFLOW, timeNs=9),
            'except',
            None,
            OverflowError,
            id='overflow-except',
        ),
        pytest.param(
            StreamResult(ret=CONSTANTS['SOAPY_SDR_TIMEOUT']),
            'ignore',
            None,
            ReceiveStreamError,
            id='timeout',
        ),
    ],
)
def test_validate_stream_read_errors(
    fake_soapy, result, on_overflow, sync_time_ns, exc
):
    with pytest.raises(exc):
        validate(result, on_overflow, sync_time_ns=sync_time_ns)


# %% compute_overload_info


def _samples(xp, peaks, count=64):
    """return one row per port, each with ``|x|`` peaking at the value in `peaks`"""
    rows = []
    for peak in peaks:
        x = np.zeros(count, dtype='complex64')
        x[3] = peak
        x[7] = 0.5 * peak * 1j
        rows.append(x)
    return xp.asarray(np.stack(rows))


@pytest.mark.parametrize('index', [0, -1], ids=['first', 'last'])
@pytest.mark.parametrize(
    'count',
    [64, soapy._PEAK_BIN_SIZE, 2 * soapy._PEAK_BIN_SIZE + 5],
    ids=['below_one_bin', 'one_bin', 'bins_and_tail'],
)
def test_peak_power_is_the_largest_squared_magnitude(xp, count, index):
    """check the peak at the first and at the last sample of a row"""
    x = np.full((2, count), 0.25 + 0.25j, dtype='complex64')
    x[0, index] = 3 - 4j
    x[1, index] = 0.5j

    peak = soapy._peak_power(xp.asarray(x))

    # the squared magnitudes 25, 0.25, and 0.125 of the samples are exact in float32
    assert peak.dtype == xp.float32
    assert peak.tolist() == [25.0, 0.25]


def test_no_limits_gives_no_info():
    source = source_spec(adc_overload_limit=None, if_overload_limit=None)
    capture = soapy_capture()
    assert soapy.compute_overload_info(_samples(np, [1.0]), source, capture) == {}


# |x| of a complex sample with both rails at full scale is sqrt(2). The peak level
# of a rail in dBFS is 20 log10(max |x|) - 3 dB for a float32 transport.
RAIL_dB = -3


def peak_dBFS(peak):
    return 20 * np.log10(peak) + RAIL_dB


HEADROOM_CASES = {
    # (source, capture, |x| peak per port, expected headroom per port)
    'adc': (
        source_spec(adc_overload_limit=-1),
        soapy_capture(port=(0, 1), gain=(0, -10)),
        [1.0, 0.1],
        [math.floor(-1 - peak_dBFS(1.0)), math.floor(-1 - peak_dBFS(0.1))],
    ),
    'if': (
        source_spec(adc_overload_limit=None, if_overload_limit=-10),
        soapy_capture(port=(0, 1), gain=(0, -30)),
        [1.0, 1.0],
        # the IF limit applies at maximum gain (port 0). The headroom at 30 dB less
        # gain (port 1) follows the intermod slope of the model and is asserted
        # only to exceed port 0.
        [math.floor(-10 - peak_dBFS(1.0)), None],
    ),
}


@pytest.mark.parametrize('limit', list(HEADROOM_CASES), ids=list(HEADROOM_CASES))
def test_headroom_is_the_floored_margin_below_the_limit(limit, xp):
    """only the limit the source sets is reported, as int8 dB per port in the
    namespace of the samples"""
    source, capture, peaks, expected = HEADROOM_CASES[limit]
    info = soapy.compute_overload_info(_samples(xp, peaks), source, capture)

    assert list(info) == [f'{limit}_headroom']
    headroom = info[f'{limit}_headroom']
    assert sw.array_namespace(headroom) is sw.array_namespace(xp.zeros(1))
    assert headroom.dtype == xp.int8
    values = headroom.tolist()
    assert values[0] == expected[0]
    if expected[1] is None:
        assert values[1] > values[0]
    else:
        assert values[1] == expected[1]


# %% probe_soapy_info (fake device)


def test_probe_soapy_info_derives_port_counts_ranges_and_retries(soapy_device):
    info = soapy.probe_soapy_info(soapy_device, retries=3)

    assert (info.num_rx_ports, info.num_tx_ports) == (NUM_RX_PORTS, 0)
    assert info.has_timestamps is True
    assert info.retries == 3
    assert len(info.rx_ports) == NUM_RX_PORTS
    minimum, maximum, step = GAIN_RANGE
    assert info.rx_ports[1].full_gain_range == soapy._SoapyRange(
        minimum=minimum, maximum=maximum, step=step
    )
    assert soapy.SoapyInfo.from_dict(info.to_dict()) == info


def test_probe_soapy_info_with_a_channel_sensor(soapy_device):
    soapy_device.channel_sensors['rssi'] = '-40.0'
    info = soapy.probe_soapy_info(soapy_device)
    assert info.rx_ports[0].sensors['rssi'].reading == '-40.0'


# %% RxStream (fake device)


SHARED = {'share_stream_across_ports': True}


def _stream(device, spec=None, **kws):
    """return an `RxStream` on `device` that is not yet set up"""
    if spec is None:
        spec = source_spec()
    return soapy.RxStream(spec, soapy.probe_soapy_info(device), **kws)


class TestRxStreamSetup:
    @pytest.mark.parametrize(
        'ports, expected',
        [((1,), (1,)), (0, (0,)), ((0, 1), (0, 1)), ((1, 0), (0, 1))],
        ids=['tuple', 'scalar', 'both', 'reversed'],
    )
    def test_requested_ports_open_the_stream(self, soapy_device, ports, expected):
        stream = _stream(soapy_device)
        stream.setup(soapy_device, ports=ports)

        assert stream.ports == expected
        assert soapy_device.streams[0].channels == expected
        assert soapy_device.gains == {(RX, 0): 0.0, (RX, 1): 0.0}

    def test_no_ports_is_an_error(self, soapy_device):
        with pytest.raises(ValueError):
            _stream(soapy_device).setup(soapy_device, ports=())
        assert soapy_device.calls_named('setupStream') == []

    def test_int16_transport_selects_cs16(self, soapy_device):
        stream = _stream(soapy_device, source_spec(transport_dtype='int16'))
        stream.setup(soapy_device, ports=(0,))
        assert soapy_device.streams[0].format == 'CS16'

    def test_setup_with_another_port_set_replaces_the_stream(self, soapy_device):
        ports = (1,)
        stream = _stream(soapy_device)
        stream.setup(soapy_device, ports=(0, 1))
        stream.enable(soapy_device, True)
        stream.setup(soapy_device, ports=ports)

        assert call_names(soapy_device, 'setupStream', 'closeStream') == [
            'setupStream',
            'closeStream',
            'setupStream',
        ]
        assert [s.channels for s in soapy_device.streams] == [ports]
        assert stream.ports == stream.capture_ports == ports
        assert not stream.is_enabled

    def test_setup_with_reordered_ports_keeps_the_stream(self, soapy_device):
        stream = _stream(soapy_device)
        stream.setup(soapy_device, ports=(0, 1))
        stream.setup(soapy_device, ports=(1, 0))

        assert call_names(soapy_device, 'setupStream', 'closeStream') == ['setupStream']
        assert stream.ports == (0, 1)
        assert stream.capture_ports == (1, 0)


class TestRxStreamEnable:
    def test_enable_activates_with_a_delayed_timestamp(self, soapy_device):
        stream = _stream(soapy_device, source_spec(rx_enable_delay=0.35))
        stream.setup(soapy_device, ports=(0,))
        before = soapy_device.getHardwareTime('now')

        stream.enable(soapy_device, True)

        ((_, flags, time_ns),) = soapy_device.calls_named('activateStream')
        assert flags == HAS_TIME
        assert time_ns - before == pytest.approx(0.35e9, abs=0.05e9)
        assert stream.is_enabled
        assert stream.checked_timestamp is False

    def test_enable_without_a_delay_activates_immediately(self, soapy_device):
        stream = _stream(soapy_device, source_spec(rx_enable_delay=None))
        stream.setup(soapy_device, ports=(0,))
        stream.enable(soapy_device, True)
        assert soapy_device.calls_named('activateStream') == [
            ('activateStream', HAS_TIME, 0)
        ]
        count, _ = _read8(stream, soapy_device)
        assert count == 8


def _float_buffers(count, ports=1):
    return [np.zeros(2 * count, dtype='float32') for _ in range(ports)]


def _read8(stream, device, last_sync_time=None):
    """return an 8-sample read into fresh buffers, at offset 0 for the whole buffer"""
    return stream.read(
        device, _float_buffers(8), 0, 8, 0.1, last_sync_time=last_sync_time
    )


class TestRxStreamRead:
    def test_read_fills_from_the_offset(self, soapy_device, soapy_stream):
        (buf,) = _float_buffers(64)

        count, time_ns = soapy_stream.read(
            soapy_device,
            [buf],
            offset=10,
            count=20,
            timeout_sec=0.1,
            last_sync_time=None,
        )

        assert count == 20
        assert time_ns == soapy_device.streams[0].activate_time_ns
        assert not buf[:20].any()
        assert buf[20:60].all()
        assert not buf[60:].any()

    def test_only_the_first_read_is_checked(self, soapy_device, soapy_stream):
        activation = soapy_device.streams[0].activate_time_ns

        _read8(soapy_stream, soapy_device, activation)
        _read8(soapy_stream, soapy_device, activation + 10**12)
        assert soapy_stream.checked_timestamp

    def test_re_enabling_checks_the_timestamp_again(self, soapy_device, soapy_stream):
        _read8(soapy_stream, soapy_device)
        soapy_stream.enable(soapy_device, False)
        soapy_stream.enable(soapy_device, True)

        activation = soapy_device.streams[0].activate_time_ns
        with pytest.raises(ReceiveStreamError):
            _read8(soapy_stream, soapy_device, activation + 10**12)

    def test_read_uses_the_configured_overflow_policy(self, soapy_device):
        stream = _stream(soapy_device, on_overflow='ignore')
        stream.setup(soapy_device, ports=(0,))
        stream.enable(soapy_device, True)
        soapy_device.fault_queue = [OVERFLOW]

        count, _ = _read8(stream, soapy_device)
        assert count == 0


class TestRxStreamClose:
    def test_close_deactivates_and_closes_the_stream(self, soapy_device, soapy_stream):
        soapy_stream.close(soapy_device)

        assert call_names(soapy_device, 'deactivateStream', 'closeStream') == [
            'deactivateStream',
            'closeStream',
        ]
        assert soapy_stream.stream is None
        assert soapy_stream.ports == ()
        assert soapy_device.streams == []

    def test_close_twice_is_a_no_op(self, soapy_device):
        stream = _stream(soapy_device)
        stream.setup(soapy_device, ports=(0,))
        stream.close(soapy_device)
        stream.close(soapy_device)
        assert len(soapy_device.calls_named('closeStream')) == 1

    def test_close_tolerates_a_stream_the_device_forgot(self, soapy_device):
        stream = _stream(soapy_device)
        stream.setup(soapy_device, ports=(0,))
        soapy_device.streams.clear()
        stream.close(soapy_device)
        assert stream.stream is None


# %% HardwareTimeSync (fake device)

_SYNC_SLACK_NS = 200_000_000
_STALE_CLOCK_NS = 100 * 10**9


class TestHardwareTimeSync:
    def test_host_sync_sets_a_clock_that_is_far_off(self, soapy_device):
        sync = soapy.HardwareTimeSync(source_spec())
        before = soapy.time.time()

        assert sync(soapy_device) == sync.last_sync_time

        assert isinstance(sync.last_sync_time, int)
        assert sync.last_sync_time / 1e9 == pytest.approx(before, abs=0.05)
        assert soapy_device.calls_named('setHardwareTime') == [
            ('setHardwareTime', sync.last_sync_time, 'now')
        ]
        assert soapy_device.getHardwareTime('now') / 1e9 == pytest.approx(
            soapy.time.time(), abs=0.05
        )

    def test_host_sync_keeps_a_clock_within_200_ms(self, soapy_device):
        sync = soapy.HardwareTimeSync(source_spec())
        first = sync(soapy_device)

        assert sync(soapy_device) == first
        assert len(soapy_device.calls_named('setHardwareTime')) == 1

    @pytest.mark.parametrize(
        'host_time, expected_ns',
        [(1000.3, 1001 * 10**9), (1000.9, 1002 * 10**9)],
        ids=['host_after_the_edge', 'host_lags_the_edge'],
    )
    def test_pps_sync_applies_the_second_of_the_next_edge_after_a_transition(
        self, soapy_device, monkeypatch, host_time, expected_ns
    ):
        monkeypatch.setattr(soapy.time, 'time', lambda: host_time)
        sync = soapy.HardwareTimeSync(source_spec(time_source='external'))

        result = sync(soapy_device)

        assert result == sync.last_sync_time == expected_ns
        assert soapy_device.calls_named('setHardwareTime') == [
            ('setHardwareTime', expected_ns, 'pps')
        ]
        assert soapy_device.pps_count == 2  # one transition was awaited
        assert soapy_device.getHardwareTime('now') < expected_ns
        soapy_device.pps_edge()
        assert 0 <= soapy_device.getHardwareTime('now') - expected_ns < _SYNC_SLACK_NS

    def test_pps_sync_times_out_without_a_pps_input(
        self, soapy_device, fake_soapy, monkeypatch
    ):
        fake_soapy.model.pps_present = False
        clock = iter(range(10))
        monkeypatch.setattr(soapy.time, 'perf_counter', lambda: float(next(clock)))
        monkeypatch.setattr(soapy.time, 'sleep', lambda s: None)
        sync = soapy.HardwareTimeSync(source_spec(time_source='gps'))

        with pytest.raises(RuntimeError):
            sync(soapy_device)

    def test_elapsed_sync_sets_the_clock_to_zero_at_every_call(self, soapy_device):
        soapy_device.setHardwareTime(_STALE_CLOCK_NS, 'now')
        sync = soapy.HardwareTimeSync(source_spec(time_epoch='elapsed'))

        assert sync(soapy_device) == sync.last_sync_time == 0
        assert 0 <= soapy_device.getHardwareTime('now') < _SYNC_SLACK_NS

        soapy_device.setHardwareTime(_STALE_CLOCK_NS, 'now')
        assert sync(soapy_device) == 0
        assert 0 <= soapy_device.getHardwareTime('now') < _SYNC_SLACK_NS
        assert soapy_device.calls_named('setHardwareTime')[1::2] == [
            ('setHardwareTime', 0, 'now'),
            ('setHardwareTime', 0, 'now'),
        ]

    @pytest.mark.parametrize('pps_time_key', ['pps', 'latched'])
    def test_elapsed_pps_sync_sets_zero_at_the_edge_after_a_transition(
        self, soapy_device, pps_time_key
    ):
        soapy_device.pps_time_key = pps_time_key
        soapy_device.setHardwareTime(_STALE_CLOCK_NS, 'now')
        spec = source_spec(
            time_epoch='elapsed', time_source='external', pps_time_key=pps_time_key
        )
        sync = soapy.HardwareTimeSync(spec)

        assert sync(soapy_device) == sync.last_sync_time == 0

        assert soapy_device.calls_named('setHardwareTime')[1:] == [
            ('setHardwareTime', 0, pps_time_key)
        ]
        assert soapy_device.pps_count == 2  # one transition was awaited
        assert soapy_device.getHardwareTime('now') >= _STALE_CLOCK_NS
        soapy_device.pps_edge()
        assert 0 <= soapy_device.getHardwareTime('now') < _SYNC_SLACK_NS


# %% SoapySource (fake device)


def _source(**spec_kws):
    kws = {'rx_enable_delay': 0.35, **SHARED, **spec_kws}
    return soapy.SoapySource(source_spec(**kws))


class TestSoapySourceOpen:
    def test_requires_the_module(self, monkeypatch):
        monkeypatch.setattr(soapy, 'SoapySDR', None)
        with pytest.raises(ImportError):
            _source()

    def test_opens_one_device_with_the_kwargs(self, fake_soapy):
        source = soapy.SoapySource(source_spec(), driver=DRIVER_KEY, serial='1')
        assert source.device is fake_soapy.devices[0]
        assert source.device.kwargs == {'driver': DRIVER_KEY, 'serial': '1'}
        assert source.get_id() == HARDWARE_KEY

    def test_rejects_a_non_sequence_device(self, fake_soapy, monkeypatch):
        monkeypatch.setattr(fake_soapy, 'Device', lambda args: fake_soapy._open({}))
        with pytest.raises(RuntimeError):
            _source()

    def test_get_info_is_probed_once(self, fake_soapy):
        source = _source(receive_retries=2)
        info = source.get_info()
        assert info.retries == 2
        assert source.get_info() is info


class TestSoapySourceSetup:
    @pytest.mark.parametrize('time_source', ['internal', 'external'])
    def test_time_source_configures_the_device(self, fake_soapy, time_source):
        """automatic gain is off on every port, and the time source, clock source,
        and master clock rate of the spec are set on the device before any stream is
        opened"""
        source = _source(time_source=time_source, clock_source='external')
        source.setup()

        device = fake_soapy.devices[0]
        assert device.gain_modes == {(RX, 0): False, (RX, 1): False}
        assert device.time_source == time_source
        assert device.clock_source == 'external'
        assert device.master_clock_rate == MCR
        assert source.rx_stream.stream is None

    def test_source_names_of_the_class_are_set_on_the_device(self, fake_soapy):
        source = _source(
            time_source='gps',
            clock_source='external',
            time_source_names=ss.specs.frozendict({'gps': 'gpsdo'}),
            clock_source_names=ss.specs.frozendict({'external': 'ref_in'}),
        )
        device = fake_soapy.devices[0]
        device.time_sources = ['internal', 'gpsdo']
        device.clock_sources = ['internal', 'ref_in']

        source.setup()

        assert device.calls_named('setTimeSource', 'setClockSource') == [
            ('setTimeSource', 'gpsdo'),
            ('setClockSource', 'ref_in'),
        ]

    @pytest.mark.parametrize(
        'field, listed',
        [('time_source', 'time_sources'), ('clock_source', 'clock_sources')],
    )
    def test_rejects_a_source_name_that_the_device_does_not_list(
        self, fake_soapy, field, listed
    ):
        source = _source(**{field: 'external'})
        device = fake_soapy.devices[0]
        setattr(device, listed, ['Internal'])

        with pytest.raises(ss.specs.SpecValidationError) as excinfo:
            source.setup()

        assert error_locs(excinfo) == [('source', field)]
        assert device.calls_named('setTimeSource', 'setClockSource') == []

    def test_accepts_any_source_name_when_the_device_lists_none(self, fake_soapy):
        source = _source(time_source='gps', clock_source='external')
        device = fake_soapy.devices[0]
        device.time_sources = device.clock_sources = []

        source.setup()

        assert (device.time_source, device.clock_source) == ('gps', 'external')

    def test_accepts_a_source_name_in_the_letter_case_of_the_spec(self, fake_soapy):
        source = _source(time_source='gps', clock_source='external')
        device = fake_soapy.devices[0]
        assert device.time_sources == ['Internal', 'External', 'GPS']
        assert device.clock_sources == ['Internal', 'External']

        source.setup()

        assert (device.time_source, device.clock_source) == ('gps', 'external')

    def test_sync_at_open(self, fake_soapy):
        source = _source(time_sync_at='open')
        source.setup()
        assert len(fake_soapy.devices[0].calls_named('setHardwareTime')) == 1
        assert source.sync_time.last_sync_time is not None

    def test_initial_ports_set_up_the_stream(self, fake_soapy):
        source = _source()
        source.setup(rx_ports=(1, 0))
        assert source.rx_stream.ports == (0, 1)
        assert [s.channels for s in fake_soapy.devices[0].streams] == [(0, 1)]

    def test_initial_ports_open_no_stream_without_a_shared_stream(self, fake_soapy):
        source = _source(share_stream_across_ports=False)
        source.setup(rx_ports=(0, 1))
        device = fake_soapy.devices[0]
        assert device.streams == []

        source.arm(soapy_capture(port=1))
        assert [s.channels for s in device.streams] == [(1,)]


class TestSoapySourceArm:
    def test_gain_is_set_before_frequency_per_port(self, fake_soapy):
        source = _source()
        source.setup(rx_ports=(0, 1))
        device = fake_soapy.devices[0]
        del device.calls[:]

        capture = soapy_capture(port=(0, 1), gain=(0, -10), sample_rate=62.5e6)
        assert source.arm(capture) == capture

        # gain before frequency, so the attenuator settles during the retune
        assert device.calls_named('setGain', 'setFrequency') == [
            ('setGain', RX, 0, 0.0),
            ('setFrequency', RX, 0, 1e9),
            ('setGain', RX, 1, -10.0),
            ('setFrequency', RX, 1, 1e9),
        ]
        assert sorted(device.calls_named('setSampleRate')) == [
            ('setSampleRate', RX, 0, 62.5e6),
            ('setSampleRate', RX, 1, 62.5e6),
        ]

    def test_host_resampling_tunes_to_the_designed_backend_rate(self, fake_soapy):
        source = _source()
        source.setup(rx_ports=(0,))
        capture = soapy_capture(sample_rate=50e6, host_resample=True)
        source.arm(capture)
        fs = fs_sdr(capture, source.spec)
        assert fs == pytest.approx(62.5e6)
        assert fake_soapy.devices[0].sample_rate == fs

    def test_external_lo_tunes_to_the_difference_frequency(self, fake_soapy):
        source = _source()
        source.setup(rx_ports=(0,))
        source.arm(
            soapy_capture(center_frequency=7.35e9, external_lo_frequency=11.38e9)
        )
        assert fake_soapy.devices[0].frequencies[RX, 0] == pytest.approx(4.03e9)

    def test_arm_disables_a_running_stream(self, fake_soapy):
        source = _source()
        source.setup(rx_ports=(0,))
        source.arm(soapy_capture())
        source.trigger()
        source.arm(soapy_capture(gain=-5))
        assert not source.rx_stream.is_enabled

    @pytest.mark.parametrize(
        'first, second, stream_calls, stream_ports',
        [
            pytest.param(
                {'port': 0},
                {'port': 1},
                ['setupStream', 'closeStream', 'setupStream'],
                (0, 1),
                id='other_port',
            ),
            pytest.param(
                {'port': 0},
                {'port': (0, 1), 'gain': (0, 0)},
                ['setupStream', 'closeStream', 'setupStream'],
                (0, 1),
                id='more_ports',
            ),
            pytest.param(
                {'port': (0, 1), 'gain': (0, 0)},
                {'port': (1, 0), 'gain': (0, 0)},
                ['setupStream'],
                (0, 1),
                id='reordered',
            ),
            pytest.param(
                {'port': (0, 1), 'gain': (0, 0)},
                {'port': 1, 'gain': 0},
                ['setupStream'],
                (0, 1),
                id='fewer_ports',
            ),
            pytest.param(
                {'port': 1, 'gain': 0},
                {'port': 1, 'gain': -5},
                ['setupStream'],
                (1,),
                id='same_port',
            ),
        ],
    )
    def test_stream_is_rebuilt_only_for_a_port_outside_the_stream(
        self, fake_soapy, first, second, stream_calls, stream_ports
    ):
        source = _source()
        source.setup()
        source.arm(soapy_capture(**first))
        capture = soapy_capture(**second)
        source.arm(capture)

        device = fake_soapy.devices[0]
        assert call_names(device, 'setupStream', 'closeStream') == stream_calls
        assert source.rx_stream.ports == stream_ports
        assert source.rx_stream.capture_ports == ss.specs.captures.ensure_tuple(
            capture.port
        )
        assert [s.channels for s in device.streams] == [stream_ports]

    def test_alternating_ports_do_not_rebuild_a_stream_on_both_ports(self, fake_soapy):
        source = _source()
        source.setup(rx_ports=(0, 1))
        for port in (0, 1, 0, 1):
            source.arm(soapy_capture(port=port))

        device = fake_soapy.devices[0]
        assert call_names(device, 'setupStream', 'closeStream') == ['setupStream']


class TestSoapySourceDisarm:
    def _enabled_source(self, fake_soapy):
        source = _source()
        source.setup(rx_ports=(0,))
        source.arm(soapy_capture())
        source.trigger()
        assert source.rx_stream.is_enabled
        return source, fake_soapy.devices[-1]

    def test_disarm_deactivates_and_keeps_the_stream(self, fake_soapy):
        source, device = self._enabled_source(fake_soapy)
        stream = source.rx_stream.stream

        source.disarm()

        assert not source.rx_stream.is_enabled
        assert not stream.active
        assert source.rx_stream.stream is stream
        assert device.streams == [stream]
        assert call_names(device, 'deactivateStream', 'closeStream') == [
            'deactivateStream'
        ]


class TestSoapySourceAcquire:
    def _acquire(self, source, capture, count):
        source.arm(capture)
        source.trigger()
        ports = len(ss.specs.captures.split_capture_ports(capture))
        samples = np.zeros((ports, count), dtype='complex64')
        bufs = [row.view('float32') for row in samples]
        received, time_ns = source.read(bufs, 0, count, 0.01)
        return samples, received, time_ns

    def test_trigger_syncs_and_enables(self, fake_soapy):
        source = _source()
        source.setup(rx_ports=(0, 1))
        device = fake_soapy.devices[0]

        samples, received, time_ns = self._acquire(
            source, soapy_capture(port=(0, 1), gain=(0, 0)), 4096
        )

        assert received == 4096
        assert time_ns == device.streams[0].activate_time_ns
        assert time_ns >= source.sync_time.last_sync_time
        assert samples.all()
        assert call_names(device, 'setHardwareTime', 'activateStream') == [
            'setHardwareTime',
            'activateStream',
        ]

    @pytest.mark.parametrize('time_sync_at, sync_count', [('open', 1), ('acquire', 2)])
    def test_elapsed_clock_is_zeroed_at_each_sync(
        self, fake_soapy, time_sync_at, sync_count
    ):
        source = _source(time_epoch='elapsed', time_sync_at=time_sync_at)
        device = fake_soapy.devices[0]
        device.setHardwareTime(_STALE_CLOCK_NS, 'now')
        source.setup(rx_ports=(0,))
        capture = soapy_capture()
        delay_ns = 350_000_000

        _, _, first = self._acquire(source, capture, 4096)
        _, _, second = self._acquire(source, capture, 4096)

        assert (
            device.calls_named('setHardwareTime')[1:]
            == [('setHardwareTime', 0, 'now')] * sync_count
        )
        assert delay_ns <= first < delay_ns + _SYNC_SLACK_NS
        if time_sync_at == 'acquire':
            assert delay_ns <= second < delay_ns + _SYNC_SLACK_NS
        else:
            assert first < second < 2 * delay_ns + _SYNC_SLACK_NS

    @pytest.mark.parametrize(
        'external_lo, keep_timestamp, conjugate',
        [(11.38e9, True, True), (None, False, False)],
        ids=['highside_lo', 'no_timestamp'],
    )
    def test_package_iq(self, fake_soapy, external_lo, keep_timestamp, conjugate):
        """a start time is packaged only when the read reported one, and the samples
        are conjugated only for a high-side external LO (11.38 GHz above 7.35)"""
        source = _source(adc_overload_limit=-1)
        source.setup(rx_ports=(0,))
        capture = soapy_capture(
            center_frequency=7.35e9, external_lo_frequency=external_lo
        )
        samples, _, time_ns = self._acquire(source, capture, 64)
        iq = build_acquired_iq(
            samples,
            capture,
            source.spec,
            info=ss.specs.AcquisitionInfo(source_id='x'),
            power_units='FS',
        )

        iq = source.package_iq(iq, samples, time_ns if keep_timestamp else None)

        assert isinstance(iq.info, ss.specs.SoapyAcquisitionInfo)
        assert iq.info.backend_sample_rate == MCR
        assert iq.info.source_id == 'x'
        assert iq.conjugate == (conjugate,)
        assert iq.extra_data['adc_headroom'].dtype == np.int8
        if keep_timestamp:
            assert int(iq.info.start_time.astype('int64')) == time_ns
        else:
            assert iq.info.start_time is None


class TestSoapySourceClose:
    def test_close_releases_the_stream_and_device(self, fake_soapy):
        source = _source()
        source.setup(rx_ports=(0,))
        device = fake_soapy.devices[0]

        source.close()

        assert call_names(device, 'closeStream', 'close') == ['closeStream', 'close']
        assert device.streams == []
        assert device.closed

    def test_close_twice_is_a_no_op(self, fake_soapy):
        source = _source()
        source.setup(rx_ports=(0,))
        device = fake_soapy.devices[0]

        source.close()
        source.close()

        assert call_names(device, 'closeStream', 'close') == ['closeStream', 'close']


# %% real SoapySDR bindings: the null driver (pixi environments)


@pytest.fixture
def null_device(real_soapy):
    devices = real_soapy.Device(({'driver': 'null'},))
    assert isinstance(devices, (list, tuple)) and len(devices) == 1
    return devices[0]


class TestNullDriver:
    def test_fake_module_matches_the_library(self, real_soapy, subtests):
        """the constants, error names, and the `ArgInfo`, `Range`, and `StreamResult`
        attributes of the fake module are those of the installed bindings"""
        for name, value in CONSTANTS.items():
            with subtests.test(msg=name):
                assert getattr(real_soapy, name) == value
        for value, name in ERROR_NAMES.items():
            with subtests.test(msg=f'errToStr({value})'):
                assert real_soapy.errToStr(value) == name

        info = real_soapy.ArgInfo()
        for attr in vars(ArgInfo('x')):
            with subtests.test(msg=f'ArgInfo.{attr}'):
                assert hasattr(info, attr)
        with pytest.raises(TypeError):
            info[0]

        def span_values(span):
            return (span.minimum(), span.maximum(), span.step())

        assert span_values(real_soapy.Range(1.0, 2.0, 0.5)) == span_values(
            Range(1.0, 2.0, 0.5)
        )
        assert real_soapy.Range(1.0, 2.0).step() == pytest.approx(0.0)

        result = real_soapy.StreamResult()
        assert (result.ret, result.flags, result.timeNs, result.chanMask) == (
            0,
            0,
            0,
            0,
        )

    def test_probe_null_device(self, null_device):
        info = soapy.probe_soapy_info(null_device)
        assert (info.driver, info.hardware) == ('null', 'null')
        assert (info.num_rx_ports, info.num_tx_ports) == (0, 0)
        assert info.has_timestamps is False
        assert info.rx_ports == ()
        assert info.timesources == ()
        assert dict(info.hardware_info) == {}
        assert type(info).from_dict(info.to_dict()) == info

    def test_time_sync_needs_hardware_time(self, null_device):
        with pytest.raises(IOError):
            soapy.HardwareTimeSync(source_spec())(null_device)
        with pytest.raises(IOError):
            soapy.HardwareTimeSync(source_spec(time_source='external'))(null_device)
        with pytest.raises(IOError):
            soapy.HardwareTimeSync(source_spec(time_epoch='elapsed'))(null_device)

    def test_soapy_source_opens_and_closes(self, real_soapy):
        source = soapy.SoapySource(source_spec(), driver='null')
        assert source.get_id() == 'null'
        assert source.get_info().num_rx_ports == 0
        source.setup()
        assert source.rx_stream.stream is None
        source.close()
