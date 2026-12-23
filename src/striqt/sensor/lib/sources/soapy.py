from __future__ import annotations as __

import contextlib
import logging
import time
import typing

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib.util import np
from striqt.analysis.specs import frozendict

from ... import specs
from .. import util
from ..typing import SourceBackend
from . import base, buffers

if typing.TYPE_CHECKING:
    import SoapySDR  # type: ignore[import-not-found, unused-ignore]

    from ..typing import Array, Self
else:
    try:
        SoapySDR = util.lazy_import('SoapySDR')
    except ImportError:
        SoapySDR = None


SS = typing.TypeVar('SS', bound='specs.SoapySource')
SC = typing.TypeVar('SC', bound='specs.SoapyCapture')


class _SoapyRange(specs.SpecBase):
    """Represents a range with a minimum, maximum, and step."""

    minimum: float
    maximum: float
    step: float | None = None

    @classmethod
    def from_soapy(cls, r: SoapySDR.Range) -> Self:
        return cls(minimum=r.minimum(), maximum=r.maximum(), step=r.step())

    @classmethod
    def from_soapy_tuple(cls, seq: tuple[SoapySDR.Range]) -> tuple[Self, ...]:
        return tuple([cls.from_soapy(r) for r in seq])


class _SoapyArgInfo(specs.SpecBase):
    """Represents information about a configurable device argument."""

    name: str
    description: str
    units: str
    type: int
    value: str
    range: tuple[_SoapyRange, ...]
    options: tuple[str, ...]

    @classmethod
    def from_soapy(cls, arg: SoapySDR.ArgInfo) -> Self:
        return cls(
            name=arg.name,
            description=arg.description,
            units=arg.units,
            type=arg.type,
            value=arg.value,
            range=(_SoapyRange.from_soapy(arg.range),),
            options=tuple(arg.options),
        )

    @classmethod
    def from_soapy_map(cls, soapy_args: list[SoapySDR.ArgInfo]) -> dict[str, Self]:
        return {arg.key: cls.from_soapy(arg) for arg in soapy_args}


class _SoapySensorReading(specs.SpecBase):
    """a device sensor and the reading taken when the device was probed"""

    name: str
    info: _SoapyArgInfo
    reading: str


# class NativeFormat(NamedTuple):
#     """Represents the native stream format and its full-scale value."""
#     format: str
#     full_scale: float


class _SoapyPortInfo(specs.SpecBase):
    """capability metadata of one RX or TX channel"""

    port_info: frozendict[str, str]
    full_duplex: bool
    agc: bool
    stream_formats: tuple[str, ...]
    # native_format: NativeFormat
    stream_args: frozendict[str, _SoapyArgInfo]
    antennas: tuple[str, ...]
    corrections: tuple[str, ...]
    gains: frozendict[str, _SoapyRange]
    full_gain_range: _SoapyRange
    frequencies: frozendict[str, tuple[_SoapyRange, ...]]
    full_freq_range: tuple[_SoapyRange, ...]
    tune_args: frozendict[str, _SoapyArgInfo]
    backend_sample_rate_range: tuple[_SoapyRange, ...]
    master_clock_rates: tuple[float, ...]
    bandwidths: tuple[_SoapyRange, ...]
    sensors: frozendict[str, _SoapySensorReading]
    settings: frozendict[str, _SoapyArgInfo]


class SoapyInfo(specs.SourceInfo):
    """Top-level container for all device capabilities metadata."""

    driver: str
    hardware: str
    hardware_info: frozendict[str, str]
    num_rx_ports: int
    num_tx_ports: int
    has_timestamps: bool
    clocksources: tuple[str, ...]
    timesources: tuple[str, ...]
    global_sensors: frozendict[str, _SoapySensorReading]
    registers: tuple[str, ...]
    settings: frozendict[str, _SoapyArgInfo]
    gpios: tuple[str, ...]
    uarts: tuple[str, ...]
    rx_ports: tuple[_SoapyPortInfo, ...]
    tx_ports: tuple[_SoapyPortInfo, ...]


# the cupy reduction kernel of `iq_to_bin_power` runs in parallel across its output
# elements. For 2 ports of 2**22 samples on a Tegra X2 with cupy 12.3.0, the maximum
# over 4096-sample bins takes 4.1 ms, and the maximum over one bin per port 6.2 ms.
_PEAK_BIN_SIZE = 4096


def _peak_power(x: Array) -> Array:
    """return the maximum of ``|x|**2`` along the last axis of `x`."""
    xp = sw.array_namespace(x)
    size = x.shape[-1]
    whole = size - size % _PEAK_BIN_SIZE

    if whole == 0:
        return sw.envtopow(x).max(axis=-1)

    bins = sw.iq_to_bin_power(
        x[..., :whole], Ts=1, Tbin=_PEAK_BIN_SIZE, kind='max', axis=-1
    )
    peak = bins.max(axis=-1)
    if whole < size:
        peak = xp.maximum(peak, sw.envtopow(x[..., whole:]).max(axis=-1))
    return peak


def _get_adc_peak(x: Array, capture: specs.SoapyCapture, source: specs.SoapySource):
    xp = sw.array_namespace(x)

    adc_scale = buffers.get_dtype_scale(source.transport_dtype)

    unscaled_peak = 10 * xp.log10(_peak_power(x) * adc_scale**2) - 3
    return unscaled_peak


def _probe_channel(
    device: SoapySDR.Device, direction: int, port: int
) -> _SoapyPortInfo:
    """return the capabilities of channel `port` in `direction`, read from `device`"""

    args = (direction, port)

    corrections_list = []
    if device.hasDCOffsetMode(*args):
        corrections_list.append('DC removal')
    if device.hasDCOffset(*args):
        corrections_list.append('DC offset')
    if device.hasIQBalance(*args):
        corrections_list.append('IQ balance')

    gains = {}
    for name in device.listGains(*args):
        soapy_gain_range = device.getGainRange(*args, name)
        gain_range = _SoapyRange(
            minimum=soapy_gain_range.minimum(),
            maximum=soapy_gain_range.maximum(),
            step=soapy_gain_range.step(),
        )
        gains[name] = gain_range

    freqs = {
        name: _SoapyRange.from_soapy_tuple(device.getFrequencyRange(*args, name))
        for name in device.listFrequencies(*args)
    }

    sensors = {}
    for key in device.listSensors(*args):
        sensor_info = device.getSensorInfo(*args, key)
        sensors[key] = _SoapySensorReading(
            name=sensor_info.name,
            info=_SoapyArgInfo.from_soapy(sensor_info),
            reading=device.readSensor(*args, key),
        )

    return _SoapyPortInfo(
        port_info=dict(device.getChannelInfo(*args)),
        full_duplex=device.getFullDuplex(*args),
        agc=device.hasGainMode(*args),
        stream_formats=tuple(device.getStreamFormats(*args)),
        # native_format=NativeFormat(format=native_fmt, full_scale=full_scale),
        stream_args=_SoapyArgInfo.from_soapy_map(device.getStreamArgsInfo(*args)),
        antennas=tuple(device.listAntennas(*args)),
        corrections=tuple(corrections_list),
        gains=gains,
        full_gain_range=_SoapyRange.from_soapy(device.getGainRange(*args)),
        frequencies=freqs,
        full_freq_range=_SoapyRange.from_soapy_tuple(device.getFrequencyRange(*args)),
        tune_args=_SoapyArgInfo.from_soapy_map(device.getFrequencyArgsInfo(*args)),
        backend_sample_rate_range=_SoapyRange.from_soapy_tuple(
            device.getSampleRateRange(*args)
        ),
        master_clock_rates=tuple(device.getMasterClockRates()),
        bandwidths=_SoapyRange.from_soapy_tuple(device.getBandwidthRange(*args)),
        sensors=sensors,
        settings=_SoapyArgInfo.from_soapy_map(device.getSettingInfo(*args)),
    )


def _assign_iq_calibration(iq: specs.AcquiredIQ, spec: specs.SoapySource) -> None:
    """set the calibration values on `iq`, in place.

    The 3 values are set when `spec.calibration` is not None:

    - `voltage_scale`: the factor that scales the transport samples to the square
      root of mW, one value per receiver port
    - ``extra_data['system_noise']``: the input-referred noise power density
      (dBm/Hz), one value per receiver port
    - `dynamic_range_dB`: the return value of `specs.structs.capture_dynamic_range`
      for the calibrated power at full scale and the noise power density

    Raises:
        KeyError: if the calibration grid lacks the receiver port, gain, LO shift,
            backend sample rate, or analysis bandwidth of `iq.capture`
        ValueError: if a center frequency of `iq.capture` is outside the calibrated
            range
    """
    from ..compute.cal_lookups import lookup_power_correction, lookup_system_noise_power

    assert isinstance(iq.capture, specs.SoapyCapture)

    xp = buffers.get_array_namespace(spec.array_backend)
    cal_data = spec.calibration
    master_clock_rate = spec.master_clock_rate

    power_scale = lookup_power_correction(
        cal_data, iq.capture, master_clock_rate, iq.format_path, xp=xp
    )
    if power_scale is None:
        return

    voltage_scale = buffers.get_dtype_scale(spec.transport_dtype)
    iq.voltage_scale = voltage_scale * (power_scale**0.5)
    system_noise = lookup_system_noise_power(
        cal_data, iq.capture, master_clock_rate, iq.format_path
    )
    iq.extra_data['system_noise'] = system_noise

    if sw.is_cupy_array(power_scale):
        power_scale = power_scale.get()
    iq.dynamic_range_dB = specs.structs.capture_dynamic_range(
        spec, iq.capture, power_scale=power_scale, system_noise=system_noise
    )


def post_acquire(spec: specs.SoapySource, iq: specs.AcquiredIQ, samples: Array) -> None:
    """set on `iq`, in place, the values computed without the device.

    The values are computed from `samples`, `spec`, and `iq.capture`:

    - ``extra_data``: the entries returned by `compute_overload_info`
    - the 3 calibration values set by `_assign_iq_calibration`
    - `conjugate`: one flag per receiver port, True for a positive value of
      `compute.radio_frequency_offsets`

    Args:
        spec: the source spec with the overload limits, the `calibration`, and the
            `transport_dtype`
        iq: the acquisition of a `SoapyCapture`
        samples: the acquired samples in transport units, with shape (ports, count)
    """
    from .. import compute

    capture = typing.cast(specs.SoapyCapture, iq.capture)

    iq.extra_data.update(compute_overload_info(samples, spec, capture))
    _assign_iq_calibration(iq, spec)

    # a high-side external LO inverts the spectrum
    offsets = compute.radio_frequency_offsets(capture, spec.master_clock_rate)
    iq.conjugate = tuple(offset > 0 for offset in offsets)


def probe_soapy_info(device: SoapySDR.Device, retries: int | None = None) -> SoapyInfo:
    """return the capabilities of `device` as a `SoapyInfo`.

    The fields follow the ``SoapySDRUtil --probe`` output. Every sensor of the
    device is read during the probe.

    Args:
        device: an open ``SoapySDR.Device``
        retries: stored as the `retries` field of the result
    """
    global_sensors = {
        key: _SoapySensorReading(
            name=device.getSensorInfo(key).name,
            info=_SoapyArgInfo.from_soapy(device.getSensorInfo(key)),
            reading=device.readSensor(key),
        )
        for key in device.listSensors()
    }

    num_rx = device.getNumChannels(SoapySDR.SOAPY_SDR_RX)
    num_tx = device.getNumChannels(SoapySDR.SOAPY_SDR_TX)

    rx_channels = tuple(
        _probe_channel(device, SoapySDR.SOAPY_SDR_RX, i) for i in range(num_rx)
    )
    tx_channels = tuple(
        _probe_channel(device, SoapySDR.SOAPY_SDR_TX, i) for i in range(num_tx)
    )

    return SoapyInfo(
        driver=device.getDriverKey(),
        hardware=device.getHardwareKey(),
        hardware_info=dict(device.getHardwareInfo()),
        num_rx_ports=num_rx,
        num_tx_ports=num_tx,
        has_timestamps=device.hasHardwareTime(),
        clocksources=tuple(device.listClockSources()),
        timesources=tuple(device.listTimeSources()),
        global_sensors=global_sensors,
        registers=tuple(device.listRegisterInterfaces()),
        settings=_SoapyArgInfo.from_soapy_map(device.getSettingInfo()),
        gpios=tuple(device.listGPIOBanks()),
        uarts=tuple(device.listUARTs()),
        rx_ports=rx_channels,
        tx_ports=tx_channels,
        retries=retries,
    )


def compute_overload_info(
    samples: Array, setup: specs.SoapySource, capture: specs.SoapyCapture
):
    adc_limit = setup.adc_overload_limit
    if_limit = setup.if_overload_limit
    if adc_limit is None and if_limit is None:
        return {}

    info = {}
    peak = _get_adc_peak(samples, capture, setup)
    xp = sw.array_namespace(peak)

    if adc_limit is not None:
        adc_headroom = xp.floor(adc_limit - peak)
        info['adc_headroom'] = xp.clip(adc_headroom, -100, 100).astype('int8')
    if if_limit is not None:
        xp = sw.array_namespace(samples)
        gains = [c.gain for c in specs.captures.split_capture_ports(capture)]
        peak_im3 = peak + (2 / 3) * xp.array(gains)  # 2/3 arises from intermod
        if_headroom = xp.floor(if_limit - peak_im3)
        info['if_headroom'] = xp.clip(if_headroom, -100, 100).astype('int8')

    return info


class RxStream:
    """manage the state of the RX stream"""

    ports: tuple[int, ...]

    def __init__(
        self,
        source_spec: specs.SoapySource,
        info: SoapyInfo,
        *,
        on_overflow: specs.types.OnOverflow = 'except',
    ):
        self.source_spec = source_spec
        self.info = info

        self.checked_timestamp = False
        self.overflow_before_samples = False
        self.stream = None
        self._enabled: bool = False
        self._on_overflow: specs.types.OnOverflow = on_overflow
        self.ports = ()
        self.capture_ports: tuple[int, ...] = ()
        self._scratch: np.ndarray | None = None

    @sa.util.stage(
        'stream initialization',
        log_level=sa.util.PERFORMANCE_INFO,
        logger_suffix='source',
    )
    def setup(self, device: SoapySDR.Device, ports: specs.types.Port) -> None:
        """open the stream for a capture on `ports`, or keep the open stream.

        The open stream is kept or replaced by one of 2 rules, selected by the
        `share_stream_across_ports` tweak of the source:

        - True: a stream opened on a superset of `ports` is kept. Otherwise the
          stream is closed, then a stream is opened on the sorted union of the ports
          of the closed stream and `ports`.
        - False: a stream opened on the same set of ports is kept. Otherwise the
          stream is closed, then a stream is opened on the sorted `ports`.

        `read` fills one buffer per entry of `ports`, in that order.

        Args:
            ports: the receiver ports of the armed capture, at least 1

        Raises:
            ValueError: when `ports` is empty
        """
        ports = specs.captures.ensure_tuple(ports)

        if len(ports) == 0:
            raise ValueError('an RX stream requires at least one port')

        share = self.source_spec.tweaks.share_stream_across_ports
        stream_ports = set(ports)
        if self.stream is not None:
            open_ports = set(self.ports)
            if stream_ports == open_ports or (share and stream_ports <= open_ports):
                self.capture_ports = ports
                return
            if share:
                # `setupStream` takes seconds on the AIR-T, so the ports of the
                # closed stream are kept in the reopened stream
                stream_ports |= open_ports
            self.close(device)

        self.ports = tuple(sorted(stream_ports))
        self.capture_ports = ports

        if self.source_spec.transport_dtype == 'int16':
            stype = SoapySDR.SOAPY_SDR_CS16
        elif self.source_spec.transport_dtype == 'float32':
            stype = SoapySDR.SOAPY_SDR_CF32
        else:
            raise ValueError(
                f'unsupported transport type {self.source_spec.transport_dtype!r}'
            )

        with self._minimized_rx_gain(device):
            self.stream = device.setupStream(SoapySDR.SOAPY_SDR_RX, stype, self.ports)

    @contextlib.contextmanager
    def _minimized_rx_gain(self, device: SoapySDR.Device):
        """minimize the gain setting while in the context"""
        start_gains = {}

        for port, info in enumerate(self.info.rx_ports):
            start_gains[port] = device.getGain(SoapySDR.SOAPY_SDR_RX, port)
            min_gain = info.full_gain_range.minimum
            device.setGain(SoapySDR.SOAPY_SDR_RX, port, min_gain)

        try:
            yield
        finally:
            for port, gain in start_gains.items():
                device.setGain(SoapySDR.SOAPY_SDR_RX, port, gain)

    def close(self, device: SoapySDR.Device):
        stream = getattr(self, 'stream', None)
        if stream is None:
            return

        try:
            self.enable(device, False)
        except ValueError:
            # channel not yet set
            pass

        try:
            if device is not None:
                device.closeStream(self.stream)
        except ValueError as ex:
            if 'invalid parameter' in str(ex):
                # already closed
                pass
            else:
                raise

        self.stream = None
        self.ports = ()

    def enable(self, device: SoapySDR.Device, enable: bool):
        if enable == self._enabled:
            return

        if enable:
            if device.hasHardwareTime():
                kws = {'flags': SoapySDR.SOAPY_SDR_HAS_TIME}
            else:
                kws = {}

            if self.source_spec.tweaks.rx_enable_delay is not None:
                delay_ns = round(self.source_spec.tweaks.rx_enable_delay * 1e9)
                time_ns = device.getHardwareTime('now') + delay_ns
                kws['timeNs'] = time_ns

            self.checked_timestamp = False
            self.overflow_before_samples = False
            device.activateStream(self.stream, **kws)

        elif self.stream is not None:
            device.deactivateStream(self.stream)

        self._enabled = enable

    def read(
        self,
        device: SoapySDR.Device,
        buffers,
        offset,
        count,
        timeout_sec,
        *,
        last_sync_time: int | None,
        on_overflow: specs.types.OnOverflow | None = None,
    ) -> tuple[int, int]:
        """read up to `count` samples per port into `buffers` from `offset`.

        The first read that returns samples after an enable is checked against
        `last_sync_time` and must carry ``SOAPY_SDR_HAS_TIME`` when an overflow was
        tolerated before it. One DEBUG record per call on the ``source`` logger
        carries `stream_ret`, `stream_has_time`, `stream_time_ns`, `stream_request`,
        and `stream_elapsed` (in s).

        Returns:
            ``(samples received, time (ns) of the first sample received)``

        Raises:
            OverflowError: on an overflow return under ``on_overflow='except'``
            ReceiveStreamError: on any other error return, on a time stamp before
                `last_sync_time`, or on first samples without a time stamp after a
                tolerated overflow
        """
        enable_delay = self.source_spec.tweaks.rx_enable_delay or 0
        total_timeout = enable_delay + timeout_sec + 0.5

        offset_bufs = self._stream_buffers(buffers, offset, count)
        t0 = time.perf_counter()
        rx_result = device.readStream(
            self.stream,
            offset_bufs,
            count,
            timeoutUs=round(total_timeout * 1e6),
        )
        elapsed = time.perf_counter() - t0

        has_time = bool(rx_result.flags & SoapySDR.SOAPY_SDR_HAS_TIME)
        util.log_record(
            'source',
            logging.DEBUG,
            f'readStream returned {rx_result.ret} of {count} samples',
            stream_ret=rx_result.ret,
            stream_has_time=has_time,
            stream_time_ns=rx_result.timeNs,
            stream_request=count,
            stream_elapsed=elapsed,
        )

        first_samples = not self.checked_timestamp and device.hasHardwareTime()
        if first_samples and rx_result.ret > 0:
            # these samples carry the time stamp of the stream until the next enable
            sync_time_ns = last_sync_time
            self.checked_timestamp = True
            if not has_time and self.overflow_before_samples:
                raise base.ReceiveStreamError(
                    'the first samples after a tolerated overflow carry no time stamp'
                )
        else:
            sync_time_ns = None

        result = self.validate_stream_read(
            rx_result,
            on_overflow=on_overflow or self._on_overflow,
            sync_time_ns=sync_time_ns,
        )
        if first_samples and rx_result.ret == SoapySDR.SOAPY_SDR_OVERFLOW:
            self.overflow_before_samples = True
        return result

    def _stream_buffers(self, buffers: list, offset: int, count: int) -> list:
        """return one buffer per stream port for a read of `count` samples.

        The buffer for a port of the armed capture is the entry of `buffers` for
        that port, from sample `offset`. The buffer for any other stream port is a
        scratch array held by the stream.
        """
        if self.ports == self.capture_ports:
            return [buf[offset * 2 :] for buf in buffers]

        by_port = dict(zip(self.capture_ports, buffers))
        if self._scratch is None or self._scratch.size < 2 * count:
            self._scratch = np.empty(2 * count, dtype=buffers[0].dtype)

        return [
            by_port[port][offset * 2 :] if port in by_port else self._scratch
            for port in self.ports
        ]

    @staticmethod
    def validate_stream_read(
        sr: SoapySDR.StreamResult,
        on_overflow: specs.types.OnOverflow,
        sync_time_ns: int | None = None,
    ) -> tuple[int, int]:
        """track the number of samples received and remaining in a read stream.

        Args:
            sr: the return value from self.backend.readStream
            count: the expected number of samples (1 (I,Q) pair each)

        Returns:
            (samples received, start clock timestamp (ns))
        """

        if sr.ret >= 0:
            result = sr.ret, sr.timeNs
        elif sr.ret == SoapySDR.SOAPY_SDR_OVERFLOW:
            if on_overflow == 'except':
                msg = f'{time.perf_counter()}: overflow'
                raise OverflowError(msg)
            result = 0, sr.timeNs
        else:
            err_str = SoapySDR.errToStr(sr.ret)
            raise base.ReceiveStreamError(f'{err_str} (error code {sr.ret})')

        if sync_time_ns is None or sr.timeNs == 0:
            pass
        elif sync_time_ns > sr.timeNs:
            raise base.ReceiveStreamError('invalid timestamp from before last sync')

        return result

    @property
    def is_enabled(self) -> bool:
        return self._enabled


class HardwareTimeSync:
    """set the clock of a SoapySDR device to the epoch of a source spec.

    A call sets the clock by the `time_epoch` and the `time_source` of the spec:

    - ``'host'`` and ``'internal'``: `to_host_os`
    - ``'host'`` and ``'external'`` or ``'gps'``: `to_external_pps`
    - ``'elapsed'`` and ``'internal'``: `to_zero`
    - ``'elapsed'`` and ``'external'`` or ``'gps'``: `to_zero_on_pps`
    """

    last_sync_time: int | None
    """the value (in ns) set on the device clock by the last call that set the
    clock; None when the clock has not been set"""

    def __init__(self, spec: specs.SoapySource) -> None:
        """store the `time_source`, the `time_epoch`, and the `pps_time_key` tweak
        of `spec`; nothing is set on a device."""
        self.last_sync_time = None
        self.time_source = spec.time_source
        self.time_epoch = spec.time_epoch
        self.pps_time_key = spec.tweaks.pps_time_key

    def __call__(self, device: SoapySDR.Device) -> int | None:
        """set the clock of `device`.

        Returns:
            `last_sync_time` after the call

        Raises:
            OSError: if `device` has no hardware time
            RuntimeError: if the PPS time of `device` does not change within 1.5 s
        """
        on_pps = self.time_source != 'internal'
        if self.time_epoch == 'elapsed':
            sync = self.to_zero_on_pps if on_pps else self.to_zero
        else:
            sync = self.to_external_pps if on_pps else self.to_host_os
        self.last_sync_time = sync(device)
        return self.last_sync_time

    def to_host_os(self, device: SoapySDR.Device) -> int | None:
        """set the clock of `device` to the host clock when the 2 clocks differ by
        0.2 s or more.

        Returns:
            the time (in ns) set on the device, or `last_sync_time` when the clock
            is not set

        Raises:
            OSError: if `device` has no hardware time
        """
        _require_hardware_time(device)

        hardware_time = device.getHardwareTime('now') / 1e9
        if abs(hardware_time - time.time()) >= 0.2:
            sync_time = round(time.time() * 1e9)
            device.setHardwareTime(sync_time, 'now')
            return sync_time
        else:
            return self.last_sync_time

    def to_external_pps(self, device: SoapySDR.Device) -> int:
        """set the time of `device` at the next PPS edge to the next whole second
        of the host clock.

        `to_external_pps` waits for one PPS edge, then reads the host clock. Logs on
        the `source` logger at WARNING when the fractional second of that host time
        exceeds 0.2 s.

        Returns:
            the time (in ns) set on the device

        Raises:
            OSError: if `device` has no hardware time
            RuntimeError: if the PPS time of `device` does not change within 1.5 s
        """
        _require_hardware_time(device)
        _await_pps_edge(device, self.pps_time_key)

        # the PPS edge has passed, so the system time is read well before the next one
        sys_time_now = time.time()
        full_secs = int(sys_time_now)
        frac_secs = sys_time_now - full_secs
        if frac_secs > 0.8:
            # System time is lagging behind the PPS transition
            full_secs += 1
        time_to_set_ns = int((full_secs + 1) * 1e9)
        device.setHardwareTime(time_to_set_ns, self.pps_time_key)

        if frac_secs > 0.2:
            sa.util.get_logger('source').warning(
                f'system time and PPS out of sync by {frac_secs:0.2f}s'
            )

        return time_to_set_ns

    def to_zero(self, device: SoapySDR.Device) -> int:
        """set the clock of `device` to 0.

        Returns:
            0, the time (in ns) set on the device

        Raises:
            OSError: if `device` has no hardware time
        """
        _require_hardware_time(device)
        device.setHardwareTime(0, 'now')
        return 0

    def to_zero_on_pps(self, device: SoapySDR.Device) -> int:
        """set the time of `device` at the next PPS edge to 0.

        The call returns after one PPS edge.

        Returns:
            0, the time (in ns) set on the device

        Raises:
            OSError: if `device` has no hardware time
            RuntimeError: if the PPS time of `device` does not change within 1.5 s
        """
        _require_hardware_time(device)
        _await_pps_edge(device, self.pps_time_key)
        device.setHardwareTime(0, self.pps_time_key)
        return 0


def _require_hardware_time(device: SoapySDR.Device) -> None:
    """raise OSError if `device` has no hardware time."""
    if not device.hasHardwareTime():
        raise OSError('device does not expose hardware time')


def _await_pps_edge(device: SoapySDR.Device, pps_time_key: str) -> None:
    """block until the PPS time of `device` changes.

    Args:
        pps_time_key: the name of the hardware time that `device` latches on a PPS
            edge

    Raises:
        RuntimeError: if the PPS time does not change within 1.5 s
    """
    # let a PPS transition pass to avoid race conditions involving
    # applying the time of the next PPS
    init_pps_time = device.getHardwareTime(pps_time_key)
    start_time = time.perf_counter()
    while init_pps_time == device.getHardwareTime(pps_time_key):
        if time.perf_counter() - start_time > 1.5:
            raise RuntimeError('no pps input detected for external time source')
        time.sleep(20e-3)


def time_source_name(spec: specs.SoapySource) -> str:
    """return the device name of `spec.time_source`."""
    return spec.tweaks.time_source_names.get(spec.time_source, spec.time_source)


def clock_source_name(spec: specs.SoapySource) -> str:
    """return the device name of `spec.clock_source`."""
    return spec.tweaks.clock_source_names.get(spec.clock_source, spec.clock_source)


def _require_listed(name: str, listed: tuple[str, ...], field: str) -> None:
    """raise if `listed` is not empty and does not contain `name` in any letter case.

    Raises:
        ValidationError: with the `loc` ``('source', field)``, if `listed` is not
            empty and has no entry equal to `name` after case folding
    """
    # SoapyAIRT lists 'Internal', 'External', and 'GPS', and accepts each name in
    # any letter case
    if listed and name.casefold() not in {entry.casefold() for entry in listed}:
        raise sa.specs.helpers.error_at(
            f'Expected one of {listed!r} for this device, got {name!r}',
            ('source', field),
        )


class SoapySource(SourceBackend[SS, specs.SoapyCapture]):
    """a source backend for device control and acquisition through SoapySDR"""

    device: SoapySDR.Device
    rx_stream: RxStream
    sync_time: HardwareTimeSync
    _info: SoapyInfo | None = None

    acquisition_info_cls: typing.ClassVar[type[specs.AcquisitionInfo]] = (
        specs.SoapyAcquisitionInfo
    )
    post_acquire = staticmethod(post_acquire)

    # %% connection
    @sa.util.stage(
        'open soapy radio', log_level=sa.util.PERFORMANCE_INFO, logger_suffix='source'
    )
    def __init__(self, spec: SS, **device_kwargs: typing.Any):
        self.spec = spec

        if SoapySDR is None:
            raise ImportError('could not import SoapySDR')

        # a tuple argument avoids an instantiation bug on some platforms
        # https://github.com/pothosware/SoapySDR/issues/472
        devices = SoapySDR.Device((device_kwargs,))

        if isinstance(devices, (list, tuple)) and len(devices) == 1:
            self.device = devices[0]
        else:
            raise RuntimeError('SoapySDR instantiated an unexpected type')

    def get_id(self) -> str:
        return self.device.getHardwareKey()

    def get_info(self) -> SoapyInfo:
        if self._info is not None:
            return self._info
        self._info = probe_soapy_info(self.device, retries=self.spec.receive_retries)
        return self._info

    def power_units(self) -> sw.units.PowerUnits:
        """return ``'FS'`` without a `calibration` file in the spec and ``'mW'`` with one."""
        return 'FS' if self.spec.calibration is None else 'mW'

    @sa.util.stage(
        'setup radio', log_level=sa.util.PERFORMANCE_INFO, logger_suffix='source'
    )
    def setup(self, *, rx_ports: tuple[int, ...] | None = None) -> None:
        """configure the device from the spec.

        Raises:
            SpecValidationError: if the list from ``listTimeSources`` is not empty
                and does not contain the return value of `time_source_name`, or if
                the list from ``listClockSources`` is not empty and does not
                contain the return value of `clock_source_name`
        """
        for p in range(self.get_info().num_rx_ports):
            self.device.setGainMode(SoapySDR.SOAPY_SDR_RX, p, False)

        info = self.get_info()
        time_source = time_source_name(self.spec)
        clock_source = clock_source_name(self.spec)
        _require_listed(time_source, info.timesources, 'time_source')
        _require_listed(clock_source, info.clocksources, 'clock_source')

        self.sync_time = HardwareTimeSync(self.spec)

        trigger_strobe = getattr(self.spec, 'trigger_strobe', None)
        host_time = specs.structs.soapy_timebase(self.spec) == 'host_utc'
        if host_time and trigger_strobe is not None:
            sa.util.get_logger('source').warning(
                'periodic trigger with host time will suffer from inaccuracy on overflow'
            )

        self.rx_stream = RxStream(self.spec, info)

        self.device.setTimeSource(time_source)
        self.device.setClockSource(clock_source)
        self.device.setMasterClockRate(self.spec.master_clock_rate)

        if self.spec.time_sync_at == 'open':
            self.sync_time(self.device)

        # with `share_stream_across_ports` False, `arm` opens the stream on the
        # receiver ports of each capture
        if rx_ports and self.spec.tweaks.share_stream_across_ports:
            self.rx_stream.setup(self.device, rx_ports)

    def close(self):
        """deactivate and close the receive stream, then close the device.

        A second call returns without effect. Logs on the `source` logger at INFO
        when the device is closed.
        """
        # `device` is unset after a close, and when `__init__` raised before it was set
        device = getattr(self, 'device', None)
        if device is None:
            return
        rx_stream = getattr(self, 'rx_stream', None)

        try:
            if rx_stream is not None:
                rx_stream.close(device)
        finally:
            device.close()
            del self.device

        sa.util.get_logger('source').info('closed')

    def arm(self, capture: specs.SoapyCapture) -> specs.SoapyCapture | None:
        from .. import compute

        if self.rx_stream is None:
            return  # not connected

        self.rx_stream.enable(self.device, False)
        self.rx_stream.setup(self.device, specs.captures.ensure_tuple(capture.port))

        rs = self.get_resampler(capture)
        freqs = compute.radio_frequencies(capture, self.spec.master_clock_rate)

        # gain before center frequency to accommodate attenuator settling time
        for c, freq in zip(specs.captures.split_capture_ports(capture), freqs):
            self.device.setGain(SoapySDR.SOAPY_SDR_RX, c.port, c.gain)
            self.device.setFrequency(SoapySDR.SOAPY_SDR_RX, c.port, freq)
            self.device.setSampleRate(SoapySDR.SOAPY_SDR_RX, c.port, rs['fs_sdr'])

        return capture

    def get_resampler(self, capture: specs.SoapyCapture) -> sw.ResamplerDesign:
        from ..compute import design_resampler

        return design_resampler(capture, self.spec.master_clock_rate)

    def read_peripherals(self) -> dict[str, typing.Any]:
        return {}

    # %% triggering
    def prepare_retrigger(self):
        self.disarm()

    def disarm(self) -> None:
        self.rx_stream.enable(self.device, False)

    @sa.util.stage('enable stream')
    def trigger(self, overlaps: tuple[int, int] = (0, 0)) -> None:
        assert self.rx_stream is not None, 'soapy device is not open'
        assert self.device is not None, 'soapy device is not open'

        if self.spec.time_sync_at == 'acquire':
            self.rx_stream.enable(self.device, False)
            self.sync_time(self.device)

        util.propagate_thread_interrupts()

        if not self.rx_stream.is_enabled:
            self.rx_stream.enable(self.device, True)

        util.propagate_thread_interrupts()

    # %% data acquisition
    def read(
        self,
        buffers,
        offset,
        count,
        timeout_sec,
        *,
        on_overflow: specs.types.OnOverflow = 'except',
    ) -> tuple[int, int]:
        return self.rx_stream.read(
            self.device,
            buffers,
            offset,
            count,
            timeout_sec,
            last_sync_time=self.sync_time.last_sync_time,
            on_overflow=on_overflow,
        )

    def package_iq(
        self,
        iq: specs.AcquiredIQ,
        samples: Array,
        time_ns: int | None,
    ) -> specs.AcquiredIQ:
        capture = typing.cast(specs.SoapyCapture, iq.capture)

        # timestamps
        if time_ns is None:
            ts = None
        else:
            ts = np.datetime64(time_ns, 'ns')

        iq.info = specs.SoapyAcquisitionInfo(
            start_time=ts,
            backend_sample_rate=self.get_resampler(capture)['fs_sdr'],
            **iq.info.to_dict(),
        )

        post_acquire(self.spec, iq, samples)
        iq.extra_data.update(self.read_peripherals())

        return iq
