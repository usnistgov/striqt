from __future__ import annotations as __

import socket
import typing

from ... import specs
from .. import util
from . import soapy

if typing.TYPE_CHECKING:
    import psutil
else:
    psutil = util.lazy_import('psutil')


# The `time_sources` and the `clock_sources` of each class are the values of the
# ``time_src`` and ``clk_src`` device arguments in the Deepwave product guide of the
# model (https://docs.deepwave.ai/AIR-T/Products/). `pps_time_key` is the ``what``
# argument of `getHardwareTime` and `setHardwareTime` in the AirStack time API
# tutorial (https://docs.deepwave.ai/AirStack/Core/Tutorials/time_api/).


# `dynamic_range` (dB) is estimated from lab tests of the receiver
@specs.tweak_soapy(
    rx_enable_delay=0.35,
    transient_holdoff_time=2e-3,
    shared_internal_rx_lo=True,
    share_stream_across_ports=True,
    dynamic_range=74,
    dynamic_range_bandwidth=100e6,
    time_sources=('internal', 'external'),
    clock_sources=('internal', 'external'),
    pps_time_key='pps',
)
class Air7101BSourceSpec(specs.SoapySource):
    master_clock_rate: specs.types.MasterClockRate = 125e6
    array_backend: specs.types.ArrayBackend = 'cupy'
    receive_retries: specs.types.ReceiveRetries = 3


# `dynamic_range` (dB) is estimated from lab tests of the receiver
@specs.tweak_soapy(
    rx_enable_delay=0.35,
    transient_holdoff_time=2e-3,
    shared_internal_rx_lo=True,
    share_stream_across_ports=True,
    dynamic_range=74,
    dynamic_range_bandwidth=100e6,
    time_sources=('internal', 'external'),
    clock_sources=('internal', 'external'),
    pps_time_key='pps',
)
class Air7201BSourceSpec(specs.SoapySource):
    master_clock_rate: specs.types.MasterClockRate = 125e6
    array_backend: specs.types.ArrayBackend = 'cupy'
    receive_retries: specs.types.ReceiveRetries = 3


# `dynamic_range` (dB) is estimated from lab tests of the receiver
@specs.tweak_soapy(
    rx_enable_delay=0.5,
    transient_holdoff_time=2e-3,
    shared_internal_rx_lo=True,
    share_stream_across_ports=True,
    dynamic_range=74,
    dynamic_range_bandwidth=100e6,
    time_sources=('internal', 'external', 'gps'),
    clock_sources=('internal', 'external', 'gps'),
    pps_time_key='pps',
)
class Air8201BSourceSpec(specs.SoapySource):
    master_clock_rate: specs.types.MasterClockRate = 125e6
    array_backend: specs.types.ArrayBackend = 'cupy'
    receive_retries: specs.types.ReceiveRetries = 3


def _eth0_mac() -> str:
    """return the MAC address of the ``eth0`` interface as 12 hex digits.

    Raises:
        OSError: if the host has no ``eth0`` interface, or if the interface has no
            MAC address
    """
    try:
        if_addrs = psutil.net_if_addrs()['eth0']
    except KeyError:
        raise OSError('no eth0 network interface')

    for snic_addr in if_addrs:
        if snic_addr.family == psutil.AF_LINK:
            return snic_addr.address.replace(':', '')

    raise OSError('no MAC address reported for the eth0 interface')


class Airstack1Source(soapy.SoapySource):
    def __init__(self, spec: specs.SoapySource, **kwargs: typing.Any) -> None:
        """open the AIR-T through the ``SoapyAIRT`` driver with the time and clock
        sources of `spec`, and set the JESD204B SYSREF delay to 0."""
        # trim script startup time by setting these here
        air_kwargs = dict(
            kwargs,
            driver='SoapyAIRT',
            time_src=soapy.time_source_name(spec),
            clk_src=soapy.clock_source_name(spec),
        )

        super().__init__(spec, **air_kwargs)

        self._set_jesd_sysref_delay(0)

    def _set_jesd_sysref_delay(self, value: int):
        """set the SYSREF delay of the FPGA JESD204B SYSREF handling register.

        A nonzero delay moves the re-alignment of the LMFC counter away from the LMFC
        rollover. The register must be written before the JESD204B bus is
        synchronized.

        Args:
            value: the delay (in core_clk cycles, 0 to 15) of the SYSREF
                re-alignment, written to bits 11:8 of the register at address
                ``0x0004_0010``

        References:
            https://docs.deepwavedigital.com/Tutorials/8_triggered_signal_stream/#maintaining-fixed-delay-between-calibrations
        """
        assert self.device is not None
        addr = 0x00040010
        start_bit = 8
        field_size = 4
        bit_range = range(start_bit, start_bit + field_size)
        field_mask = 0
        for bit in bit_range:
            field_mask |= 1 << bit

        reg = self.device.readRegister('FPGA', addr)
        reg &= ~field_mask
        field_val_mask = (value << start_bit) & field_mask

        reg |= field_val_mask
        self.device.writeRegister('FPGA', addr, reg)

    def get_id(self) -> str:
        # AirStack 1.0.0 returns no serial through Soapy, so the Jetson eth0 MAC
        # address is the radio id
        return _eth0_mac()

    def get_name(self) -> str:
        """return the hostname of the Jetson that hosts the AIR-T."""
        return socket.gethostname()

    def read_peripherals(self) -> dict[str, float]:
        """return the transceiver temperature (in °C), keyed by ``'transceiver'``"""
        assert self.device is not None

        return {'transceiver': self.device.readSensorFloat('xcvr_temp')}
