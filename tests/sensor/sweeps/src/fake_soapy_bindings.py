"""a SoapySource binding for the fake SoapySDR module in ``tests/sensor/fake_soapy.py``.

The source spec has the Airstack defaults with `array_backend` set to numpy.
"""

from __future__ import annotations

import dataclasses

from striqt.sensor import bindings, peripherals, sources, specs


@specs.tweak_soapy(
    rx_enable_delay=0.35,
    transient_holdoff_time=2e-3,
    share_stream_across_ports=True,
)
class FakeSoapySourceSpec(specs.SoapySource):
    master_clock_rate: specs.types.MasterClockRate = 125e6
    array_backend: specs.types.ArrayBackend = 'numpy'
    receive_retries: specs.types.ReceiveRetries = 3


_sensor = bindings.Implementation(
    source_cls=sources.SoapySource, peripherals_cls=peripherals.NoPeripherals
)
_schema = bindings.Schema(
    source=FakeSoapySourceSpec,
    init_like=FakeSoapySourceSpec,
    capture=specs.SoapyCapture,
    arm_like=specs.SoapyCapture,
    peripherals=specs.Peripherals,
)
fake_soapy = bindings.bind_action('fake_soapy', _sensor, _schema)

fake_soapy_calibration = bindings.bind_action(
    'fake_soapy_calibration',
    _sensor,
    dataclasses.replace(_schema, action=specs.ManualYFactorCalibration),
)
fake_soapy_cellular = bindings.bind_action(
    'fake_soapy_cellular',
    _sensor,
    dataclasses.replace(
        _schema,
        capture=specs.CellCapture,
        arm_like=specs.CellCapture,
        action=specs.Cellular5GNRSweep,
        analysis=specs.Cellular5GNRAnalysis,
    ),
)
