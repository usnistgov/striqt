"""the built-in action bindings.

Each binding pairs a source backend with the spec types that configure the
backend. The ``binding`` key of a sweep file selects a binding by name.
"""

import dataclasses

from . import specs
from .lib import peripherals, sources
from .lib.bindings import (
    BoundImplementation,
    Implementation,
    bind_action,
)
from .lib.controller import Controller
from .specs import Schema

# %% Synthetic data sources for testing/warmup/post-analysis
warmup = bind_action(
    'warmup',
    Implementation(source_cls=sources.NoSource),
    Schema(
        source=specs.NoSource,
        init_like=specs.NoSource,
        capture=specs.SensorCapture,
        arm_like=specs.SensorCapture,
        peripherals=specs.NoPeripherals,
    ),
)


mat_file = bind_action(
    'mat_file',
    Implementation(source_cls=sources.MATSource),
    Schema(
        source=specs.MATSource,
        init_like=specs.MATSource,
        capture=specs.FileCapture,
        arm_like=specs.FileCapture,
        peripherals=specs.NoPeripherals,
    ),
)


tdms_file = bind_action(
    'tdms_file',
    Implementation(source_cls=sources.TDMSSource),
    Schema(
        source=specs.TDMSSource,
        init_like=specs.TDMSSource,
        capture=specs.FileCapture,
        arm_like=specs.FileCapture,
        peripherals=specs.NoPeripherals,
    ),
)


zarr_iq = bind_action(
    'zarr_iq',
    Implementation(source_cls=sources.ZarrIQSource),
    Schema(
        source=specs.ZarrIQSource,
        init_like=specs.ZarrIQSource,
        capture=specs.FileCapture,
        arm_like=specs.FileCapture,
        peripherals=specs.NoPeripherals,
    ),
)


zarr_iq_cellular = bind_action(
    'zarr_iq_cellular',
    zarr_iq.implementation,
    dataclasses.replace(
        zarr_iq.schema,
        capture=specs.CellFileCapture,
        arm_like=specs.CellFileCapture,
        action=specs.Cellular5GNRSweep,
        analysis=specs.Cellular5GNRAnalysis,
    ),
)


# %% Function generator sources
noise = bind_action(
    'noise',
    Implementation(source_cls=sources.NoiseSource),
    Schema(
        source=specs.FunctionSource,
        init_like=specs.FunctionSource,
        capture=specs.NoiseCapture,
        arm_like=specs.NoiseCapture,
        peripherals=specs.NoPeripherals,
    ),
)

dirac_delta = bind_action(
    'dirac_delta',
    Implementation(source_cls=sources.DiracDeltaSource),
    Schema(
        source=specs.FunctionSource,
        init_like=specs.FunctionSource,
        capture=specs.DiracDeltaCapture,
        arm_like=specs.DiracDeltaCapture,
        peripherals=specs.NoPeripherals,
    ),
)

single_tone = bind_action(
    'single_tone',
    Implementation(source_cls=sources.SingleToneSource),
    Schema(
        source=specs.FunctionSource,
        init_like=specs.FunctionSource,
        capture=specs.SingleToneCapture,
        arm_like=specs.SingleToneCapture,
        peripherals=specs.NoPeripherals,
    ),
)

sawtooth = bind_action(
    'sawtooth',
    Implementation(source_cls=sources.SawtoothSource),
    Schema(
        source=specs.FunctionSource,
        init_like=specs.FunctionSource,
        capture=specs.SawtoothCapture,
        arm_like=specs.SawtoothCapture,
        peripherals=specs.NoPeripherals,
    ),
)


# %% Hardware data sources
air7101b = bind_action(
    'air7101b',
    Implementation(source_cls=sources.deepwave.Airstack1Source),
    Schema(
        source=sources.deepwave.Air7101BSourceSpec,
        init_like=sources.deepwave.Air7101BSourceSpec,
        capture=specs.SoapyCapture,
        arm_like=specs.SoapyCapture,
        peripherals=specs.NoPeripherals,
    ),
)

air7101b_calibration = bind_action(
    'air7101b_calibration',
    air7101b.implementation,
    dataclasses.replace(air7101b.schema, action=specs.ManualYFactorCalibration),
)

air7101b_cellular = bind_action(
    'air7101b_cellular',
    air7101b.implementation,
    dataclasses.replace(
        air7101b.schema,
        capture=specs.CellCapture,
        arm_like=specs.CellCapture,
        action=specs.Cellular5GNRSweep,
        analysis=specs.Cellular5GNRAnalysis,
    ),
)

air7201b = bind_action(
    'air7201b',
    Implementation(source_cls=sources.deepwave.Airstack1Source),
    Schema(
        source=sources.deepwave.Air7201BSourceSpec,
        init_like=sources.deepwave.Air7201BSourceSpec,
        capture=specs.SoapyCapture,
        arm_like=specs.SoapyCapture,
        peripherals=specs.NoPeripherals,
    ),
)

air7201b_calibration = bind_action(
    'air7201b_calibration',
    air7201b.implementation,
    dataclasses.replace(air7201b.schema, action=specs.ManualYFactorCalibration),
)

air7201b_cellular = bind_action(
    'air7201b_cellular',
    air7201b.implementation,
    dataclasses.replace(
        air7201b.schema,
        capture=specs.CellCapture,
        arm_like=specs.CellCapture,
        action=specs.Cellular5GNRSweep,
        analysis=specs.Cellular5GNRAnalysis,
    ),
)

air8201b = bind_action(
    'air8201b',
    Implementation(source_cls=sources.deepwave.Airstack1Source),
    Schema(
        source=sources.deepwave.Air8201BSourceSpec,
        init_like=sources.deepwave.Air8201BSourceSpec,
        capture=specs.SoapyCapture,
        arm_like=specs.SoapyCapture,
        peripherals=specs.NoPeripherals,
    ),
)

air8201b_calibration = bind_action(
    'air8201b_calibration',
    air8201b.implementation,
    dataclasses.replace(air8201b.schema, action=specs.ManualYFactorCalibration),
)

air8201b_cellular = bind_action(
    'air8201b_cellular',
    air8201b.implementation,
    dataclasses.replace(
        air8201b.schema,
        capture=specs.CellCapture,
        arm_like=specs.CellCapture,
        action=specs.Cellular5GNRSweep,
        analysis=specs.Cellular5GNRAnalysis,
    ),
)
