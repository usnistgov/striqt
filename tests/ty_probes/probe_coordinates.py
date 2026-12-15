"""`register.coordinates` returns a wrapper with the parameter types of the factory"""

from __future__ import annotations

import numpy as np
from typing_extensions import assert_type

import striqt.analysis as sa
from striqt.analysis.measurements import cellular, power


def probe(cap: sa.specs.Capture, spec: sa.specs.ChannelPowerTimeSeries) -> None:
    assert_type(power.time_elapsed(cap, spec), np.ndarray)
    power.time_elapsed(cap, cap)  # ty: ignore[invalid-argument-type]
    power.time_elapsed(cap, spec, 1)  # ty: ignore[too-many-positional-arguments]
    power.time_elapsed(capture=cap, spec=spec)  # ty: ignore[positional-only-parameter-as-kwarg]


def probe_radio_context(
    cap: sa.specs.Capture,
    spec: sa.specs.Cellular5GNPSSSync,
    cell: sa.specs.CellularContext,
    radio: sa.specs.RadioContext,
) -> None:
    assert_type(cellular.cellular_ssb_beam_index(cap, spec, cell), list[int])
    cellular.cellular_ssb_beam_index(cap, spec)  # ty: ignore[missing-argument]
    cellular.cellular_ssb_beam_index(cap, spec, radio)  # ty: ignore[invalid-argument-type]
