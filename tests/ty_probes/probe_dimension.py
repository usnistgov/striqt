from __future__ import annotations

from typing_extensions import assert_type

import striqt.analysis as sa


@sa.register.dimension
def probe_rows(capture: sa.specs.Capture, spec: sa.specs.ChannelPowerTimeSeries) -> int:
    return round(capture.duration / spec.detector_period)


def probe(cap: sa.specs.Capture, spec: sa.specs.ChannelPowerTimeSeries) -> None:
    assert_type(probe_rows(cap, spec), int)
    probe_rows(cap, cap)  # ty: ignore[invalid-argument-type]
    probe_rows(cap, spec, 1)  # ty: ignore[too-many-positional-arguments]
    probe_rows(capture=cap, spec=spec)  # ty: ignore[positional-only-parameter-as-kwarg]
