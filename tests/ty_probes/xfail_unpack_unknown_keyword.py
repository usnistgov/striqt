"""an unknown keyword through `**kwargs: Unpack[TypedDict]` must be rejected.

ty 1.0.0 lowers the unpacked TypedDict to ``**kwargs: object``, so ty reports no
diagnostic for the 2 calls in `probe` and reports both ignore comments as unused.
"""

from __future__ import annotations

import striqt.sensor as ss
from striqt.sensor.lib import resources
from striqt.sensor.lib.actions import core
from striqt.sensor.lib.compute import corrections


def probe(cap: ss.specs.SensorCapture, res: resources.Resources) -> None:
    corrections.design_resampler(cap, 1e6, bogus=1)  # ty: ignore[unknown-argument]
    core.iterate_sweep(res, bogus=1)  # ty: ignore[unknown-argument]
