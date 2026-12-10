from __future__ import annotations

from typing_extensions import assert_type

import striqt.sensor as ss


@ss.specs.tweak_soapy(rx_enable_delay=0.35, shared_internal_rx_lo=True)
class ProbeSource(ss.specs.SoapySource, frozen=True, kw_only=True):
    pass


def probe() -> None:
    assert_type(ProbeSource(master_clock_rate=125e6), ProbeSource)
    assert_type(ProbeSource.tweaks, ss.specs.SoapyTweaks)
    ss.specs.tweak_soapy(rx_enabel_delay=0.35)  # ty: ignore[unknown-argument]
    ss.specs.tweak_soapy(shared_internal_rx_lo='yes')  # ty: ignore[invalid-argument-type]
