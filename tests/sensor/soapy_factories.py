"""factories for SoapySDR-backed spec instances and the fake device, shared by the
sensor tests."""

from __future__ import annotations

import functools

import msgspec

import striqt.sensor as ss

MCR = 125e6

CAPTURE_DEFAULTS = {
    'port': 0,
    'center_frequency': 1e9,
    'gain': 0,
    'sample_rate': MCR,
    'duration': 1e-3,
    'analysis_bandwidth': 40e6,
    'host_resample': False,
}

# a `SoapyTweaks` field is set on a source class, so `source_spec` builds a subclass
# of `SoapySource` for an override of a `SoapyTweaks` field
_TWEAKS = ss.specs.SoapyTweaks.__struct_fields__


def soapy_capture(**kws) -> ss.specs.SoapyCapture:
    """return a `SoapyCapture` at the master clock rate of the fake device, with `kws`
    overriding the defaults."""
    return ss.specs.SoapyCapture(**{**CAPTURE_DEFAULTS, **kws})


@functools.cache
def _source_preset_cls(tweaks: tuple):
    cls = msgspec.defstruct(
        'SoapySourcePreset',
        [],
        bases=(ss.specs.SoapySource,),
        kw_only=True,
        frozen=True,
    )
    return ss.specs.tweak_soapy(**dict(tweaks))(cls)


def source_spec(**overrides) -> ss.specs.SoapySource:
    """return a `SoapySource` at the master clock rate of the fake device.

    A `SoapyTweaks` field in `overrides` selects a cached `SoapySource` subclass
    with that tweak. Any other entry sets a field of the returned spec.
    """
    tweaks = tuple(
        sorted((k, overrides.pop(k)) for k in list(overrides) if k in _TWEAKS)
    )
    cls = _source_preset_cls(tweaks) if tweaks else ss.specs.SoapySource
    return cls(**{'master_clock_rate': MCR, **overrides})


def call_names(device, *names) -> list[str]:
    """return the names of the recorded calls of the fake `device` that match `names`,
    in call order."""
    return [c[0] for c in device.calls_named(*names)]
