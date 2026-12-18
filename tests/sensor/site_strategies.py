"""factories for the site-style binding defined in ``sweeps/src/extensions.py``.

Importing this module registers the binding by reading a site sweep through
`striqt.sensor.read_yaml_spec`.
"""

from __future__ import annotations

import sys

from conftest import SITE_SPEC
from sweep_strategies import SOURCE

import striqt.sensor as ss

if 'site_single_tone' not in ss.lib.bindings.registry:
    ss.read_yaml_spec(SITE_SPEC)

EXT = sys.modules['extensions']
RADIO_ID: str = EXT.RADIO_ID

SiteCaptureCls = EXT.SiteCapture
SurveyCaptureCls = EXT.SiteSurveyCapture
SiteSweepCls = EXT.site_single_tone.implementation.action_cls
SurveySweepCls = EXT.site_survey.implementation.action_cls


def make_site_capture_kws(**kws) -> dict:
    return {
        'port': 0,
        'center_frequency': 3750e6,
        'gain': -10,
        'sample_rate': 53.76e6,
        'duration': 1e-3,
        **kws,
    }


def make_site_capture(cls=SiteCaptureCls, **kws):
    return cls(**make_site_capture_kws(**kws))


def make_site_sweep(captures=(), loops=(), cls=SiteSweepCls, **kws):
    if len(captures) == 0:
        captures = (make_site_capture(cls=cls.schema.capture),)
    return cls(source=SOURCE, captures=tuple(captures), loops=tuple(loops), **kws)
