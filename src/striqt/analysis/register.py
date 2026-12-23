"""Register measurements, coordinate factories, dimensions, and signal triggers, and
select the hooks of a measurement.

The decorators write to one registry per process, so a registration made by an
imported extension module applies to every sweep run by that process.
"""

from __future__ import annotations as __

from .lib.register import (  # noqa: F401, the public names of this module
    DEFAULT_HOOKS,
    MINIMUM_HOOKS,
    UNALIGNED_HOOKS,
    UNFILTERED_HOOKS,
    KwArgCache,
    MeasurementHooks,
    coordinates,
    dimension,
    hint_keywords,
    measurement,
    remap,
    signal_trigger,
)
