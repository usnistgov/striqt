"""Register measurements, coordinate factories, and signal triggers for evaluation by spec.

Each decorator writes to one registry per process, so a registration made by an
imported extension module applies to every sweep that the process runs.
"""

from __future__ import annotations as __

from typing import TYPE_CHECKING, Any, Callable

from .lib import register as _register
from .lib.register import KwArgCache  # noqa: F401, re-exported for measurement modules

if TYPE_CHECKING:
    from .lib.typing import P, R, WrappedAnalysis

measurement = _register.registry.measurement
coordinates = _register.registry.coordinates.__call__
signal_trigger = _register.registry.signal_trigger.__call__


def hint_keywords(
    func: Callable[P, Any],
) -> Callable[[WrappedAnalysis[..., R]], WrappedAnalysis[P, R]]:
    """type the keywords of the decorated measurement wrapper as the parameters of `func`.

    The decorator is applied above `measurement` and returns the wrapper unchanged.

    Args:
        func: the callable with the keyword signature to expose, the spec type of
            the measurement
    """
    return lambda f: f
