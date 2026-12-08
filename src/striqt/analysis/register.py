"""Register measurements, coordinate factories, and signal triggers for evaluation by spec.

Each decorator writes to one registry per process, so a registration made by an
imported extension module applies to every sweep that the process runs.
"""

from __future__ import annotations as __

from typing import TYPE_CHECKING, Any, Callable

from .lib.register import (  # noqa: F401, the public names of this module
    KwArgCache,
    coordinates,
    measurement,
    signal_trigger,
)

if TYPE_CHECKING:
    from .lib.typing import P, R, WrappedAnalysis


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
