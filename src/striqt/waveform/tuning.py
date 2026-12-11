"""Apply the process settings that change the speed or the memory use of the compute."""

from __future__ import annotations as __

from .lib.tuning import (
    ComputeTuning,
    configure_cupy,
    has_transparent_huge_pages,
    retain_freed_heap,
    tune_compute,
)

__all__ = [
    'ComputeTuning',
    'configure_cupy',
    'has_transparent_huge_pages',
    'retain_freed_heap',
    'tune_compute',
]
