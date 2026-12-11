"""settings of the process that change the speed or the memory use of the compute, not
its results.

Every setting is global to the process and is not restored.
"""

from __future__ import annotations as __

import dataclasses
import functools
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .util import cp

if TYPE_CHECKING:
    from .typing import ArrayBackend


@dataclasses.dataclass(frozen=True)
class ComputeTuning:
    """the settings applied by one `tune_compute` call."""

    cupy_configured: bool
    """True when `configure_cupy` was called"""
    freed_heap_retained: bool
    """the return value of `retain_freed_heap`, or False when the function was not
    called"""


def tune_compute(array_backend: ArrayBackend) -> ComputeTuning:
    """apply the process settings for compute on `array_backend`.

    `retain_freed_heap` is called when `has_transparent_huge_pages` returns False.

    Args:
        array_backend: ``'cupy'`` selects the call to `configure_cupy`
    """
    cupy_configured = array_backend == 'cupy'
    if cupy_configured:
        configure_cupy()
    freed_heap_retained = not has_transparent_huge_pages() and retain_freed_heap()
    return ComputeTuning(cupy_configured, freed_heap_retained)


@functools.cache
def configure_cupy() -> None:
    """set the cupy FFT plan cache size to 0 and disable the pinned-memory pool.

    Both settings are global to the process: the cuFFT plan cache of the current
    device holds no plans, and each pinned host allocation is made by the CUDA driver
    rather than reused from a pool. The settings are applied once per process; later
    calls, and any call without cupy installed, return with no effect.
    """
    if cp is not None:
        from cupy import fft  # ty: ignore[import-not-found]

        # the FFT plan cache allocates large buffers that striqt does not reuse
        fft.config.get_plan_cache().set_size(0)
        cp.cuda.set_pinned_memory_allocator(None)


TRANSPARENT_HUGE_PAGES_PATH = Path('/sys/kernel/mm/transparent_hugepage/enabled')


def has_transparent_huge_pages() -> bool:
    """return whether the Linux kernel gives transparent huge pages to a process.

    The return value is False when the file at `TRANSPARENT_HUGE_PAGES_PATH` cannot
    be read, as on a kernel without the feature and on another platform, and when
    the file selects ``never``.
    """
    try:
        text = TRANSPARENT_HUGE_PAGES_PATH.read_text()
    except OSError:
        return False
    return '[never]' not in text


_MALLOC_ENVIRONMENT = (
    'MALLOC_MMAP_MAX_',
    'MALLOC_TRIM_THRESHOLD_',
    'MALLOC_TOP_PAD_',
    'GLIBC_TUNABLES',
)

# the (parameter, value) arguments for 3 `mallopt` calls. glibc defines the parameter
# constants in malloc/malloc.h:
# - M_MMAP_MAX (-4) set to 0: allocation with mmap is disabled
# - M_TRIM_THRESHOLD (-1) set to -1: the heap is not trimmed
# - M_TOP_PAD (-2) set to 1 << 28: each growth of the heap requests 256 MiB of extra
#   memory
_MALLOPT_SETTINGS = ((-4, 0), (-1, -1), (-2, 1 << 28))


@functools.cache
def retain_freed_heap() -> bool:
    """set the glibc allocator of the process to keep freed memory in the heap.

    The call sets 3 `mallopt` parameters: allocation with `mmap` is disabled, the heap
    is not trimmed, and each growth of the heap requests 256 MiB of extra memory. An
    allocation after the call reuses the pages of freed memory, so the resident set
    of the process does not shrink. The parameters are global to the process and are
    not restored. The parameters are set at the first call in a process. A later call
    returns the value of the first call without a call to `mallopt`.

    `mallopt` is not called when the platform is not Linux, when the C library is not
    glibc, or when the environment has one of the variables ``MALLOC_MMAP_MAX_``,
    ``MALLOC_TRIM_THRESHOLD_``, ``MALLOC_TOP_PAD_``, and ``GLIBC_TUNABLES``.

    Returns:
        True when `mallopt` accepted the 3 parameters, and False otherwise
    """
    if not sys.platform.startswith('linux'):
        return False
    if any(name in os.environ for name in _MALLOC_ENVIRONMENT):
        return False

    import ctypes

    libc = ctypes.CDLL(None)
    if not hasattr(libc, 'gnu_get_libc_version') or not hasattr(libc, 'mallopt'):
        return False

    libc.mallopt.argtypes = (ctypes.c_int, ctypes.c_int)
    libc.mallopt.restype = ctypes.c_int
    accepted = [libc.mallopt(param, value) == 1 for param, value in _MALLOPT_SETTINGS]
    return all(accepted)
