#!/usr/bin/env python3
"""Run a sweep and list the cupy kernels loaded after the warmup of the sweep.

cupy loads each kernel into the process at the first call that uses the kernel, from
the kernel cache on disk or from the compiler. A load in the acquisition thread delays
the next read of an enabled stream.

The command line is ``python tests/profiling/warmup_coverage.py SWEEP.yaml``, followed
by any option of ``sensor-sweep``. The script runs the sweep in this process with a
counter on ``cupy.cuda.compiler._compile_module_with_cache``.

The output has one line for each kernel loaded after the warmup: the time (in s) after
the end of the warmup, the load time (in ms), the thread, and the kernel name. The last
line has the count of kernels loaded during the warmup and the count loaded after the
warmup. For a sweep with ``skip_warmup: true`` or on numpy, each kernel is counted as
loaded after the warmup.
"""

from __future__ import annotations

import re
import sys
import threading
import time
from typing import Any

KERNEL_NAME = re.compile(r'__global__\s+void\s+(\w+)')


def main() -> int:
    import cupy

    from striqt.cli import sensor_sweep
    from striqt.sensor.lib import compute

    loads: list[tuple[float, float, str, str]] = []
    warmup_end: list[float] = []

    load_module = cupy.cuda.compiler._compile_module_with_cache

    def counted_load(source: str, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        module = load_module(source, *args, **kwargs)
        match = KERNEL_NAME.search(source)
        name = match.group(1) if match else 'unnamed'
        elapsed = time.perf_counter() - start
        loads.append((start, elapsed, threading.current_thread().name, name))
        return module

    prepare_compute = compute.prepare_compute

    def marked_prepare_compute(*args: Any, **kwargs: Any) -> Any:
        yield from prepare_compute(*args, **kwargs)
        warmup_end.append(time.perf_counter())

    cupy.cuda.compiler._compile_module_with_cache = counted_load
    compute.prepare_compute = marked_prepare_compute
    try:
        sensor_sweep.cli.main(sys.argv[1:], standalone_mode=False)
    finally:
        cupy.cuda.compiler._compile_module_with_cache = load_module
        compute.prepare_compute = prepare_compute

    end = warmup_end[0] if warmup_end else float('-inf')
    after = [load for load in loads if load[0] > end]
    for start, elapsed, thread, name in after:
        offset = start - end if warmup_end else float('nan')
        print(f'{offset:9.3f} s  {1e3 * elapsed:8.1f} ms  {thread:<20s} {name}')
    print(
        f'kernels loaded during the warmup: {len(loads) - len(after)}, '
        f'after the warmup: {len(after)}'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
