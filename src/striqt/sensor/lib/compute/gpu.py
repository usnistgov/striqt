"""decide whether any stage of a sweep runs on the GPU"""

from __future__ import annotations as __

import math

import striqt.analysis as sa

from ... import specs


def sweep_touches_gpu(sweep: specs.Sweep) -> bool:
    """return whether a stage of `sweep` runs on the GPU.

    Returns:
        False for the ``'numpy'`` array backend. For another backend, False only
        for a sweep with no calibration, `iq_waveform` as the 1 key in
        ``sweep.analysis.to_dict()``, and no capture or capture loop point with
        `host_resample` set or a finite `analysis_bandwidth`.
    """

    if sweep.source.array_backend == 'numpy':
        return False

    if sweep.source.calibration is not None:
        return True

    analysis_dict = sweep.analysis.to_dict()
    if tuple(analysis_dict.keys()) != (sa.measurements.iq_waveform.__name__,):
        # iq_waveform is the one measurement that runs no GPU kernel
        return True

    # check the inner loop (explicit) values
    for capture in sweep.captures:
        if capture.host_resample or math.isfinite(capture.analysis_bandwidth):
            return True

    # check any values specified in outer loops
    for loop in sweep.loops:
        if loop.isin == 'analysis':
            continue
        if loop.field == 'host_resample' and True in loop.get_points():
            return True
        elif loop.field == 'analysis_bandwidth':
            points = loop.get_points()
            if any(p is not None and math.isfinite(p) for p in points):
                return True

    return False
