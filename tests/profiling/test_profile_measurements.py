"""Benchmark the analysis of one ADA-style 3750 MHz capture: the whole ``analysis:``
block, and each measurement on its own.

The capture, source, and analysis are the fixtures of `profiling_tools` (2 ports, 0.1 s
at 107.52 MS/s, 12 measurements, the ``cellular_5g_pss_sync`` trigger), on a buffer of
ones at the source rate with the production overlaps. Each round conditions the input
afresh and runs `striqt.analysis.analyze_by_spec` under ``block_each=True``, the call
that `iterate_captures` makes. The ``stage_s`` entry of a result lists the conditioning
stages (``resampling filter``, ``analysis filter``, the trigger) beside the measurement,
so the time of a measurement alone is its own entry.

Usage:
    pixi run benchmark -- tests/profiling/test_profile_measurements.py
    pixi run -e cupy pytest --benchmark-only --profile-backend cupy tests/profiling/test_profile_measurements.py
    pixi run -e test315 pytest --benchmark-only --profile cprofile --profile-duration 0.02 tests/profiling/test_profile_measurements.py
"""

from __future__ import annotations

from typing import Any

import pytest
from profiling_tools import (
    ANALYSIS,
    Setup,
    build_raw,
    build_setup,
    device_synchronize,
    select_backend,
    sync_perf_counter,
)

import striqt.analysis as sa
import striqt.sensor as ss
from striqt.analysis.lib import register

pytestmark = pytest.mark.benchmark(group='measurements', timer=sync_perf_counter)


@pytest.fixture(scope='module')
def setup(request: pytest.FixtureRequest) -> tuple[Setup, ss.specs.AcquiredIQ]:
    """the ADA specs and the input buffer for the ``--profile-backend`` and
    ``--profile-duration`` of the run"""
    opts = request.config.option
    xp, _ = select_backend(opts.profile_backend)
    specs = build_setup(opts.profile_duration, opts.profile_backend, True)
    return specs, build_raw(specs, xp)


def evaluate(
    raw: ss.specs.AcquiredIQ, setup: Setup, analysis: sa.specs.AnalysisGroup
) -> dict[str, Any]:
    """return the results of the measurements of `analysis` on a fresh conditioning
    of `raw`, under ``block_each=True``."""
    raw.x[:] = 1
    device_synchronize()
    iq = ss.lib.compute.attach_corrections(
        raw, signal_trigger=setup.trigger, overwrite_x=True
    )
    options = sa.EvaluationOptions(
        as_xarray='delayed', block_each=True, radio=setup.radio
    )
    with register.cache_context(setup.capture, None):
        results = sa.analyze_by_spec(iq, analysis, setup.capture, options)
    device_synchronize()
    return dict(results)


def test_all_measurements(profiled_benchmark, setup):
    specs, raw = setup
    profiled_benchmark(lambda: evaluate(raw, specs, specs.analysis))


@pytest.mark.parametrize('name', list(ANALYSIS))
def test_measurement(profiled_benchmark, setup, name):
    specs, raw = setup
    kws = specs.analysis.to_dict()[name]
    if not kws:
        pytest.skip(f'{name} is disabled in the analysis')
    analysis = type(specs.analysis).from_dict({name: kws})
    profiled_benchmark(lambda: evaluate(raw, specs, analysis))
