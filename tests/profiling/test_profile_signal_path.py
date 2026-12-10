"""Benchmark the record-sized copies, the resampling stage, the cellular span
extraction and correlators, and the channel-power layers of the signal path at the ADA
shapes.

The rows are those of the stage and layer tables of `contiguity.py`, on the capture and
source of the aggregate-directivity-acquisition fragments ``denver-3750`` and ``7201b``
(2 ports, 0.1 s at 107.52 MS/s from the 125 MHz master clock). The layer rows condition
the acquisition with the ``cellular_5g_pss_sync`` trigger and let the resampling stage
consume the raw waveform in place, as the pipeline does; a row that conditions a fresh
acquisition refills the raw waveform with ones first.

Usage:
    pixi run benchmark -- tests/profiling/test_profile_signal_path.py
    pixi run -e cupy pytest --benchmark-only --profile-backend cupy tests/profiling/test_profile_signal_path.py
"""

from __future__ import annotations

import math
from collections.abc import Callable
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
from contiguity import (
    DEFAULT_SSS_CELLS,
    FRACTIONAL_OVERLAP,
    FREQUENCY_RESOLUTION,
    HISTOGRAM,
    INTEGRATION_BANDWIDTH,
    PORTS,
    SSB_FREQUENCY_OFFSET,
    SYNC_BLOCKS,
    SYNC_CASE,
    SYNC_SAMPLE_RATE,
    SYNC_SCS,
    host_empty,
)
from profiling_tools import (
    Setup,
    build_raw,
    build_setup,
    oaresample_kws,
    select_backend,
    sync_perf_counter,
)

import striqt.sensor as ss
import striqt.waveform as sw
from striqt.analysis.lib import register
from striqt.analysis.measurements import power
from striqt.sensor.lib.sources import buffers

pytestmark = pytest.mark.benchmark(group='signal_path', timer=sync_perf_counter)


@pytest.fixture(scope='module')
def namespace(request: pytest.FixtureRequest) -> ModuleType:
    """the array namespace of ``--profile-backend``"""
    return select_backend(request.config.option.profile_backend)[0]


@pytest.fixture(scope='module')
def setup(request: pytest.FixtureRequest, namespace: ModuleType) -> Setup:
    """the ADA specs for ``--profile-duration``, without the signal trigger"""
    opts = request.config.option
    return build_setup(opts.profile_duration, opts.profile_backend, False)


@pytest.fixture(scope='module')
def raw(setup: Setup, namespace: ModuleType) -> ss.specs.AcquiredIQ:
    """an acquisition of ones at the source rate, with the production overlaps"""
    return build_raw(setup, namespace)


@pytest.fixture(scope='module')
def resampled(raw: ss.specs.AcquiredIQ) -> Any:
    """the resampled record, written in place over `raw.x`"""
    raw.x[:] = 1
    return sw.oaresample(raw.x, overwrite_x=True, out=raw.x, **oaresample_kws(raw))


def record_slice(resampled: Any, capture: Any) -> Any:
    """return the view of `resampled` without the lead and tail pads."""
    record = round(capture.duration * capture.sample_rate)
    pad = (resampled.shape[1] - record) // 2
    return resampled[:, pad : pad + record]


# %% Stage table
def test_cast_iq_column_slice(profiled_benchmark, setup: Setup, namespace: ModuleType):
    capture, source = setup.capture, setup.source
    lead, tail = ss.lib.compute.get_correction_overlaps(capture, source, None)
    overlap = lead + tail
    output_count = buffers.get_read_count(capture, source, overlap=overlap)
    buffer_count = buffers.get_read_count(
        capture, source, include_holdoff=True, overlap=overlap
    )
    holdoff = buffer_count - output_count
    span = slice(holdoff, holdoff + output_count)
    buffer = host_empty((PORTS, buffer_count), np.complex64, namespace)
    buffer[:] = 0
    profiled_benchmark(lambda: buffers.cast_iq(source, buffer[:, span], output_count))


def test_oaresample_into_x(profiled_benchmark, raw: ss.specs.AcquiredIQ):
    kws = oaresample_kws(raw)

    def refill() -> None:
        raw.x[:] = 1

    profiled_benchmark(
        lambda: sw.oaresample(raw.x, overwrite_x=True, out=raw.x, **kws), setup=refill
    )


def test_stft_stage_block(profiled_benchmark, raw: ss.specs.AcquiredIQ):
    design = cast(Any, raw.resampler)
    nfft = design['nfft']
    profiled_benchmark(
        lambda: sw.stft(
            raw.x,
            fs=design['fs_sdr'],
            window=design['window'],
            nperseg=nfft,
            noverlap=nfft // 2,
            axis=1,
            truncate=True,
        )[2]
    )


def test_d2h_column_slice(
    profiled_benchmark, resampled: Any, setup: Setup, namespace: ModuleType
):
    sliced = record_slice(resampled, setup.capture)
    profiled_benchmark(lambda: np.array(sliced) if namespace is np else sliced.get())


def test_get_5g_ssb_spans(profiled_benchmark, resampled: Any, setup: Setup):
    sliced = record_slice(resampled, setup.capture)
    params = sw.comms_5gnr.pss_params(
        sample_rate=SYNC_SAMPLE_RATE,
        subcarrier_spacing=SYNC_SCS,
        symbol_indexes=SYNC_CASE,
    )
    profiled_benchmark(
        lambda: sw.comms_5gnr.get_5g_ssb_spans(
            sliced,
            params=params,
            fs_in=setup.capture.sample_rate,
            frequency_offset=SSB_FREQUENCY_OFFSET,
        )
    )


@pytest.mark.parametrize('sequence', ['pss', 'sss'])
def test_correlate_sync_spans(profiled_benchmark, namespace: ModuleType, sequence: str):
    xp = namespace
    if sequence == 'pss':
        params = sw.comms_5gnr.pss_params(
            sample_rate=SYNC_SAMPLE_RATE,
            subcarrier_spacing=SYNC_SCS,
            symbol_indexes=SYNC_CASE,
        )
        templates = sw.comms_5gnr.pss_5g_nr(SYNC_SAMPLE_RATE, SYNC_SCS, xp=xp)
    else:
        params = sw.comms_5gnr.sss_params(
            sample_rate=SYNC_SAMPLE_RATE,
            subcarrier_spacing=SYNC_SCS,
            symbol_indexes=SYNC_CASE,
        )
        templates = sw.comms_5gnr.sss_5g_nr(SYNC_SAMPLE_RATE, SYNC_SCS, xp=xp)
        templates = templates[:DEFAULT_SSS_CELLS]
    rng = np.random.default_rng(0)
    shape = (PORTS, SYNC_BLOCKS, params.corr_size)
    spans = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    spans = xp.asarray(spans.astype('complex64'))
    profiled_benchmark(
        lambda: sw.comms_5gnr.correlate_sync_spans(spans, templates, params=params)
    )


def test_histogram_ravel(profiled_benchmark, setup: Setup, namespace: ModuleType):
    xp = namespace
    capture = setup.capture
    nperseg = round(capture.sample_rate / FREQUENCY_RESOLUTION)
    hop = round(nperseg * (1 - FRACTIONAL_OVERLAP))
    frames = math.floor(capture.duration * capture.sample_rate / hop)
    bins = round(capture.analysis_bandwidth / INTEGRATION_BANDWIDTH)
    spg = xp.asarray(
        np.random
        .default_rng(0)
        .uniform(-120, -60, (PORTS, frames, bins))
        .astype('float32')
    )
    edges = power.make_power_histogram_bin_edges(**HISTOGRAM, xp=xp)
    profiled_benchmark(lambda: xp.histogram(spg[0].ravel(), edges)[0])


# %% Layer table
LAYERS = (
    'refill raw.x',
    'resample stage',
    'aligned stage',
    'body on the stage',
    'registry call, stages memoized',
    'registry call, cold',
)


@pytest.fixture(scope='module')
def layers(
    request: pytest.FixtureRequest, namespace: ModuleType
) -> dict[str, tuple[Callable[[], Any], Callable[[], None] | None]]:
    """the timed call and the untimed setup of each row of `LAYERS`, for
    `channel_power_time_series` on the ADA acquisition conditioned with the
    ``cellular_5g_pss_sync`` trigger"""
    opts = request.config.option
    setup = build_setup(opts.profile_duration, opts.profile_backend, True)
    raw = build_raw(setup, namespace)
    name = 'channel_power_time_series'
    spec = getattr(setup.analysis, name)
    info = register.registry.measurements[type(spec)]
    kws = setup.analysis.to_dict()[name]
    capture = setup.capture

    def refill() -> None:
        raw.x[:] = 1

    def conditioned() -> Any:
        refill()
        return ss.lib.compute.attach_corrections(
            raw, signal_trigger=setup.trigger, overwrite_x=True
        )

    # the preprocessor holds the acquisition weakly, so each fresh acquisition stays
    # bound to a local, or to `pending`, for the duration of the call
    def resample_stage() -> Any:
        fresh = conditioned()
        return fresh.preprocess(prefer_filtered=False, prefer_aligned=False)

    def registry_cold() -> Any:
        fresh = conditioned()
        return info.func(iq=fresh, capture=capture, as_xarray=False, **kws)

    pending: list[Any] = []

    def prepare_aligned() -> None:
        fresh = conditioned()
        fresh.preprocess(prefer_filtered=False, prefer_aligned=False)
        pending[:] = [fresh]

    def aligned_stage() -> Any:
        return pending[0].preprocess(prefer_filtered=True, prefer_aligned=True)

    iq = conditioned()
    iq.preprocess(prefer_filtered=False, prefer_aligned=False)
    x = iq.preprocess(prefer_filtered=True, prefer_aligned=True)

    return {
        'refill raw.x': (refill, None),
        'resample stage': (resample_stage, None),
        'aligned stage': (aligned_stage, prepare_aligned),
        'body on the stage': (
            lambda: power.evaluate_channel_power_time_series(x, capture, spec),
            None,
        ),
        'registry call, stages memoized': (
            lambda: info.func(iq=iq, capture=capture, as_xarray=False, **kws),
            None,
        ),
        'registry call, cold': (registry_cold, None),
    }


@pytest.mark.parametrize('layer', LAYERS)
def test_channel_power_layer(profiled_benchmark, layers, layer: str):
    func, prepare = layers[layer]
    profiled_benchmark(func, setup=prepare)
