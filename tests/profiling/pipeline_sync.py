#!/usr/bin/env python3
"""Run the sweep pipeline end to end on a synthetic source, time each run, and compare
the results of the runs bit for bit.

The sweep is the production path: `open_resources` and `iterate_sweep` over the
``single_tone`` function-generator source with the acquisition thread, the analysis in
the foreground thread, and the sink in the thread pool. The sink is `NoSink` by
default; ``--sink zarr`` writes each run through the production `ZarrCaptureSink` into
a directory store under ``--workdir``, which loads the sink thread with the dataset
assembly, compression, and file writes of a sweep. The captures are the ADA 3750 MHz
cellular capture (`profiling_tools.CAPTURE`) with the ``cellular`` analysis
(`profiling_tools.ANALYSIS`), with a tone at a distinct frequency in each capture, so
a result read from a stale or half-copied receive buffer differs from the result of
the right capture. ``--buffers`` and ``--burst`` exercise the 2-deep pinned receive
buffer pair and the burst re-read that `cast_iq` synchronizes against.

Usage:
    pixi run -e cupy python tests/profiling/pipeline_sync.py
    pixi run -e cupy python tests/profiling/pipeline_sync.py --buffers 2 --burst 4 --repeat 20
    pixi run -e cupy python tests/profiling/pipeline_sync.py --no-trigger --captures 8
    pixi run -e cupy python tests/profiling/pipeline_sync.py --sink zarr --captures 8 --repeat 5
    pixi run -e test39 python tests/profiling/pipeline_sync.py --backend numpy --captures 2 --duration 0.02
    nsys profile -t cuda,nvtx,osrt -o pipeline pixi run -e cupy python tests/profiling/pipeline_sync.py --captures 4 --repeat 1

Run with a separate cache directory beside a test session or another striqt script
(``STRIQT_CACHE_DIR=$(mktemp -d)``): two processes sharing the window shelf corrupt it on
macOS Python 3.9.

Reading the output:
    One row per sweep run after one untimed warmup run. ``ms/capture`` is the time of
    `iterate_sweep` over all captures divided by the capture count. ``x dur`` is that
    time over the capture duration; the pipeline keeps up with acquisition below 1.
    ``pool MB`` is the growth of the cupy memory pool over the run; the pool is never
    freed, so the growth of the first run is its high-water mark. ``RSS MB`` is the
    resident set of the process after the run and a garbage collection. A rise in
    ``RSS MB`` from run to run is a host-side leak; ``--keep-open`` runs every
    repetition on one set of open resources to tell a leak per `open_resources` from
    one per capture. The synthetic source then continues the sample index across
    runs, so the results of those runs are not compared. ``mismatch`` lists the data
    variables of any capture that differ from the first run, with the capture index
    and the largest difference, or ``-``. The kernels are the same in every run, so a
    mismatch is nondeterminism in the pipeline. The breakdown table is the `stage`
    time of each measurement per capture, summed from the per-capture timing records
    of `iterate_captures`; the time of a measurement ends at the device copy of the
    result. The exit status is 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import logging
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal, Optional, cast

import numpy as np
from profiling_tools import (
    ANALYSIS,
    CAPTURE,
    StageTimesCollector,
    attach_stage_times_collector,
    device_synchronize,
    pool_total_bytes,
    rss_bytes,
    select_backend,
)

import striqt.analysis as sa
import striqt.sensor as ss

MASTER_CLOCK_RATE = 125e6
TONE_OFFSET_START = -30e6
TONE_OFFSET_STEP = 7e6


# %% The sweep
class ToneCellCapture(ss.specs.CellCapture):
    """a `CellCapture` with the tone fields read by `SingleToneSource`."""

    frequency_offset: ss.specs.types.FrequencyOffset = 0
    snr: Optional[ss.specs.types.SNR] = None


TONE_CELL = ss.bindings.bind_action(
    'tone_cell',
    ss.bindings.Implementation(source_cls=ss.sources.SingleToneSource),
    ss.bindings.Schema(
        source=ss.specs.FunctionSource,
        init_like=ss.specs.FunctionSource,
        capture=ToneCellCapture,
        arm_like=ToneCellCapture,
        peripherals=ss.specs.NoPeripherals,
    ),
    module=__name__,
)


def capture_fields(duration: float) -> dict[str, Any]:
    """return the fields of the ADA capture, with `duration` replaced."""
    return {**CAPTURE, 'duration': duration}


def build_sweep(
    captures: int,
    duration: float,
    backend: Literal['numpy', 'cupy'],
    trigger: bool,
    buffers: int,
    burst: int,
) -> Any:
    binding = TONE_CELL
    source = ss.specs.FunctionSource(
        master_clock_rate=MASTER_CLOCK_RATE,
        num_rx_ports=2,
        array_backend=backend,
        signal_trigger='cellular_5g_pss_sync' if trigger else None,
        trigger_strobe=20e-3 if trigger else None,
        bursts=ss.specs.BurstOptions(buffers=buffers),
    )
    fields = capture_fields(duration)
    specs = tuple(
        binding.schema.capture(
            **fields,
            frequency_offset=TONE_OFFSET_START + TONE_OFFSET_STEP * i,
            snr=None,
            burst=burst,
        )
        for i in range(captures)
    )
    analysis = ss.specs.BundledAnalysis.from_dict(ANALYSIS)
    sweep_cls = cast(Any, binding.implementation.action_cls)
    return sweep_cls(
        source=source,
        captures=specs,
        loops=(),
        analysis=analysis,
        sink=ss.specs.ZarrSink(path=None),
    )


# %% One run
@dataclasses.dataclass
class Run:
    wall_s: float
    """the time of `iterate_sweep` over every capture"""
    capture_count: int
    """the datasets delivered"""
    pool_growth_bytes: int
    """the growth of the cupy memory pool over the run"""
    rss_bytes: int
    """the resident set of the process after the run and a garbage collection"""
    stage_s: dict[str, float]
    """the summed time (in s) of each stage over the run"""
    mismatches: list[str] = dataclasses.field(default_factory=list)
    """the variables that differ from the reference, with capture index and difference"""


def make_sink(sweep: Any, store_path: Path | None) -> Any:
    """return the sink of one run, not yet entered.

    Args:
        sweep: the sweep the resources were opened for
        store_path: the directory store that a `ZarrCaptureSink` writes; None selects
            `NoSink`
    """
    if store_path is None:
        return ss.sinks.NoSink(sweep)
    spec = ss.specs.ZarrSink(path=str(store_path), store='directory')
    # the sink reads the source id from the lookup, so the resources must be open
    return ss.sinks.ZarrCaptureSink(sweep.replace(sink=spec))


def run_sweep(
    sweep: Any,
    collector: StageTimesCollector,
    resources: Any = None,
    store_path: Path | None = None,
) -> tuple[Run, list]:
    """run `sweep` once and return the timing and the datasets.

    `resources` are open resources to run on; None opens and closes a set for the run.
    `store_path` selects the sink as in `make_sink`; the timed region includes the
    sink's close, which writes the rows still queued.
    """
    collector.times.clear()
    pool_before = pool_total_bytes()
    datasets = []
    if resources is None:
        opened: Any = ss.open_resources(sweep, None)
    else:
        opened = contextlib.nullcontext(resources)
    with opened as res:
        sink = make_sink(sweep, store_path)
        device_synchronize()
        collector.enabled = True
        t0 = time.perf_counter()
        with sa.util.stage('sweep'), sink:
            results = ss.iterate_sweep(res, sink=sink)
            for dd in results:
                if isinstance(dd, ss.lib.compute.DelayedDataset):
                    datasets.append(ss.lib.compute.from_delayed(dd))
                elif dd is not None:
                    datasets.append(dd)
            device_synchronize()
        wall = time.perf_counter() - t0
        collector.enabled = False
    gc.collect()
    run = Run(
        wall_s=wall,
        capture_count=len(datasets),
        pool_growth_bytes=pool_total_bytes() - pool_before,
        rss_bytes=rss_bytes(),
        stage_s=dict(collector.times),
    )
    return run, datasets


def compare(reference: list, datasets: list) -> list[str]:
    """return one entry per data variable of a capture that differs from `reference`."""
    bad = []
    if len(datasets) != len(reference):
        return [f'{len(datasets)} datasets, reference {len(reference)}']
    for index, (ref, got) in enumerate(zip(reference, datasets)):
        for name in ref.data_vars:
            a = np.asarray(ref[name].values)
            b = np.asarray(got[name].values)
            if a.shape != b.shape:
                bad.append(f'{index}:{name}(shape)')
            elif not np.array_equal(a, b, equal_nan=True):
                diff = np.nanmax(
                    np.abs(a.astype(np.complex128) - b.astype(np.complex128))
                )
                bad.append(f'{index}:{name}({diff:.3g})')
    return bad


# %% Reporting
def print_header() -> None:
    print(
        f'\n{"run":>4} {"ms/capture":>11} {"x dur":>6} {"pool MB":>8} '
        f'{"RSS MB":>7}  mismatch'
    )


def print_run(run: Run, index: int, duration: float) -> None:
    per_capture = run.wall_s / max(run.capture_count, 1)
    bad = ', '.join(run.mismatches[:6])
    if len(run.mismatches) > 6:
        bad += f', ... ({len(run.mismatches)} total)'
    print(
        f'{index:4d} {per_capture * 1e3:11.1f} {per_capture / duration:6.2f} '
        f'{run.pool_growth_bytes / 2**20:8.0f} {run.rss_bytes / 2**20:7.0f}  {bad or "-"}',
        flush=True,
    )


def print_breakdown(runs: list[Run], names: list[str]) -> None:
    print('\nstage time per capture (ms), mean over the timed runs')
    print(f'{"measurement":<36} {"ms":>11}')
    for name in names:
        per = [r.stage_s.get(name, 0.0) / max(r.capture_count, 1) for r in runs]
        cell = f'{statistics.mean(per) * 1e3:11.2f}' if per else f'{"-":>11}'
        print(f'{name:<36} {cell}')


def quiet_sweep_loggers() -> None:
    """show only warnings of the sweep loggers on the screen."""
    sa.util.show_messages(
        logging.WARNING, logger_names=('sweep', 'source', 'sink', 'periph')
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--backend', choices=('cupy', 'numpy'), default='cupy')
    parser.add_argument('--captures', type=int, default=4)
    parser.add_argument('--duration', type=float, default=CAPTURE['duration'])
    parser.add_argument('--buffers', type=int, default=1)
    parser.add_argument('--burst', type=int, default=1)
    parser.add_argument('--no-trigger', action='store_true')
    parser.add_argument('--repeat', type=int, default=3, help='timed runs compared')
    parser.add_argument(
        '--keep-open',
        action='store_true',
        help='open the resources once for every run instead of once per run',
    )
    parser.add_argument(
        '--sink',
        choices=('none', 'zarr'),
        default='none',
        help='none: NoSink; zarr: the production ZarrCaptureSink into a directory store',
    )
    parser.add_argument(
        '--workdir',
        type=Path,
        default=None,
        help='directory for the --sink zarr stores (default: a new temporary directory)',
    )
    args = parser.parse_args()

    select_backend(args.backend)
    trigger = not args.no_trigger
    backend = cast("Literal['numpy', 'cupy']", args.backend)
    sample_rate = float(cast(float, CAPTURE['sample_rate']))
    sweep = build_sweep(
        args.captures, args.duration, backend, trigger, args.buffers, args.burst
    )
    print(
        f'{args.captures} captures of {args.duration} s at '
        f'{sample_rate / 1e6:g} MS/s, 2 ports, trigger {trigger}, '
        f'buffers {args.buffers}, burst {args.burst}'
    )
    workdir: Path | None = None
    if args.sink == 'zarr':
        workdir = args.workdir or Path(tempfile.mkdtemp(prefix='pipeline-sync-'))
        workdir.mkdir(parents=True, exist_ok=True)
        print(f'sink: ZarrCaptureSink, directory stores under {workdir}')

    def store_path(name: str) -> Path | None:
        return None if workdir is None else workdir / f'{name}.zarr'

    quiet_sweep_loggers()
    collector = attach_stage_times_collector()
    sa.util.enable_nvtx(args.backend == 'cupy')

    # the warmup run compiles the kernels, designs the windows, and fills the caches
    run_sweep(sweep, collector, store_path=store_path('warmup'))

    print_header()
    runs: list[Run] = []
    reference: list | None = None
    failed = False
    shared: Any = ss.open_resources(sweep, None) if args.keep_open else None
    with shared if shared is not None else contextlib.nullcontext() as resources:
        for index in range(args.repeat):
            run, datasets = run_sweep(
                sweep, collector, resources, store_path(f'run-{index}')
            )
            if reference is None:
                reference = datasets
            elif args.keep_open:
                # the synthetic source continues the sample index across runs on one
                # open source, so the results of later runs differ by design
                run.mismatches = ['not compared']
            else:
                run.mismatches = compare(reference, datasets)
                failed |= bool(run.mismatches)
            runs.append(run)
            print_run(run, index, args.duration)

    names = [name for name, kws in ANALYSIS.items() if kws]
    print_breakdown(runs, names)
    if failed:
        print('\nFAIL: results differ between runs')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
