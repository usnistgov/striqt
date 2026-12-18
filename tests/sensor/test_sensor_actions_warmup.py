"""striqt.sensor.lib.actions.warmup: the warmup sweep derived from a sweep, the
resources of a warmup run, and whether a sweep warms up at all
"""

from __future__ import annotations

import dataclasses

import pytest
from soapy_factories import MCR, soapy_capture
from sweep_strategies import (
    SOURCE,
    QuickAnalyses,
    as_sweep,
    make_calibration_sweep,
    make_cellular_capture,
    make_cellular_sweep,
    quick_binding,
)
from synthetic_sources import (
    ANALYSIS,
    CUPY_SOURCE,
    IQ_ONLY,
    NO_SINK,
    cupy_sweep,
    preset_sweep,
    scale_only,
)

import striqt.analysis as sa
import striqt.sensor as ss
from striqt.sensor.lib.actions import SweepRunner, warmup

WARMUP_ENABLED = ss.specs.SweepOptions(skip_warmup=False)
PSS_SYNC = sa.specs.Cellular5GNRAnalysis(
    cellular_5g_pss_sync=sa.specs.Cellular5GNRSSBSyncSettings()
)


# %% derive_warmup_sweep

PORT_LOOP = ss.specs.List(field='port', values=(0, 1))

WARMUP_PORTS = {
    'port_0': ((scale_only(port=0),), (), 1),
    'ports_0_1': ((scale_only(port=(0, 1)),), (), 2),
    'port_1_only': ((scale_only(port=1),), (), 2),
    'port_loop': ((scale_only(port=0),), (PORT_LOOP,), 2),
}


@pytest.mark.parametrize('case', list(WARMUP_PORTS), ids=list(WARMUP_PORTS))
def test_warmup_source_has_enough_rx_ports(case):
    """the warmup source has max(port) + 1 ports over every port a capture or a
    port loop names. Port numbers index the ports of the receiver from 0."""
    captures, loops, num_rx_ports = WARMUP_PORTS[case]
    warm = warmup.derive_warmup_sweep(cupy_sweep(captures, loops=loops))
    assert isinstance(warm.source, ss.specs.NoSource)
    assert warm.source.num_rx_ports == num_rx_ports


GAIN_LOOP = ss.specs.List(field='gain', values=(-10, 0))


def test_warmup_sweep_keeps_one_capture_of_each_shape():
    """keep the first capture of each `duration`, across a loop over `gain`"""
    durations = (10e-3, 20e-3, 10e-3)
    captures = tuple(make_cellular_capture(duration=d) for d in durations)
    spec = make_cellular_sweep(captures=captures, loops=(GAIN_LOOP,), analysis=PSS_SYNC)
    warm = warmup.derive_warmup_sweep(as_sweep(spec))
    assert warm.loops == ()
    assert [c.duration for c in warm.captures] == [10e-3, 20e-3]
    assert [c.gain for c in warm.captures] == [-10, -10]
    assert type(warm.captures[0]) is type(captures[0])


def test_warmup_sweep_keeps_at_most_max_shapes_captures(caplog):
    captures = tuple(scale_only(frequency_offset=f) for f in (1e6, 2e6, 3e6))
    with caplog.at_level('INFO', logger='sweep'):
        warm = warmup.derive_warmup_sweep(cupy_sweep(captures), max_shapes=2)
    assert warm.captures == captures[:2]
    assert [(r.name, r.levelname) for r in caplog.records] == [('striqt.sweep', 'INFO')]


def test_warmup_sweep_preserves_analysis_and_trigger_and_nulls_the_sink_path():
    sink = ss.specs.ZarrSink(path='somewhere.zarr')
    sweep = as_sweep(
        make_cellular_sweep(
            # the correlator needs whole 10 ms frames
            captures=(make_cellular_capture(duration=10e-3),),
            analysis=PSS_SYNC,
            source=CUPY_SOURCE.replace(signal_trigger='cellular_5g_pss_sync'),
            sink=sink,
        )
    )
    warm = warmup.derive_warmup_sweep(sweep)
    assert warm.analysis == sweep.analysis
    assert warm.analysis.cellular_5g_pss_sync is not None
    assert warm.sink == sink.replace(path=None)
    assert warm.source.signal_trigger == 'cellular_5g_pss_sync'
    assert warm.source.master_clock_rate == SOURCE.master_clock_rate
    assert warm.implementation.source_cls is ss.sources.NoSource


# the fields of `specs.Source` not copied by `derive_warmup_sweep`
WARMUP_SOURCE_OVERRIDES = {'trigger_strobe', 'bursts'}


def test_warmup_source_copies_the_fields_of_the_source():
    """check each `specs.Source` field outside `WARMUP_SOURCE_OVERRIDES`"""
    source = SOURCE.replace(
        array_backend='cupy',
        signal_trigger='cellular_5g_pss_sync',
        trigger_strobe=20e-3,
        bursts=ss.specs.BurstOptions(buffers=10, on_gap='except', trigger_on='all'),
    )
    spec = make_cellular_sweep(
        captures=(make_cellular_capture(duration=10e-3),),
        analysis=PSS_SYNC,
        source=source,
        options=ss.specs.SweepOptions(reuse_iq=True, skip_warmup=False),
    )
    sweep = as_sweep(spec)
    warm = warmup.derive_warmup_sweep(sweep)

    for name in set(ss.specs.Source.model_fields) - WARMUP_SOURCE_OVERRIDES:
        assert getattr(warm.source, name) == getattr(sweep.source, name), name
    assert warm.source.transport_dtype == sweep.source.transport_dtype == 'complex64'
    assert warm.source.trigger_strobe is None
    assert warm.source.bursts == sweep.source.bursts
    assert warm.options == sweep.options.replace(skip_warmup=True)


@pytest.mark.parametrize(
    'burst, buffers, expected', [(1, 1, (1, 1)), (5, 1, (2, 2)), (5, 10, (2, 10))]
)
def test_warmup_capture_has_at_most_2_burst_segments(burst, buffers, expected):
    source = CUPY_SOURCE.replace(bursts=ss.specs.BurstOptions(buffers=buffers))
    sweep = cupy_sweep((scale_only(burst=burst),)).replace(source=source)
    warm = warmup.derive_warmup_sweep(sweep)
    assert (warm.captures[0].burst, warm.source.bursts.buffers) == expected


def test_warmup_capture_has_the_largest_burst_of_its_shape():
    """check a loop over `burst` with the value 1 before the value 3"""
    loop = ss.specs.List(field='burst', values=(1, 3))
    warm = warmup.derive_warmup_sweep(cupy_sweep((scale_only(),), loops=(loop,)))
    assert [c.burst for c in warm.captures] == [2]


def test_one_warmup_binding_per_origin():
    a = warmup.warmup_binding(ss.bindings.single_tone)
    assert a is warmup.warmup_binding(ss.bindings.single_tone)
    assert a is not warmup.warmup_binding(ss.bindings.noise)
    assert a.implementation.action_cls.__name__ not in ss.lib.bindings.registry


def test_warmup_binding_and_sweep_keep_the_analysis_group(isolated_bindings):
    assert warmup.warmup_binding(quick_binding()).schema.analysis is QuickAnalyses

    origin = ss.bindings.single_tone
    ctrl = ss.bindings.bind_action(
        'quick_registered',
        origin.implementation,
        dataclasses.replace(origin.schema, analysis=QuickAnalyses),
    )
    analysis = QuickAnalyses.from_dict({
        'channel_power_time_series': {'detector_period': 1e-4}
    })
    sweep = ctrl.implementation.action_cls(
        source=SOURCE, captures=(scale_only(),), analysis=analysis
    )
    warm = warmup.derive_warmup_sweep(sweep)
    assert type(warm).schema.analysis is QuickAnalyses
    assert type(warm.analysis) is QuickAnalyses
    assert warm.analysis == analysis


# %% warmup_sweep_for

# test_sensor_compute_gpu.py covers the GPU condition. These rows are the
# `skip_warmup` option, set directly and by the sweep a calibration builds
NO_WARMUP = {
    'skip_option': cupy_sweep(
        (scale_only(),),
        analysis=ANALYSIS,
        options=ss.specs.SweepOptions(skip_warmup=True),
    ),
    'calibration': make_calibration_sweep(),
}


@pytest.mark.parametrize('case', list(NO_WARMUP), ids=list(NO_WARMUP))
def test_warmup_sweep_is_none_under_skip_warmup(case):
    spec = NO_WARMUP[case]
    assert warmup.warmup_sweep_for(as_sweep(spec)) is None


def test_warmup_sweep_derives_from_a_cellular_sweep():
    spec = make_cellular_sweep(
        captures=(make_cellular_capture(duration=10e-3),),
        analysis=PSS_SYNC,
        source=CUPY_SOURCE,
        options=WARMUP_ENABLED,
    )
    sweep = as_sweep(spec)
    warm = warmup.warmup_sweep_for(sweep)
    assert isinstance(warm, ss.specs.Sweep)
    assert warm.analysis == sweep.analysis
    (capture,) = warm.captures
    context = warm.source.radio_context(capture)
    assert context == sweep.source.radio_context(sweep.captures[0])
    assert isinstance(context, sa.specs.CellularContext)


def test_a_warmup_has_no_warmup():
    warm = warmup.derive_warmup_sweep(
        cupy_sweep((scale_only(),), analysis=ANALYSIS, options=WARMUP_ENABLED)
    )
    assert warmup.warmup_sweep_for(warm) is None


# %% open_warmup_resources


def run_warmup(warm, origin=None):
    """return the yields of a `SweepRunner` over the warmup sweep `warm`"""
    runner = SweepRunner(warm)
    res = warmup.open_warmup_resources(runner, origin=origin)
    with res['source']:
        return list(runner.iterate(res, always_yield=True))


def test_warmup_runs_a_sweep_with_a_named_signal_trigger(isolated_lookup):
    """run the warmup of a sweep with a string `signal_trigger` to a dataset"""
    spec = make_cellular_sweep(
        # the correlator needs whole 10 ms frames
        captures=(make_cellular_capture(duration=10e-3),),
        analysis=PSS_SYNC,
        source=SOURCE.replace(signal_trigger='cellular_5g_pss_sync'),
    )
    items = run_warmup(warmup.derive_warmup_sweep(as_sweep(spec)))
    assert isinstance(items[-1], ss.lib.compute.DelayedDataset)


def test_warmup_runs_the_post_acquire_of_the_source_class(isolated_lookup):
    sweep_cls = ss.bindings.air7201b.implementation.action_cls
    sweep = sweep_cls(
        source=sweep_cls.schema.source(
            master_clock_rate=MCR,
            array_backend='numpy',
            adc_overload_limit=-1,
            transport_dtype='int16',
        ),
        captures=(soapy_capture(port=(0, 1)),),
        analysis=IQ_ONLY,
        sink=NO_SINK,
    )
    items = run_warmup(warmup.derive_warmup_sweep(sweep), origin=sweep)

    headroom = items[-1].extra_data['adc_headroom']
    assert headroom.dtype == 'int8'
    assert headroom.shape == (2,)


def test_warmup_without_an_origin_has_no_post_acquire(isolated_lookup):
    warm = warmup.derive_warmup_sweep(preset_sweep('single_tone', (scale_only(),)))
    assert run_warmup(warm)[-1].extra_data == {}


def test_warmup_yields_2_segments_of_each_capture_shape(isolated_lookup):
    bursts = ss.specs.BurstOptions(buffers=1, on_gap='except')
    captures = tuple(scale_only(sample_rate=fs, burst=5) for fs in (15.36e6, 7.68e6))
    sweep = preset_sweep('single_tone', captures, source=SOURCE.replace(bursts=bursts))
    items = run_warmup(warmup.derive_warmup_sweep(sweep))
    datasets = [item for item in items if item is not None]
    assert [d.capture.sample_rate for d in datasets] == [15.36e6] * 2 + [7.68e6] * 2


def test_open_binds_the_warmup_implementation_classes(isolated_lookup):
    warm = warmup.derive_warmup_sweep(preset_sweep('single_tone', (scale_only(),)))
    runner = SweepRunner(warm)
    res = warmup.open_warmup_resources(runner)
    with res['source']:
        assert type(res['source']) is ss.bindings.warmup
        assert isinstance(res['source'].backend, ss.sources.NoSource)
        assert isinstance(res['peripherals'], ss.peripherals.NoPeripherals)
        assert isinstance(res['sink'], ss.sinks.NoSink)
        assert res['sweep_spec'] is warm
        assert res['action_spec'] is warm
        assert res['runner'] is runner
        assert res['calibration'] is None
