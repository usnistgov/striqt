"""striqt.sensor.lib.compute.analyze: packaging around the conditioning of AcquiredIQ
and the measurement registry, trigger selection, and the warmup decision
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import numpy as np
import pytest
import xarray as xr
from numeric_checks import to_numpy
from sweep_strategies import (
    SOURCE,
    as_sweep,
    make_cellular_capture,
    make_cellular_sweep,
)
from synthetic_sources import (
    ANALYSIS,
    IQ_ONLY,
    FakeTrigger,
    acquire_corrected,
    filtered,
    preset_sweep,
    tone_captures,
)

import striqt.analysis as sa
import striqt.sensor as ss
import striqt.waveform as sw
from striqt.sensor.lib import compute

(CAPTURE,) = tone_captures((1e6,))
SWEEP = preset_sweep('single_tone', (CAPTURE,), analysis=IQ_ONLY)

PSS = ss.specs.BuiltinAnalyses.from_dict({
    'cellular_5g_pss_sync': {'subcarrier_spacing': 30e3}
})
PSS_BUNDLE = ss.specs.BuiltinTriggers(cellular_5g_pss_sync=PSS.cellular_5g_pss_sync)


def options(**kws):
    kws = {'sweep_spec': SWEEP, 'extra_attrs': {}, **kws}
    return compute.EvaluationOptions(**kws)


@pytest.fixture(scope='module')
def stages():
    return acquire_corrected('single_tone', CAPTURE, analysis=IQ_ONLY)


def fresh_raw(stages):
    """return a copy of the raw acquisition of `stages` with `sweep_index` set to 0"""
    return dataclasses.replace(
        stages.raw,
        x=stages.raw.x.copy(),
        info=stages.raw.info.replace(sweep_index=0),
    )


# %% analyze


@pytest.mark.parametrize(
    'as_xarray, container',
    [('delayed', compute.DelayedDataset), (True, xr.Dataset)],
    ids=['delayed', 'dataset'],
)
def test_analyze_result_matches_the_filtered_selection(stages, as_xarray, container):
    result = compute.analyze(fresh_raw(stages), options(as_xarray=as_xarray))
    assert isinstance(result, container)
    ds = result if as_xarray is True else compute.from_delayed(result)
    assert np.array_equal(ds.iq_waveform.values, filtered(stages.corrected))


def test_analyze_carries_the_pending_peripheral_read(stages):
    future: Future = Future()
    iq = dataclasses.replace(
        fresh_raw(stages), pending_extra_data=ss.specs.PendingExtraData(future, {})
    )
    result = compute.analyze(iq, options(as_xarray='delayed'))
    assert result.pending_extra_data is iq.pending_extra_data


def test_as_xarray_false_returns_the_delayed_arrays(stages):
    """the values are `DelayedDataArray` results keyed by measurement name"""
    result = compute.analyze(fresh_raw(stages), options(as_xarray=False))
    assert isinstance(result, dict)
    assert set(result) == {'iq_waveform'}
    assert isinstance(result['iq_waveform'], sa.dataarrays.DelayedDataArray)


def test_analyze_rejects_a_bare_capture(stages):
    iq = dataclasses.replace(fresh_raw(stages), capture=sa.specs.Capture())
    with pytest.raises(TypeError, match='SensorCapture'):
        compute.analyze(iq, options(as_xarray=True))


# %% analyze: select_analysis

FULL_SWEEP = preset_sweep('single_tone', (CAPTURE,), analysis=ANALYSIS)

# the correlator requires whole 10 ms frames. The 20 MHz channel has a minimum sample
# rate of 26.88 MS/s (896 x 30 kHz)
PSS_SWEEP = as_sweep(
    make_cellular_sweep(
        captures=(
            make_cellular_capture(
                duration=10e-3,
                sample_rate=26.88e6,
                analysis_bandwidth=20e6,
                ssb_frequency_offset=0,
            ),
        ),
        source=SOURCE.replace(signal_trigger='cellular_5g_pss_sync'),
        analysis=sa.specs.Cellular5GNRAnalysis(
            iq_waveform=sa.specs.IQWaveform(),
            cellular_5g_pss_sync=sa.specs.Cellular5GNRSSBSyncSettings(),
        ),
    )
)


def delayed_options(**kws: Any) -> compute.EvaluationOptions:
    return options(as_xarray='delayed', **kws)


def keep(*names: str) -> Callable:
    """return a `select_analysis` hook that keeps only the measurements in `names`"""
    return lambda capture, analysis: sa.specs.helpers.narrow_analysis_group(
        analysis, names
    )


def zero_lags(
    self,
    iq: sw.typing.Array | sa.AcquiredIQ,
    capture: sa.specs.Capture,
    radio: sa.specs.RadioContext | None = None,
) -> sw.typing.Array:
    """return a zero lag for every port, in place of `sa.Trigger.__call__`"""
    x = iq.preprocess(prefer_aligned=False) if isinstance(iq, sa.AcquiredIQ) else iq
    return sw.array_namespace(x).zeros(x.shape[0], dtype='float64')


def test_select_analysis_evaluates_only_the_returned_group(stages):
    full = compute.analyze(fresh_raw(stages), delayed_options(sweep_spec=FULL_SWEEP))
    narrowed = compute.analyze(
        fresh_raw(stages),
        delayed_options(sweep_spec=FULL_SWEEP, select_analysis=keep('iq_waveform')),
    )
    assert set(full.delayed) == set(ANALYSIS.to_dict())
    assert set(narrowed.delayed) == {'iq_waveform'}
    assert np.array_equal(
        compute.from_delayed(narrowed).iq_waveform.values,
        compute.from_delayed(full).iq_waveform.values,
    )


@pytest.mark.parametrize('kept', ['iq_waveform', 'power_spectral_density'])
def test_select_analysis_receives_the_analysis_of_the_sweep(stages, kept):
    received = []

    def hook(capture, analysis):
        received.append((capture, analysis))
        return sa.specs.helpers.narrow_analysis_group(analysis, [kept])

    iq = fresh_raw(stages)
    result = compute.analyze(
        iq, delayed_options(sweep_spec=FULL_SWEEP, select_analysis=hook)
    )

    ((capture, group),) = received
    assert capture is iq.capture
    assert group is FULL_SWEEP.analysis
    assert set(result.delayed) == {kept}
    assert result.delayed[kept].spec == getattr(group, kept)


@pytest.mark.parametrize(
    'returned',
    [ss.specs.BuiltinTriggers(), {'iq_waveform': {}}],
    ids=['other_group_type', 'dict'],
)
def test_select_analysis_must_return_the_group_type_of_the_sweep(stages, returned):
    opts = delayed_options(sweep_spec=FULL_SWEEP, select_analysis=lambda c, a: returned)
    with pytest.raises(TypeError, match=type(returned).__name__):
        compute.analyze(fresh_raw(stages), opts)


@pytest.mark.parametrize('set_by_controller', [True, False])
def test_the_trigger_is_resolved_before_select_analysis_narrows(
    monkeypatch, set_by_controller
):
    """a hook that drops the trigger measurement leaves the trigger of the source in
    place for the alignment stage"""
    sweep = PSS_SWEEP
    (capture,) = sweep.captures
    raw = acquire_corrected(
        type(sweep).controller, capture, source=sweep.source, analysis=sweep.analysis
    ).raw
    assert isinstance(raw.signal_trigger, sa.Trigger)
    if not set_by_controller:
        raw = dataclasses.replace(raw, signal_trigger=None)
    monkeypatch.setattr(sa.Trigger, '__call__', zero_lags)

    analyze_module = sys.modules['striqt.sensor.lib.compute.analyze']
    attach_corrections = analyze_module.corrections.attach_corrections
    triggers = []

    def spy(iq, **kws):
        triggers.append(kws['signal_trigger'])
        return attach_corrections(iq, **kws)

    monkeypatch.setattr(analyze_module.corrections, 'attach_corrections', spy)

    result = compute.analyze(
        raw, delayed_options(sweep_spec=sweep, select_analysis=keep('iq_waveform'))
    )

    assert set(result.delayed) == {'iq_waveform'}
    (trigger,) = triggers
    assert isinstance(trigger, sa.Trigger)
    assert trigger.info.name == 'cellular_5g_pss_sync'
    assert trigger.meas_spec == sweep.analysis.cellular_5g_pss_sync


def test_analyze_passes_the_radio_context_of_the_capture_to_each_measurement():
    sweep = PSS_SWEEP
    (capture,) = sweep.captures
    raw = acquire_corrected(
        type(sweep).controller, capture, source=sweep.source, analysis=sweep.analysis
    ).raw
    context = sweep.source.radio_context(capture)
    assert type(context) is sa.specs.CellularContext
    assert raw.radio == context

    result = compute.analyze(raw, delayed_options(sweep_spec=sweep))

    assert set(result.delayed) == {'iq_waveform', 'cellular_5g_pss_sync'}
    assert [d.radio for d in result.delayed.values()] == [context, context]


def test_analyze_runs_the_trigger_of_the_acquisition(stages):
    """the source of `SWEEP` names no trigger, so the shift comes from the acquisition"""
    shift = 3
    trigger = FakeTrigger(shift / CAPTURE.sample_rate, max_lag=0)
    iq = dataclasses.replace(fresh_raw(stages), signal_trigger=trigger)
    ds = compute.analyze(iq, options(as_xarray=True))
    expected = to_numpy(filtered(stages.corrected))
    assert np.array_equal(ds.iq_waveform.values[:, :-shift], expected[:, shift:])


# %% get_trigger_from_spec

TRIGGER_CASES = {
    'no_trigger': (SOURCE, IQ_ONLY, None),
    'name_in_analysis': (
        SOURCE.replace(signal_trigger='cellular_5g_pss_sync'),
        PSS,
        'pss',
    ),
    'name_missing_from_analysis': (
        SOURCE.replace(signal_trigger='cellular_5g_pss_sync'),
        IQ_ONLY,
        ValueError,
    ),
    'name_without_analysis': (
        SOURCE.replace(signal_trigger='cellular_5g_pss_sync'),
        None,
        ValueError,
    ),
    'bundle_without_analysis': (
        SOURCE.replace(signal_trigger=PSS_BUNDLE),
        None,
        'pss',
    ),
    'bundle_with_other_analysis': (
        SOURCE.replace(signal_trigger=PSS_BUNDLE),
        IQ_ONLY,
        'pss',
    ),
}


@pytest.mark.parametrize('case', list(TRIGGER_CASES), ids=list(TRIGGER_CASES))
def test_get_trigger_from_spec(case):
    source, analysis, expected = TRIGGER_CASES[case]
    if expected is ValueError:
        with pytest.raises(ValueError):
            compute.get_trigger_from_spec(source, analysis)
    elif expected is None:
        assert compute.get_trigger_from_spec(source, analysis) is None
    else:
        trigger = compute.get_trigger_from_spec(source, analysis)
        assert isinstance(trigger, sa.Trigger)
        assert trigger.info.name == 'cellular_5g_pss_sync'
        assert trigger.meas_spec == PSS.cellular_5g_pss_sync


# %% prepare_compute

WARMUP_ENABLED = ss.specs.SweepOptions(skip_warmup=False)


@pytest.mark.parametrize(
    'skip_warmup, sweep',
    [
        (True, preset_sweep('single_tone', (CAPTURE,), options=WARMUP_ENABLED)),
        (False, preset_sweep('single_tone', (CAPTURE,), options=WARMUP_ENABLED)),
        (False, preset_sweep('single_tone', (CAPTURE,))),
    ],
    ids=['skip_argument', 'numpy_backend', 'skip_option'],
)
def test_prepare_compute_yields_once_without_a_warmup(skip_warmup, sweep):
    assert list(compute.prepare_compute(sweep, skip_warmup=skip_warmup)) == [None]


@pytest.mark.namespaces('cupy')
def test_prepare_compute_runs_a_warmup_sweep_on_cupy(array_backend):
    """the warmup is one capture through ``iterate_sweep(always_yield=True)``. The 3
    pipeline stages yield 2 placeholders and 1 result."""
    source = SOURCE.replace(array_backend=array_backend)
    sweep = preset_sweep(
        'single_tone',
        (CAPTURE,),
        analysis=ANALYSIS,
        source=source,
        options=WARMUP_ENABLED,
    )
    items = list(compute.prepare_compute(sweep, skip_warmup=False))
    assert [item is None for item in items] == [True, True, False]
    assert isinstance(items[-1], compute.DelayedDataset)
