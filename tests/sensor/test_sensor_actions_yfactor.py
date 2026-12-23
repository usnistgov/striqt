"""striqt.sensor.lib.actions.yfactor: the Y-factor corrections, and the calibration
runner that derives its sweep, passes, analysis, and operator prompts from a
`ManualYFactorCalibration` spec
"""

from __future__ import annotations

import logging
import re
from fractions import Fraction
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import xarray as xr
from conftest import error_locs
from sweep_strategies import (
    GAIN_LOOP,
    INF,
    PORT_LOOP,
    SOURCE,
    T_REF,
    YFACTOR_GRID,
    QuickAnalyses,
    RecordingPrompt,
    assert_corrections_match,
    expected_yfactor,
    make_calibration_capture,
    make_calibration_runner,
    make_calibration_sweep,
    make_capture,
    make_yfactor_dataset,
    noise_diode_ports,
    quick_binding,
    yfactor_rms_power,
)

import striqt.sensor as ss
from striqt.sensor.lib.actions import yfactor

H = ss.specs.sequencing
Repeat = ss.specs.Repeat
TOGGLE = 'noise_diode_enabled'
DURATION_LOOP = ss.specs.List(field='duration', values=(1e-3, 2e-3))


# %% compute_y_factor_corrections


# the receiver model overrides passed to both the dataset and the closed form
RECEIVER_MODELS = {
    'default': {},
    'frequency_dependent_nf': {'nf_dB': {0: {1e9: 5.0, 2e9: 7.0}, 1: 8.0}},
    'infinite_bandwidth': {'grid': dict(YFACTOR_GRID, analysis_bandwidth=(40e6, INF))},
}


class TestYFactorCorrections:
    @pytest.mark.parametrize('case', list(RECEIVER_MODELS), ids=list(RECEIVER_MODELS))
    def test_recovers_the_receiver_model(self, case):
        """an infinite analysis bandwidth is evaluated at the backend sample rate"""
        model = RECEIVER_MODELS[case]
        corrections = yfactor.compute_y_factor_corrections(
            make_yfactor_dataset(**model)
        )
        assert_corrections_match(corrections, expected_yfactor(**model))

    @pytest.mark.parametrize('ambient', [294.5389, 310.0])
    def test_recovers_the_receiver_model_with_a_source_off_the_reference(self, ambient):
        corrections = yfactor.compute_y_factor_corrections(
            make_yfactor_dataset(ambient=ambient)
        )
        assert_corrections_match(corrections, expected_yfactor())
        assert corrections.attrs['ambient_temperature'] == ambient
        assert corrections.attrs['reference_temperature'] == T_REF

    def test_recovers_the_receiver_model_with_a_different_enr_at_each_port(self):
        ports = list(YFACTOR_GRID['port'])
        enr = xr.DataArray([20.87, 14.8], dims='port', coords={'port': ports})
        corrections = yfactor.compute_y_factor_corrections(
            make_yfactor_dataset(enr_dB=enr)
        )
        assert_corrections_match(corrections, expected_yfactor())

    def test_a_dataset_without_the_noise_diode_coordinates_is_rejected(self):
        ds = make_yfactor_dataset().drop_vars('noise_diode_enr')
        with pytest.raises(KeyError, match='noise_diode_enr'):
            yfactor.compute_y_factor_corrections(ds)

    def test_a_source_taken_as_290_K_reads_the_noise_figure_high(self):
        # the diode-off output power is G*k*B*(T_amb + Te), so the noise factor
        # estimated with noise_diode_ambient_temperature=T_REF is (T_amb + Te)/(T_REF + Te) times
        # the noise factor of the receiver
        ambient = 310.0
        corrections = yfactor.compute_y_factor_corrections(
            make_yfactor_dataset(ambient=ambient, diode_ambient=T_REF)
        )
        expected = expected_yfactor()
        Te = expected.temperature
        bias_dB = 10 * np.log10((ambient + Te) / (T_REF + Te))
        biased = expected.assign(noise_figure=expected.noise_figure + bias_dB)
        names = ('noise_figure', 'power_correction')
        assert_corrections_match(corrections, biased, names=names)

    def test_output_is_indexed_by_the_calibration_fields(self):
        corrections = yfactor.compute_y_factor_corrections(make_yfactor_dataset())
        assert set(corrections.dims) == set(YFACTOR_GRID)
        assert 'noise_diode_enabled' not in corrections.coords
        assert corrections.noise_figure.attrs['units'] == 'dB'
        assert corrections.power_correction.attrs['units'] == 'mW/FS'

    def test_papr_and_raw_powers(self):
        ds = make_yfactor_dataset(papr_dB=7.5)
        corrections = yfactor.compute_y_factor_corrections(ds)
        assert corrections.papr_on.values == pytest.approx(7.5)
        assert corrections.papr_off.values == pytest.approx(7.5)
        p_off = yfactor_rms_power(0.0, 5.0, 40e6, diode_on=False)
        p_on = yfactor_rms_power(0.0, 5.0, 40e6, diode_on=True)
        point = {'port': 0, 'gain': 0.0, 'center_frequency': 1e9}
        assert corrections.p_off.sel(point).item() == pytest.approx(p_off, rel=1e-9)
        assert corrections.p_on.sel(point).item() == pytest.approx(p_on, rel=1e-9)


# %% calibration_analysis


def test_explicit_detector_period_is_used():
    cal = ss.specs.ManualYFactorSpec(detector_period=Fraction(1, 4000))
    analysis = yfactor.calibration_analysis(make_calibration_sweep(calibration=cal))
    meas = analysis.channel_power_time_series
    assert meas.detector_period == Fraction(1, 4000)
    assert set(meas.power_detectors) == {'rms', 'peak'}
    assert [k for k, v in analysis.to_dict().items() if v is not None] == [
        'channel_power_time_series'
    ]


@pytest.mark.parametrize(
    'loops, period',
    [
        ((), Fraction(1, 500)),
        ((ss.specs.List(field='duration', values=(5e-3,)),), Fraction(1, 200)),
    ],
    ids=['capture', 'loop'],
)
def test_default_detector_period_is_the_one_duration(loops, period):
    """the default period is one bin per capture. A looped duration overrides the
    duration of the capture."""
    sweep = make_calibration_sweep(
        captures=(make_calibration_capture(duration=2e-3),), loops=loops
    )
    meas = yfactor.calibration_analysis(sweep).channel_power_time_series
    assert meas.detector_period == period


def test_calibration_analysis_is_the_group_of_the_binding():
    """the generated analysis is an instance of `schema.analysis`. The `check_schema`
    of the binding requires that group to declare `channel_power_time_series`."""
    cls = quick_binding(ss.specs.ManualYFactorCalibration).implementation.action_cls
    spec = cls(
        source=SOURCE,
        captures=(make_capture(),),
        ports=noise_diode_ports(),
    )
    assert type(yfactor.calibration_analysis(spec)) is QuickAnalyses
    assert type(yfactor.build_calibration_sweep(spec).analysis) is QuickAnalyses


def test_default_detector_period_needs_one_duration():
    """a duration loop with 2 values leaves no single duration, and the
    `detector_period` error is raised at construction of the spec"""
    with pytest.raises(ss.specs.ValidationError) as info:
        make_calibration_sweep(loops=(DURATION_LOOP,))
    assert error_locs(info) == [('calibration', 'detector_period')]


# %% build_calibration_sweep and validate


def test_build_sweep_is_cached_on_the_spec():
    runner = make_calibration_runner()
    assert yfactor.build_calibration_sweep(runner.spec) is runner.sweep


# %% passes and pass_sweep

PASS_CASES = {
    'port_loop': ({'loops': (PORT_LOOP, GAIN_LOOP)}, (0, 1)),
    'single_capture': ({}, (0,)),
    'explicit_ports': (
        {
            'captures': (
                make_calibration_capture(port=1),
                make_calibration_capture(port=0),
            ),
            'calibration': ss.specs.ManualYFactorSpec(implied_loops=('port',)),
        },
        (1, 0),
    ),
}


@pytest.mark.parametrize('case', list(PASS_CASES), ids=list(PASS_CASES))
def test_passes_are_port_major_with_the_diode_off_then_on(case):
    kws, ports = PASS_CASES[case]
    runner = make_calibration_runner(**kws)
    assert yfactor.calibration_ports(runner.spec) == ports
    assert yfactor.calibration_passes(runner.spec) == [
        (p, on) for p in ports for on in (False, True)
    ]


# a row is (runner keywords, loop fields of the pass, number of captures in the pass).
# `loop_captures` does not expand a `Repeat`.
PASS_SWEEPS = {
    'port_loop': (
        {'loops': (Repeat(count=2), PORT_LOOP, GAIN_LOOP)},
        [None, 'gain'],
        len(GAIN_LOOP.values),
    ),
    'explicit_ports': (PASS_CASES['explicit_ports'][0], [], 1),
}


@pytest.mark.parametrize('case', list(PASS_SWEEPS), ids=list(PASS_SWEEPS))
def test_pass_sweep_drops_the_port_loop_and_the_captures_at_other_ports(
    case: str,
) -> None:
    kws, fields, count = PASS_SWEEPS[case]
    runner = make_calibration_runner(**kws)
    sweep = yfactor.pass_sweep(runner.sweep, 1)
    assert [loop.field for loop in sweep.loops] == fields
    assert [c.port for c in H.loop_captures(sweep)] == [1] * count


# %% open_sink and calibration_fields


# a row is (runner keywords, calibration fields)
CALIBRATION_FIELDS = {
    'diode_after_port': (
        {
            'loops': (
                PORT_LOOP,
                ss.specs.List(field='sample_rate', values=(1e6, 2e6)),
                GAIN_LOOP,
            ),
            'calibration': ss.specs.ManualYFactorSpec(
                implied_loops=('center_frequency',)
            ),
        },
        ['center_frequency', 'port', TOGGLE, 'backend_sample_rate', 'gain'],
    ),
    'diode_first_without_a_port_loop': ({'loops': (GAIN_LOOP,)}, [TOGGLE, 'gain']),
}


@pytest.mark.parametrize('case', list(CALIBRATION_FIELDS), ids=list(CALIBRATION_FIELDS))
def test_calibration_fields_follow_the_implied_loops_and_the_loops(case: str) -> None:
    kws, fields = CALIBRATION_FIELDS[case]
    runner = make_calibration_runner(**kws)
    assert yfactor.calibration_fields(runner.spec, runner.sweep) == fields


def test_corrections_path_is_the_formatted_sink_path(fake_source_id):
    runner = make_calibration_runner(sink=ss.specs.Sink(path='cal-{binding}.nc'))
    fmt = ss.specs.paths.PathFormatter(runner.spec)
    assert yfactor.corrections_path(runner.sweep, None) == Path('cal-{binding}.nc')
    assert yfactor.corrections_path(runner.sweep, fmt) == Path(
        'cal-air7101b_calibration.nc'
    )


def test_corrections_path_rejects_a_null_path():
    runner = make_calibration_runner(sink=ss.specs.Sink(path=None))
    with pytest.raises(ValueError):
        yfactor.corrections_path(runner.sweep, None)


# %% operator prompts


class TestOperatorPrompts:
    def test_confirm_enr_prompts_once_for_every_port(self, scripted_input) -> None:
        scripted_input['answers'] += ['y']
        yfactor.confirm_enr({0: 20.87, 1: 14.8})
        assert len(scripted_input['prompts']) == 1

    def test_confirm_enr_reprompts_until_answered(self, scripted_input):
        scripted_input['answers'] += ['maybe', '', 'Y']
        yfactor.confirm_enr({0: 20.87})
        assert len(scripted_input['prompts']) == 3

    def test_confirm_enr_rejection_raises(self, scripted_input):
        scripted_input['answers'] += ['N']
        with pytest.raises(RuntimeError):
            yfactor.confirm_enr({0: 20.87})

    def test_switch_diode_prompts_per_pass(self, scripted_input):
        scripted_input['answers'] += ['', '', '']
        yfactor.switch_diode(0, False)
        yfactor.switch_diode(0, True)
        yfactor.switch_diode(1, True)

        # conftest.fake_sweep_runner parses this wording to switch the fake diode
        matches = [
            re.match(r'(enable|disable) noise diode at port (\d+)', prompt)
            for prompt in scripted_input['prompts']
        ]
        assert [m.groups() for m in matches if m is not None] == [
            ('disable', '0'),
            ('enable', '0'),
            ('enable', '1'),
        ]


@pytest.fixture
def no_stdin(monkeypatch):
    """fail the test if `sa.util.blocking_input` is called"""
    import striqt.analysis as sa

    def refuse(prompt=None):
        raise AssertionError(f'stdin read with prompt {prompt!r}')

    monkeypatch.setattr(sa.util, 'blocking_input', refuse)


# %% calibration_acquisition_count


RATE_LOOP = ss.specs.List(field='sample_rate', values=(1e6, 2e6))
BANDWIDTH_LOOP = ss.specs.List(field='analysis_bandwidth', values=(0.5e6, 1.5e6))

# a row is (runner keywords, acquisition count)
ACQUISITION_COUNTS = {
    # 2 values of `port`, 2 diode states, and 2 values of `gain`
    'port_loop': ({'loops': (PORT_LOOP, GAIN_LOOP)}, 2 * 2 * 2),
    # the count is 2 diode states times 3 pairs of `sample_rate` and
    # `analysis_bandwidth`, because a calibration does not acquire the capture with
    # the 1.5 MHz bandwidth at the 1 MS/s rate
    'bandwidth_above_the_sample_rate': ({'loops': (RATE_LOOP, BANDWIDTH_LOOP)}, 2 * 3),
}


@pytest.mark.parametrize('case', list(ACQUISITION_COUNTS), ids=list(ACQUISITION_COUNTS))
def test_a_calibration_acquires_each_capture_with_the_diode_off_and_on(
    case: str,
) -> None:
    kws, count = ACQUISITION_COUNTS[case]
    runner = make_calibration_runner(**kws)
    assert yfactor.calibration_acquisition_count(runner.spec) == count
    assert runner.acquisition_count() == count
    assert runner.capture_index_period() == count


# %% ManualYFactorRunner.iterate


class _RecordingSource:
    source_id = 'beef'

    def __init__(self):
        self.discards = 0

    def discard_iq(self):
        self.discards += 1


@pytest.fixture
def pipeline_calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """replace `core.iterate_captures` with a generator that yields nothing."""
    calls = []

    def fake_iterate_captures(resources, **kws):
        calls.append((resources['source'].discards, dict(kws['extra_data'])))
        yield from ()

    monkeypatch.setattr(yfactor.core, 'iterate_captures', fake_iterate_captures)
    return calls


def test_each_pass_begins_with_a_fresh_acquisition(
    pipeline_calls: list, scripted_input
) -> None:
    """the runner calls `discard_iq` before every pass and passes the diode state to
    the pipeline. With `reuse_iq` on, the controller would otherwise serve the
    diode-off IQ to the equal diode-on capture."""
    runner = make_calibration_runner(loops=(PORT_LOOP,))
    scripted_input['answers'] += ['y'] + [''] * len(
        yfactor.calibration_passes(runner.spec)
    )
    resources = {
        'source': _RecordingSource(),
        'sink': ss.sinks.NoSink,
        'format_path': None,
    }
    list(runner.iterate(resources))

    assert pipeline_calls == [
        (1, {TOGGLE: False}),
        (2, {TOGGLE: True}),
        (3, {TOGGLE: False}),
        (4, {TOGGLE: True}),
    ]


def test_iterate_prompts_through_the_callbacks_hook(pipeline_calls, no_stdin) -> None:
    runner = make_calibration_runner(loops=(PORT_LOOP,))
    # one answer to the ENR confirmation, then one per diode switch
    prompt = RecordingPrompt('y', '', '', '', '')
    resources = {
        'source': _RecordingSource(),
        'sink': ss.sinks.NoSink,
        'format_path': None,
        'callbacks': ss.lib.resources.SweepCallbacks(prompt=prompt),
    }
    list(runner.iterate(resources))

    switches = [
        re.match(r'(enable|disable) noise diode at port (\d+)', text).groups()
        for text in prompt.texts[1:]
    ]
    # the ports of `PORT_LOOP` in order, each with the diode off and then on
    assert switches == [
        ('disable', '0'),
        ('enable', '0'),
        ('disable', '1'),
        ('enable', '1'),
    ]


class CountingSource(ss.bindings.single_tone.implementation.source_cls):
    """a source that counts the calls of `read`"""

    reads: ClassVar[int] = 0

    def read(self, buffers, offset, count, timeout_sec=None, *, on_overflow='except'):
        type(self).reads += 1
        return super().read(
            buffers, offset, count, timeout_sec, on_overflow=on_overflow
        )


def test_a_pass_reads_the_source_once_for_the_bandwidths_of_one_radio_setting(
    monkeypatch, isolated_lookup
) -> None:
    binding = quick_binding(ss.specs.ManualYFactorCalibration)
    monkeypatch.setattr(binding.implementation, 'source_cls', CountingSource)
    monkeypatch.setattr(CountingSource, 'reads', 0)
    spec = binding.implementation.action_cls(
        source=SOURCE,
        captures=(make_capture(sample_rate=2e6),),
        loops=(BANDWIDTH_LOOP,),
        ports=noise_diode_ports(),
        sink=ss.specs.Sink(path=None),
    )
    prompt = RecordingPrompt('y', '', '')
    with ss.open_resources(spec, None).set_callbacks(prompt=prompt) as res:
        datasets = [item for item in ss.iterate_sweep(res) if item is not None]

    # the count of datasets is 2 diode states times 2 values of
    # `analysis_bandwidth`. The source is read once in each diode state, because the
    # 2 captures in a diode state differ only in `analysis_bandwidth`.
    assert len(datasets) == 4
    assert CountingSource.reads == 2


def _run_passes_into_a_memory_sink(runner, monkeypatch, scripted_input):
    """run every pass of `runner` into a `MemoryCacheSink` without an acquisition.

    Returns:
        the `path` of each call to `save_yfactor_corrections`
    """
    scripted_input['answers'] += ['y'] + [''] * len(
        yfactor.calibration_passes(runner.spec)
    )
    saves = []

    def record_save(data, calibration_fields, path):
        saves.append(path)

    monkeypatch.setattr(yfactor, 'save_yfactor_corrections', record_save)
    resources = {
        'source': _RecordingSource(),
        'sink': ss.sinks.MemoryCacheSink(runner.sweep),
        'format_path': None,
    }
    list(runner.iterate(resources))
    return saves


def test_null_sink_path_skips_the_save(
    pipeline_calls, monkeypatch, scripted_input, caplog
) -> None:
    """nothing is saved, and the ``striqt.sink`` logger records the skip at INFO"""
    runner = make_calibration_runner(sink=ss.specs.Sink(path=None))
    caplog.set_level(logging.INFO, logger='striqt.sink')
    saves = _run_passes_into_a_memory_sink(runner, monkeypatch, scripted_input)
    assert saves == []
    assert [r.levelno for r in caplog.records] == [logging.INFO]


def test_sink_path_is_saved_once_after_the_last_pass(
    pipeline_calls, monkeypatch, scripted_input, tmp_path
) -> None:
    path = tmp_path / 'cal.nc'
    runner = make_calibration_runner(sink=ss.specs.Sink(path=str(path)))
    saves = _run_passes_into_a_memory_sink(runner, monkeypatch, scripted_input)
    assert saves == [path]


@pytest.mark.parametrize('use_captures', [False, True], ids=['loop', 'captures'])
def test_iterate_rejects_loop_and_a_capture_sequence(use_captures: bool) -> None:
    runner = make_calibration_runner()
    kws = {'captures': runner.sweep.captures} if use_captures else {'loop': True}
    with pytest.raises(ValueError):
        next(runner.iterate({}, **kws))
