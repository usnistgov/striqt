"""striqt.sensor.specs.action: the located errors validate_sweep raises from
Sweep.__post_init__
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
from conftest import SWEEP_DIR
from soapy_factories import soapy_capture
from sweep_strategies import (
    AIR,
    SOURCE,
    SPG,
    as_sweep,
    make_capture,
    make_sweep,
)

import striqt.sensor as ss
from striqt.analysis.lib import register as sa_register
from striqt.analysis.specs.helpers import SpecValidationError

# %% validate_sweep

IN_TREE_SWEEPS = sorted([
    SWEEP_DIR / 'synthetic.yaml',
    SWEEP_DIR / 'air7101b.yaml',
    *SWEEP_DIR.glob('fake_soapy-*.yaml'),
    *SWEEP_DIR.glob('site/*.yaml'),
])
DOWNSTREAM_SWEEP = (
    Path(__file__).parents[2]
    / '_training_material'
    / 'downstream test acquisition'
    / 'basic.yaml'
)


def test_validate_sweep_ignores_loops_over_sensor_only_fields(monkeypatch):
    """`AnalysisCapture` has no `snr` field, so the 2 looped captures convert to the
    same `AnalysisCapture`, and `validate_sweep` calls `validate_group` once."""
    # the sweep is built before the patch because `Sweep.__post_init__` also calls
    # `validate_group`, and the patch would count that call
    sweep = make_sweep(
        captures=(make_capture(),),
        loops=(ss.specs.List(field='snr', values=(10.0, 20.0)),),
        analysis=SPG,
    )
    assert len(ss.specs.sequencing.loop_captures(sweep)) == 2

    seen = []
    monkeypatch.setattr(
        sa_register, 'validate_group', lambda capture, analysis: seen.append(capture)
    )

    ss.specs.action.validate_sweep(sweep)

    assert len(seen) == 1


def test_validate_sweep_skips_an_empty_analysis(monkeypatch):
    sweep = make_sweep(captures=(make_capture(),))

    seen = []
    monkeypatch.setattr(
        sa_register, 'validate_group', lambda capture, analysis: seen.append(capture)
    )

    ss.specs.action.validate_sweep(sweep)

    assert seen == []


def test_fir_band_errors_name_the_analysis_bandwidth():
    capture = make_capture(sample_rate=1e6, analysis_bandwidth=0.9e6)
    match = re.escape('$.captures[0].analysis_bandwidth: analysis_bandwidth')
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(captures=(capture,))


def test_design_resampler_errors_name_the_sample_rate():
    capture = make_capture(
        host_resample=False, sample_rate=2 * SOURCE.master_clock_rate
    )
    match = re.escape('$.captures[0].sample_rate: upsampling requires host_resample')
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(captures=(capture,))


def test_a_looped_capture_is_located_by_its_loop_point():
    loops = (ss.specs.List(field='lo_shift', values=('none', 'left')),)
    capture = make_capture(analysis_bandwidth=math.inf)
    match = (
        re.escape('frequency shifting may only be applied')
        + '.*'
        + re.escape("at $.loops: {'lo_shift': 'left'} on $.captures[0]")
    )
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(captures=(capture,), loops=loops)


def test_reuse_iq_rejects_a_capture_burst():
    """the reuse cache holds one acquisition, so a burst is located at the capture
    that asks for several"""
    loops = (ss.specs.List(field='burst', values=(1, 3)),)
    match = (
        re.escape('$.options.reuse_iq: Expected false')
        + '.*'
        + re.escape("at $.loops: {'burst': 3} on $.captures[0]")
    )
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(
            captures=(make_capture(),),
            loops=loops,
            options=ss.specs.SweepOptions(reuse_iq=True),
        )
    assert make_sweep(captures=(make_capture(),), loops=loops)


@ss.specs.tweak_soapy(shared_internal_rx_lo=True)
class SharedLOSource(AIR.schema.source, frozen=True, kw_only=True):
    pass


@pytest.mark.parametrize(
    ('source_cls', 'center_frequency', 'accepted'),
    [
        (SharedLOSource, (3.7e9, 3.8e9), False),
        (SharedLOSource, (3.7e9, 3.7e9), True),
        (SharedLOSource, 3.7e9, True),
        (AIR.schema.source, (3.7e9, 3.8e9), True),
    ],
    ids=['different', 'equal_tuple', 'scalar', 'no_shared_lo'],
)
def test_shared_internal_rx_lo_requires_one_center_frequency(
    source_cls, center_frequency, accepted
):
    capture = soapy_capture(port=(0, 1), center_frequency=center_frequency)

    def build():
        return AIR.sensor.sweep_spec_cls(source=source_cls(), captures=(capture,))

    if accepted:
        assert build()
    else:
        match = (
            re.escape('$.center_frequency: Expected one center frequency')
            + '.*'
            + re.escape('at $.captures[0]')
        )
        with pytest.raises(SpecValidationError, match=match):
            build()


@pytest.mark.parametrize(
    'strobe, accepted',
    [(0.5e-3, True), (0.3e-3, False), (None, True)],
    ids=['divides', 'remainder', 'no_strobe'],
)
def test_a_burst_capture_duration_is_a_whole_number_of_strobe_periods(strobe, accepted):
    """a burst capture with a 1 ms duration is accepted with a 0.5 ms strobe and
    rejected with a 0.3 ms strobe, located at the capture. A capture with burst 1 is
    not checked."""
    source = SOURCE.replace(trigger_strobe=strobe)
    burst = make_capture(burst=3)
    if accepted:
        assert make_sweep(captures=(burst,), source=source)
        return
    match = (
        re.escape('$.duration: Expected a whole number of `trigger_strobe` periods')
        + '.*'
        + re.escape('at $.captures[0]')
    )
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(captures=(burst,), source=source)
    assert make_sweep(captures=(make_capture(),), source=source)


def test_a_trigger_without_its_measurement_is_rejected_at_the_source():
    source = SOURCE.replace(signal_trigger='cellular_5g_pss_sync')
    match = re.escape('$.source.signal_trigger: signal_trigger')
    with pytest.raises(SpecValidationError, match=match):
        make_sweep(captures=(make_capture(),), source=source)


def test_file_sources_skip_the_resampler_design_but_not_the_filter():
    """the sample rate of the file, not `master_clock_rate`, is the input rate of the
    resampler design"""
    source = ss.specs.MATSource(path='absent.mat', master_clock_rate=1e6)
    capture = ss.specs.FileCapture(
        port=0, sample_rate=2e6, duration=1e-3, host_resample=False
    )
    with pytest.raises(ValueError, match='upsampling requires host_resample'):
        ss.lib.compute.design_resampler(capture, source.master_clock_rate)

    cls = ss.bindings.mat_file.sensor.sweep_spec_cls
    assert cls(source=source, captures=(capture,)).captures == (capture,)

    filtered = capture.replace(analysis_bandwidth=capture.sample_rate - 1e3)
    with pytest.raises(SpecValidationError, match='analysis_bandwidth'):
        cls(source=source, captures=(filtered,))


@pytest.mark.parametrize('path', IN_TREE_SWEEPS, ids=lambda p: p.name)
def test_in_tree_sweeps_still_load(path):
    sweep = ss.read_yaml_spec(path)
    assert len(ss.specs.sequencing.loop_captures(as_sweep(sweep))) > 0


@pytest.mark.skipif(not DOWNSTREAM_SWEEP.exists(), reason='not checked in')
def test_downstream_sweep_still_loads():
    sweep = ss.read_yaml_spec(DOWNSTREAM_SWEEP)
    assert len(ss.specs.sequencing.loop_captures(as_sweep(sweep))) > 0


# %% null_sink


def test_null_sink_clears_the_path_and_keeps_the_rest_of_the_spec():
    spec = make_sweep(
        captures=(make_capture(),),
        sink=ss.specs.ZarrSink(path='out/run', store='zip'),
    )
    nulled = ss.specs.action.null_sink(spec)
    assert nulled.sink.path is None
    assert nulled.sink.store == 'zip'
    assert nulled.replace(sink=spec.sink) == spec
