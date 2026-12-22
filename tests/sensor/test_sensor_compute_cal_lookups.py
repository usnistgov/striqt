"""striqt.sensor.lib.compute.cal_lookups: the lookups and summaries of a saved Y-factor
calibration.

The lookups are checked against files that `save_yfactor_corrections` writes from
model captures and from the closed loop through the fake SoapySDR device.
`test_sensor_actions_yfactor.py` tests the Y-factor math.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from conftest import FAKE_SOAPY_CALIBRATION_SPEC, FAKE_SOAPY_SPEC, FakeRun
from numeric_checks import to_numpy
from pytest_lazy_fixtures import lf
from soapy_factories import MCR, soapy_capture
from sweep_strategies import (
    BOLTZMANN_MW,
    CORRECTION_VARS,
    EXACT_DB,
    GAIN_LOOP,
    INF,
    PORT_LOOP,
    YFACTOR_GRID,
    YFACTOR_NF_DB,
    CalSourceCls,
    assert_corrections_match,
    expected_yfactor,
    make_calibration_capture,
    make_calibration_runner,
    make_yfactor_dataset,
    noise_figure_lookup,
    receiver_gain,
    save_yfactor_calibration,
    yfactor_rms_power,
)

import striqt.sensor as ss
import striqt.waveform as sw
from striqt.sensor.lib.actions import yfactor
from striqt.sensor.lib.compute import cal_lookups
from striqt.sensor.lib.compute.datasets import build_capture_coords, port_layout

H = ss.specs.sequencing
TOGGLE = 'noise_diode_enabled'


# %% summarize_calibration


@pytest.fixture(scope='module')
def model_corrections():
    nf = {0: {1e9: 5.0, 2e9: 7.0}, 1: 8.0}
    return yfactor.compute_y_factor_corrections(make_yfactor_dataset(nf_dB=nf))


@pytest.mark.parametrize(
    'port, expected_nf',
    [(0, {1e9: 5.0, 2e9: 7.0}), (1, {1e9: 8.0, 2e9: 8.0})],
    ids=['nf_per_frequency', 'constant_nf'],
)
def test_summarize_selects_the_port_at_maximum_gain(
    model_corrections, port, expected_nf
):
    summary = cal_lookups.summarize_calibration(model_corrections, port=port)
    assert list(summary.columns) == ['NF (dB)', 'Power Corr (mW/FS)']
    assert 'gain' not in summary.index.names
    assert 'port' not in summary.index.names
    assert set(summary.index.names) >= {'center_frequency'}
    assert len(summary) == len(expected_nf)
    by_frequency = summary['NF (dB)'].groupby(level='center_frequency').first()
    assert by_frequency.to_dict() == pytest.approx(expected_nf)
    # the model noise figure is the same at each gain, while the power correction is
    # 1 / receiver_gain: 1e-5 at the maximum gain (0 dB), 1e-4 at the -10 dB grid point
    assert summary['Power Corr (mW/FS)'].to_numpy() == pytest.approx(
        1 / receiver_gain(0.0)
    )


# %% calibration lookups


def _lookup_pc(path, capture, **kws):
    return cal_lookups.lookup_power_correction(path, capture, MCR, **kws)


@pytest.fixture
def legacy_channel_nc(tmp_path, calibration_nc):
    """return the path of a copy of `calibration_nc` with the `port` coordinate renamed
    ``channel``"""
    path = tmp_path / 'legacy.nc'
    saved = ss.lib.io.read_calibration(calibration_nc)
    ss.lib.io.save_calibration(path, saved.rename(port='channel'))
    return str(path)


@pytest.fixture
def squeezed_lo_shift_nc(tmp_path, calibration_nc):
    """return the path of a copy of `calibration_nc` with the single-valued `lo_shift`
    dimension squeezed out"""
    path = tmp_path / 'squeezed.nc'
    saved = ss.lib.io.read_calibration(calibration_nc)
    ss.lib.io.save_calibration(path, saved.squeeze('lo_shift'))
    return str(path)


@pytest.fixture
def single_frequency_nc(tmp_path, clear_function_caches):
    grid = dict(YFACTOR_GRID, center_frequency=(1e9,))
    return save_yfactor_calibration(tmp_path / 'one.nc', grid)


def test_a_saved_calibration_replaces_the_cached_read_and_lookup(calibration_nc):
    saved = ss.read_calibration(calibration_nc)
    before = _lookup_pc(calibration_nc, soapy_capture())

    # the saved correction is doubled, so the value of each lookup doubles
    ss.lib.io.save_calibration(
        calibration_nc, saved.assign(power_correction=2 * saved.power_correction)
    )

    after = _lookup_pc(calibration_nc, soapy_capture())
    assert float(ss.read_calibration(calibration_nc).power_correction.max()) == (
        2 * float(saved.power_correction.max())
    )
    np.testing.assert_allclose(after, 2 * np.asarray(before), rtol=1e-6)


def test_read_calibration_does_not_depend_on_the_open_file(calibration_nc):
    saved = ss.read_calibration(calibration_nc)
    Path(calibration_nc).write_bytes(b'')
    assert saved.noise_figure.max().item() == pytest.approx(8.0)
    saved.close()


LOOKUPS = [cal_lookups.lookup_power_correction, cal_lookups.lookup_system_noise_power]


@pytest.mark.parametrize('lookup', LOOKUPS)
def test_captures_that_differ_in_an_unread_field_share_a_cache_entry(
    calibration_nc, lookup
):
    before = lookup.cache_info()
    first = lookup(calibration_nc, soapy_capture(duration=0.01), MCR)
    second = lookup(calibration_nc, soapy_capture(duration=0.02), MCR)
    after = lookup.cache_info()

    assert after.misses - before.misses == 1
    assert after.hits - before.hits == 1
    assert second is first


@pytest.mark.parametrize('lookup', LOOKUPS)
def test_numpy_result_is_read_only(calibration_nc, lookup):
    values = np.asarray(lookup(calibration_nc, soapy_capture(), MCR))
    assert not values.flags.writeable


def test_cache_holds_more_captures_than_the_default_lru_bound(calibration_nc):
    # a default `lru_cache` holds 128 entries, so the second pass over 129 captures
    # hits only in a cache with a higher bound
    captures = [soapy_capture(center_frequency=1e9 + 1e6 * i) for i in range(129)]
    first = [_lookup_pc(calibration_nc, c) for c in captures]
    before = cal_lookups.lookup_power_correction.cache_info()
    second = [_lookup_pc(calibration_nc, c) for c in captures]
    after = cal_lookups.lookup_power_correction.cache_info()

    assert after.hits - before.hits == len(captures)
    assert after.misses == before.misses
    assert all(a is b for a, b in zip(first, second))


@pytest.mark.parametrize('lookup', LOOKUPS)
def test_clear_caches_empties_the_lookup_cache(calibration_nc, lookup):
    lookup(calibration_nc, soapy_capture(), MCR)
    assert lookup.cache_info().currsize > 0
    sw.util.clear_caches()
    assert lookup.cache_info().currsize == 0


class TestLookupPowerCorrection:
    @pytest.mark.parametrize(
        'cal_path, capture_kws',
        [
            pytest.param(
                lf('calibration_nc'),
                {'port': (0, 1), 'gain': (0, -10)},
                id='one_value_per_port',
            ),
            pytest.param(
                lf('legacy_channel_nc'), {'port': 1}, id='legacy_channel_coordinate'
            ),
            pytest.param(
                lf('single_frequency_nc'),
                {},
                id='single_frequency_calibration',
            ),
            pytest.param(
                lf('squeezed_lo_shift_nc'),
                {},
                id='calibration_without_a_lo_shift_loop',
            ),
        ],
    )
    def test_recovers_the_receiver_gain(self, cal_path, capture_kws):
        result = _lookup_pc(cal_path, soapy_capture(**capture_kws))
        assert result.dtype == np.float32
        gains = capture_kws.get('gain', 0)
        gains = gains if isinstance(gains, tuple) else (gains,)
        expected = [1 / receiver_gain(g) for g in gains]
        assert result == pytest.approx(expected, rel=1e-6)

    @pytest.mark.namespaces('cupy')
    def test_array_namespace(self, calibration_nc, xp):
        result = _lookup_pc(calibration_nc, soapy_capture(), xp=xp)
        assert isinstance(result, xp.ndarray)
        assert to_numpy(result) == pytest.approx([1 / receiver_gain(0)], rel=1e-6)

    def test_host_resampled_capture_matches_on_backend_sample_rate(
        self, calibration_nc
    ):
        # the 125 MS/s -> 62.5 MS/s resampler has fs_sdr = 62.5 MS/s, which is not
        # calibrated
        capture = soapy_capture(sample_rate=62.5e6, host_resample=True)
        with pytest.raises(KeyError, match='backend_sample_rate'):
            _lookup_pc(calibration_nc, capture)

    def test_none_and_invalid_inputs(self):
        assert _lookup_pc(None, soapy_capture()) is None
        with pytest.raises(TypeError):
            _lookup_pc(3, soapy_capture())

    def test_missing_grid_point_names_the_field(self, calibration_nc):
        with pytest.raises(KeyError, match='gain'):
            _lookup_pc(calibration_nc, soapy_capture(gain=5.0))

    def test_missing_value_of_a_scalar_coordinate_names_the_field(
        self, squeezed_lo_shift_nc
    ):
        capture = soapy_capture(
            lo_shift='left',
            host_resample=True,
            sample_rate=15.36e6,
            analysis_bandwidth=10e6,
        )
        with pytest.raises(KeyError, match='lo_shift'):
            _lookup_pc(squeezed_lo_shift_nc, capture)

    def test_out_of_range_frequency(self, calibration_nc):
        with pytest.raises(ValueError):
            _lookup_pc(calibration_nc, soapy_capture(center_frequency=3e9))
        with pytest.raises(ValueError):
            _lookup_pc(calibration_nc, soapy_capture(center_frequency=0.5e9))


def test_lookup_interpolates_over_the_finite_points_of_an_unsorted_row():
    dims = ('port', 'gain', 'lo_shift', 'backend_sample_rate', 'analysis_bandwidth')
    cal_var = xr.DataArray(
        np.array([30.0, np.nan, 10.0], 'float32').reshape(1, 1, 1, 1, 1, 3),
        dims=(*dims, 'center_frequency'),
        coords={
            **dict(zip(dims, ([0], [0.0], ['none'], [15.36e6], [10e6]))),
            'center_frequency': [3e9, 2e9, 1e9],
        },
    )
    rows = [
        cal_lookups._CalibrationRow(0, 0.0, 'none', 15.36e6, 10e6, fc)
        for fc in (1e9, 2e9, 2.5e9, 3e9)
    ]
    values = cal_lookups._lookup_calibration_var(cal_var, rows, xp=np)
    assert values.dtype == np.float32
    assert values.tolist() == [10.0, 20.0, 25.0, 30.0]


class TestLookupSystemNoisePower:
    def _lookup(self, path, capture, **kws):
        return cal_lookups.lookup_system_noise_power(path, capture, MCR, **kws)

    def test_spectral_density_from_the_noise_figure(self, calibration_nc):
        noise = self._lookup(calibration_nc, soapy_capture(port=1))
        assert noise.dims == ('capture',)
        assert noise.attrs['units'] == 'dBm/Hz'
        assert noise.attrs['standard_name'] == 'System noise'
        assert noise.attrs['reference_temperature'] == 290.0
        assert '290 K' in noise.attrs['long_name']
        assert '(' not in noise.attrs['long_name']
        assert 'noise_bandwidth' not in noise.attrs
        assert noise.item() == pytest.approx(8.0 + 10 * np.log10(BOLTZMANN_MW * 290))

    def test_bandwidth_and_temperature_scale_the_result(self, calibration_nc):
        """a bandwidth other than 1 Hz gives a power in dBm at temperature `T` with the
        bandwidth in the `noise_bandwidth` attr"""
        noise = self._lookup(calibration_nc, soapy_capture(), B=1e6, T=300.0)
        expected = 5.0 + 10 * np.log10(BOLTZMANN_MW * 300.0 * 1e6)
        assert noise.item() == pytest.approx(expected)
        assert noise.attrs['units'] == 'dBm'
        assert noise.attrs['noise_bandwidth'] == 1e6
        assert noise.attrs['reference_temperature'] == 300.0
        assert noise.attrs['long_name'].endswith('300 K source')
        assert '(' not in noise.attrs['long_name']

    def test_noise_figure_is_interpolated_in_frequency(self, calibration_nc):
        noise = self._lookup(calibration_nc, soapy_capture(center_frequency=1.5e9))
        assert noise.item() == pytest.approx(6.0 + 10 * np.log10(BOLTZMANN_MW * 290))

    def test_none_input(self):
        assert self._lookup(None, soapy_capture()) is None


# %% save_yfactor_corrections

# the grid covered both by the flushed model captures and by
# sweeps/fake_soapy-calibration-cpu.yaml
SWEEP_GRID = dict(
    YFACTOR_GRID, backend_sample_rate=(125e6, 62.5e6), analysis_bandwidth=(40e6, INF)
)
FLUSH_LOOPS = (
    PORT_LOOP,
    ss.specs.List(field='sample_rate', values=SWEEP_GRID['backend_sample_rate']),
    ss.specs.List(field='center_frequency', values=SWEEP_GRID['center_frequency']),
    GAIN_LOOP,
    ss.specs.List(field='analysis_bandwidth', values=SWEEP_GRID['analysis_bandwidth']),
    ss.specs.List(field='lo_shift', values=SWEEP_GRID['lo_shift']),
)


def _capture_dataset(runner, capture, index, start, diode_on, layout=None):
    """return the result of one capture in the layout of `from_delayed`, with the rms
    power of the receiver model"""
    info = ss.specs.SoapyAcquisitionInfo(
        sweep_start_time=start,
        start_time=start + pd.Timedelta(seconds=index),
        backend_sample_rate=capture.sample_rate,
        source_id='beef',
        sweep_index=0,
        capture_index=index,
    )
    bandwidth = capture.analysis_bandwidth
    if not np.isfinite(bandwidth):
        bandwidth = capture.sample_rate
    values = []
    for port in ss.specs.captures.ensure_tuple(capture.port):
        nf = noise_figure_lookup(YFACTOR_NF_DB, port, capture.center_frequency)
        rms_power = yfactor_rms_power(capture.gain, nf, bandwidth, diode_on=diode_on)
        rms = 10 * np.log10(rms_power)
        values.append([[rms] * 4, [rms + 10.0] * 4])
    values = np.array(values)

    pvt_dims = ('capture', 'power_detector', 'time_elapsed')
    if layout is not None:
        pvt_dims = ('capture', 'port', *pvt_dims[1:])
        values = values[np.newaxis]
    coords = {'power_detector': ['rms', 'peak'], 'time_elapsed': np.arange(4) * 1e-3}
    ds = xr.Dataset({'channel_power_time_series': (pvt_dims, values)}, coords=coords)
    ds = ds.assign_coords(
        build_capture_coords(capture, info, runner.spec.ports, layout)
    )
    runner_data = {
        yfactor.DIODE_FIELD: xr.DataArray(diode_on, dims=[]).expand_dims({'capture': 1})
    }
    ds = ds.assign(runner_data)
    ds.attrs.update(runner.spec.to_dict(frozen=False))
    return ds


def _flush_model_captures(path, port_loop=PORT_LOOP):
    """run `save_yfactor_corrections` over a full grid of model captures in the pass
    order of the runner.

    Returns:
        the calibration spec of the runner
    """
    captures = (make_calibration_capture(sample_rate=MCR, host_resample=False),)
    source = CalSourceCls(array_backend='numpy')
    sink_spec = ss.specs.Sink(path=str(path))
    runner = make_calibration_runner(
        captures=captures,
        loops=(port_loop, *FLUSH_LOOPS[1:]),
        source=source,
        sink=sink_spec,
    )
    start = pd.Timestamp('2026-09-15T00:00:00')

    data = []
    for port, diode_on in yfactor.calibration_passes(runner.spec):
        pass_sweep = yfactor.pass_sweep(runner.sweep, port)
        layout = port_layout(pass_sweep)
        for capture in H.loop_captures(pass_sweep):
            data.append(
                _capture_dataset(runner, capture, len(data), start, diode_on, layout)
            )
    yfactor.save_yfactor_corrections(
        data,
        yfactor.calibration_fields(runner.spec, runner.sweep),
        yfactor.corrections_path(runner.sweep, None),
    )
    return runner.spec


@pytest.fixture(scope='module')
def flushed_calibration(tmp_path_factory) -> FakeRun:
    """return a `FakeRun` over the corrections saved from a full grid of model captures,
    with the sweep but no prompts, fake device, or results"""
    path = tmp_path_factory.mktemp('yfactor') / 'flushed.nc'
    sweep = _flush_model_captures(path)
    return FakeRun(str(path), [], sweep, None, None)


class TestSavedCorrections:
    def test_saved_file_is_usable_for_lookups(self, flushed_calibration):
        capture = soapy_capture(port=1, gain=-10, sample_rate=62.5e6)
        result = _lookup_pc(flushed_calibration.path, capture)
        assert result == pytest.approx([1 / receiver_gain(-10)], rel=1e-6)

    def test_saved_attrs_record_the_calibration_fields(self, flushed_calibration):
        saved = ss.lib.io.read_calibration(flushed_calibration.path)
        assert list(saved.attrs['calibration_fields']) == [
            'port',
            'noise_diode_enabled',
            'backend_sample_rate',
            'center_frequency',
            'gain',
            'analysis_bandwidth',
            'lo_shift',
        ]

    def test_a_pass_over_both_ports_saves_the_corrections_of_single_port_passes(
        self, flushed_calibration, tmp_path
    ):
        path = tmp_path / 'both_ports.nc'
        both = ss.specs.List(field='port', values=((0, 1),))
        spec = _flush_model_captures(path, port_loop=both)
        assert yfactor.calibration_passes(spec) == [((0, 1), False), ((0, 1), True)]

        saved = ss.lib.io.read_calibration(path)
        expected = ss.lib.io.read_calibration(flushed_calibration.path)
        assert set(saved.dims) == set(expected.dims)
        # the capture coordinates do not span `port` in the pass over both ports
        for name in ('noise_figure', 'power_correction'):
            xr.testing.assert_allclose(
                saved[name].reset_coords(drop=True).transpose(*expected[name].dims),
                expected[name].reset_coords(drop=True),
                rtol=1e-12,
            )
        assert saved.noise_diode_enr.dims == ('port',)


# %% closed loop through the fake SoapySDR device

FAKE_TONE = (1.505e9, -60.0)
# The least averaged grid points are the 2 ms captures at the 40 MHz analysis
# bandwidth: N = 8e4 independent samples, for a standard deviation of
# 4.34/sqrt(N) = 0.015 dB on each rms power estimate. The Y-factor ratio of 2
# estimates gives sqrt(2) x that on the noise figure (0.022 dB). The temperature
# T0 (F - 1) is the most sensitive variable when compared in dB: F/(F - 1) = 1.46 x
# the noise figure error at NF = 5 dB, or 0.033 dB, and 3 sigma is 0.098 dB. At 1 ms
# the same bound is 0.14 dB.
FAKE_TOL_DB = 0.1


@pytest.fixture(scope='module')
def fake_calibration_run(fake_sweep_runner) -> FakeRun:
    return fake_sweep_runner(FAKE_SOAPY_CALIBRATION_SPEC, output_name='calibration.nc')


@pytest.fixture
def fake_model(fake_calibration_run):
    """yield the signal model of the fake device with the noise diodes switched off.
    The calibration sweep leaves the diodes on. Tones set by the test are cleared
    afterwards."""
    model = fake_calibration_run.fake.model
    model.diode_on.clear()
    yield model
    model.tones.clear()


SAVED_CALIBRATIONS = [
    pytest.param(lf('flushed_calibration'), EXACT_DB, id='flushed'),
    pytest.param(lf('fake_calibration_run'), FAKE_TOL_DB, id='fake_sweep'),
]


class TestSavedCalibration:
    @pytest.mark.parametrize('run, tol_dB', SAVED_CALIBRATIONS)
    def test_indexed_by_the_looped_fields(self, run, tol_dB):
        saved = ss.read_calibration(run.path)
        assert set(saved.dims) == set(SWEEP_GRID)
        assert sorted(saved.backend_sample_rate.values) == [62.5e6, 125e6]
        assert 'noise_diode_enabled' not in saved.coords
        assert set(saved.data_vars) >= set(CORRECTION_VARS)

    @pytest.mark.parametrize('run, tol_dB', SAVED_CALIBRATIONS)
    def test_points_match_the_model(self, run, tol_dB):
        assert_corrections_match(
            run.calibration(), expected_yfactor(SWEEP_GRID), tol_dB
        )


def _rms_dBm(ds):
    return ds.channel_power_time_series.sel(power_detector='rms').mean('time_elapsed')


def _expected_dBm(port, bandwidth, tone_mW=0.0, nf_dB=YFACTOR_NF_DB):
    Te = 290.0 * (10 ** (nf_dB[port] / 10) - 1)
    return 10 * np.log10(tone_mW + BOLTZMANN_MW * (290.0 + Te) * bandwidth)


class TestFakeMeasurementSweep:
    def test_uncalibrated_power_is_in_full_scale_units(
        self, fake_sweep_runner, fake_model
    ):
        fake_model.tones[0] = FAKE_TONE
        ds = fake_sweep_runner(FAKE_SOAPY_SPEC, output_name='raw.zarr.zip').results

        assert _rms_dBm(ds).dims == ('capture', 'port')
        assert ds.port.values.tolist() == [0, 1]
        assert ds.gain.values.tolist() == [0, -10]
        gain_dB = np.array([[50.0], [40.0]])
        tone_dBm = _expected_dBm(0, 40e6, tone_mW=1e-6)
        noise_dBm = _expected_dBm(1, 40e6)
        expected = np.array([tone_dBm, noise_dBm]) + gain_dB
        assert _rms_dBm(ds).values == pytest.approx(expected, abs=0.1)
        assert ds.channel_power_time_series.attrs['units'] == 'dBFS'
        assert 'system_noise' not in ds

    def test_calibrated_power_recovers_the_input(
        self, fake_sweep_runner, fake_calibration_run, fake_model
    ):
        fake_model.tones[0] = FAKE_TONE
        spec = ss.read_yaml_spec(FAKE_SOAPY_SPEC)
        source = spec.source.replace(calibration=fake_calibration_run.path)

        ds = fake_sweep_runner(
            FAKE_SOAPY_SPEC, output_name='cal.zarr.zip', source=source
        ).results

        rms = _rms_dBm(ds).values
        assert ds.channel_power_time_series.attrs['units'] == 'dBm'
        tone_dBm = _expected_dBm(0, 40e6, tone_mW=1e-6)
        assert rms[:, 0] == pytest.approx([tone_dBm, tone_dBm], abs=0.05)
        # a wider tolerance for the noise-only port, where the FIR passband is not
        # exactly 40 MHz
        noise_dBm = _expected_dBm(1, 40e6)
        assert rms[:, 1] == pytest.approx([noise_dBm, noise_dBm], abs=0.15)
        assert ds.system_noise.attrs['units'] == 'dBm/Hz'
        assert ds.system_noise.dims == ('capture', 'port')
        noise_figure = np.array([[5.0, 8.0], [5.0, 8.0]])
        assert ds.system_noise.values == pytest.approx(
            noise_figure + 10 * np.log10(BOLTZMANN_MW * 290.0), abs=0.1
        )

    def test_calibrated_power_at_infinite_bandwidth(
        self, fake_sweep_runner, fake_calibration_run, fake_model
    ):
        spec = ss.read_yaml_spec(FAKE_SOAPY_SPEC)
        capture = spec.captures[0].replace(analysis_bandwidth=INF)

        source = spec.source.replace(calibration=fake_calibration_run.path)
        overrides = {'source': source, 'captures': (capture,)}
        ds = fake_sweep_runner(
            FAKE_SOAPY_SPEC, output_name='inf.zarr.zip', **overrides
        ).results

        expected = np.array([[_expected_dBm(0, 125e6), _expected_dBm(1, 125e6)]])
        assert _rms_dBm(ds).values == pytest.approx(expected, abs=0.1)
