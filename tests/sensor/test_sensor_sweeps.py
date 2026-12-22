"""striqt.sensor sweeps end to end over the synthetic sources: the CLI on the YAML files
under sweeps/, and in-memory sweeps checked against the generators the sources call.

The PSD oracle is the spectrum of the window: a unit tone at fine bin k0 puts
``|W(k - k0)|**2 / (nfft * sum(w**2))`` of its power in fine bin k (Parseval), and a
reported bin integrates the fine bins it spans. For a bin-centered tone with no
integration, the fraction in the tone bin is the ``-10*log10(enbw_bins)`` of
tests/analysis. With the 24-bin integration of ``fragments/analysis/quick.yaml`` the
oracle is the in-block fraction of the kaiser window, about -0.002 dB, and the
remaining -33 dB spills into the neighboring block.
"""

from __future__ import annotations

import ast
import math
import re
from fractions import Fraction

import click
import numpy as np
import pytest
from conftest import (
    FAKE_SOAPY_CELLULAR_SPEC,
    SITE_CELLULAR_SPEC,
    SITE_CELLULAR_SSB_SPEC,
    SITE_DIR,
    SWEEP_DIR,
    error_locs,
)
from numeric_checks import COLA_LEVEL_DB, COLA_RIPPLE_DB, assert_close, cross_backend
from site_strategies import RADIO_ID
from sweep_strategies import SOURCE
from synthetic_sources import (
    ANALYSIS,
    DETECTOR_PERIOD,
    FILTER_ONLY,
    FILTER_SIZE,
    ONE_PORT,
    RESAMPLE_FILTER,
    flat_rows,
    fs_sdr,
    preset_capture,
    preset_sweep,
    run_in_memory,
    tone_capture,
)

import striqt.analysis as sa
import striqt.sensor as ss
import striqt.waveform as sw
from striqt.cli import check_sweep, convert_spec, sensor_sweep
from striqt.sensor.lib.compute import capture_tolerances, correction_error
from striqt.waveform import fourier
from striqt.waveform.fourier import off_peak_floor_dBc, on_peak_roundoff

# the ports of a capture in row order
ports_of = ss.specs.captures.ensure_tuple


def port_rows(ds):
    """return ``flat_rows(ds)`` for a `ds` with a `port` dimension, and `ds` otherwise."""
    return flat_rows(ds) if 'port' in ds.dims else ds


# %% oracles


def tone_bin_powers(
    window, nfft, nzero, tone_bin, bin_centers, half_width, bin_offset=0.0
):
    """return the fraction of the power of a unit tone in each reported PSD bin.

    Args:
        window: the taper name or ``(name, parameter)`` pair passed to
            `sw.get_window`
        nfft: the number of fine bins, equal to the length (in samples) of the
            taper with its zero padding
        nzero: the number of zero samples that pad the taper
        tone_bin: the tone position, in fine bins
        bin_centers: the center of each reported bin, in fine bins
        half_width: the half-width of a reported bin, in fine bins
        bin_offset: the displacement of each fine bin above a whole fine bin
            index, in fine bins

    Returns:
        a float64 array with one power fraction for each entry in `bin_centers`
    """
    w = np.zeros(nfft)
    w[: nfft - nzero] = np.asarray(sw.get_window(window, nfft - nzero), dtype='float64')
    ramp = np.exp(-2j * np.pi * bin_offset * np.arange(nfft) / nfft)
    spectrum = np.abs(np.fft.fft(w * ramp)) ** 2 / (nfft * np.sum(w**2))
    fine_bins = np.fft.fftfreq(nfft, 1 / nfft).round().astype(int) + bin_offset
    powers = []
    for center in bin_centers:
        members = np.abs(fine_bins + tone_bin - center) < half_width
        powers.append(spectrum[members].sum())
    return np.asarray(powers)


def exponential_mean_bound(windows, count, p=1e-3):
    """return x such that the mean of `windows` unit exponentials exceeds x in any of
    `count` bins with probability below `p`, from the Chernoff bound
    ``P(mean > x) <= (x*exp(1-x))**windows``"""
    lo, hi = 1.0, 100.0
    for _ in range(60):
        x = (lo + hi) / 2
        if count * (x * math.exp(1 - x)) ** windows > p:
            lo = x
        else:
            hi = x
    return hi


def window_count(attrs, capture) -> int:
    nfft = round(capture.sample_rate / attrs['frequency_resolution'])
    hop = nfft - round(Fraction(str(attrs['fractional_overlap'])) * nfft)
    return (round(capture.duration * capture.sample_rate) - nfft) // hop + 1


def check_tone_psd(psd, freqs, attrs, capture, frequency_offset, snr, err_msg=''):
    """assert that the mean PSD of one port has a unit tone at `frequency_offset` (Hz)
    at the modeled level and nothing else above the noise and roundoff floors"""
    res = attrs['frequency_resolution']
    nfft = round(capture.sample_rate / res)
    nzero = round((1 - Fraction(str(attrs['window_fill']))) * nfft)
    window = attrs['window']
    if isinstance(window, list):
        window = tuple(window)
    assert sw.isroundmod(frequency_offset, res), 'the test tone must be on the grid'

    # the fine bins are half a fine bin above the `fftfreq` grid when a reported bin
    # sums an even count of fine bins
    fine_count = round(attrs['noise_bandwidth'] / res)
    tone = tone_bin_powers(
        window,
        nfft,
        nzero,
        tone_bin=round(frequency_offset / res),
        bin_centers=freqs / res,
        half_width=attrs['noise_bandwidth'] / res / 2,
        bin_offset=0.5 if fine_count % 2 == 0 else 0.0,
    )
    if snr is None:
        noise_bin = 0.0
    else:
        # the source draws its noise at the source sample rate
        noise_bin = 10 ** (-snr / 10) / fs_sdr(capture) * attrs['noise_bandwidth']

    k0 = int(np.argmin(np.abs(freqs - frequency_offset)))
    assert int(np.argmax(psd)) == k0, f'{err_msg} tone bin'
    assert_close(
        psd[k0],
        10 * np.log10(tone[k0] + noise_bin),
        atol=COLA_LEVEL_DB,
        err_msg=f'{err_msg} tone level',
    )

    others = np.arange(psd.size) != k0
    tail = exponential_mean_bound(window_count(attrs, capture), others.sum())
    sigma = math.hypot(
        correction_error(capture, SOURCE, ANALYSIS),
        fourier.fft_tolerance_rms(np.complex64, [nfft]),
    )
    roundoff_dB = off_peak_floor_dBc(sigma, nfft, size=others.sum())
    with np.errstate(divide='ignore'):
        bound = 10 * np.log10(tone + noise_bin * tail) + COLA_LEVEL_DB
    bound = np.maximum(bound, roundoff_dB)
    excess = psd[others] - bound[others]
    assert excess.max() <= 0, (
        f'{err_msg} other bins exceed the model by {excess.max():.2f} dB'
    )


def mean_psd(ds, row):
    """return the ``'mean'`` PSD of one row and the frequency axis, without the NaN
    padding added by concatenating captures of different bandwidths"""
    psd = ds.power_spectral_density.sel(time_statistic='mean').isel(capture=row)
    psd = psd.dropna('baseband_frequency')
    return psd.values.astype('float64'), psd.baseband_frequency.values


def check_site(ds):
    assert set(ds.source_id.values) == {RADIO_ID}
    assert set(ds.center_frequency.values) == {3750e6}
    assert set(ds.gain.values) == {-10.0}
    assert ds.antenna_polarization.values.tolist() == ['V', 'H']
    assert ds.antenna_index.values.tolist() == [0, 1]


def check_site_captures(ds, written, stored):
    # site_entries/radio02.yaml is keyed on the RADIO_ID of extensions.py, and
    # site_entries/bench.yaml on a source name
    assert set(written.by_source) == {RADIO_ID, 'bench-jetson'}
    assert stored.captures == written.by_source[RADIO_ID].captures
    assert type(stored) is type(written).plan_cls
    assert set(ds.source_id.values) == {RADIO_ID}
    assert ds.center_frequency.values.tolist() == [3750e6, 3829.8e6]
    assert ds.channel_name.values.tolist() == ['3750 MHz', '3830 MHz']
    assert ds.antenna_name.values.tolist() == ['Omni', '1x32']
    assert set(ds.radio_name.values) == {'radio02'}

    assert stored.ports == written.by_source[RADIO_ID].ports
    assert ds.port.values.tolist() == [0, 1]
    assert ds.port_kind.values.tolist() == ['measurement'] * 2
    assert ds.measurement_name.values.tolist() == [
        'tone generator',
        'reference generator',
    ]
    assert ds.measurement_model.values.tolist() == ['SG-1', '']
    assert ds.measurement_model.attrs == {'standard_name': 'Connected device model'}


# %% the CLI entry point

CLI_SWEEPS = {
    'synthetic': SWEEP_DIR / 'synthetic.yaml',
    'site': SITE_DIR / 'site-cpu.yaml',
    'site-captures': SITE_DIR / 'site-captures.yaml',
}


@pytest.mark.parametrize('name', list(CLI_SWEEPS), ids=list(CLI_SWEEPS))
def test_cli_run(name, tmp_path, subtests):
    path = CLI_SWEEPS[name]
    out_path = tmp_path / 'out.zarr.zip'

    sensor_sweep.run(str(path), output_path=str(out_path))

    written = ss.read_yaml_spec(path, output_path=str(out_path))
    # the stored spec has the captures of the `by_source` entry for the source
    spec = ss.specs.action.resolve_source_entry(written, RADIO_ID, None)
    stored = ss.read_zarr_spec(out_path, extension_root=path.parent)
    assert stored == spec
    stored_ds = sa.load(out_path)

    captures = ss.specs.sequencing.loop_captures(spec)
    repeat = spec.loops[0].count if isinstance(spec.loops[0], ss.specs.Repeat) else 1

    # a sweep of 2-port captures is stored along `capture` and `port`, but a sweep
    # of single-port captures along `capture` only
    multi_port = name != 'site-captures'
    assert ('port' in stored_ds.dims) == multi_port
    if multi_port:
        assert stored_ds.sizes['capture'] == len(captures) * repeat
        assert stored_ds.port.values.tolist() == [0, 1]
        assert stored_ds.power_spectral_density.dims[:2] == ('capture', 'port')
    if name == 'synthetic':
        # the second `captures` entry sets one LO frequency per port
        lo = stored_ds.external_lo_frequency
        assert lo.dims == ('capture', 'port')
        assert np.unique(lo.values[~np.isnan(lo.values[:, 0])], axis=0).tolist() == [
            [10.0e9, 10.5e9]
        ]
        assert stored_ds.frequency_offset.dims == ('capture',)
    ds = port_rows(stored_ds)

    rows = [(i, p) for i, c in enumerate(captures) for p in ports_of(c.port)]
    assert ds.capture_index.values.tolist() == [i for i, _ in rows] * repeat
    assert ds.port.values.tolist() == [p for _, p in rows] * repeat
    assert ds.sweep_index.values.tolist() == sorted([*range(repeat)] * len(rows))
    assert set(spec.analysis.to_dict()) <= set(ds.data_vars)

    attrs = ds.power_spectral_density.attrs
    for row, (i, port) in enumerate(rows * repeat):
        with subtests.test('tone in the PSD', row=row, port=port):
            psd, freqs = mean_psd(ds, row)
            capture = captures[i]
            check_tone_psd(
                psd, freqs, attrs, capture, capture.frequency_offset, capture.snr
            )

    if name == 'site':
        check_site(ds)
    if name == 'site-captures':
        check_site_captures(ds, written, stored)


def tolerance_rows(out: str) -> dict[str, list[str]]:
    """return the numeric fields of each row of the tolerance table in `out`, keyed
    by the measurement name that starts the row"""
    pattern = r'^([a-z_]+) +(\S+) +(\S+) +(\S+) +(\S+) +(\S+)$'
    return {m[1]: list(m.groups()[1:]) for m in re.finditer(pattern, out, re.MULTILINE)}


def test_check_sweep_prints_the_error_budget(capsys):
    """one row per measurement with a registered tolerance: rtol, then the on-peak
    and off-peak rms and peak bounds, each finite"""
    path = SWEEP_DIR / 'synthetic.yaml'

    check_sweep.run(str(path))

    table = tolerance_rows(capsys.readouterr().out)
    assert set(table) == {
        'power_spectral_density',
        'channel_power_time_series',
        'spectrogram',
        'iq_waveform',
    }
    for name, fields in table.items():
        assert all(math.isfinite(float(f)) for f in fields), name


SINK_SPEC = """
binding: single_tone
source:
  master_clock_rate: 125e6
  num_rx_ports: 1
  array_backend: numpy
captures:
  - port: 0
    sample_rate: 6.144e6
    duration: 1e-3
    analysis_bandwidth: 5e6
analysis:
  iq_waveform: {}
sink:
  path: out/run.zip
"""


@pytest.mark.parametrize('as_json', [False, True], ids=['yaml', 'json'])
def test_check_sweep_reports_the_measurements_and_writes_no_store(
    as_json: bool, write_yaml, capsys
) -> None:
    path = write_yaml('sink-output.yaml', SINK_SPEC)
    if as_json:
        path = convert_spec.run(str(path), yaml=False)
        assert path.suffix == '.json'

    check_sweep.run(str(path))

    assert set(tolerance_rows(capsys.readouterr().out)) == {'iq_waveform'}
    assert not (path.parent / 'out').exists()


def test_convert_spec_keeps_the_source_entries(sweeps_copy):
    path = sweeps_copy / 'site' / 'site-captures.yaml'

    json_path = convert_spec.run(str(path), yaml=False)

    spec = ss.read_json_spec(json_path)
    assert spec == ss.read_yaml_spec(path)
    assert {key: len(entry.captures) for key, entry in spec.by_source.items()} == {
        RADIO_ID: 2,
        'bench-jetson': 1,
    }
    assert {key: entry.sensor.latitude for key, entry in spec.by_source.items()} == {
        RADIO_ID: 39.99,
        'bench-jetson': None,
    }
    assert {
        key: entry.peripherals.control_orientation
        for key, entry in spec.by_source.items()
    } == {RADIO_ID: True, 'bench-jetson': False}


def printed_fields(out: str, block: str) -> dict[str, object]:
    """return the ``field: value`` lines indented under the line ``block:`` in `out`.

    Returns:
        a dict keyed by field name, with each value evaluated as a literal
    """
    lines = out.splitlines()
    fields = {}
    for line in lines[lines.index(f'{block}:') + 1 :]:
        if not line.startswith('  '):
            break
        name, _, value = line.strip().partition(': ')
        fields[name] = ast.literal_eval(value)
    return fields


def test_check_sweep_prints_the_sensor_and_the_peripherals_of_the_open_source(
    sweeps_copy, capsys
) -> None:
    path = sweeps_copy / 'site' / 'site-captures.yaml'

    check_sweep.run(str(path))

    out = capsys.readouterr().out
    assert printed_fields(out, 'sensor') == {
        'latitude': 39.99,
        'longitude': -105.26,
        'altitude': 1655.0,
    }
    assert printed_fields(out, 'peripherals') == {
        'control_orientation': True,
        'connect_x410': False,
    }


def test_check_sweep_of_a_spec_with_source_entries_writes_no_store(
    sweeps_copy, capsys
) -> None:
    path = sweeps_copy / 'site' / 'site-captures.yaml'

    check_sweep.run(str(path))

    assert set(tolerance_rows(capsys.readouterr().out)) == {
        'spectrogram',
        'power_spectral_density',
        'channel_power_time_series',
    }
    assert not (sweeps_copy / 'outputs').exists()


def test_check_sweep_reports_a_clock_source_that_the_device_does_not_list(
    fake_soapy, sweeps_copy
) -> None:
    path = sweeps_copy / 'fake_soapy-cpu.yaml'
    text = path.read_text()
    assert 'clock_source: internal' in text
    # the fake device lists the clock sources 'internal' and 'external'
    path.write_text(text.replace('clock_source: internal', 'clock_source: gps'))

    with pytest.raises(click.ClickException) as excinfo:
        check_sweep.run(str(path))

    cause = excinfo.value.__cause__
    assert isinstance(cause, ss.specs.SpecValidationError)
    assert error_locs(cause) == [('source', 'clock_source')]


# %% cellular sweeps: the Sweep that the runner derives from a Cellular5GNRSweep


def test_check_sweep_budgets_a_cellular_sweep_with_2_subcarrier_spacings(
    fake_soapy, sweeps_copy, capsys
) -> None:
    path = sweeps_copy / SITE_CELLULAR_SPEC.relative_to(SWEEP_DIR)
    spec = ss.read_yaml_spec(path)
    assert {c.subcarrier_spacing for c in spec.captures} == {15e3, 30e3}

    check_sweep.run(str(path))

    assert set(tolerance_rows(capsys.readouterr().out)) == {
        'power_spectral_density',
        'channel_power_time_series',
        'cyclic_channel_power',
    }
    assert not (sweeps_copy / 'outputs').exists()


def test_cli_run_cellular(fake_soapy, tmp_path):
    path = FAKE_SOAPY_CELLULAR_SPEC
    out_path = tmp_path / 'out.zarr.zip'

    sensor_sweep.run(str(path), output_path=str(out_path))

    spec = ss.read_yaml_spec(path, output_path=str(out_path))
    assert isinstance(spec, ss.specs.Cellular5GNRSweep)
    assert ss.read_zarr_spec(out_path, extension_root=path.parent) == spec
    stored_ds = sa.load(out_path)
    assert stored_ds.cellular_5g_pss_correlation.dims[:2] == ('capture', 'port')
    ds = port_rows(stored_ds)

    assert ds.sample_rate.values.tolist() == [107.52e6] * 2 + [53.76e6] * 2
    assert ds.analysis_bandwidth.values.tolist() == [100e6, 100e6, 40e6, 40e6]
    assert ds.port.values.tolist() == [0, 1, 0, 1]
    assert 'subcarrier_spacing' not in ds.attrs
    cell_coords = {
        'subcarrier_spacing': [30e3] * 4,
        'ssb_frequency_offset': [-40.08e6, -40.08e6, -10.08e6, -10.08e6],
        'ssb_case': ['c'] * 4,
        'guard_bandwidth_lower': [875e3, 875e3, 505e3, 505e3],
        'guard_bandwidth_upper': [575e3, 575e3, 505e3, 505e3],
        'frame_slots': ['dddsuudddddddsuudddd'] * 4,
        'special_symbols': ['ddddddfffffffu'] * 4,
    }
    for name, values in cell_coords.items():
        assert ds[name].dims == ('capture',), name
        assert ds[name].values.tolist() == values, name
    assert ds.ssb_frequency_offset.attrs['units'] == 'Hz'
    assert ds.subcarrier_spacing.attrs['units'] == 'Hz'

    enabled = {k for k, v in spec.analysis.to_dict().items() if v is not None}
    assert enabled == {
        'channel_power_time_series',
        'cyclic_channel_power',
        'cellular_5g_pss_correlation',
        'iq_waveform',
    }
    assert enabled <= set(ds.data_vars)
    # the default detector period is one OFDM symbol: 28000 per second at 30 kHz
    # subcarrier spacing with a normal cyclic prefix
    (duration,) = {c.duration for c in spec.captures}
    assert ds.sizes['time_elapsed'] == round(duration * 28000)


def test_cli_run_cellular_ssb_frequency_offset_loop(tmp_path):
    path = SITE_CELLULAR_SSB_SPEC
    out_path = tmp_path / 'out.zarr.zip'

    sensor_sweep.run(str(path), output_path=str(out_path))

    spec = ss.read_yaml_spec(path, output_path=str(out_path))
    (loop,) = spec.loops
    (capture,) = spec.captures
    ds = sa.load(out_path)
    offsets = ds.ssb_frequency_offset.values
    assert offsets.tolist() == loop.get_points()
    assert ds.capture_index.values.tolist() == list(range(len(offsets)))

    symbols = ['cellular_ssb_index', 'cellular_ssb_symbol_index']
    level = ds.cellular_5g_ssb_spectrogram.mean(symbols)
    peak = level.idxmax('cellular_ssb_baseband_frequency').values
    # the tone frequency, each offset, and each coordinate value are whole multiples
    # of subcarrier_spacing, so the peak coordinate is exact
    assert peak.tolist() == [capture.frequency_offset - f for f in offsets.tolist()]


# %% in-memory sweeps against the generators

FS = RESAMPLE_FILTER['sample_rate']
SAMPLES_PER_DETECTOR_BIN = round(FS * DETECTOR_PERIOD)
DETECTOR_BINS = round(RESAMPLE_FILTER['duration'] / DETECTOR_PERIOD)
# 100 samples past the start of detector bin 8, so that neither the impulse nor the
# FIR ringing around it touches a bin edge
IMPULSE_BIN = 8
IMPULSE_TIME = (IMPULSE_BIN * SAMPLES_PER_DETECTOR_BIN + 100) / FS
FILTER_ONLY_FS = FILTER_ONLY['sample_rate']
FILTER_ONLY_IMPULSE_TIME = (
    IMPULSE_BIN * round(FILTER_ONLY_FS * DETECTOR_PERIOD) + 100
) / FILTER_ONLY_FS

# -1e6 and 1.6e6 Hz are on the 8 kHz PSD grid and on the 1 kHz grid of the
# 6250-point resampler FFT at 6.25 MS/s, so the tone passes without COLA ripple
FIDELITY_CAPTURES = {
    'single_tone': (
        preset_capture('single_tone', frequency_offset=-1e6, snr=None),
        preset_capture('single_tone', frequency_offset=1.6e6, snr=None),
    ),
    'noise': (preset_capture('noise', noise_psd=1e-17),),
    'sawtooth': (
        preset_capture('sawtooth', period=RESAMPLE_FILTER['duration'], power=0.0),
    ),
    'dirac_delta': (
        preset_capture('dirac_delta', time=IMPULSE_TIME, power=0.0),
        preset_capture(
            'dirac_delta', **FILTER_ONLY, time=FILTER_ONLY_IMPULSE_TIME, power=-3.0
        ),
    ),
}


def detector(ds, kind):
    return ds.channel_power_time_series.sel(power_detector=kind).values.astype(
        'float64'
    )


def check_single_tone(ds, capture, subtests):
    with subtests.test('rms detector reads 0 dBm'):
        tol = capture_tolerances(capture, SOURCE, ANALYSIS)['channel_power_time_series']
        assert_close(detector(ds, 'rms'), 0.0, rtol=tol.rtol, atol=tol.on_peak.peak)
    attrs = ds.power_spectral_density.attrs
    for row in range(ds.sizes['capture']):
        with subtests.test('tone in the PSD', row=row):
            psd, freqs = mean_psd(ds, row)
            check_tone_psd(psd, freqs, attrs, capture, capture.frequency_offset, None)


def check_noise(ds, capture, subtests):
    """assert that the PSD is flat at ``noise_psd * noise_bandwidth`` per bin. Only the
    noise power survives resampling. The mean over ports, windows, and bins averages
    that many exponential variates, with hann bins correlated over the ENBW."""
    attrs = ds.power_spectral_density.attrs
    nfft = round(capture.sample_rate / attrs['frequency_resolution'])
    mean_dB = ds.power_spectral_density.sel(time_statistic='mean')
    linear = 10 ** (mean_dB.values.astype('float64') / 10)
    expected = capture.noise_psd * attrs['noise_bandwidth']
    count = linear.size * window_count(attrs, capture)
    sigma = math.sqrt(
        float(sw.equivalent_noise_bandwidth(attrs['window'], nfft)) / count
    )
    with subtests.test('PSD level'):
        assert_close(
            10 * np.log10(linear.mean()),
            10 * np.log10(expected),
            atol=sw.power_analysis.level_tolerance_dB(5 * sigma, power=True)
            + COLA_LEVEL_DB,
        )


def sawtooth_rms_model_dB(capture, bins):
    """return the rms power (dB) of the ramp ``amplitude * t / period`` over each
    detector bin `i` in `bins`, each N samples long: the closed-form mean over n of
    ``((i*N + n) / (period*fs))**2``"""
    N = round(capture.sample_rate * DETECTOR_PERIOD)
    i = np.asarray(bins)
    mean_sq = i**2 * N**2 + i * N * (N - 1) + (N - 1) * (2 * N - 1) / 6
    amplitude = 10 ** (capture.power / 20)
    return 10 * np.log10(
        mean_sq * (amplitude / (capture.period * capture.sample_rate)) ** 2
    )


def check_sawtooth(ds, capture, subtests):
    """assert that the rms detector follows a single ramp over the capture. The source
    pre-roll ends at full scale, and the ramp start is a step with FIR ringing over
    ``FILTER_SIZE//2`` samples at each end. A linear ramp passes a symmetric unit-gain
    filter unchanged elsewhere."""
    tol = capture_tolerances(capture, SOURCE, ANALYSIS)['channel_power_time_series']
    pad = FILTER_SIZE // 2
    with subtests.test('rms detector follows the ramp'):
        skip = math.ceil(pad / SAMPLES_PER_DETECTOR_BIN)
        bins = np.arange(skip, DETECTOR_BINS - skip)
        rms_dB = detector(ds, 'rms')[:, bins]
        assert np.all(np.diff(rms_dB, axis=1) > 0)
        model = np.broadcast_to(sawtooth_rms_model_dB(capture, bins), rms_dB.shape)
        assert_close(
            rms_dB, model, rtol=tol.rtol, atol=sa.util.elementwise_atol(tol, model)
        )


def check_dirac_delta(ds, capture, subtests):
    amplitude = 10 ** (capture.power / 20)
    peak = detector(ds, 'peak')
    with subtests.test('peak detector bin'):
        assert np.argmax(peak, axis=1).tolist() == [IMPULSE_BIN, IMPULSE_BIN]
    # the central FIR tap is bw/fs (a symmetric transition around bw/2), and the
    # resampler passband can only reduce the peak further
    filter_peak_dB = 20 * np.log10(
        amplitude * capture.analysis_bandwidth / fs_sdr(capture)
    )
    if capture.host_resample:
        with subtests.test('peak level bounded by the filter'):
            assert peak[:, IMPULSE_BIN].max() <= filter_peak_dB + COLA_RIPPLE_DB


CHECKS = {
    'single_tone': check_single_tone,
    'noise': check_noise,
    'sawtooth': check_sawtooth,
    'dirac_delta': check_dirac_delta,
}


@pytest.mark.parametrize('binding', list(CHECKS), ids=list(CHECKS))
def test_in_memory_fidelity(binding, subtests):
    captures = FIDELITY_CAPTURES[binding]
    datasets = run_in_memory(preset_sweep(binding, captures))
    assert len(datasets) == len(captures)
    for i, (capture, ds) in enumerate(zip(captures, datasets)):
        assert dict(ds.sizes)['port'] == len(ports_of(capture.port))
        ds = port_rows(ds)
        assert set(ANALYSIS.to_dict()) <= set(ds.data_vars)
        with subtests.test(capture=i):
            CHECKS[binding](ds, capture, subtests)


@pytest.mark.namespaces('cupy')
@pytest.mark.parametrize('binding', list(CHECKS), ids=list(CHECKS))
def test_in_memory_fidelity_cupy(binding, array_backend, subtests):
    """the cupy signal path agrees with numpy to within the roundoff of both"""
    captures = FIDELITY_CAPTURES[binding]
    reference = run_in_memory(preset_sweep(binding, captures))
    source = SOURCE.replace(array_backend=array_backend)
    datasets = run_in_memory(preset_sweep(binding, captures, source=source))
    backends = ('numpy', 'cupy')
    for i, (capture, ds, ref) in enumerate(zip(captures, datasets, reference)):
        budget = {
            b: capture_tolerances(capture, SOURCE, ANALYSIS, array_backend=b)
            for b in backends
        }
        err = {
            b: correction_error(capture, SOURCE, ANALYSIS, array_backend=b)
            for b in backends
        }
        with subtests.test('iq_waveform', capture=i):
            expected = ref.iq_waveform.values
            peak_roundoff = on_peak_roundoff(np.complex64)
            assert_close(
                ds.iq_waveform.values,
                expected,
                sigma=cross_backend(err['numpy'], err['cupy']),
                # the resample concentrates its roundoff on the samples at the peak,
                # which an rms-referenced sigma understates by the crest factor (near
                # 100 for the impulse captures)
                atol=cross_backend(peak_roundoff, peak_roundoff)
                * np.abs(expected).max(),
            )
        for name in ('power_spectral_density', 'channel_power_time_series'):
            with subtests.test(name, capture=i):
                expected = ref[name].values
                tol = cross_backend(budget['numpy'][name], budget['cupy'][name])
                assert_close(
                    ds[name].values,
                    expected,
                    rtol=tol.rtol,
                    atol=sa.util.elementwise_atol(tol, expected),
                )


# %% bandwidth attrs of a store written from more than one analysis bandwidth

CAPTURE_BANDWIDTH_OUTPUTS = ss.specs.BundledAnalysis.from_dict({
    'iq_waveform': {},
    'channel_power_time_series': {'detector_period': DETECTOR_PERIOD},
    'channel_power_histogram': {
        'detector_period': DETECTOR_PERIOD,
        'power_low': -120,
        'power_high': 0,
        'power_resolution': 1,
    },
})


def test_mixed_analysis_bandwidth_store_resolves_bandwidth_per_capture(tmp_path):
    """channel power and IQ outputs written from captures at 2 analysis bandwidths have
    no `noise_bandwidth` attr. `striqt.figures` resolves the bandwidth of each capture
    from the coordinates: the finite `analysis_bandwidth`, else the `sample_rate`."""
    from striqt.figures import util as figures_util

    captures = (tone_capture(ONE_PORT), tone_capture(ONE_PORT, analysis_bandwidth=5e6))
    path = tmp_path / 'out.zarr'
    sweep = preset_sweep(
        'single_tone',
        captures,
        analysis=CAPTURE_BANDWIDTH_OUTPUTS,
        sink=ss.specs.ZarrSink(path=str(path)),
    )

    with ss.open_resources(sweep) as resources:
        for _ in ss.iterate_sweep(resources):
            pass
    ds = sa.load(path)

    assert ds.analysis_bandwidth.values.tolist() == [float('inf'), 5e6]
    expected = [ONE_PORT['sample_rate'], 5e6]
    outputs = (
        'iq_waveform',
        'channel_power_time_series',
        'channel_power_histogram',
        'channel_power_bin',
    )
    for name in outputs:
        assert 'noise_bandwidth' not in ds[name].attrs, name
    # a histogram resolves through its bin coordinate, as check_noise_floor does
    for name in ('iq_waveform', 'channel_power_time_series', 'channel_power_bin'):
        bandwidth = figures_util.noise_bandwidth(ds, name)
        assert bandwidth is not None, name
        assert bandwidth.values.tolist() == expected, name
