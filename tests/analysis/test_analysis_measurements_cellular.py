"""striqt.analysis.measurements.cellular: the 5G NR synchronization, cyclic prefix, and
resource grid measurements.

The tests cover the (capture, spec) validation the measurement layer adds, and the
coordinates and levels of the spectrogram products. Two frames at 3.84 MS/s is the
smallest capture in which a 30 kHz cell search (case C, 3GPP TS 38.213 Section 4.1)
and a 2-frame `frame_range` both fit.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Literal

import numpy as np
import pytest
import xarray as xr
from analysis_strategies import (
    CELL_FRAME,
    CELL_FS,
    POWER_BINS,
    RTOL,
    capture_of,
    registered_tolerance,
)
from numeric_checks import RTOL_FLOAT64, assert_close, levels
from numpy.testing import assert_array_equal

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis import testing
from striqt.analysis.lib import register
from striqt.analysis.lib.register import registry as analysis_registry
from striqt.analysis.measurements import cellular

DURATION = 2 * CELL_FRAME / CELL_FS
SCS = 30e3
SSB = {'sample_rate': CELL_FS}
SSB_RADIO = {'subcarrier_spacing': SCS, 'ssb_case': 'c'}
Context = sa.specs.CellularContext


def capture(
    samples: int = 2 * CELL_FRAME, sample_rate: float = CELL_FS
) -> sa.specs.Capture:
    return capture_of(samples, sample_rate)


def measure(spec, cap: sa.specs.Capture, radio: sa.specs.CellularContext):
    """return the ``(data, attrs)`` that the measurement registered for `type(spec)`
    returns for unit-power white noise over `cap`, with ``as_xarray=False``."""
    info = analysis_registry.measurements[type(spec)]
    iq = testing.circular_awgn(cap.duration, cap.sample_rate, power=1.0)
    return info.func(iq, cap, as_xarray=False, radio=radio, **spec.to_dict())


# %% the 5G NR SSB correlators and synchronizers

# A row is (capture, spec fields, context fields, message token)
SSB_REJECTED = {
    'odd_sample_count': (
        capture(2 * CELL_FRAME + 1),
        {},
        {},
        'resampled',
    ),
    'frequency_offset_off_the_resampler_grid': (
        capture(),
        # the resampler's frequency step is sample_rate/duration = 50 Hz
        {},
        {'ssb_frequency_offset': 125.0},
        'ssb_frequency_offset must',
    ),
    'partial_frame': (
        capture(2 * CELL_FRAME + CELL_FRAME // 2),
        {},
        {},
        'duration must',
    ),
    'auto_case_at_30_kHz_without_a_center_frequency': (
        capture(),
        {},
        {'ssb_case': 'auto'},
        "ssb_case 'auto'",
    ),
}


@pytest.mark.parametrize('case', list(SSB_REJECTED), ids=list(SSB_REJECTED))
def test_ssb_layout_the_resampler_cannot_produce_is_rejected(case: str) -> None:
    """`fourier.resample` and `correlate_sync_sequence` raise on these layouts once
    given IQ. The validator rejects each layout at the measurement path and names the
    field."""
    cap, kwargs, radio_kwargs, token = SSB_REJECTED[case]
    spec = sa.specs.Cellular5GNRPSSCorrelator(**{**SSB, **kwargs})
    radio = Context(**{**SSB_RADIO, **radio_kwargs})

    with pytest.raises(sa.specs.ValidationError, match=token):
        measure(spec, cap, radio)


@pytest.mark.parametrize(
    ('center_frequency', 'count'),
    [(None, 8), (1e9, 4), (3.5e9, 8), ((1e9, 3.5e9), 8)],
    ids=['unknown', 'below_1.88_GHz', 'above_1.88_GHz', 'per_port'],
)
def test_ssb_beam_index_count_follows_the_center_frequency_of_the_radio(
    center_frequency, count
):
    """SSB case C has 4 candidate blocks at or below 1.88 GHz and 8 above (3GPP TS
    38.213 §4.1)."""
    spec = sa.specs.Cellular5GNPSSSync()
    radio = Context(
        subcarrier_spacing=30e3, center_frequency=center_frequency, ssb_case='c'
    )
    beams = cellular.cellular_ssb_beam_index(capture(), spec, radio)
    assert list(beams) == list(range(count))


@pytest.mark.parametrize(
    ('max_block_count', 'count'), [(None, 4), (3, 3), (1, 1)], ids=['all', '3', '1']
)
def test_ssb_start_time_has_one_entry_per_block_of_the_correlation(
    max_block_count, count
):
    cap = capture(4 * CELL_FRAME)
    spec = sa.specs.Cellular5GNRPSSCorrelator(
        **SSB, discovery_periodicity=10e-3, max_block_count=max_block_count
    )
    radio = Context(**SSB_RADIO)

    R, _ = measure(spec, cap, radio)
    start_time = cellular.cellular_ssb_start_time(cap, spec, radio)

    assert R.shape[2] == count
    assert_close(start_time, 10e-3 * np.arange(count), rtol=RTOL)


# %% cellular_cyclic_autocorrelation

# a row is (spec fields, `frame_slots` of the context, message token)
AUTOCORRELATION_REJECTED = {
    'symbol_range_past_the_slot': (
        {'symbol_range': (14, 15)},
        None,
        'symbol_range must index',
    ),
    'symbol_range_below_the_slot': (
        {'symbol_range': (-15, 0)},
        None,
        'symbol_range must index',
    ),
    'empty_symbol_range': (
        {'symbol_range': (0, 0)},
        None,
        'symbol_range must select',
    ),
    'no_downlink_slot': (
        {},
        'u',
        'frame_slots must',
    ),
    'frame_range_past_the_capture': (
        {'frame_range': (1, 3)},
        None,
        'frame_range must index',
    ),
    'negative_frame': (
        {'frame_range': (-1, 1)},
        None,
        'frame_range must index',
    ),
    'empty_frame_range': (
        {'frame_range': (0, 0)},
        None,
        'frame_range must select',
    ),
}


@pytest.mark.parametrize(
    'case', list(AUTOCORRELATION_REJECTED), ids=list(AUTOCORRELATION_REJECTED)
)
def test_autocorrelation_index_out_of_the_capture_is_rejected(case: str) -> None:
    """`Phy3GPP.index_cyclic_prefix` bounds the symbol axis but not the frame axis.
    The correlation kernel reads frame indices past the capture as zeros. An
    all-uplink frame leaves the downlink correlation with no indices. The validator
    rejects each case at the measurement path and names the field."""
    kwargs, frame_slots, token = AUTOCORRELATION_REJECTED[case]
    spec = sa.specs.CellularCyclicAutocorrelator(**kwargs)
    radio = Context(subcarrier_spacing=SCS, frame_slots=frame_slots)

    with pytest.raises(sa.specs.ValidationError, match=token):
        measure(spec, capture(), radio)


def test_autocorrelation_guards_a_waveform_shorter_than_its_capture():
    """the wrapper validates the capture, not the array, so a direct call of the body
    with fewer samples than the capture declares raises before the kernel reads past
    the end."""
    body = sa.measurements.cellular_cyclic_autocorrelation.__wrapped__
    spec = sa.specs.CellularCyclicAutocorrelator(frame_range=(0, 2))
    short_iq = testing.circular_awgn(DURATION / 2, CELL_FS, power=1.0)

    with pytest.raises(ValueError, match='waveform'):
        body(short_iq, capture(), Context(subcarrier_spacing=SCS), **spec.to_dict())


def test_autocorrelation_rejects_a_1_sample_cyclic_prefix():
    # the FFT size is 0.96e6 / 60e3 = 16 samples, so the normal cyclic prefix
    # (9/128 of the FFT size) is 1.125 samples
    cap = capture(9600, sample_rate=0.96e6)
    spec = sa.specs.CellularCyclicAutocorrelator(
        subcarrier_spacings=(60e3,), generation='4G'
    )
    with pytest.raises(sa.specs.ValidationError):
        measure(spec, cap, Context())


# %% tdd_config_from_str


@pytest.mark.parametrize('frame_slots', ['u', 'U', 'DDDSUUDDDD', 'dddsuudddd'])
def test_tdd_frame_slots_are_read_in_either_case(frame_slots):
    config = cellular.tdd_config_from_str(15e3, frame_slots, 'ddddddfffffffu')
    expected = frame_slots.lower() * (10 // len(frame_slots))
    assert config.frame_slots == expected


@pytest.mark.parametrize('frame_slots', ['x', 'X', 'dddsuuddxd'])
def test_tdd_frame_slots_reject_an_unknown_character(frame_slots):
    with pytest.raises(ValueError):
        cellular.tdd_config_from_str(15e3, frame_slots)


# %% cellular_5g_ssb_spectrogram

# the SSB spectrogram hops one STFT window per OFDM symbol at a frequency resolution
# of half the subcarrier spacing, where one window spans 2 subcarrier periods. With the
# normal cyclic prefix, the 14 symbols of a slot span 15 subcarrier periods (3GPP TS
# 38.211 §5.3.1: 2048κ2^-μ per symbol, 144κ2^-μ per prefix, 16κ more on 2 symbols per
# subframe, 30720κ2^-μ per slot), so one symbol with its prefix fills 15/14 of a
# subcarrier period, or 15/28 of the window
SSB_WINDOW_FILL = Fraction(15, 28)

# the STFT nfft is sample_rate/(subcarrier_spacing/2) and must be a multiple of 28
# for the 13/28 overlap and 15/28 window fill to be whole samples. 420 kHz is the
# smallest such rate, so a whole 20 ms discovery period takes the fewest samples
SSB_SPECTROGRAM_SCS = 30e3
SSB_SPECTROGRAM_FS = 420e3
SSB_SPECTROGRAM_SAMPLE_RATE = 120e3
SSB_SPECTROGRAM_PERIODICITY = 20e-3
SSB_SPECTROGRAM_SPEC = sa.specs.Cellular5GNRSSBSpectrogram(
    sample_rate=SSB_SPECTROGRAM_SAMPLE_RATE,
    discovery_periodicity=SSB_SPECTROGRAM_PERIODICITY,
    window='boxcar',
)


def ssb_spectrogram_capture(duration) -> sa.specs.Capture:
    return sa.specs.Capture(duration=duration, sample_rate=SSB_SPECTROGRAM_FS)


SSB_SYMBOLS = round(28 * SSB_SPECTROGRAM_SCS / 15e3)


def ssb_context(**fields: Any) -> sa.specs.CellularContext:
    return Context(subcarrier_spacing=SSB_SPECTROGRAM_SCS, **fields)


def ssb_of(duration, frequency=None, ssb_frequency_offset=0.0, **kwargs):
    if frequency is None:
        iq = testing.circular_awgn(duration, SSB_SPECTROGRAM_FS, power=1.0)
    else:
        iq = testing.tone(duration, SSB_SPECTROGRAM_FS, frequency=frequency)
    return sa.measurements.cellular_5g_ssb_spectrogram(
        iq,
        ssb_spectrogram_capture(duration),
        as_xarray=True,
        radio=Context(
            subcarrier_spacing=SSB_SPECTROGRAM_SCS,
            ssb_frequency_offset=ssb_frequency_offset,
        ),
        **(SSB_SPECTROGRAM_SPEC.to_dict() | kwargs),
    )


def ssb_tone_level_dB() -> float:
    """return the power (dB) summed for one subcarrier from a unit tone at the subcarrier center.

    The STFT taper is a boxcar of L = `SSB_WINDOW_FILL` * nfft samples zero-padded
    to nfft. The tone is half a DFT bin from each of the 2 DFT bins summed for the
    subcarrier, so the power in each of the 2 DFT bins is L/nfft times the squared
    Dirichlet kernel of L samples at half a DFT bin.
    """
    nfft = round(2 * SSB_SPECTROGRAM_FS / SSB_SPECTROGRAM_SCS)
    L = round(SSB_WINDOW_FILL * nfft)
    half_bin = np.pi / (2 * nfft)
    dirichlet = np.sin(L * half_bin) / (L * np.sin(half_bin))
    return 10 * np.log10(2 * L / nfft * dirichlet**2)


class TestCellular5GSSBSpectrogram:
    @pytest.mark.parametrize('blocks', [1, 2], ids='blocks{}'.format)
    def test_axis_shapes(self, blocks):
        da = ssb_of(blocks * SSB_SPECTROGRAM_PERIODICITY)

        assert da.sizes['cellular_ssb_index'] == blocks
        assert da.sizes['cellular_ssb_symbol_index'] == SSB_SYMBOLS
        assert list(da.cellular_ssb_symbol_index.values) == list(range(SSB_SYMBOLS))

        # the frequency axis has one value for each subcarrier in the band of width
        # `sample_rate`
        freqs = da.cellular_ssb_baseband_frequency.values
        assert freqs.size == round(SSB_SPECTROGRAM_SAMPLE_RATE / SSB_SPECTROGRAM_SCS)
        assert_close(np.diff(freqs), SSB_SPECTROGRAM_SCS, rtol=RTOL_FLOAT64)
        assert np.all(np.abs(freqs) <= SSB_SPECTROGRAM_SAMPLE_RATE / 2)

    def test_tone_at_a_subcarrier_center_peaks_at_its_frequency(self):
        tone_frequency = SSB_SPECTROGRAM_SCS
        da = ssb_of(SSB_SPECTROGRAM_PERIODICITY, frequency=tone_frequency)

        freqs = da.cellular_ssb_baseband_frequency.values
        peak = np.argmax(levels(da), axis=-1)
        assert_array_equal(freqs[peak], tone_frequency)

    def test_band_holds_the_subcarriers_about_the_ssb_frequency_offset(self):
        da = ssb_of(SSB_SPECTROGRAM_PERIODICITY)

        freqs = da.cellular_ssb_baseband_frequency.values
        count = round(SSB_SPECTROGRAM_SAMPLE_RATE / SSB_SPECTROGRAM_SCS)
        subcarriers = np.round(freqs / SSB_SPECTROGRAM_SCS)
        assert_array_equal(subcarriers, np.arange(count) - count // 2)

    def test_frequency_axis_is_relative_to_the_ssb_frequency_offset_of_the_radio(
        self,
    ):
        offset = 2 * SSB_SPECTROGRAM_SCS
        tone_frequency = 3 * SSB_SPECTROGRAM_SCS
        da = ssb_of(
            SSB_SPECTROGRAM_PERIODICITY,
            frequency=tone_frequency,
            ssb_frequency_offset=offset,
        )
        centered = ssb_of(
            SSB_SPECTROGRAM_PERIODICITY, frequency=tone_frequency - offset
        )

        freqs = da.cellular_ssb_baseband_frequency.values
        assert_array_equal(freqs, centered.cellular_ssb_baseband_frequency.values)
        # without the offset the tone is above the upper edge of the 120 kHz band
        assert tone_frequency > freqs.max() + SSB_SPECTROGRAM_SCS / 2
        expected = int(np.argmin(np.abs(freqs - (tone_frequency - offset))))
        assert np.all(np.argmax(levels(da), axis=-1) == expected)
        assert_array_equal(levels(da), levels(centered))

    def test_frequency_axis_is_shared_by_captures_that_differ_in_center_frequency(
        self,
    ):
        cap = ssb_spectrogram_capture(SSB_SPECTROGRAM_PERIODICITY)
        offset = 2 * SSB_SPECTROGRAM_SCS
        freqs = [
            cellular.cellular_ssb_baseband_frequency(
                cap,
                SSB_SPECTROGRAM_SPEC,
                ssb_context(center_frequency=fc, ssb_frequency_offset=offset),
            )
            for fc in (None, 1.9e9, 3.75e9)
        ]
        centered = cellular.cellular_ssb_baseband_frequency(
            cap, SSB_SPECTROGRAM_SPEC, ssb_context(center_frequency=1.9e9)
        )

        # the axis does not depend on `center_frequency`, so the 3 calls return the
        # same cached array
        assert freqs[1] is freqs[0]
        assert freqs[2] is freqs[0]
        assert centered is not freqs[0]

    def test_tone_level_sums_the_2_dft_bins_about_the_subcarrier_center(self):
        duration = 2 * SSB_SPECTROGRAM_PERIODICITY
        da = ssb_of(duration, frequency=SSB_SPECTROGRAM_SCS)

        freqs = da.cellular_ssb_baseband_frequency.values
        index = int(np.argmin(np.abs(freqs - SSB_SPECTROGRAM_SCS)))
        tol = registered_tolerance(
            ssb_spectrogram_capture(duration),
            SSB_SPECTROGRAM_SPEC,
            radio=ssb_context(),
        )
        assert_close(
            levels(da)[..., index],
            ssb_tone_level_dB(),
            rtol=tol.rtol,
            atol=tol.on_peak.peak,
        )

    def test_tone_at_a_subcarrier_center_leaks_equally_into_both_adjacent_subcarriers(
        self,
    ):
        duration = SSB_SPECTROGRAM_PERIODICITY
        da = ssb_of(duration, frequency=-SSB_SPECTROGRAM_SCS, window='hann')

        freqs = da.cellular_ssb_baseband_frequency.values
        index = int(np.argmin(np.abs(freqs + SSB_SPECTROGRAM_SCS)))
        spg = levels(da)
        assert int(np.argmax(spg[0, 0, 0])) == index
        tol = registered_tolerance(
            ssb_spectrogram_capture(duration),
            SSB_SPECTROGRAM_SPEC.replace(window='hann'),
            radio=ssb_context(),
        )
        assert_close(
            spg[..., index - 1], spg[..., index + 1], atol=2 * tol.on_peak.peak
        )

    @pytest.mark.parametrize(
        ('duration', 'kwargs', 'token'),
        [
            (
                SSB_SPECTROGRAM_PERIODICITY,
                {'ssb_frequency_offset': SSB_SPECTROGRAM_SCS / 2},
                'centered at ssb_frequency_offset',
            ),
            (
                SSB_SPECTROGRAM_PERIODICITY,
                {'sample_rate': 2 * SSB_SPECTROGRAM_FS},
                'sample_rate must',
            ),
            (
                # the STFT does not return a subcarrier at -fs/2
                SSB_SPECTROGRAM_PERIODICITY,
                {'sample_rate': SSB_SPECTROGRAM_FS},
                'sample_rate must',
            ),
            (
                # half a burst set (one slot) past the discovery period
                SSB_SPECTROGRAM_PERIODICITY
                + sw.comms_5gnr.slot_period(SSB_SPECTROGRAM_SCS),
                {},
                'duration must',
            ),
            (
                # a discovery period of one slot is shorter than the 2 ms burst set
                SSB_SPECTROGRAM_PERIODICITY,
                {
                    'discovery_periodicity': sw.comms_5gnr.slot_period(
                        SSB_SPECTROGRAM_SCS
                    )
                },
                'discovery_periodicity must',
            ),
        ],
        ids=[
            'frequency_offset_off_the_subcarrier_grid',
            'sample_rate_above_capture',
            'band_includes_the_subcarrier_at_the_capture_edge',
            'partial_burst_set',
            'discovery_period_shorter_than_the_burst_set',
        ],
    )
    def test_incompatible_burst_layout_is_rejected(
        self, duration: float, kwargs: dict[str, float], token: str
    ) -> None:
        """the frequency cut and the per-block reshape at the end of the measurement
        raise on these layouts. The validator rejects each layout first and names the
        field."""
        with pytest.raises(sa.specs.ValidationError, match=token):
            ssb_of(duration, **kwargs)


# %% noise bandwidth of the SSB measurements


def test_pss_correlation_noise_bandwidth_is_one_subcarrier():
    # the unit-energy PSS template passes one subcarrier of white noise per lag, so
    # |R|^2 of white noise averages N0 * subcarrier_spacing. The `noise_bandwidth` attr
    # equals the `subcarrier_spacing` of the radio context.
    cap = capture()
    spec = sa.specs.Cellular5GNRPSSCorrelator(**SSB)
    R, metadata = measure(spec, cap, Context(**SSB_RADIO))

    assert metadata['units'] == sa.units.AMPLITUDE
    assert metadata['noise_bandwidth'] == SCS

    # the awgn has unit power over CELL_FS. The last lags of each block are zero
    psd = 1.0 / CELL_FS
    power = np.abs(np.asarray(R)) ** 2
    lags = power.shape[-1]
    mean = float(power[..., : lags - 32].mean())
    sigma = 1 / math.sqrt(power[..., : lags - 32].size)
    assert_close(
        10 * np.log10(mean),
        10 * np.log10(psd * SCS),
        atol=sw.power_analysis.level_tolerance_dB(5 * sigma, power=True),
    )


def test_ssb_spectrogram_white_noise_reads_one_subcarrier():
    # the 2 DFT bins summed for one subcarrier are `subcarrier_spacing` / 2 apart, so
    # the mean power in one subcarrier for white noise is N0 * subcarrier_spacing
    periods = 10
    da = ssb_of(periods * SSB_SPECTROGRAM_PERIODICITY)

    assert da.attrs['noise_bandwidth'] == SSB_SPECTROGRAM_SCS
    nfft = round(2 * SSB_SPECTROGRAM_FS / SSB_SPECTROGRAM_SCS)
    nwindow = round(SSB_WINDOW_FILL * nfft)
    assert da.attrs['resolution_bandwidth'] == pytest.approx(
        SSB_SPECTROGRAM_FS / nwindow
    )

    psd = 1.0 / SSB_SPECTROGRAM_FS
    linear = 10 ** (da.values.astype('float64') / 10)
    sigma = math.sqrt(2 / linear.size)
    assert_close(
        10 * np.log10(np.nanmean(linear)),
        10 * np.log10(psd * SSB_SPECTROGRAM_SCS),
        atol=sw.power_analysis.level_tolerance_dB(5 * sigma, power=True),
    )


# %% cellular_resource_power_histogram

# the cellular resource grid requires sample_rate/(subcarrier_spacing/2) divisible by
# 28, because the spectrogram overlaps 13/28 of the window and fills 15/28 of the
# window. At 15 kHz subcarriers, 210 kHz gives the smallest such FFT (28 bins, hopping
# 1 symbol of 15 samples). 2 ms covers 2 of the 10 slots in a frame, enough to
# exercise the slot mask.
RESOURCE_GRID_FS = 210e3
RESOURCE_GRID_DURATION = 2e-3
RESOURCE_GRID_SCS = 15e3
RESOURCE_GRID_SLOTS = 10
RESOURCE_GRID_CAPTURE = sa.specs.Capture(
    duration=RESOURCE_GRID_DURATION,
    sample_rate=RESOURCE_GRID_FS,
    analysis_bandwidth=150e3,
)
RESOURCE_GRID_KWS = {
    'window': 'hamming',
    **POWER_BINS,
}


def resource_grid_context(**fields: Any) -> sa.specs.CellularContext:
    return Context(subcarrier_spacing=RESOURCE_GRID_SCS, **fields)


def resource_histogram(*, frame_slots, guard_bandwidths=(0, 0), **kwargs):
    x = sa.testing.tone(RESOURCE_GRID_DURATION, RESOURCE_GRID_FS)
    iq = sa.AcquiredIQ(
        x, RESOURCE_GRID_CAPTURE, power_units='mW', dynamic_range_dB=None
    )
    return sa.measurements.cellular_resource_power_histogram(
        iq,
        RESOURCE_GRID_CAPTURE,
        radio=resource_grid_context(
            frame_slots=frame_slots,
            guard_bandwidth_lower=guard_bandwidths[0],
            guard_bandwidth_upper=guard_bandwidths[1],
        ),
        as_xarray=True,
        **RESOURCE_GRID_KWS,
        **kwargs,
    )


def test_cellular_resource_power_histogram_leaves_the_cached_spectrogram_intact():
    """a `spectrogram` measurement with the spectrogram spec of the sizing reads the
    same cache entry after the histogram, so that entry stays free of guard-band NaN."""
    x = sa.testing.tone(RESOURCE_GRID_DURATION, RESOURCE_GRID_FS)
    spec = sa.specs.CellularResourcePowerHistogram(**RESOURCE_GRID_KWS)
    radio = resource_grid_context(
        frame_slots='dddddddddd',
        guard_bandwidth_lower=RESOURCE_GRID_SCS,
        guard_bandwidth_upper=RESOURCE_GRID_SCS,
    )
    sizing = cellular.validated_resource_grid_sizing(RESOURCE_GRID_CAPTURE, spec, radio)

    with cellular.spectrum.spectrogram_cache:
        cached, _ = cellular.spectrum.evaluate_spectrogram(
            x, RESOURCE_GRID_CAPTURE, sizing.spectrogram, dtype='float32', dB=False
        )
        before = cached.copy()
        sa.measurements.cellular_resource_power_histogram(
            x, RESOURCE_GRID_CAPTURE, radio=radio, **spec.to_dict()
        )
        after, _ = cellular.spectrum.evaluate_spectrogram(
            x, RESOURCE_GRID_CAPTURE, sizing.spectrogram, dtype='float32', dB=False
        )

    assert after is cached, 'the measurement and this test share one cache entry'
    assert_array_equal(after, before)


@pytest.mark.parametrize(
    'average_rbs,resource_blocks', [(False, 1 / 12), ('half', 1 / 2)]
)
def test_cellular_resource_power_histogram_bin_coordinate_bandwidth(
    average_rbs, resource_blocks
):
    """the bin coordinate and the histogram have the noise bandwidth of one bin:
    a subcarrier, or the 6 subcarriers averaged per half resource block. A full block
    exceeds the 150 kHz analysis bandwidth of the test capture."""
    da = resource_histogram(frame_slots='dddddddddd', average_rbs=average_rbs)

    bandwidth = 12 * RESOURCE_GRID_SCS * resource_blocks
    coord_attrs = da.cellular_resource_power_bin.attrs
    assert coord_attrs['units'] == 'dBm'
    assert coord_attrs['noise_bandwidth'] == pytest.approx(bandwidth)
    assert da.attrs['noise_bandwidth'] == pytest.approx(bandwidth)
    assert da.attrs['resolution_bandwidth'] == coord_attrs['resolution_bandwidth']
    assert 'units' not in da.attrs


# the 2 ms capture spans 2 slots of 14 symbols, but the STFT (28-sample window hopping
# 15 samples over 420 samples) yields 27 windows, so the second slot has 13 symbols
RESOURCE_GRID_SYMBOLS = 27


@pytest.mark.parametrize(
    ('frame_slots', 'expected'),
    [
        ('d' * RESOURCE_GRID_SLOTS, (1.0, 0.0)),
        (
            'd' + 'u' * (RESOURCE_GRID_SLOTS - 1),
            (14 / RESOURCE_GRID_SYMBOLS, 13 / RESOURCE_GRID_SYMBOLS),
        ),
    ],
    ids=['all_downlink', 'downlink_then_uplink'],
)
def test_cellular_resource_power_histogram_splits_the_fraction_by_link_direction(
    frame_slots, expected
):
    """the normalization sums over link direction as well as power bin, so the
    (downlink, uplink) rows share the fraction of 1 in the ratio of the symbols that
    `frame_slots` assigns to each. A link direction without symbols is exactly 0."""
    da = resource_histogram(frame_slots=frame_slots)

    assert tuple(da.link_direction.values) == ('downlink', 'uplink')
    assert_close(da.values[0].sum(axis=-1), expected, rtol=RTOL)


def test_cellular_resource_power_histogram_extended_prefix_slot_has_12_symbols():
    # an extended-prefix slot has 12 OFDM symbols (3GPP TS 38.211 Table 4.3.2-2)
    fs = 120e3
    cap = sa.specs.Capture(
        duration=RESOURCE_GRID_DURATION, sample_rate=fs, analysis_bandwidth=90e3
    )

    da = sa.measurements.cellular_resource_power_histogram(
        sa.testing.tone(RESOURCE_GRID_DURATION, fs),
        cap,
        radio=resource_grid_context(frame_slots='d' + 'u' * (RESOURCE_GRID_SLOTS - 1)),
        **(RESOURCE_GRID_KWS | {'cyclic_prefix': 'extended'}),
    )

    assert_close(da.values[0].sum(axis=-1), (12 / 23, 11 / 23), rtol=RTOL)


# 18 of the 20 DFT bins in the 150 kHz analysis band are summed in pairs into 9
# subcarriers, centered on -60 kHz to 60 kHz in steps of 15 kHz. `apply_mask` nulls
# each subcarrier with a center inside a guard band or on the edge of a guard band.
RETAINED_SUBCARRIERS = {
    (0, 0): 9,
    (22.5e3, 22.5e3): 7,
    (37.5e3, 37.5e3): 5,
    (22.5e3, 37.5e3): 6,
    (15e3, 15e3): 7,
}


@pytest.mark.parametrize(
    'guard_bandwidths',
    list(RETAINED_SUBCARRIERS),
    ids=[
        'no_guard',
        'guard_1_subcarrier',
        'guard_2_subcarriers',
        'guard_1_below_2_above',
        'guard_edge_on_a_subcarrier_center',
    ],
)
def test_cellular_resource_power_histogram_guard_bandwidths(guard_bandwidths):
    """a guard band masks the frequency bins at the edges of the analysis band with
    nan, and the histogram drops nan.

    A constant-envelope input makes every symbol of the grid identical, so each
    retained frequency bin contributes the same count and the smallest non-zero
    fraction is the reciprocal of the retained bin count.
    """
    da = resource_histogram(
        frame_slots='d' * RESOURCE_GRID_SLOTS, guard_bandwidths=guard_bandwidths
    )

    downlink = da.values[0, 0]
    smallest = downlink[downlink > 0].min()
    assert_close(smallest, 1 / RETAINED_SUBCARRIERS[guard_bandwidths], rtol=RTOL)


@pytest.mark.parametrize(
    ('capture', 'kwargs', 'token'),
    [
        (
            # a whole resource block spans 24 half-subcarrier bins, but the 105 kHz
            # analysis band keeps only 14 of the 28
            RESOURCE_GRID_CAPTURE.replace(analysis_bandwidth=RESOURCE_GRID_FS / 2),
            {'average_rbs': True},
            'integration_bandwidth',
        ),
        (
            # 13 symbols: one short of the slot over which average_slots reduces
            RESOURCE_GRID_CAPTURE.replace(duration=1e-3),
            {'average_slots': True},
            'duration must',
        ),
    ],
    ids=[
        'resource_block_wider_than_analysis_band',
        'capture_shorter_than_a_slot',
    ],
)
def test_cellular_resource_power_histogram_rejects_undersized_grids(
    capture: sa.specs.Capture, kwargs: dict[str, bool], token: str
) -> None:
    """`truncate_freqs` and both `binned_mean` calls raise array-shape errors on these
    grids. The validator rejects each grid first, at the measurement path."""
    iq = sa.testing.tone(capture.duration, RESOURCE_GRID_FS)
    with pytest.raises(sa.specs.ValidationError, match=token):
        sa.measurements.cellular_resource_power_histogram(
            iq,
            capture,
            radio=resource_grid_context(frame_slots='d' * RESOURCE_GRID_SLOTS),
            **RESOURCE_GRID_KWS,
            **kwargs,
        )


# %% the subcarrier spacing of the radio context

SPACING_CAPTURE = sa.specs.Capture(duration=20e-3, sample_rate=420e3)
BY_SPACING = {
    'cellular_5g_pss_correlation': (
        capture(CELL_FRAME),
        sa.specs.Cellular5GNRPSSCorrelator(sample_rate=CELL_FS),
    ),
    'cellular_5g_pss_sync': (
        capture(CELL_FRAME),
        sa.specs.Cellular5GNPSSSync(sample_rate=CELL_FS),
    ),
    'cellular_5g_ssb_spectrogram': (
        SPACING_CAPTURE,
        sa.specs.Cellular5GNRSSBSpectrogram(sample_rate=120e3, window='boxcar'),
    ),
    'cellular_cyclic_autocorrelation': (
        capture(CELL_FRAME),
        sa.specs.CellularCyclicAutocorrelator(),
    ),
    'cellular_resource_power_histogram': (
        SPACING_CAPTURE,
        sa.specs.CellularResourcePowerHistogram(window='hamming', **POWER_BINS),
    ),
}


def spacing_context(subcarrier_spacing: float) -> sa.specs.CellularContext:
    return Context(subcarrier_spacing=subcarrier_spacing, center_frequency=3.5e9)


@pytest.mark.parametrize('name', list(BY_SPACING))
def test_contexts_that_differ_in_subcarrier_spacing_give_the_output_of_each_spacing(
    name: str,
) -> None:
    cap, spec = BY_SPACING[name]
    info = analysis_registry.measurements[type(spec)]
    iq = testing.circular_awgn(cap.duration, cap.sample_rate, power=1.0)

    alone = {}
    for scs in (15e3, 30e3):
        sw.util.clear_caches()
        alone[scs] = info.evaluate(iq, cap, spec, True, spacing_context(scs))
    # the `cellular_5g_pss_sync` output for white noise is 0 s at both spacings
    if name != 'cellular_5g_pss_sync':
        assert not alone[15e3].identical(alone[30e3])

    sw.util.clear_caches()
    with register.cache_context(cap):
        for scs in (15e3, 30e3, 15e3, 30e3):
            shared = info.evaluate(iq, cap, spec, True, spacing_context(scs))
            xr.testing.assert_identical(shared, alone[scs])


@pytest.mark.parametrize('scs', [15e3, 30e3], ids=['15kHz', '30kHz'])
def test_ssb_spectrogram_grid_follows_the_spacing_of_the_context(scs: float) -> None:
    cap, spec = BY_SPACING['cellular_5g_ssb_spectrogram']
    iq = testing.circular_awgn(cap.duration, cap.sample_rate, power=1.0)

    da = sa.measurements.cellular_5g_ssb_spectrogram(
        iq, cap, radio=Context(subcarrier_spacing=scs), **spec.to_dict()
    )

    assert da.sizes['cellular_ssb_symbol_index'] == round(28 * scs / 15e3)
    freqs = da.cellular_ssb_baseband_frequency.values
    assert freqs.size == round(spec.sample_rate / scs)
    assert_close(np.diff(freqs), scs, rtol=RTOL_FLOAT64)
    assert da.attrs['noise_bandwidth'] == scs


@pytest.mark.parametrize('scs', [15e3, 30e3], ids=['15kHz', '30kHz'])
def test_autocorrelation_without_spacings_uses_the_spacing_of_the_context(
    scs: float,
) -> None:
    cap, spec = BY_SPACING['cellular_cyclic_autocorrelation']
    assert spec.subcarrier_spacings is None
    iq = testing.circular_awgn(cap.duration, cap.sample_rate, power=1.0)
    # the spacing of the context is not `scs` in the call with `subcarrier_spacings`
    other = 45e3 - scs

    da = sa.measurements.cellular_cyclic_autocorrelation(
        iq, cap, radio=Context(subcarrier_spacing=scs), **spec.to_dict()
    )
    listed = sa.measurements.cellular_cyclic_autocorrelation(
        iq,
        cap,
        radio=Context(subcarrier_spacing=other),
        **spec.replace(subcarrier_spacings=(scs,)).to_dict(),
    )

    assert da.dims == (
        'port',
        'link_direction',
        'candidate_subcarrier_spacing',
        'cyclic_sample_lag',
    )
    assert_array_equal(da.candidate_subcarrier_spacing.values, [scs])
    assert_array_equal(da.cyclic_sample_lag.values, listed.cyclic_sample_lag.values)
    assert_array_equal(da.values, listed.values)


# %% the general measurements registered for the cellular specs

REMAP_CAPTURE = sa.specs.Capture(duration=10e-3, sample_rate=420e3)
# a row is (cellular spec, measurement, a function that returns the keywords of the
# measurement for a subcarrier spacing)
REMAPPED = {
    'spectrogram': (
        sa.specs.CellularSpectrogram(window='hamming'),
        sa.measurements.spectrogram,
        lambda scs: {
            'window': 'hamming',
            **cellular.symbol_stft_fields(scs, 12 * scs),
        },
    ),
    'power_spectral_density': (
        sa.specs.CellularPowerSpectralDensity(window='hamming'),
        sa.measurements.power_spectral_density,
        lambda scs: {
            'window': 'hamming',
            **cellular.symbol_stft_fields(scs, scs),
        },
    ),
    'cyclic_channel_power': (
        sa.specs.CellularCyclicChannelPower(),
        sa.measurements.cyclic_channel_power,
        lambda scs: {
            'cyclic_period': cellular.FRAME_PERIOD,
            'detector_period': cellular.symbol_period(scs),
        },
    ),
    'channel_power_time_series': (
        sa.specs.CellularChannelPowerTimeSeries(),
        sa.measurements.channel_power_time_series,
        lambda scs: {'detector_period': cellular.symbol_period(scs)},
    ),
    'channel_power_histogram': (
        sa.specs.CellularChannelPowerHistogram(**POWER_BINS),
        sa.measurements.channel_power_histogram,
        lambda scs: {
            **POWER_BINS,
            'detector_period': cellular.symbol_period(scs),
        },
    ),
}


@pytest.mark.parametrize('name', list(REMAPPED))
def test_a_cellular_spec_is_evaluated_as_the_measurement_at_the_spacing_of_the_context(
    name: str,
) -> None:
    spec, measurement, fields = REMAPPED[name]
    info = analysis_registry.measurements[type(spec)]
    iq = testing.circular_awgn(
        REMAP_CAPTURE.duration, REMAP_CAPTURE.sample_rate, power=1.0
    )

    outputs = {}
    for scs in (15e3, 30e3):
        radio = Context(subcarrier_spacing=scs)
        outputs[scs] = info.evaluate(iq, REMAP_CAPTURE, spec, True, radio)
        expected = measurement(iq, REMAP_CAPTURE, **fields(scs))
        xr.testing.assert_identical(outputs[scs], expected)

    assert info.name == name
    assert not outputs[15e3].identical(outputs[30e3])
    # the histogram intervals do not depend on the detector period
    if name != 'channel_power_histogram':
        assert outputs[15e3].shape != outputs[30e3].shape


# %% symbol_period

# TS 38.211 §4.3.2: 14 symbols per slot with a normal cyclic prefix, 2**mu slots per
# 1 ms subframe, so 280 symbols per 10 ms frame at 30 kHz (mu = 1)
SYMBOL_30K = Fraction(1, 28000)


@pytest.mark.parametrize(
    'scs, period',
    [(30e3, SYMBOL_30K), (15e3, Fraction(1, 14000))],
    ids=['30kHz', '15kHz'],
)
def test_symbol_period_is_the_frame_over_its_symbol_count(
    scs: float, period: Fraction
) -> None:
    assert cellular.symbol_period(scs) == period


# %% symbol_stft_fields


@pytest.mark.parametrize(
    'cyclic_prefix, symbols_per_slot',
    [('normal', 14), ('extended', 12)],
    ids=['normal', 'extended'],
)
def test_symbol_stft_fields_hop_one_symbol_per_window(
    cyclic_prefix: Literal['normal', 'extended'], symbols_per_slot: int
) -> None:
    # A slot at a subcarrier spacing of 30 kHz is 0.5 ms (3GPP TS 38.211 §4.3.2). A
    # DFT window at a frequency resolution of 15 kHz is 1/15000 s. The hop is
    # `window_fill` times the DFT window, so the hop equals the slot divided by the
    # number of OFDM symbols in the slot.
    fields = cellular.symbol_stft_fields(30e3, 360e3, cyclic_prefix)

    assert fields['frequency_resolution'] == 15e3
    assert fields['integration_bandwidth'] == 360e3
    assert fields['window_fill'] * Fraction(1, 15000) == Fraction(
        1, 2000 * symbols_per_slot
    )
    assert fields['fractional_overlap'] == 1 - fields['window_fill']


# %% the convert functions of the remapped measurement specs

SYMBOL_15K = Fraction(1, 14000)
# A DFT window at a frequency resolution of half the subcarrier spacing spans 2
# subcarrier periods. A hop of 15/28 of that DFT window is one OFDM symbol period with
# a normal cyclic prefix.
SYMBOL_GRID = {
    'fractional_overlap': Fraction(13, 28),
    'window_fill': Fraction(15, 28),
}
# a row is (convert function, cellular spec, the type of the return value, the fields
# set from the subcarrier spacing at 15 kHz and at 30 kHz). A resource block is 12
# subcarriers (TS 38.211 §4.4.4.1). A radio frame is 10 ms (TS 38.211 §4.3.1).
CONVERTED = {
    'spectrogram': (
        cellular.cellular_spectrogram,
        sa.specs.CellularSpectrogram(window='hann', time_aperture=1e-3),
        sa.specs.Spectrogram,
        {
            15e3: {
                **SYMBOL_GRID,
                'frequency_resolution': 7.5e3,
                'integration_bandwidth': 180e3,
            },
            30e3: {
                **SYMBOL_GRID,
                'frequency_resolution': 15e3,
                'integration_bandwidth': 360e3,
            },
        },
    ),
    'power_spectral_density': (
        cellular.cellular_power_spectral_density,
        sa.specs.CellularPowerSpectralDensity(window='hann', time_statistic=('max',)),
        sa.specs.PowerSpectralDensity,
        {
            15e3: {
                **SYMBOL_GRID,
                'frequency_resolution': 7.5e3,
                'integration_bandwidth': 15e3,
            },
            30e3: {
                **SYMBOL_GRID,
                'frequency_resolution': 15e3,
                'integration_bandwidth': 30e3,
            },
        },
    ),
    'cyclic_channel_power': (
        cellular.cellular_cyclic_channel_power,
        sa.specs.CellularCyclicChannelPower(cyclic_statistics=('mean',)),
        sa.specs.CyclicChannelPower,
        {
            15e3: {'cyclic_period': 10e-3, 'detector_period': SYMBOL_15K},
            30e3: {'cyclic_period': 10e-3, 'detector_period': SYMBOL_30K},
        },
    ),
    'channel_power_time_series': (
        cellular.cellular_channel_power_time_series,
        sa.specs.CellularChannelPowerTimeSeries(power_detectors=('rms',)),
        sa.specs.ChannelPowerTimeSeries,
        {15e3: {'detector_period': SYMBOL_15K}, 30e3: {'detector_period': SYMBOL_30K}},
    ),
    'channel_power_time_series_with_a_detector_period': (
        cellular.cellular_channel_power_time_series,
        sa.specs.CellularChannelPowerTimeSeries(detector_period=1e-3),
        sa.specs.ChannelPowerTimeSeries,
        {
            15e3: {'detector_period': Fraction(1, 1000)},
            30e3: {'detector_period': Fraction(1, 1000)},
        },
    ),
    'channel_power_histogram': (
        cellular.cellular_channel_power_histogram,
        sa.specs.CellularChannelPowerHistogram(**POWER_BINS),
        sa.specs.ChannelPowerHistogram,
        {15e3: {'detector_period': SYMBOL_15K}, 30e3: {'detector_period': SYMBOL_30K}},
    ),
    'channel_power_histogram_with_a_detector_period': (
        cellular.cellular_channel_power_histogram,
        sa.specs.CellularChannelPowerHistogram(detector_period=1e-3, **POWER_BINS),
        sa.specs.ChannelPowerHistogram,
        {
            15e3: {'detector_period': Fraction(1, 1000)},
            30e3: {'detector_period': Fraction(1, 1000)},
        },
    ),
}


@pytest.mark.parametrize('scs', [15e3, 30e3], ids=['15kHz', '30kHz'])
@pytest.mark.parametrize('case', list(CONVERTED))
def test_convert_sets_the_fields_that_follow_from_the_spacing_of_the_context(
    case: str, scs: float
) -> None:
    convert, spec, converted_type, derived = CONVERTED[case]

    converted = convert(spec, sa.specs.CellularContext(subcarrier_spacing=scs))

    assert type(converted) is converted_type
    assert {k: getattr(converted, k) for k in derived[scs]} == derived[scs]
    kept = set(sa.specs.helpers.field_names(spec)) - set(derived[scs])
    assert {k: getattr(converted, k) for k in kept} == {
        k: getattr(spec, k) for k in kept
    }
