"""striqt.waveform.lib.fourier.spectrum: the power spectrogram as the real power of the
STFT on the same axes, on numpy and cupy.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from numeric_checks import ATOL, assert_close, elementwise_rtol, numpy_and_cupy
from numpy.testing import assert_array_equal
from waveform_strategies import cross_backend_sigma, noise_waveforms

from striqt.analysis import testing
from striqt.waveform.lib.fourier.fft import (
    fft_tolerance_rms,
    off_peak_floor_dBc,
    on_peak_roundoff,
)
from striqt.waveform.lib.fourier.spectrum import spectrogram
from striqt.waveform.lib.fourier.stft import stft
from striqt.waveform.lib.power import envelope_power_rtol


# %% spectrogram
class TestSpectrogram:
    NFFT = 64

    @pytest.mark.parametrize('return_axis_arrays', [True, False], ids=['axes', 'array'])
    @pytest.mark.parametrize(
        'noverlap', [0, NFFT // 2], ids=['no_overlap', 'half_overlap']
    )
    def test_bin_centered_unit_tone_reads_unit_power_in_one_bin(
        self, noverlap: int, return_axis_arrays: bool
    ) -> None:
        nfft, k = self.NFFT, 5
        x = testing.tone(None, nfft, frequency=k, count=8 * nfft)[0]
        kws = {'fs': nfft, 'window': 'rect', 'nperseg': nfft, 'noverlap': noverlap}

        if return_axis_arrays:
            freqs, times, Sxx = spectrogram(x, **kws)
            stft_freqs, stft_times, _ = stft(x, **kws)
            assert_array_equal(freqs, stft_freqs)
            assert_array_equal(times, stft_times)
        else:
            Sxx = spectrogram(x, return_axis_arrays=False, **kws)

        assert Sxx.dtype == np.float32
        # `spectrogram` scales the rect window to unit mean square, so each window
        # sample is 1. The STFT divides each segment by `nperseg`. Thus, the power of
        # a unit tone in its DFT bin is 1.
        peak_bin = k + nfft // 2
        on_peak_rtol = 2 * on_peak_roundoff(x.dtype) + envelope_power_rtol(
            Sxx.dtype, complex_input=True
        )
        assert_close(Sxx[:, peak_bin], 1.0, rtol=on_peak_rtol)

        off_peak = np.delete(Sxx, peak_bin, axis=1)
        sigma = fft_tolerance_rms(x.dtype, [nfft], n_elementwise=2)
        with np.errstate(divide='ignore'):
            off_peak_dBc = 10 * np.log10(off_peak.max())
        assert off_peak_dBc < off_peak_floor_dBc(sigma, nfft, off_peak.size)

    def test_bin_offset_puts_a_tone_between_2_bins_in_one_bin(self):
        nfft, k = self.NFFT, 5
        x = testing.tone(None, nfft, frequency=k + 0.5, count=8 * nfft)[0]

        Sxx = spectrogram(
            x,
            fs=nfft,
            window='rect',
            nperseg=nfft,
            bin_offset=0.5,
            return_axis_arrays=False,
        )

        peak_bin = k + nfft // 2
        on_peak_rtol = 2 * on_peak_roundoff(x.dtype) + envelope_power_rtol(
            Sxx.dtype, complex_input=True
        )
        assert_close(Sxx[:, peak_bin], 1.0, rtol=on_peak_rtol)
        assert_close(Sxx.sum(axis=1), 1.0, rtol=nfft * on_peak_rtol)


# %% numpy vs cupy
class TestNumpyCupyCrossComparison:
    @given(x=noise_waveforms(min_size=256, max_size=512, dtype=np.complex64))
    def test_spectrogram(self, cupy_available, x):
        kws = {
            'fs': 1e6,
            'window': 'hamming',
            'nperseg': 64,
            'noverlap': 32,
            'truncate': True,
        }
        (freqs_np, times_np, S_np), (freqs_cp, times_cp, S_cp) = numpy_and_cupy(
            cupy_available, spectrogram, x, **kws
        )

        assert_close(
            freqs_cp, freqs_np, rtol=elementwise_rtol(freqs_np.dtype), atol=ATOL
        )
        assert_close(
            times_cp, times_np, rtol=elementwise_rtol(times_np.dtype), atol=ATOL
        )

        # window/nfft and the window multiply, then fft(nperseg), then the |X|**2
        # rounding. For noise-like input the relative rms error of power equals
        # that of amplitude, but the error in one bin grows with sqrt(Sxx), so rtol
        # covers the large bins and atol the small ones.
        sigma = cross_backend_sigma(x.dtype, [64], n_elementwise=3)
        assert_close(S_cp, S_np, rtol=4 * sigma, sigma=sigma)
