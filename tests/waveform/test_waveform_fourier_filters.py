"""striqt.waveform.lib.fourier.filters: the COLA overlap design, the FIR low-pass
designs and the STFT-domain response of each, the overlap-add bandpass filter on tones,
and overlap-add convolution, on numpy and cupy.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import gaussian_iq
from hypothesis import given, settings, strategies as st
from numeric_checks import (
    FIR_LEAKAGE,
    assert_close,
    assert_tone_level,
    interior,
    level_error_dB,
    numpy_and_cupy,
    rms,
    tone_frequency,
)
from numpy.testing import assert_array_equal
from waveform_strategies import (
    assert_cola_at_hop,
    cross_backend_sigma,
    noise_waveforms,
    tiled_tone,
)

from striqt.waveform.lib.fourier.fft import fft_tolerance_rms, fftfreq
from striqt.waveform.lib.fourier.filters import (
    _fir_lowpass_fft,
    design_fir_lpf,
    design_oafilter,
    oaconvolve,
    oafilter,
)
from striqt.waveform.power_analysis import level_tolerance_dB


# %% design_oafilter, design_fir_lpf, _fir_lowpass_fft
class TestFilterDesign:
    @pytest.mark.parametrize('window', ['hann', 'blackman', 'blackmanharris'])
    def test_design_oafilter_overlap_satisfies_cola(self, window):
        """the window overlapped at the hop ``nfft_out - noverlap`` sums to a
        constant, and the hop divides the block"""
        nfft = 120
        nfft_out, noverlap, scale, pad_out = design_oafilter(
            40 * nfft, window=window, nfft_out=nfft, nfft=nfft, extend=False
        )
        assert nfft_out == nfft
        assert pad_out == 0
        assert scale == pytest.approx(noverlap / nfft_out)
        assert_cola_at_hop(window, nfft_out, noverlap / nfft_out)

    @pytest.mark.parametrize('window', ['rect', None])
    def test_design_oafilter_rect_window_has_no_overlap(self, window):
        nfft = 120
        design = design_oafilter(
            40 * nfft, window=window, nfft_out=nfft, nfft=nfft, extend=False
        )
        assert design == (nfft, 0, 0, 0)
        assert assert_cola_at_hop(window, nfft, 0) == nfft

        # 1000 samples pad by 80 to 9 hops of 120
        pad = design_oafilter(
            1000, window=window, nfft_out=nfft, nfft=nfft, extend=True
        )[3]
        assert pad == 80

    def test_rect_window_filters_without_overlap(self):
        fs = 1e6
        nfft = 256
        t = np.arange(40 * nfft) / fs
        x = np.exp(2j * np.pi * (fs / nfft) * 4 * t).astype('complex64')

        y = oafilter(x, fs=fs, nfft=nfft, window='rect', passband=(-fs / 8, fs / 8))

        assert y.shape == x.shape
        # the tone completes 4 whole cycles in each block, so the power of the tone
        # is in DFT bin 4 only. The output then differs from `x` by the roundoff of
        # the 2 transforms.
        sigma = fft_tolerance_rms(np.complex64, [nfft, nfft], n_elementwise=2)
        assert_close(y, x, sigma=sigma)

    @pytest.mark.parametrize(
        'size, kws, exc',
        [
            (1200, {'window': 'flattop'}, TypeError),
            (1210, {'window': 'blackman', 'nfft_out': 121}, ValueError),
            (1000, {'window': 'hann'}, ValueError),
            (1230, {'window': 'blackman', 'nfft_out': 123}, ValueError),
            (1200, {'window': 'rect', 'nfft': 125}, ValueError),
            (1000, {'window': 'rect'}, ValueError),
        ],
        ids=[
            'unsupported_window',
            'nfft_out_off_divisor',
            'size_off_hop',
            'odd_nfft_out',
            'odd_nfft',
            'rect_size_off_hop',
        ],
    )
    def test_design_oafilter_errors(self, size, kws, exc):
        kws = {'nfft_out': 120, 'nfft': 120, 'extend': False, **kws}
        with pytest.raises(exc):
            design_oafilter(size, **kws)

    def test_design_oafilter_options(self):
        """the hann hop is half the block, so 1000 samples pad by 20 to 17 hops of 60"""
        pad = design_oafilter(1000, window='hann', nfft_out=120, nfft=120, extend=True)[
            3
        ]
        assert pad == 20

        nfft_out = design_oafilter(
            1200, window='hann', nfft_out=None, nfft=120, extend=False
        )[0]
        assert nfft_out == 120

    @pytest.mark.parametrize(
        'numtaps, dtype',
        [(401, np.float32), (1001, np.float64), (4001, np.float32)],
        ids=['401_float32', '1001_float64', '4001_float32'],
    )
    def test_design_fir_lpf(self, numtaps, dtype):
        """the taps pass the band inside the transition and reject the band beyond
        it, within `FIR_LEAKAGE`, at frequencies more than the main lobe width
        ``4 * fs / numtaps`` from the transition edges"""
        bw, fs, transition = 10e6, 50e6, 250e3
        b = design_fir_lpf(
            bw, fs, numtaps=numtaps, transition_bw=transition, dtype=dtype
        )
        assert b.shape == (numtaps,)
        assert b.dtype == np.dtype(dtype)
        # least-squares passband ripple bounds the DC gain error
        assert abs(level_error_dB(b.sum())) < level_tolerance_dB(FIR_LEAKAGE)

        H = np.abs(np.fft.fft(b.astype(np.float64), n=8 * numtaps))
        freqs = np.fft.fftfreq(H.size, 1 / fs)
        margin = 4 * fs / numtaps
        passband = np.abs(freqs) < bw / 2 - transition / 2 - margin
        stopband = np.abs(freqs) > bw / 2 + transition / 2 + margin
        assert np.abs(H[passband] - 1).max() < FIR_LEAKAGE
        assert H[stopband].max() < FIR_LEAKAGE

    def test_fir_lowpass_fft_response(self):
        """the transition band is centered on the cutoff, as in `design_fir_lpf`: unity
        below ``cutoff - transition/2``, zero above ``cutoff + transition/2``, and
        half gain (-6 dB) at the cutoff"""
        size = 256
        cutoff, transition = 0.1, 0.05
        H = _fir_lowpass_fft(size, 1.0, cutoff=cutoff, transition=transition)
        freqs = fftfreq(size, 1.0)
        assert H.shape == (size,) and H.dtype == np.complex64

        passband = np.abs(freqs) < cutoff - transition / 2 - 2 / size
        stopband = np.abs(freqs) > cutoff + transition / 2 + 2 / size
        assert np.abs(np.abs(H[passband]) - 1).max() < FIR_LEAKAGE
        assert np.abs(H[stopband]).max() < FIR_LEAKAGE
        # the ramp is linear over the transition, so the gain at the cutoff is 1/2
        # within the slope times half a bin
        at_cutoff = np.abs(H[np.argmin(np.abs(freqs - cutoff))])
        assert abs(at_cutoff - 0.5) < (1 / size) / transition / 2 + FIR_LEAKAGE

    def test_fir_lowpass_fft_cutoff_at_or_past_nyquist_is_allpass(self):
        H = _fir_lowpass_fft(256, 1.0, cutoff=0.5, transition=0.05)
        assert H.dtype == np.complex64
        assert_array_equal(H, 1)

    def test_fir_lowpass_fft_transition_is_cut_at_nyquist(self):
        """a transition band that runs past Nyquist ends at Nyquist"""
        size = 256
        H = _fir_lowpass_fft(size, 1.0, cutoff=0.4, transition=0.3)
        freqs = fftfreq(size, 1.0)
        assert H.shape == (size,) and H.dtype == np.complex64

        passband = np.abs(freqs) < 0.4 - 0.15 - 2 / size
        assert np.abs(np.abs(H[passband]) - 1).max() < FIR_LEAKAGE
        # firwin2 constrains an even-length (type II) design to zero gain at nyquist
        assert np.abs(H[np.argmin(freqs)]) < FIR_LEAKAGE

    def test_fir_lowpass_fft_rejects_a_transition_reaching_dc(self):
        with pytest.raises(ValueError):
            _fir_lowpass_fft(256, 1.0, cutoff=0.1, transition=0.3)

    @pytest.mark.parametrize(
        'bw',
        [0.2e6, 0.75e6],
        ids=['reaching_dc', 'reaching_nyquist'],
    )
    def test_design_fir_lpf_rejects_a_transition_reaching_an_edge(self, bw):
        with pytest.raises(ValueError):
            design_fir_lpf(bw, 1e6, numtaps=401, transition_bw=250e3)


# %% oafilter
class TestOafilter:
    FS = 1e6
    NFFT = 256
    NSEG = 40
    PASSBAND = (-0.2e6, 0.2e6)

    def _tone(self, f0):
        return tiled_tone(self.FS, f0, self.NFFT * self.NSEG)

    def _oafilter(self, x, **kws):
        kws = {'window': 'hann', 'passband': self.PASSBAND, **kws}
        return oafilter(x, fs=self.FS, nfft=self.NFFT, **kws)

    @settings(max_examples=20)
    @given(f0_bins=st.integers(min_value=-40, max_value=40))
    def test_passes_in_band_tone(self, f0_bins):
        f0 = f0_bins * self.FS / self.NFFT
        x = self._tone(f0)
        y = self._oafilter(x)
        assert y.shape == x.shape and y.dtype == x.dtype
        yi = interior(y, self.NFFT)
        assert_tone_level(yi)
        assert abs(tone_frequency(yi, self.FS) - f0) <= self.FS / yi.size

    def test_rejects_out_of_band_tone(self):
        y = self._oafilter(self._tone(0.4e6))
        yi = interior(y, self.NFFT)
        # the residual is the hann sidelobe leakage, which falls 18 dB per octave.
        # 50 bins past the passband edge the leakage is near the float32 roundoff floor
        assert level_error_dB(rms(yi)) < -90
        assert level_error_dB(yi).max() < -80

    def test_downsample_length_and_level(self):
        x = self._tone(0.05e6)
        nfft_out = self.NFFT // 2
        y = self._oafilter(x, nfft_out=nfft_out)
        assert y.shape == (round(x.size * nfft_out / self.NFFT),)
        assert_tone_level(interior(y, nfft_out))

    @pytest.mark.parametrize('rows', [None, 2], ids=['1d', '2d_axis_1'])
    def test_extend_pads_a_partial_hop(self, rows):
        f0 = 4 * self.FS / self.NFFT
        x = self._tone(f0)[:-37]
        axis = 0
        if rows is not None:
            x = np.stack([x] * rows)
            axis = 1

        with pytest.raises(ValueError):
            self._oafilter(x, axis=axis)

        y = self._oafilter(x, axis=axis, extend=True)
        assert y.shape == x.shape and y.dtype == x.dtype
        for row in y.reshape(-1, x.shape[axis]):
            yi = interior(row, self.NFFT)
            assert_tone_level(yi)
            assert abs(tone_frequency(yi, self.FS) - f0) <= self.FS / yi.size

    def test_rect_rejects_out_of_band_bin_centered_tone(self):
        y = self._oafilter(self._tone(100 * self.FS / self.NFFT), window='rect')
        # the tone completes 100 whole cycles in each block, so the power of the
        # tone is in DFT bin 100 only. The output is then the roundoff of the 2
        # transforms.
        sigma = fft_tolerance_rms(y.dtype, [self.NFFT, self.NFFT], n_elementwise=2)
        assert_close(y, np.zeros_like(y), sigma=sigma, scale=1.0)

    def test_rect_downsample_shifts_the_passband_center_to_0_hz(self):
        nfft_out = self.NFFT // 4
        x = self._tone(40 * self.FS / self.NFFT)
        y = self._oafilter(
            x, window='rect', nfft_out=nfft_out, passband=(self.FS / 8, self.FS / 4)
        )

        # the passband center is DFT bin 48, so the tone at DFT bin 40 moves to DFT
        # bin -8 in each output block. The tone completes whole cycles in each
        # block, so the phase at each block start stays 0.
        fs_out = self.FS * nfft_out / self.NFFT
        expected = tiled_tone(fs_out, -8 * self.FS / self.NFFT, x.size // 4)
        assert y.dtype == x.dtype
        sigma = fft_tolerance_rms(y.dtype, [self.NFFT, nfft_out], n_elementwise=2)
        assert_close(y, expected, sigma=sigma)

    def test_none_window_selects_rect(self):
        x = gaussian_iq(self.NFFT * self.NSEG)
        assert_array_equal(
            self._oafilter(x, window=None), self._oafilter(x, window='rect')
        )


# %% numpy vs cupy
class TestNumpyCupyCrossComparison:
    def test_design_fir_lpf_on_cupy(self, cupy_available):
        b_np = design_fir_lpf(10e6, 50e6, numtaps=401)
        b_cp = design_fir_lpf(10e6, 50e6, numtaps=401, xp=cupy_available)
        assert isinstance(b_cp, cupy_available.ndarray)
        assert_close(b_cp, b_np)

    @given(x=noise_waveforms(64, 256, dtype=[np.float32, np.float64]))
    def test_oaconvolve(self, cupy_available, x):
        kernel = np.array([0.25, 0.5, 0.25], dtype=x.dtype)
        y_np, y_cp = numpy_and_cupy(cupy_available, oaconvolve, x, kernel, mode='same')
        # overlap-add blocks are at most len(x) long. Anchoring to the input rms
        # accounts for the gain of the kernel
        sigma = cross_backend_sigma(x.dtype, [len(x), len(x)], n_elementwise=1)
        assert_close(y_cp, y_np, sigma=sigma, scale=rms(x))

    @settings(max_examples=10)
    @given(f0_bins=st.integers(min_value=-20, max_value=20))
    def test_oafilter(self, cupy_available, f0_bins):
        fs, nfft = 1e6, 256
        x = tiled_tone(fs, f0_bins * fs / nfft, nfft * 40)

        kws = {'fs': fs, 'nfft': nfft, 'window': 'hann', 'passband': (-0.2e6, 0.2e6)}
        y_np, y_cp = numpy_and_cupy(cupy_available, oafilter, x, **kws)
        # window multiply, fft(nfft), zeroing, ifft(nfft), window multiply, overlap add
        sigma = cross_backend_sigma(x.dtype, [nfft, nfft], n_elementwise=3)
        assert_close(y_cp, y_np, sigma=sigma)
