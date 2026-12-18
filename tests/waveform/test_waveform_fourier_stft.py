"""test `stft`, `istft`, the window stacking helpers, and the frequency-domain edits
of an STFT, on numpy and cupy.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import as_xp, gaussian_iq, iq_waveforms
from hypothesis import given, settings
from numeric_checks import (
    RTOL_FLOAT64,
    assert_close,
    interior,
    numpy_and_cupy,
    to_numpy,
)
from numpy.testing import assert_allclose, assert_array_equal
from waveform_strategies import cross_backend_sigma, noise_waveforms

from striqt.waveform.lib.arrays import accum_rtol
from striqt.waveform.lib.fourier.fft import fft_tolerance_rms, fftfreq
from striqt.waveform.lib.fourier.stft import (
    _stack_stft_windows,
    _unstack_stft_windows,
    downsample_stft,
    istft,
    stft,
    zero_stft_by_freq,
)


# %% stft
class TestStft:
    @pytest.mark.parametrize('noverlap', [0, 32])
    def test_transposed_input_gives_a_c_contiguous_result(self, noverlap):
        """the result of a Fortran-ordered input is C-contiguous and equals the result
        of the C-ordered input"""
        x = gaussian_iq(2 * 512, dtype=np.complex64, seed=1).reshape(2, 512)
        kws = {'fs': 1e6, 'window': 'hamming', 'nperseg': 64, 'noverlap': noverlap}

        _, _, X = stft(np.asfortranarray(x), axis=1, truncate=True, **kws)
        _, _, X_c = stft(np.ascontiguousarray(x), axis=1, truncate=True, **kws)

        assert X.flags.c_contiguous
        assert_array_equal(X, X_c)

    @pytest.mark.parametrize(
        'size, noverlap, truncate, nseg',
        [
            (128, 0, False, 2),
            (100, 0, False, None),
            (96, 32, False, 2),
            (100, 32, False, None),
            (100, 0, True, 1),
            (100, 32, True, 2),
        ],
        ids=[
            'whole',
            'partial_rejected',
            'whole_overlapped',
            'partial_overlapped_rejected',
            'partial_dropped',
            'partial_overlapped_dropped',
        ],
    )
    def test_partial_segment_is_dropped_or_rejected(
        self, size: int, noverlap: int, truncate: bool, nseg: int | None
    ) -> None:
        x = np.ones(size, dtype=np.complex64)
        kws = {
            'fs': 1e6,
            'window': 'hamming',
            'nperseg': 64,
            'noverlap': noverlap,
            'truncate': truncate,
        }
        if nseg is None:
            with pytest.raises(ValueError):
                stft(x, **kws)
        else:
            freqs, times, X = stft(x, **kws)
            assert X.shape == (nseg, 64)
            assert X.dtype == x.dtype
            # segment k starts k hops of 64 - noverlap samples after the first sample
            hop = 64 - noverlap
            assert_allclose(times, np.arange(nseg) * hop / 1e6, rtol=1e-12)
            assert_array_equal(freqs, fftfreq(64, 1e6))

    def test_array_window_matches_named_window(self):
        from scipy import signal

        x = gaussian_iq(512)
        w = signal.windows.get_window('hann', 64, fftbins=True).astype(np.complex64)

        _, _, X_named = stft(x, fs=1.0, window='hann', nperseg=64)
        _, _, X_array = stft(x, fs=1.0, window=w, nperseg=64)

        # the array path multiplies the window by a rect window, so the 2 paths
        # differ by 1 elementwise multiply
        sigma = fft_tolerance_rms(np.complex64, [64], n_elementwise=2)
        assert_close(X_array, X_named, sigma=sigma)

    @pytest.mark.parametrize('window', [None, 'rect'], ids=['none', 'rect'])
    def test_unwindowed_constant_fills_the_dc_bin(self, window):
        # the unnormalized FFT of a constant 1 over an `nfft`-sample segment is
        # `nfft` in the DC bin
        nfft, nseg = 64, 8
        x = np.ones(nfft * nseg, dtype=np.complex64)

        X = stft(
            x, fs=1.0, window=window, nperseg=nfft, noverlap=0, return_axis_arrays=False
        )

        expected = np.zeros((nseg, nfft), dtype=np.complex64)
        expected[:, nfft // 2] = nfft
        sigma = fft_tolerance_rms(np.complex64, [nfft], n_elementwise=1)
        assert_close(X, expected, sigma=sigma)

    @pytest.mark.parametrize('window', ['hann', 'array'])
    @pytest.mark.parametrize('noverlap', [0, 24], ids=['no_overlap', 'overlap'])
    def test_bin_offset_evaluates_the_dft_half_a_bin_above_each_bin(
        self, window: str, noverlap: int
    ) -> None:
        # noise has power at every frequency, so an error in the phase ramp for
        # `bin_offset` over part of the taper changes the power in every DFT bin
        from scipy import signal

        nfft, bin_offset = 64, 0.5
        hop = nfft - noverlap
        x = gaussian_iq(8 * nfft)
        taper = signal.windows.get_window('hann', nfft, fftbins=True)
        taper /= np.sqrt(np.mean(taper**2))

        freqs, _, X = stft(
            x,
            fs=1.0,
            window=window if window == 'hann' else taper.astype(np.float32),
            nperseg=nfft,
            noverlap=noverlap,
            norm='power',
            bin_offset=bin_offset,
        )

        n = np.arange(nfft)
        bins = np.arange(nfft) - nfft // 2 + bin_offset
        kernel = np.exp(-2j * np.pi * np.outer(bins, n) / nfft)
        starts = np.arange(0, x.size - nfft + 1, hop)
        segments = np.stack([x[s : s + nfft] for s in starts]).astype(np.complex128)
        expected = (segments * taper) @ kernel.T / nfft

        sigma = fft_tolerance_rms(np.complex64, [nfft], n_elementwise=2)
        assert_close(X, expected, sigma=sigma)
        assert_allclose(freqs, bins / nfft, rtol=1e-12)
        assert_array_equal(freqs, fftfreq(nfft, 1.0, bin_offset=bin_offset))

    def test_bin_offset_with_real_input_is_rejected(self):
        x = np.ones(512, dtype=np.float32)
        with pytest.raises(ValueError):
            stft(x, fs=1.0, window='hann', nperseg=64, bin_offset=0.5)

    def test_unknown_norm_is_rejected(self):
        x = np.ones(512, dtype=np.complex64)
        with pytest.raises(TypeError):
            stft(x, fs=1.0, window='hann', nperseg=64, norm='bogus')

    def test_no_overlap_writes_in_place(self):
        x = gaussian_iq(512)
        kws = {'fs': 1.0, 'window': 'hann', 'nperseg': 64}
        _, _, X_ref = stft(x, **kws)

        y = x.copy()
        X = stft(y, overwrite_x=True, return_axis_arrays=False, **kws)
        assert np.shares_memory(X, y)
        assert_array_equal(X, X_ref)

        out = np.empty((8, 64), dtype=np.complex64)
        X = stft(x, out=out, return_axis_arrays=False, **kws)
        assert np.shares_memory(X, out)
        assert_array_equal(X, X_ref)


# %% istft
class TestIstft:
    NFFT = 64

    def _roundtrip_sigma(self, dtype):
        # window multiply, fft, ifft, fftshift multiply and the overlap-add
        return fft_tolerance_rms(dtype, [self.NFFT, self.NFFT], n_elementwise=3)

    @pytest.mark.parametrize('window', ['hann', 'hamming'])
    @pytest.mark.parametrize('overwrite_x', [False, True], ids=['copy', 'in_place'])
    @settings(max_examples=10)
    @given(x=iq_waveforms(min_size=8 * NFFT, max_size=16 * NFFT, multiple_of=NFFT))
    def test_cola_roundtrip_is_identity(self, x, window, overwrite_x):
        nfft = self.NFFT
        _, _, X = stft(x, fs=1.0, window=window, nperseg=nfft, noverlap=nfft // 2)
        y = istft(X, nfft=nfft, noverlap=nfft // 2, overwrite_x=overwrite_x)

        assert y.dtype == x.dtype
        assert y.shape == x.shape
        sigma = self._roundtrip_sigma(x.dtype)
        assert_close(interior(y, nfft), interior(x, nfft), sigma=sigma)

    def test_forward_norm_returns_nfft_times_the_backward_norm(self):
        nfft = self.NFFT
        x = gaussian_iq((16 * nfft,))
        _, _, X = stft(x, fs=1.0, window='hann', nperseg=nfft, noverlap=nfft // 2)

        scaled = istft(X, nfft=nfft, noverlap=nfft // 2)
        unscaled = istft(X, nfft=nfft, noverlap=nfft // 2, norm='forward')

        sigma = self._roundtrip_sigma(x.dtype)
        assert_close(unscaled, nfft * scaled, sigma=sigma)

    @settings(max_examples=30)
    @given(x=iq_waveforms(min_size=8 * NFFT, max_size=16 * NFFT, multiple_of=NFFT))
    def test_no_overlap_roundtrip_is_identity(self, x):
        """istft(stft(x)) reproduces x with a rectangular window and no overlap."""
        nfft = self.NFFT
        _, _, X = stft(x, fs=1.0, window='rect', nperseg=nfft, noverlap=0)
        y = istft(X, nfft=nfft, noverlap=0)

        assert y.dtype == x.dtype
        assert y.shape == x.shape
        assert_close(y, x, sigma=self._roundtrip_sigma(x.dtype))

    @settings(max_examples=20)
    @given(x=iq_waveforms(min_size=8 * NFFT, max_size=16 * NFFT, multiple_of=NFFT))
    def test_fftfreq_order_bins_skip_the_shift(self, x):
        """bins rolled into `fftfreq` order with ``fftshift=False`` reconstruct the
        same waveform as the ascending-order bins with the time-domain shift"""
        nfft = self.NFFT
        _, _, X = stft(x, fs=1.0, window='hann', nperseg=nfft, noverlap=nfft // 2)
        y_shifted = istft(X.copy(), nfft=nfft, noverlap=nfft // 2)
        y_rolled = istft(
            np.fft.ifftshift(X, axes=1), nfft=nfft, noverlap=nfft // 2, fftshift=False
        )
        # one inverse FFT each on differently ordered bins, and the shift multiply
        sigma = fft_tolerance_rms(x.dtype, [nfft], n_elementwise=1)
        assert_close(y_rolled, y_shifted, sigma=sigma)

    @pytest.mark.parametrize(
        'size',
        [NFFT, 5 * NFFT + 8, 8 * NFFT],
        ids=['one_window', 'partial_hop', 'untrimmed'],
    )
    def test_size_trims_output(self, size: int) -> None:
        nfft = self.NFFT
        x = gaussian_iq(8 * nfft)
        _, _, X = stft(x, fs=1.0, window='hann', nperseg=nfft, noverlap=nfft // 2)
        untrimmed = istft(X.copy(), nfft=nfft, noverlap=nfft // 2)
        y = istft(X, size, nfft=nfft, noverlap=nfft // 2)
        trim = (untrimmed.size - size) // 2
        assert_array_equal(y, untrimmed[trim : trim + size])

    def test_out_buffer_is_used(self):
        """the reconstruction of a constant is written into `out` at unit level"""
        nfft = self.NFFT
        x = np.ones(8 * nfft, dtype=np.complex64)
        _, _, X = stft(x, fs=1.0, window='hann', nperseg=nfft, noverlap=nfft // 2)
        out = np.empty(X.size, dtype=X.dtype)
        y = istft(X, nfft=nfft, noverlap=nfft // 2, out=out)
        assert np.shares_memory(y, out)
        sigma = self._roundtrip_sigma(x.dtype)
        assert_close(interior(y, nfft), interior(x, nfft), sigma=sigma)

    @pytest.mark.parametrize('hop_divisor', [2, 4])
    def test_stack_unstack_roundtrip(self, hop_divisor):
        nfft = self.NFFT
        noverlap = nfft - nfft // hop_divisor
        x = gaussian_iq(8 * nfft)
        window = np.ones(nfft, dtype=np.complex64)

        stacked = _stack_stft_windows(x, window, nfft, noverlap, norm=None)
        assert stacked.shape == ((x.size - nfft) // (nfft - noverlap) + 1, nfft)
        y = _unstack_stft_windows(stacked, noverlap=noverlap, nperseg=nfft)

        # only the overlap-add sums round
        sigma = accum_rtol(np.float32, hop_divisor)
        assert_close(interior(y, nfft), interior(x, nfft), sigma=sigma)

    @pytest.mark.parametrize('count', [1, 2, 7, 8], ids=lambda n: f'{n}_windows')
    @pytest.mark.parametrize('axis', [0, 1])
    @pytest.mark.parametrize('hop_divisor', [2, 4])
    def test_unstack_equals_the_window_by_window_sum(
        self, xp, hop_divisor, axis, count
    ):
        nfft = 16
        hop = nfft // hop_divisor
        shape = (count, nfft, 3) if axis == 0 else (2, count, nfft)
        y_np = gaussian_iq(shape)

        y = _unstack_stft_windows(
            as_xp(xp, y_np), noverlap=nfft - hop, nperseg=nfft, axis=axis
        )

        windows = np.moveaxis(y_np, (axis, axis + 1), (0, 1))
        ref = np.zeros((count * hop + nfft - hop,) + windows.shape[2:], 'complex64')
        for k in range(count):
            ref[k * hop : k * hop + nfft] += windows[k]
        ref = np.moveaxis(ref, 0, axis)
        assert y.shape == ref.shape
        if hop_divisor == 2:
            # each sample is the sum of at most 2 terms, so the order has no effect
            assert_array_equal(to_numpy(y), ref)
        else:
            assert_close(y, ref, sigma=accum_rtol(np.float32, hop_divisor))


# %% zero_stft_by_freq and downsample_stft
class TestStftFrequencyEditing:
    NFFT = 64
    NSEG = 8

    def _stft(self, fs, dtype=np.complex64):
        x = gaussian_iq(self.NFFT * self.NSEG, dtype)
        freqs, _, Y = stft(x, fs=fs, window='rect', nperseg=self.NFFT, noverlap=0)
        return freqs, Y

    @pytest.mark.parametrize(
        'edge_shift_bins',
        [0, 0.5, 16],
        ids=['on_grid', 'off_grid', 'above_the_last_bin'],
    )
    def test_zero_stft_by_freq_zeroes_outside_passband(self, edge_shift_bins):
        fs = 1e6
        freqs, Y = self._stft(fs)
        hi = fs / 4 + edge_shift_bins * fs / self.NFFT
        # the passband is half-open, so a bin centered on the upper cutoff is zeroed
        inside = (freqs >= -hi) & (freqs < hi)

        Yz = zero_stft_by_freq(freqs, Y.copy(), passband=(-hi, hi))
        assert_array_equal(Yz[:, ~inside], 0)
        assert_array_equal(Yz[:, inside], Y[:, inside])

    def test_downsample_stft_keeps_center_band(self):
        freqs, Y = self._stft(1e6)
        nfft_out = self.NFFT // 2
        lo = self.NFFT // 2 - nfft_out // 2

        freqs_out, Yo = downsample_stft(freqs, Y, nfft_out)
        assert Yo.shape == (self.NSEG, nfft_out)
        assert freqs_out.shape == (nfft_out,)
        assert_array_equal(Yo, Y[:, lo : lo + nfft_out])
        assert not np.shares_memory(Yo, Y)
        assert_allclose(np.diff(freqs_out), freqs[1] - freqs[0], rtol=1e-12)

    def test_downsample_stft_zero_pads_when_upsampling(self):
        freqs, Y = self._stft(1e6)
        nfft_out = 2 * self.NFFT
        pad = (nfft_out - self.NFFT) // 2

        _, Yo = downsample_stft(freqs, Y, nfft_out)
        assert Yo.shape == (self.NSEG, nfft_out)
        assert_array_equal(Yo[:, :pad], 0)
        assert_array_equal(Yo[:, pad + self.NFFT :], 0)
        assert_array_equal(Yo[:, pad : pad + self.NFFT], Y)

    @pytest.mark.parametrize(
        'edge_shift_bins',
        [0, -0.5],
        ids=['on_grid', 'off_grid'],
    )
    def test_downsample_stft_passband_zeroing(self, edge_shift_bins):
        fs = 1e6
        freqs, Y = self._stft(fs)
        nfft_out = self.NFFT // 2
        # a passband half as wide as the output leaves a quarter zeroed on each side.
        # Shifting both half-open edges down by less than a bin selects the same bins.
        shift = edge_shift_bins * fs / self.NFFT
        passband = (-fs / 8 + shift, fs / 8 + shift)
        _, Yo = downsample_stft(freqs, Y, nfft_out, passband=passband)
        quarter = nfft_out // 4
        assert_array_equal(Yo[:, :quarter], 0)
        assert_array_equal(Yo[:, -quarter:], 0)
        assert np.all(Yo[:, quarter:-quarter] != 0)

    def test_downsample_stft_centers_an_odd_width_passband_on_dc(self):
        fs = 1e6
        freqs, Y = self._stft(fs)
        nfft_out = self.NFFT // 2
        half_width = nfft_out // 4
        step = fs / self.NFFT
        # 2 * half_width + 1 passband bins leave an odd number of zeroed bins
        passband = (-half_width * step, (half_width + 0.5) * step)
        _, Yo = downsample_stft(freqs, Y, nfft_out, passband=passband)

        band_in = slice(self.NFFT // 2 - half_width, self.NFFT // 2 + half_width + 1)
        band_out = slice(nfft_out // 2 - half_width, nfft_out // 2 + half_width + 1)
        assert_array_equal(Yo[:, band_out], Y[:, band_in])
        assert_array_equal(Yo[:, : band_out.start], 0)
        assert_array_equal(Yo[:, band_out.stop :], 0)

    def test_downsample_stft_out_buffer(self):
        """the result is written into `out` when `out` is a fresh buffer and when
        `out` is the input"""
        freqs, Y = self._stft(1.0)
        nfft_out = self.NFFT // 2
        passband = (-0.125, 0.125)

        _, expected = downsample_stft(freqs, Y, nfft_out, passband=passband)
        out = np.empty_like(Y)
        _, Yo = downsample_stft(freqs, Y, nfft_out, passband=passband, out=out)
        assert np.shares_memory(Yo, out)
        assert_array_equal(Yo, expected)

        _, expected = downsample_stft(freqs, Y, nfft_out)
        _, Yo = downsample_stft(freqs, Y, nfft_out, out=Y)
        assert np.shares_memory(Yo, Y)
        assert_array_equal(Yo, expected)


# %% numpy vs cupy
class TestNumpyCupyCrossComparison:
    NFFT = 64

    @given(x=noise_waveforms(min_size=256, max_size=512, dtype=np.complex64))
    def test_stft(self, cupy_available, x):
        kws = {
            'fs': 1e6,
            'window': 'hamming',
            'nperseg': 64,
            'noverlap': 32,
            'truncate': True,
        }
        (freqs_np, times_np, X_np), (freqs_cp, times_cp, X_cp) = numpy_and_cupy(
            cupy_available, stft, x, **kws
        )

        assert_close(freqs_cp, freqs_np, rtol=RTOL_FLOAT64, atol=0)
        assert_close(times_cp, times_np, rtol=RTOL_FLOAT64, atol=0)

        # window/nfft and the window multiply, then fft(nperseg)
        sigma = cross_backend_sigma(x.dtype, [64], n_elementwise=2)
        assert_close(X_cp, X_np, sigma=sigma)

    @given(x=iq_waveforms(min_size=8 * NFFT, max_size=16 * NFFT, multiple_of=NFFT))
    def test_istft_roundtrip(self, cupy_available, x):
        nfft = self.NFFT

        def roundtrip(x):
            _, _, X = stft(x, fs=1.0, window='hann', nperseg=nfft, noverlap=nfft // 2)
            return istft(X, nfft=nfft, noverlap=nfft // 2)

        y_np, y_cp = numpy_and_cupy(cupy_available, roundtrip, x)
        sigma = cross_backend_sigma(x.dtype, [nfft, nfft], n_elementwise=3)
        assert_close(y_cp, y_np, sigma=sigma)

    def test_stft_frequency_editing(self, cupy_available):
        x = gaussian_iq(8 * 64)
        freqs, _, Y = stft(x, fs=1.0, window='rect', nperseg=64, noverlap=0)

        def zeroed(freqs, Y):
            return zero_stft_by_freq(freqs, Y.copy(), passband=(-0.25, 0.25))

        Yz_np, Yz_cp = numpy_and_cupy(cupy_available, zeroed, freqs, Y)
        assert_array_equal(Yz_cp, Yz_np)

        (fo_np, Yo_np), (fo_cp, Yo_cp) = numpy_and_cupy(
            cupy_available, downsample_stft, freqs, Y, 32
        )
        assert_array_equal(Yo_cp, Yo_np)
        assert_close(fo_cp, fo_np, rtol=RTOL_FLOAT64)
