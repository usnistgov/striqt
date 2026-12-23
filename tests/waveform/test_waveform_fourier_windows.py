"""striqt.waveform.lib.fourier.windows: window length, normalization, half-band shift,
caching and the ENBW parameter search, on numpy and cupy.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from hypothesis import given, strategies as st
from numeric_checks import ATOL, assert_close, elementwise_rtol, numpy_and_cupy
from numpy.testing import assert_allclose, assert_array_equal

from striqt.waveform.lib.fourier.windows import (
    equivalent_noise_bandwidth,
    find_window_param_from_enbw,
    get_window,
)

WINDOW_NAMES = ['hann', 'hamming', 'blackman', 'blackmanharris', 'bartlett', 'nuttall']


# %% get_window
class TestGetWindow:
    @pytest.mark.parametrize(
        'dtype, expected',
        [(np.float32, np.float32), (np.float64, np.float64), (None, np.float64)],
        ids=['float32', 'float64', 'none_keeps_float64'],
    )
    def test_dtype_follows_argument(self, dtype, expected):
        assert get_window('hann', 16, nzero=4, dtype=dtype).dtype == expected

    @given(
        name=st.sampled_from(WINDOW_NAMES),
        nwindow=st.integers(min_value=8, max_value=256),
    )
    def test_normalization(self, name, nwindow):
        w = get_window(name, nwindow, norm=True)
        assert_allclose(np.mean(np.abs(w) ** 2), 1.0, rtol=1e-6)

    @given(
        name=st.sampled_from(WINDOW_NAMES),
        nwindow=st.integers(min_value=8, max_value=128),
    )
    def test_fftshift_preserves_energy(self, name, nwindow):
        """an odd size shifts by half a sample, so the window is complex"""
        w0 = get_window(name, nwindow, fftshift=False, norm=False)
        w = get_window(name, nwindow, fftshift=True, norm=False)
        assert np.iscomplexobj(w) == bool(nwindow % 2)
        assert_allclose(np.sum(np.abs(w) ** 2), np.sum(w0**2), rtol=1e-6)

    @pytest.mark.parametrize(
        'nzero, before, after',
        # an odd count puts the extra zero after the window
        [(4, 2, 2), (5, 2, 3)],
        ids=['even', 'odd'],
    )
    def test_center_zeros_pads_both_sides(self, nzero, before, after):
        nwindow = 16
        w = get_window('hann', nwindow, nzero=nzero, center_zeros=True, norm=False)
        ws = get_window('hann', nwindow, norm=False)
        assert w.size == nwindow + nzero
        assert_array_equal(w[:before], 0)
        assert_array_equal(w[before : before + nwindow], ws)
        assert w[before + nwindow :].size == after
        assert_array_equal(w[before + nwindow :], 0)

    def test_equivalent_argument_spellings_share_one_cache_entry(self):
        """a call with a dtype string and no `xp` and a call with a numpy dtype object
        and ``xp=np`` hit one cache entry"""
        window, nwindow, nzero = ('kaiser', 11.884), 3840, 3328
        get_window.cache_clear()

        w1 = get_window(window, nwindow, nzero=nzero, dtype='complex64', fftshift=True)
        before = get_window.cache_info()
        w2 = get_window(
            window,
            nwindow,
            nzero,
            dtype=np.dtype('complex64'),
            xp=np,
            norm=True,
            fftshift=True,
        )
        after = get_window.cache_info()

        assert (after.hits, after.misses) == (before.hits + 1, before.misses)
        assert w2 is w1
        assert w1.shape == (nwindow + nzero,)

    @pytest.mark.parametrize('nwindow', [16, 15], ids=['even', 'odd'])
    def test_bin_offset_multiplies_the_window_by_a_phase_ramp(self, nwindow):
        # a `bin_offset` of 0.5 decreases the phase by ``pi / (nwindow + nzero)``
        # per sample
        nzero = 4
        kws = {'nzero': nzero, 'fftshift': True, 'dtype': 'float64'}
        w0 = get_window('hann', nwindow, **kws)
        w = get_window('hann', nwindow, bin_offset=0.5, **kws)

        n = np.arange(nwindow + nzero)
        assert w.dtype == np.complex128
        assert_allclose(
            w, w0 * np.exp(-1j * np.pi * n / (nwindow + nzero)), rtol=1e-12, atol=1e-12
        )
        assert get_window('hann', nwindow, bin_offset=0.5).dtype == np.complex64

    def test_zero_bin_offset_shares_the_cache_entry_of_the_default(self):
        get_window.cache_clear()

        w1 = get_window('hann', 32)
        before = get_window.cache_info()
        w2 = get_window('hann', 32, bin_offset=0)
        shared = get_window.cache_info()
        get_window('hann', 32, bin_offset=0.5)
        after = get_window.cache_info()

        assert w2 is w1
        assert (shared.hits, shared.misses) == (before.hits + 1, before.misses)
        assert after.misses == shared.misses + 1


# %% equivalent_noise_bandwidth and find_window_param_from_enbw
class TestEquivalentNoiseBandwidth:
    def test_enbw_of_rect_and_hann(self):
        assert equivalent_noise_bandwidth('rect', 64) == pytest.approx(1.0, abs=0)
        # the periodic hann window has ENBW exactly 1.5 bins
        assert_allclose(equivalent_noise_bandwidth('hann', 64), 1.5, rtol=1e-6)

    @pytest.mark.parametrize('window', ['kaiser', 'dpss', 'chebwin'])
    def test_find_window_param_reproduces_enbw(self, window):
        target = 1.5
        param = find_window_param_from_enbw(window, target, nfft=1024)
        enbw = equivalent_noise_bandwidth((window, param), 1024)
        # bisect stops at |param error| <= atol=1e-6. The ENBW slope in the
        # parameter is of order 1, so rtol=1e-4 is loose by a factor of 100
        assert_allclose(enbw, target, rtol=1e-4)

    @pytest.mark.parametrize(
        'window, enbw',
        [('kaiser', 1.0), ('hann', 1.5)],
        ids=['enbw_at_rect_limit', 'window_without_parameter'],
    )
    def test_find_window_param_errors(self, window, enbw):
        with pytest.raises(ValueError):
            find_window_param_from_enbw(window, enbw)


# %% numpy vs cupy
class TestNumpyCupyCrossComparison:
    def test_get_window(self, cupy_available):
        """the window designed with ``xp=cupy`` equals the numpy design"""
        dtype = np.float32
        design = functools.partial(get_window, 'hamming', 129, dtype=dtype)
        w_np, w_cp = numpy_and_cupy(cupy_available, design, xp_kwarg='xp')
        assert_close(w_cp, w_np, rtol=elementwise_rtol(dtype), atol=ATOL)
