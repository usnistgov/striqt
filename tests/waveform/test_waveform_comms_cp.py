"""striqt.waveform.lib.comms.cp: the cyclic-prefix correlation against a float64
numpy reference and on a synthetic OFDM waveform, on numpy and cupy.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import as_xp, gaussian_iq, iq_waveforms
from hypothesis import example, given, strategies as st
from numeric_checks import assert_close, reference_power
from waveform_strategies import phy_5g

from striqt.waveform.lib.comms import cp
from striqt.waveform.lib.comms.phy_3gpp import Phy3GPP


def corr_atol_for(x: np.ndarray, n_inds: int, norm: bool) -> float:
    """return `cp.corr_atol` for `n_inds` index pairs with the dtype and peak power
    scale of `x`."""
    scale = float(np.abs(x).max() ** 2)
    return cp.corr_atol(x.dtype, n_inds, norm, scale=scale)


def ofdm_slots(phy: Phy3GPP, n_slots: int) -> np.ndarray:
    """return `n_slots` contiguous slots of unit-power QPSK OFDM symbols with cyclic
    prefixes."""
    rng = np.random.default_rng(0)
    nfft = int(phy.nfft)
    qpsk = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)

    parts = []
    for _ in range(n_slots):
        for ncp in phy.cp_sizes:
            body = np.fft.ifft(rng.choice(qpsk, size=nfft)) * np.sqrt(nfft)
            parts += [body[-int(ncp) :], body]
    return np.concatenate(parts).astype(np.complex64)


def cp_case() -> tuple[Phy3GPP, np.ndarray, np.ndarray]:
    """return (phy, waveform, cyclic prefix indexes) at 30 kHz over every slot of a
    frame."""
    phy = phy_5g(30e3)
    n_slots = phy.SCS_TO_SLOTS_PER_FRAME[30e3]
    return phy, ofdm_slots(phy, n_slots), phy.index_cyclic_prefix(slots='all')


def corr_reference(inds, x, nfft, ncp, norm):
    """return the float64 cyclic-prefix correlation of `cp.correlate_cyclic_shift`.

    Index pairs that run past the end of `x` are dropped.
    """
    xc = np.asarray(x).astype(np.complex128)
    inds = np.asarray(inds)
    out = np.empty(nfft + ncp, dtype=np.complex128)

    for j in range(nfft + ncp):
        ix = inds + j
        valid = ix + nfft < xc.shape[0]
        a = xc[ix[valid]]
        b = xc[ix[valid] + nfft]
        corr = np.sum(a * b.conj())
        if norm:
            corr /= np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))
        else:
            corr /= inds.size
        out[j] = corr

    return out


@st.composite
def corr_cases(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, int, int, bool]:
    """draw (inds, x, nfft, ncp, norm) arguments with arbitrary index sets.

    The waveform length ranges from one at which only the smallest index keeps every
    pair inside `x` to one at which every index does. The indices are in arbitrary
    order. `ncp` is the index count.
    """
    nfft = draw(st.sampled_from([32, 64, 128]))
    ncp = draw(st.integers(min_value=1, max_value=8))
    positions = st.integers(min_value=0, max_value=2 * nfft)
    inds = draw(st.lists(positions, min_size=ncp, max_size=ncp, unique=True))
    inds = np.asarray(inds, dtype=np.int64)
    # every lag keeps at least one valid pair (from the smallest index) so the
    # correlation is defined. Larger indexes may still run past the end of x
    min_size = int(inds.min()) + 2 * nfft + ncp
    full_size = int(inds.max()) + 2 * nfft + ncp
    size = draw(st.integers(min_value=min_size, max_value=full_size))
    x = draw(iq_waveforms(min_size=size, max_size=size))
    norm = draw(st.booleans())
    return inds, x, nfft, ncp, norm


def runs_cases():
    """draw (inds, x, nfft, ncp, norm) arguments with 3GPP-style index sets.

    `inds` has shape ``(n_symbols, ncp)``, with each row the ``ncp`` consecutive
    samples from a symbol start. The starts are sorted and at least ``nfft + ncp``
    apart. The waveform length is drawn as in `corr_cases`, and some examples run the
    pairs of the last symbols past the end of `x`.
    """

    @st.composite
    def _case(draw):
        nfft = draw(st.sampled_from([32, 64, 128]))
        ncp = draw(st.integers(min_value=4, max_value=nfft // 4))
        n_symbols = draw(st.integers(min_value=1, max_value=6))
        first = draw(st.integers(min_value=0, max_value=nfft))
        gaps = st.integers(min_value=nfft + ncp, max_value=2 * nfft)
        steps = draw(st.lists(gaps, min_size=n_symbols - 1, max_size=n_symbols - 1))
        starts = first + np.cumsum([0, *steps], dtype=np.int64)
        inds = starts[:, np.newaxis] + np.arange(ncp, dtype=np.int64)
        min_size = int(starts.min()) + 2 * nfft + ncp
        full_size = int(starts.max()) + 2 * nfft + ncp
        size = draw(st.integers(min_value=min_size, max_value=full_size))
        x = draw(iq_waveforms(min_size=size, max_size=size))
        norm = draw(st.booleans())
        return inds, x, nfft, ncp, norm

    return _case()


def out_of_range_before_valid(norm):
    """return a `corr_cases` tuple in which the first index runs past the end of `x`
    at every lag and the second index stays inside `x` at every lag."""
    nfft, ncp = 32, 2
    x = gaussian_iq(3 * nfft, seed=0)
    inds = np.array([2 * nfft, 0], dtype=np.int64)
    return inds, x, nfft, ncp, norm


def assert_matches_reference(out, inds, x, nfft, ncp, norm):
    expected = corr_reference(inds, x, nfft, ncp, norm)
    assert_close(out, expected, atol=corr_atol_for(x, inds.size, norm))


class TestCorrelateCyclicShiftAgainstReference:
    @example(case=out_of_range_before_valid(norm=False))
    @example(case=out_of_range_before_valid(norm=True))
    @given(case=corr_cases())
    def test_arbitrary_index_order(self, xp, case):
        inds, x, nfft, ncp, norm = case
        inds_xp, x_xp = as_xp(xp, inds[np.newaxis, :], x)

        out = cp.correlate_cyclic_shift(inds_xp, x_xp, nfft, norm=norm)
        assert isinstance(out, xp.ndarray)
        assert out.shape == (nfft + ncp,)
        assert out.dtype == x.dtype
        assert_matches_reference(out, inds, x, nfft, ncp, norm)

        buffer = xp.empty(nfft + ncp, dtype=x.dtype)
        ret = cp.correlate_cyclic_shift(inds_xp, x_xp, nfft, norm=norm, out=buffer)
        assert ret is buffer
        assert_matches_reference(ret, inds, x, nfft, ncp, norm)

    @given(case=runs_cases())
    def test_consecutive_prefix_runs(self, xp, case):
        inds, x, nfft, ncp, norm = case
        inds_xp, x_xp = as_xp(xp, inds, x)
        out = cp.correlate_cyclic_shift(inds_xp, x_xp, nfft, norm=norm)
        assert out.shape == (nfft + ncp,)
        assert_matches_reference(out, inds, x, nfft, ncp, norm)


class TestCorrelateCyclicShift:
    """cyclic prefix correlation on a synthetic OFDM waveform at the 3GPP cyclic
    prefix indexes"""

    def test_normalized_correlation_peaks_at_zero_lag(self):
        phy, x, inds = cp_case()
        ncp = int(phy.cp_sizes[1])

        R = np.abs(cp.correlate_cyclic_shift(inds, x, phy.nfft, norm=True))
        assert R.shape == (phy.nfft + ncp,)

        # the cyclic prefix is an exact copy of the symbol tail
        assert R[0] == pytest.approx(1, abs=corr_atol_for(x, inds.size, norm=True))

        # partial overlap decays linearly over the prefix length. The remaining
        # pairs are independent QPSK products that average out
        lags = np.arange(ncp)
        assert_close(R[:ncp], 1 - lags / ncp, atol=0.1)
        assert R[ncp : phy.nfft].max() < 0.1

    def test_unnormalized_zero_lag_is_prefix_power(self):
        phy, x, inds = cp_case()

        R = cp.correlate_cyclic_shift(inds, x, phy.nfft, norm=False)
        power = reference_power(x[inds.ravel()]).mean()
        assert R[0] == pytest.approx(power, abs=corr_atol_for(x, inds.size, norm=False))
        assert R.dtype == x.dtype
