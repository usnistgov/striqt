"""striqt.waveform.lib.comms.phy_3gpp: the 3GPP frame model (FFT size, cyclic prefix
sizes and start indices, slot period) checked against an independent restatement of
TS 38.211 5.3.1 and a loop construction of the cyclic prefix index tensor.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, strategies as st
from numeric_checks import assert_close
from numpy.testing import assert_array_equal
from waveform_strategies import (
    FS,
    SCS_5G,
    khz_id,
    msps_id,
    phy_5g,
    standard_symbol_starts,
)

from striqt.waveform.lib.comms import phy_3gpp

# 3GPP TS 38.211 Table 4.3.2-1: 10 * subcarrier_spacing/15e3 slots per 10 ms frame
SLOT_PERIODS = {15e3: 1e-3, 30e3: 0.5e-3, 60e3: 0.25e-3, 120e3: 125e-6, 240e3: 62.5e-6}


SLOT_STRUCTURE_CASES = [
    pytest.param(
        sample_rate,
        scs,
        generation,
        id=f'{khz_id(scs)}-{msps_id(sample_rate)}-{generation}',
    )
    for scs in SCS_5G
    for sample_rate in [3.84e6, 7.68e6, 15.36e6, 30.72e6, 61.44e6]
    for generation in (('4G', '5G') if sample_rate == 15.36e6 else ('5G',))
    if (144 * round(sample_rate / scs)) % 2048 == 0
]


def cp_index_reference(scs, sample_rate, frames, symbols, slots):
    """return the cyclic prefix index tensor built from `standard_symbol_starts`.

    The axis order is (OFDM symbol, slot, radio frame, cyclic prefix sample), with
    singleton axes removed.
    """
    # a radio frame is 10 subframes of 1 ms, each with scs / 15 kHz slots of 14 OFDM
    # symbols (3GPP TS 38.211 §4.3.1 and §4.3.2)
    slots_per_subframe = round(scs / 15e3)
    symbols = range(14) if symbols == 'all' else symbols
    slots = range(10 * slots_per_subframe) if slots == 'all' else slots
    count = 14 * slots_per_subframe
    symbol_starts, cp_sizes = standard_symbol_starts(scs, sample_rate, count)
    ncp = int(cp_sizes.min())

    inds = np.empty((len(symbols), len(slots), len(frames), ncp), dtype=int)
    for a, symbol in enumerate(symbols):
        for b, slot in enumerate(slots):
            for c, frame in enumerate(frames):
                subframe, slot_in_subframe = divmod(slot, slots_per_subframe)
                start = (
                    frame * round(10e-3 * sample_rate)
                    + subframe * round(1e-3 * sample_rate)
                    + symbol_starts[14 * slot_in_subframe + symbol]
                )
                inds[a, b, c] = start + np.arange(ncp)
    return inds.squeeze()


class TestPhy3GPP:
    def test_lte_and_5g_agree_at_15khz(self):
        # the LTE normal cyclic prefix is 160 samples in the first OFDM symbol of each
        # 0.5 ms slot and 144 samples in the other 6, at 30.72 MS/s (3GPP TS 36.211
        # §5.6). A 1 ms subframe has 2 slots
        sample_rate = 15.36e6
        scale = sample_rate / 30.72e6
        expected = 2 * [round(160 * scale), *(6 * [round(144 * scale)])]

        lte = phy_3gpp.Phy3GPP(1, sample_rate=sample_rate, generation='4G')
        nr = phy_3gpp.Phy3GPP(1, sample_rate=sample_rate, generation='5G')
        assert_array_equal(lte.cp_sizes, expected)
        assert_array_equal(nr.cp_sizes, expected)
        assert lte.nfft == nr.nfft == round(sample_rate / 15e3)

    @pytest.mark.parametrize('sample_rate, scs, generation', SLOT_STRUCTURE_CASES)
    def test_5g_slot_structure(self, sample_rate, scs, generation):
        nfft = round(sample_rate / scs)
        mu = round(np.log2(scs / 15e3))
        phy = phy_3gpp.Phy3GPP(1, scs, generation=generation, sample_rate=sample_rate)

        assert phy.nfft == nfft
        assert phy.subcarrier_spacing == pytest.approx(scs)
        assert phy.frame_size == round(10e-3 * sample_rate)
        assert phy.FFT_PER_SLOT == 14
        assert phy.slots_per_subframe == 2**mu
        assert len(phy.cp_sizes) == 14 * 2**mu

        # the normal cyclic prefix is 144/2048 times the FFT size, but the cyclic
        # prefix at OFDM symbols 0 and 7 * 2**mu in the subframe is longer by
        # 16 * 2**mu / 2048 times the FFT size (3GPP TS 38.211 §5.3.1)
        normal_cp = 144 * nfft // 2048
        long_symbols = [0, 7 * 2**mu]
        assert_array_equal(np.delete(phy.cp_sizes, long_symbols), normal_cp)
        assert_array_equal(
            phy.cp_sizes[long_symbols], normal_cp + 16 * nfft * 2**mu // 2048
        )

        # the contiguous block is one 1 ms subframe (3GPP TS 38.211 §4.3.1)
        assert phy.contiguous_size == round(1e-3 * sample_rate)
        assert phy.cp_start_idx[0] == 0
        assert_array_equal(np.diff(phy.cp_start_idx), phy.cp_sizes[:-1] + nfft)
        assert phy.cp_idx.size == phy.cp_sizes.sum()
        all_idx = np.sort(np.concatenate([phy.cp_idx, phy.symbol_idx]))
        assert_array_equal(all_idx, np.arange(phy.contiguous_size))
        # 6 and 100 LTE resource blocks of 12 subcarriers, plus DC
        if nfft == 128:
            assert phy.subcarriers == 73
        elif nfft == 2048:
            assert phy.subcarriers == 1201

    @pytest.mark.parametrize(
        'kws, match',
        [
            ({'subcarrier_spacing': 45e3}, 'subcarrier_spacing'),
            ({'subcarrier_spacing': 30e3, 'sample_rate': FS + 1}, 'sample_rate'),
            ({'generation': 'LTE'}, 'generation'),
            (
                {'subcarrier_spacing': 60e3, 'sample_rate': 1.92e6, 'generation': '5G'},
                None,
            ),
            # the normal cyclic prefix is 144 / 2048 of the 64-sample FFT, 4.5 samples
            ({'sample_rate': 0.96e6, 'generation': '4G'}, None),
        ],
        ids=['scs', 'sample_rate', 'generation', 'fractional_cp', 'fractional_cp_4g'],
    )
    def test_argument_errors(self, kws, match):
        with pytest.raises(ValueError, match=match):
            phy_3gpp.Phy3GPP(1, **{'sample_rate': FS, **kws})

    def test_default_sample_rate_from_bandwidth(self):
        assert phy_3gpp.Phy3GPP(20e6).sample_rate == pytest.approx(30.72e6)


def all_or_some(max_index):
    """draw ``'all'`` or a tuple of up to 4 distinct indexes in [0, `max_index`]."""
    indexes = st.integers(0, max_index)
    some = st.lists(indexes, min_size=1, max_size=4, unique=True).map(tuple)
    return st.one_of(st.just('all'), some)


class TestIndexCyclicPrefix:
    @given(
        scs=st.sampled_from(SCS_5G),
        frames=st.sampled_from([(0,), (0, 1), (2,), (1, 3)]),
        data=st.data(),
    )
    def test_matches_loop_reference(self, scs, frames, data):
        phy = phy_5g(scs)
        slots_per_frame = phy.SCS_TO_SLOTS_PER_FRAME[scs]
        symbols = data.draw(all_or_some(13))
        slots = data.draw(all_or_some(slots_per_frame - 1))

        inds = phy.index_cyclic_prefix(frames=frames, symbols=symbols, slots=slots)
        assert_array_equal(inds, cp_index_reference(scs, FS, frames, symbols, slots))

    def test_single_selection_keeps_its_offset(self):
        # the FFT size is 256 samples at 30 kHz and 7.68 MS/s, so the normal cyclic
        # prefix is 144 * 256 / 2048 = 18 samples
        phy = phy_5g(30e3)
        base = phy.index_cyclic_prefix(slots=(0,))
        assert base.shape == (14, 18)
        assert_array_equal(
            phy.index_cyclic_prefix(slots=(7,)), base + 7 * round(0.5e-3 * FS)
        )
        assert_array_equal(
            phy.index_cyclic_prefix(frames=(2,), slots=(0,)),
            base + 2 * round(10e-3 * FS),
        )
        assert_array_equal(
            phy.index_cyclic_prefix(symbols=(5,), slots=(0,)),
            22 + 4 * 18 + 5 * 256 + np.arange(18),
        )

    @pytest.mark.parametrize(
        'kws, match',
        [
            ({'slots': 'bogus'}, 'slots'),
            ({'slots': (phy_3gpp.Phy3GPP.SCS_TO_SLOTS_PER_FRAME[30e3],)}, 'slots'),
            ({'symbols': (-15,)}, 'symbols'),
            ({'slots': ((0, 1), (2, 3))}, 'slots'),
        ],
        ids=[
            'slots_string',
            'slot_past_frame',
            'symbol_below_slot',
            'slots_nested',
        ],
    )
    def test_argument_errors(self, kws, match):
        with pytest.raises(ValueError, match=match):
            phy_5g(30e3).index_cyclic_prefix(**kws)


class TestSlotPeriod:
    @pytest.mark.parametrize('scs', list(SLOT_PERIODS), ids=khz_id)
    def test_numerology_values_are_exact(self, scs):
        # sample counts are rounded from this, so a last-bit difference moves a shape
        assert phy_3gpp.slot_period(scs) == SLOT_PERIODS[scs]


class TestSubframeCpSizes:
    @pytest.mark.parametrize('mu', range(4))
    def test_sizes_tile_one_subframe(self, mu):
        # a subframe is 1 ms at every numerology (3GPP TS 38.211 §4.3.1). The FFT
        # size is 64 samples at 120 kHz and 7.68 MS/s, so the normal cyclic prefix
        # is 144 * 64 / 2048 = 4.5 samples
        scs = 15e3 * 2**mu
        for sample_rate in (7.68e6, 15.36e6, 30.72e6, 61.44e6):
            nfft = round(sample_rate / scs)
            if 144 * nfft % 2048 != 0:
                with pytest.raises(ValueError):
                    phy_3gpp.subframe_cp_sizes(scs, sample_rate)
                continue
            sizes = phy_3gpp.subframe_cp_sizes(scs, sample_rate)
            assert len(sizes) == 14 * 2**mu
            assert sum(sizes) + len(sizes) * nfft == round(1e-3 * sample_rate)

    def test_rejects_a_spacing_off_the_numerologies(self):
        with pytest.raises(ValueError, match='subcarrier_spacing'):
            phy_3gpp.subframe_cp_sizes(45e3, FS)


class TestCupy:
    def test_phy_and_index(self, cupy_available):
        # slots 0 and 3 lie in one subframe at 60 kHz and in 2 subframes at 15 kHz
        # and 30 kHz
        for scs in SCS_5G:
            ref = phy_5g(scs)
            phy = phy_5g(scs, xp=cupy_available)
            assert_close(phy.cp_sizes, ref.cp_sizes)
            inds = phy.index_cyclic_prefix(slots=(0, 3))
            assert isinstance(inds, cupy_available.ndarray)
            assert_close(inds, ref.index_cyclic_prefix(slots=(0, 3)))


# %% nr_sample_rate

# each row has the subcarrier spacing (Hz), the channel bandwidth (Hz), the
# transition bandwidth (Hz, or None for the 250 kHz default), and the expected rate
# (S/s). The expected rate is the smallest multiple of 896 * scs at or above the sum
# of the 2 bandwidths:
#   15 kHz, 20 MHz: 20.25 MHz exceeds 13.44 MHz, so the rate is 2 * 13.44 MS/s
#   30 kHz, 100 MHz: 100.25 MHz exceeds 80.64 MHz, so the rate is 4 * 26.88 MS/s
#   60 kHz, 40 MHz: 40.25 MHz is below 53.76 MHz, so the rate is 53.76 MS/s
#   30 kHz, 80 MHz: 80.25 MHz is below 80.64 MHz, so the rate is 3 * 26.88 MS/s
#   30 kHz, 80 MHz, 1 MHz: 81 MHz exceeds 80.64 MHz, so the rate is 4 * 26.88 MS/s
NR_SAMPLE_RATE_CASES = [
    pytest.param(15e3, 20e6, None, 26.88e6, id='15kHz-20MHz'),
    pytest.param(30e3, 100e6, None, 107.52e6, id='30kHz-100MHz'),
    pytest.param(60e3, 40e6, None, 53.76e6, id='60kHz-40MHz'),
    pytest.param(30e3, 80e6, None, 80.64e6, id='30kHz-80MHz'),
    pytest.param(30e3, 80e6, 1e6, 107.52e6, id='30kHz-80MHz-1MHz_transition'),
]


class TestNRSampleRate:
    def test_min_sample_rate_is_a_lower_bound(self):
        """a bound above the unconstrained rate and on the rate grid is returned as
        is, and a bound below leaves the rate unchanged"""
        rate = phy_3gpp.nr_sample_rate(60e6, 30e3, min_sample_rate=107.52e6)
        assert rate == pytest.approx(107.52e6)
        rate = phy_3gpp.nr_sample_rate(60e6, 30e3, min_sample_rate=1e6)
        assert rate == phy_3gpp.nr_sample_rate(60e6, 30e3)

    @pytest.mark.parametrize('scs, bw, transition, expected', NR_SAMPLE_RATE_CASES)
    def test_rate_is_the_smallest_step_at_or_above_the_channel_and_transition(
        self, scs, bw, transition, expected
    ):
        kws = {} if transition is None else {'transition_bandwidth': transition}
        rate = phy_3gpp.nr_sample_rate(bw, scs, **kws)
        assert rate == expected
        assert (rate / (scs / 2)) % 28 == 0

    @pytest.mark.parametrize(
        'kws',
        [{'channel_bandwidth': 7e6}, {'subcarrier_spacing': 120e3}],
        ids=['bandwidth', 'spacing'],
    )
    def test_unknown_pair_raises(self, kws):
        kws = {'channel_bandwidth': 20e6, 'subcarrier_spacing': 30e3, **kws}
        with pytest.raises(ValueError):
            phy_3gpp.nr_occupied_bandwidth(**kws)
        with pytest.raises(ValueError):
            phy_3gpp.nr_sample_rate(**kws)


class TestNROccupiedBandwidth:
    @pytest.mark.parametrize(
        'bw, scs, n_rb',
        [(20e6, 15e3, 106), (100e6, 30e3, 273), (100e6, 60e3, 135)],
        ids=['15kHz-20MHz', '30kHz-100MHz', '60kHz-100MHz'],
    )
    def test_occupied_bandwidth_is_12_subcarriers_per_resource_block(
        self, bw, scs, n_rb
    ):
        """3GPP TS 38.104 Table 5.3.2-1"""
        expected = n_rb * 12 * scs
        assert phy_3gpp.nr_occupied_bandwidth(bw, scs) == pytest.approx(expected)

    def test_occupied_bandwidth_leaves_a_guard_band(self):
        """3GPP TS 38.104 Table 5.3.3-1 lists a positive guard band for every
        entry, so the transmission bandwidth is below the channel bandwidth"""
        for scs, row in phy_3gpp.NR_FR1_RESOURCE_BLOCKS.items():
            for bw in row:
                occupied = phy_3gpp.nr_occupied_bandwidth(bw, scs)
                assert 0.75 * bw < occupied < bw, (scs, bw)
