"""3GPP (LTE and 5G NR) frame model.

Cyclic prefix sizes and start indices follow 3GPP TS 38.211 §5.3.1, and slot timing
follows §4.3.2.
"""

from __future__ import annotations as __

import math
import typing
from fractions import Fraction

from .. import util
from ..arrays import array_namespace, isroundmod
from ..util import np
from .core import PhyOFDM, _index_or_all

if typing.TYPE_CHECKING:
    from types import ModuleType

    from ..typing import Array


def slot_period(subcarrier_spacing: float) -> float:
    """return the duration (in s) of one 3GPP slot at `subcarrier_spacing`.

    A 10 ms radio frame has 10 subframes of ``subcarrier_spacing/15e3`` slots each
    (3GPP TS 38.211 §4.3.2).

    References:
        3GPP TS 38.211, "NR; Physical channels and modulation".
    """
    return 10e-3 / (10 * subcarrier_spacing / 15e3)


# 3GPP TS 38.104 Table 5.3.2-1: transmission bandwidth configuration N_RB for FR1,
# keyed by subcarrier spacing (Hz) and then channel bandwidth (Hz)
NR_FR1_RESOURCE_BLOCKS: dict[float, dict[float, int]] = {
    15e3: {
        5e6: 25,
        10e6: 52,
        15e6: 79,
        20e6: 106,
        25e6: 133,
        30e6: 160,
        35e6: 188,
        40e6: 216,
        45e6: 242,
        50e6: 270,
    },
    30e3: {
        5e6: 11,
        10e6: 24,
        15e6: 38,
        20e6: 51,
        25e6: 65,
        30e6: 78,
        35e6: 92,
        40e6: 106,
        45e6: 119,
        50e6: 133,
        60e6: 162,
        70e6: 189,
        80e6: 217,
        90e6: 245,
        100e6: 273,
    },
    60e3: {
        10e6: 11,
        15e6: 18,
        20e6: 24,
        25e6: 31,
        30e6: 38,
        35e6: 44,
        40e6: 51,
        45e6: 58,
        50e6: 65,
        60e6: 79,
        70e6: 93,
        80e6: 107,
        90e6: 121,
        100e6: 135,
    },
}

# lcm(128, 14): a multiple of 128 subcarriers makes the 5G NR cyclic prefixes of
# `Phy3GPP` whole samples, and a multiple of 14 makes the 15/28 window fill of the
# SCS/2 spectrograms whole samples
NR_SAMPLE_RATE_STEP_SUBCARRIERS = 896


def nr_occupied_bandwidth(channel_bandwidth: float, subcarrier_spacing: float) -> float:
    """return the transmission bandwidth (in Hz) of a 5G NR FR1 channel.

    The value is ``N_RB * 12 * subcarrier_spacing`` with ``N_RB`` from 3GPP TS 38.104
    Table 5.3.2-1.

    Args:
        channel_bandwidth: the nominal channel bandwidth (Hz), a key of
            `NR_FR1_RESOURCE_BLOCKS`
        subcarrier_spacing: 15e3, 30e3, or 60e3 (Hz)

    Raises:
        ValueError: if `NR_FR1_RESOURCE_BLOCKS` has no entry for the pair

    References:
        3GPP TS 38.104, "NR; Base Station (BS) radio transmission and reception".
    """
    try:
        n_rb = NR_FR1_RESOURCE_BLOCKS[subcarrier_spacing][channel_bandwidth]
    except KeyError:
        raise ValueError(
            f'no 3GPP TS 38.104 FR1 configuration for channel bandwidth '
            f'{channel_bandwidth!r} Hz at subcarrier spacing {subcarrier_spacing!r} Hz'
        ) from None
    return n_rb * 12 * subcarrier_spacing


def nr_sample_rate(
    channel_bandwidth: float,
    subcarrier_spacing: float,
    *,
    min_sample_rate: float | None = None,
    transition_bandwidth: float = 250e3,
) -> float:
    """return the smallest 5G NR analysis sample rate (in S/s) for a channel.

    The rate is a multiple of ``896 * subcarrier_spacing`` (26.88 MS/s at 30 kHz) at
    or above ``channel_bandwidth + transition_bandwidth`` and `min_sample_rate`.

    Args:
        channel_bandwidth: the nominal channel bandwidth (Hz), a key of
            `NR_FR1_RESOURCE_BLOCKS`
        subcarrier_spacing: 15e3, 30e3, or 60e3 (Hz)
        min_sample_rate: a lower bound (S/s), or None for none
        transition_bandwidth: the analysis filter transition band (Hz) that must fit
            between the channel edge and the Nyquist frequency

    Raises:
        ValueError: if `NR_FR1_RESOURCE_BLOCKS` has no entry for the pair
    """
    nr_occupied_bandwidth(channel_bandwidth, subcarrier_spacing)
    step = NR_SAMPLE_RATE_STEP_SUBCARRIERS * subcarrier_spacing
    needed = channel_bandwidth + transition_bandwidth
    if min_sample_rate is not None:
        needed = max(needed, min_sample_rate)
    return math.ceil(needed / step) * step


def subframe_cp_sizes(subcarrier_spacing: float, sample_rate: float) -> list[int]:
    """return the cyclic-prefix size (in samples) of each OFDM symbol of a 1 ms subframe.

    The first OFDM symbol of each half of the subframe has the long cyclic prefix
    (3GPP TS 38.211 §5.3.1).

    Args:
        subcarrier_spacing: 15e3 times a power of 2 (Hz)
        sample_rate: the sample rate (S/s) of the waveform, rounded to 1 S/s

    Returns:
        ``14 * subcarrier_spacing / 15e3`` sizes (in samples), in the order of the OFDM
        symbols from the start of the subframe

    Raises:
        ValueError: if `subcarrier_spacing` is not 15 kHz times a power of 2, or if a
            cyclic prefix at `sample_rate` is not a whole number of at least 2 samples

    References:
        3GPP TS 38.211, "NR; Physical channels and modulation," §5.3.1.
        https://www.3gpp.org/DynaReport/38211.htm
    """
    ratio = Fraction(round(subcarrier_spacing), 15000)
    if ratio.denominator != 1 or ratio.numerator & (ratio.numerator - 1) != 0:
        raise ValueError(
            f'subcarrier_spacing {subcarrier_spacing!r} is not 15 kHz times a power '
            'of 2'
        )
    half_subframe = 7 * ratio.numerator

    # the product of kappa and T_c is 1/30.72e6 s (3GPP TS 38.211 §4.1)
    kappa_tc = Fraction(64, 480_000 * 4096) * round(sample_rate)
    normal = 144 * kappa_tc / ratio
    sizes = [normal] * (2 * half_subframe)
    sizes[0] += 16 * kappa_tc
    sizes[half_subframe] += 16 * kappa_tc

    if any(size.denominator != 1 or size < 2 for size in sizes):
        raise ValueError(
            f'sample_rate {sample_rate!r} with subcarrier_spacing '
            f'{subcarrier_spacing!r} produces a cyclic prefix that is not a whole '
            'number of at least 2 samples'
        )
    return [size.numerator for size in sizes]


@util.lru_cache(4)
def get_3gpp_phy(
    channel_bandwidth: float,
    subcarrier_spacing=15e3,
    generation: typing.Literal['4G', '5G'] = '4G',
    sample_rate=None,
    xp=None,
) -> Phy3GPP:
    return Phy3GPP(**locals())


@util.lru_cache(4)
def _get_3gpp_index_cyclic_prefix(
    phy: Phy3GPP,
    *,
    frames: tuple[int, ...] = (0,),
    symbols: tuple[int, ...] | typing.Literal['all'] = 'all',
    slots: tuple[int, ...] | typing.Literal['all'] = 'all',
) -> Array:
    """return the sample indices that span the normal cyclic-prefix size from the start of each selected OFDM symbol.

    Raises:
        ValueError: if `symbols` or `slots` is neither ``'all'`` nor a sequence of
            indices within one slot or radio frame
    """
    xp = array_namespace(phy.cp_sizes)

    frame_size = round(phy.sample_rate * 10e-3)
    slots_per_frame = phy.SCS_TO_SLOTS_PER_FRAME[phy.subcarrier_spacing]

    slot_inds = _index_or_all(slots, '"slots" argument', size=slots_per_frame, xp=xp)
    symbol_inds = _index_or_all(
        symbols, '"symbols" argument', size=phy.FFT_PER_SLOT, xp=xp
    )

    # the long cyclic prefix recurs once per half subframe and not once per slot, so
    # the start of each OFDM symbol is read from a table over one radio frame
    subframes = xp.arange(slots_per_frame // phy.slots_per_subframe)
    starts = phy.contiguous_size * subframes[:, xp.newaxis] + phy.cp_start_idx
    starts = starts.reshape(slots_per_frame, phy.FFT_PER_SLOT)
    starts = starts[slot_inds][:, symbol_inds].T

    frame_starts = xp.array(frames) * frame_size
    prefix = xp.arange(int(phy.cp_sizes.min()))
    inds = starts[:, :, xp.newaxis, xp.newaxis] + frame_starts[:, xp.newaxis] + prefix

    # the squeeze follows the sum so that a single nonzero frame, slot, or symbol
    # selection keeps its offset
    return inds.squeeze()


class Phy3GPP(PhyOFDM):
    """the OFDM symbol layout of a 3GPP radio frame: the FFT size, the sample rate, and the cyclic-prefix sizes of one 1 ms subframe.

    The cyclic-prefix sizes are the normal cyclic prefix of 5G NR at
    `subcarrier_spacing` (3GPP TS 38.211 §5.3.1) under both values of `generation`.
    Construction requires a `sample_rate` at which each cyclic prefix is a whole
    number of samples.

    References:
        3GPP TS 38.211, "NR; Physical channels and modulation," §5.3.1.
        https://www.3gpp.org/DynaReport/38211.htm
    """

    # a slot is 15 FFT periods: 14 FFTs and cyclic prefixes that sum to 1 FFT period
    FFT_PER_SLOT = 14

    FFT_SIZE_TO_SUBCARRIERS: typing.ClassVar[dict[int, int]] = {
        128: 73,
        256: 181,
        512: 301,
        1024: 601,
        1536: 901,
        2048: 1201,
    }

    # the sample rates of the LTE channel bandwidths, 1.536 times the bandwidth from
    # 5 MHz up
    BW_TO_SAMPLE_RATE: typing.ClassVar[dict[float, float]] = {
        1.4e6: 1.92e6,
        3e6: 3.84e6,
        5e6: 7.68e6,
        10e6: 15.36e6,
        15e6: 23.04e6,
        20e6: 30.72e6,
        25e6: 38.40e6,
        30e6: 46.08e6,
        40e6: 61.44e6,
        60e6: 92.16e6,
        80e6: 122.88e6,
        100e6: 153.6e6,
    }

    SCS_TO_SLOTS_PER_FRAME: typing.ClassVar[dict[float, int]] = {
        15e3: 10,
        30e3: 20,
        60e3: 40,
    }

    # FR1 only: 120 kHz and above (FR2) are not modeled
    SUBCARRIER_SPACINGS: typing.ClassVar[set[float]] = {15e3, 30e3, 60e3}

    slots_per_subframe: int
    """the number of slots in one 1 ms subframe, ``subcarrier_spacing / 15e3``"""

    def __init__(
        self,
        channel_bandwidth: float,
        subcarrier_spacing: float = 15e3,
        generation: typing.Literal['4G', '5G'] = '4G',
        sample_rate: float | None = None,
        xp: ModuleType | None = None,
    ) -> None:
        if xp is None:
            xp = np

        if subcarrier_spacing not in self.SUBCARRIER_SPACINGS:
            raise ValueError(
                f'subcarrier_spacing must be one of {self.SUBCARRIER_SPACINGS}'
            )

        if sample_rate is None:
            sample_rate = self.BW_TO_SAMPLE_RATE[channel_bandwidth]

        if isroundmod(sample_rate, subcarrier_spacing):
            nfft = round(sample_rate / subcarrier_spacing)
        else:
            raise ValueError('sample_rate / subcarrier_spacing must be counting number')

        if nfft in self.FFT_SIZE_TO_SUBCARRIERS:
            self.subcarriers = self.FFT_SIZE_TO_SUBCARRIERS[nfft]

        if generation.upper() not in {'4G', '5G'}:
            raise ValueError('generation must be "4G" or "5G"')

        sizes = subframe_cp_sizes(subcarrier_spacing, sample_rate)
        self.slots_per_subframe = len(sizes) // self.FFT_PER_SLOT

        super().__init__(
            channel_bandwidth=channel_bandwidth,
            nfft=nfft,
            sample_rate=sample_rate,
            frame_duration=10e-3,
            cp_sizes=xp.array(sizes, dtype=int),
        )

    def index_cyclic_prefix(
        self,
        *,
        frames: tuple[int, ...] = (0,),
        symbols: tuple[int, ...] | typing.Literal['all'] = 'all',
        slots: tuple[int, ...] | typing.Literal['all'] = 'all',
    ) -> Array:
        """return the sample indices of the cyclic prefixes in the selected radio frames, slots, and OFDM symbols.

        Args:
            frames: the 10 ms radio frame numbers, counted from the start of the
                waveform
            symbols: the OFDM symbol numbers within each slot, or ``'all'``
            slots: the slot numbers within each radio frame, or ``'all'``

        Returns:
            integer indices of shape ``(OFDM symbol, slot, radio frame, prefix
            sample)`` with singleton axes removed, in the array namespace of
            `cp_sizes`; the last axis starts at the first sample of the cyclic prefix
            and has the length of the shortest cyclic prefix

        Raises:
            ValueError: if `symbols` or `slots` is neither ``'all'`` nor a sequence of
                indices within one slot or radio frame
        """
        return _get_3gpp_index_cyclic_prefix(
            self, frames=frames, symbols=symbols, slots=slots
        )
