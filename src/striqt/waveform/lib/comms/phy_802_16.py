"""IEEE 802.16-2017 OFDMA frame model."""

from __future__ import annotations as __

import typing
from math import isclose
from numbers import Number

from .. import util
from ..arrays import array_namespace
from ..util import np
from .core import PhyOFDM, _index_or_all

if typing.TYPE_CHECKING:
    from ..typing import Array


def _isclosetoint(v, atol=1e-6):
    xp = array_namespace(v)
    return xp.isclose(v % 1, (0, 1), atol=atol).any()


@util.lru_cache(4)
def get_802_16_phy(
    channel_bandwidth: float,
    *,
    alt_sample_rate: float | None = None,
    frame_duration: float = 5e-3,
    nfft: int = 2048,
    cp_ratio: float = 1 / 8,
    xp=None,
) -> Phy802_16:
    return Phy802_16(**locals())


class Phy802_16(PhyOFDM):
    """an IEEE 802.16-2017 OFDMA frame model: FFT size, sample rate, cyclic prefixes."""

    VALID_CP_RATIOS: typing.ClassVar[set[float]] = {1 / 32, 1 / 16, 1 / 8, 1 / 4}
    VALID_FFT_SIZES: typing.ClassVar[set[int]] = {128, 512, 1024, 2048}
    VALID_FRAME_DURATIONS: typing.ClassVar[set[float]] = {
        2e-3,
        2.5e-3,
        4e-3,
        5e-3,
        8e-3,
        10e-3,
        12.5e-3,
        20e-3,
        25e-3,
        40e-3,
        50e-3,
    }

    def __init__(
        self,
        channel_bandwidth: float,
        *,
        alt_sample_rate: float | None = None,
        frame_duration: float = 5e-3,
        nfft: int = 2048,
        cp_ratio: float = 1 / 8,
        xp=None,
    ):
        """derive the sample rate, symbol timing, and cyclic-prefix indices of a channel.

        Args:
            channel_bandwidth: the channel bandwidth (in Hz), at least 1.25 MHz and a
                multiple of 125 kHz
            alt_sample_rate: the sample rate (in S/s) of the waveform when it differs
                from the IEEE 802.16-2017 value, as a whole multiple or divisor of
                that value; None selects the standard rate
            frame_duration: the frame duration (in s), one of `VALID_FRAME_DURATIONS`
            nfft: the FFT size in samples at the standard rate, one of
                `VALID_FFT_SIZES`
            cp_ratio: the cyclic-prefix length as a fraction of `nfft`, one of
                `VALID_CP_RATIOS`
            xp: the array namespace of the index arrays; None selects numpy

        Raises:
            TypeError: if `channel_bandwidth` is not a number
            ValueError: if `channel_bandwidth`, `frame_duration`, `nfft`, or `cp_ratio`
                is outside the values above, or if `alt_sample_rate` is not a whole
                multiple or divisor of the standard rate or is too small to keep a
                whole cyclic prefix
        """
        if xp is None:
            xp = np

        if not isinstance(channel_bandwidth, Number):
            raise TypeError('expected numeric value for channel_bandwidth')
        elif channel_bandwidth < 1.25e6:
            raise ValueError(
                'standardized values for channel_bandwidth not supported yet'
            )
        elif not isclose(channel_bandwidth % 125e3, 0, abs_tol=1e-6):
            raise ValueError('channel bandwidth must be set in increments of 125 kHz')

        if nfft not in self.VALID_FFT_SIZES:
            raise ValueError(f'nfft must be one of {self.VALID_FFT_SIZES}')

        if cp_ratio in self.VALID_CP_RATIOS:
            self.cp_ratio = cp_ratio
        else:
            raise ValueError(f'cp_ratio must be one of {self.VALID_CP_RATIOS}')

        if frame_duration not in self.VALID_FRAME_DURATIONS:
            raise ValueError(
                f'frame_duration must be one of {self.VALID_FRAME_DURATIONS}'
            )

        # the sampling factor is 28/25 for a channel bandwidth that is a multiple of
        # 1.25, 1.5, 2, or 2.75 MHz and not a multiple of 1.75 MHz, and 8/7 otherwise
        # (IEEE 802.16-2017 §8.4.2.4)
        bandwidth_hz = round(channel_bandwidth)
        if bandwidth_hz % 1_750_000 == 0:
            sampling_factor = 8 / 7
        elif any(
            bandwidth_hz % divisor == 0
            for divisor in (1_250_000, 1_500_000, 2_000_000, 2_750_000)
        ):
            sampling_factor = 28 / 25
        else:
            sampling_factor = 8 / 7
        self.sampling_factor = sampling_factor

        std_sample_rate = np.floor(sampling_factor * channel_bandwidth / 8000) * 8000
        cp_size = int(np.rint(cp_ratio * nfft))
        self.total_symbol_duration = (
            int(np.rint((1 + cp_ratio) * nfft)) / std_sample_rate
        )
        self.symbols_per_frame = int(
            np.floor(frame_duration / self.total_symbol_duration)
        )

        if alt_sample_rate is None:
            sample_rate = std_sample_rate
        else:
            scale = alt_sample_rate / std_sample_rate

            if not (_isclosetoint(scale) or _isclosetoint(1 / scale)):
                raise ValueError(
                    'alt_sample_rate must be integer multiple or divisor of ofdm sample_rate'
                )
            if not _isclosetoint(cp_size * scale):
                raise ValueError(
                    'alt_sample_rate is too small to capture any cyclic prefixes'
                )

            nfft = round(nfft * scale)
            cp_size = round(cp_size * scale)
            sample_rate = alt_sample_rate

        super().__init__(
            channel_bandwidth=channel_bandwidth,
            nfft=nfft,
            sample_rate=sample_rate,
            frame_duration=frame_duration,
            cp_sizes=xp.full(self.symbols_per_frame, cp_size),
            contiguous_size=round(frame_duration * sample_rate),
        )

    def index_cyclic_prefix(
        self, *, frames=(0,), symbols: tuple[int, ...] | typing.Literal['all'] = 'all'
    ) -> Array:
        """return the sample indices of the cyclic prefixes in the selected frames and symbols.

        Args:
            frames: the frame numbers, counted from the start of the waveform
            symbols: the symbol numbers within each frame, or ``'all'``

        Returns:
            integer indices of shape ``(symbol, frame, prefix sample)`` in the array
            namespace of `cp_sizes`

        Raises:
            ValueError: if `symbols` is neither ``'all'`` nor a sequence of indices
                within one frame
        """
        return _802_16_index_cyclic_prefix(self, frames=frames, symbols=symbols)


@util.lru_cache(4)
def _802_16_index_cyclic_prefix(
    phy: Phy802_16,
    *,
    frames=(0,),
    symbols: tuple[int, ...] | typing.Literal['all'] = 'all',
) -> Array:
    """return the cyclic-prefix sample indices of `phy` in the selected frames and symbols."""

    xp = array_namespace(phy.cp_sizes)
    frames = xp.array(frames)

    symbol_inds = _index_or_all(
        symbols, '"symbols" argument', size=phy.symbols_per_frame, xp=xp
    )

    grid = [
        phy.cp_start_idx[symbol_inds],
        frames * phy.frame_size,
        xp.ogrid[0 : phy.cp_sizes[1]],
    ]

    a = xp.meshgrid(*grid, indexing='ij', copy=False)

    inds = a[0].copy()
    for sub in a[1:]:
        inds += sub

    return inds
