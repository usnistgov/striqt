"""Rational resampling by FFT and by STFT overlap-add from one COLA design.

The FFT sizes of a `ResamplerDesign` are in the exact ratio of the input to the
output sample rate.
"""

from __future__ import annotations as __

import math
import typing
from fractions import Fraction
from math import inf, isfinite

from .. import util
from ..arrays import array_namespace, axis_slice, isroundmod, pad_along_axis
from ..util import np
from .fft import _broadcast_onto, fft, ifft, time_fftshift, time_ifftshift
from .filters import _COLA_WINDOW_SIZE_DIVISOR, _fir_lowpass_fft, design_oafilter
from .stft import _find_downsample_copy_range, istft, stft

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

    from ..typing import _AT, Array, ShiftType


OLA_MAX_FFT_SIZE = 128 * 1024

# the scratch size of the in-place bin reorder. The kernel launch count falls as the
# scratch grows
_REORDER_SCRATCH_BYTES = 8 * 2**20


def _next_smooth_size(n: int) -> int:
    """return the smallest 2·3·5·7-smooth integer at or above `n`."""
    # scipy.fft.next_fast_len admits a factor of 11, but cuFFT is tuned for sizes of
    # the form 2^a 3^b 5^c 7^d
    size = max(n, 1)
    while True:
        remainder = size
        for prime in (2, 3, 5, 7):
            while remainder % prime == 0:
                remainder //= prime
        if remainder == 1:
            return size
        size += 1


class ResamplerDesign(typing.TypedDict):
    """the radio and COLA resampler settings that realize a target sample rate.

    ``nfft / nfft_out`` equals the ratio of the radio rate to the target rate exactly.
    ``nfft`` and ``nfft_out`` are even and are multiples of the COLA divisor of
    ``window``.
    """

    fs_sdr: float
    """the radio sample rate (in S/s) at the resampler input"""
    lo_offset: float
    """the offset (in Hz) by which the radio is tuned below the center frequency, a
    whole number of ``fs_sdr / nfft`` bins; 0 without an LO shift"""
    window: str | tuple[str, float]
    """the COLA window of the STFT"""
    nfft: int
    """the input block size (in samples)"""
    nfft_out: int
    """the output block size (in samples)"""
    frequency_shift: ShiftType
    """the requested shift direction"""
    passband: tuple[float | None, float | None]
    """the ``(low, high)`` protected band edges (in Hz) relative to the tuned LO;
    ``(None, None)`` for an unbounded bandwidth"""
    fs: float
    """the radio sample rate (in S/s), equal to ``fs_sdr``"""


@util.lru_cache()
def design_cola_resampler(
    fs_base: float,
    fs_target: float,
    bw: float = inf,
    bw_lo: float = 0,
    min_oversampling: float = 1.1,
    min_fft_size=2 * 4096 - 1,
    shift: ShiftType = False,
    window=None,
    fs_sdr: typing.Optional[float] = None,
) -> ResamplerDesign:
    """design the radio sample rate, LO offset, and COLA FFT sizes of a resampler.

    ``nfft / nfft_out`` equals ``fs_sdr / fs_target`` within float rounding. The
    sizes are ``k * p`` and ``k * q`` for the reduced ratio ``p / q`` of ``fs_sdr`` to
    `fs_target`, with ``k`` the smallest even multiple of the COLA divisor of
    `window` that is 2·3·5·7-smooth and for which ``nfft_out`` exceeds
    `min_fft_size`. Without `fs_sdr`, the radio rate is `fs_base` divided by the
    largest integer for which the rate is at or above
    ``fs_target + min_oversampling * bw + bw_lo`` with `shift`, or at or above
    `fs_target` with no `shift`, but is `fs_base` where `fs_base` is at or below
    `fs_target`. With `shift`, the magnitude of ``lo_offset`` in DFT bins of width
    ``fs_sdr / nfft`` is ``bw / 2 + bw_lo / 2`` rounded up to a whole number, then
    rounded up to a multiple of the frames per hop of `window`.

    Args:
        fs_base: the master clock rate (in S/s), an integer multiple of the selected
            ``fs_sdr``
        fs_target: the sample rate (in S/s) after resampling
        bw: the bandwidth (in Hz) to protect from LO leakage; ``inf`` leaves the
            passband unbounded and is rejected with a `shift`
        bw_lo: the bandwidth (in Hz) of the LO leakage and phase noise kept out of
            the protected band
        min_oversampling: the factor applied to `bw` when sizing ``fs_sdr`` for an
            LO shift
        min_fft_size: the exclusive lower bound (in samples) on ``nfft_out``
        shift: ``'left'`` or ``'right'`` places the protected band below or above
            the tuned LO; ``'none'``, None, or False leaves the LO at the center
            frequency
        window: a key of the COLA window divisor table; None selects ``'hann'``
        fs_sdr: the radio sample rate (in S/s); None selects `fs_base` when
            `fs_base` is at most `fs_target`, and otherwise the lowest rate
            ``fs_base / n``, for a whole number ``n``, at or above `fs_target` plus
            the margin for the LO shift

    Returns:
        the `ResamplerDesign` for resampling from the selected radio rate to
        `fs_target`

    Raises:
        ValueError: if `shift` is set while `bw` is infinite, `shift` is not a
            recognized direction, `window` has no COLA divisor, `bw` exceeds
            `fs_base`, the LO shift needs a radio rate above `fs_base`, no
            fraction with denominator up to `OLA_MAX_FFT_SIZE` realizes the rate
            ratio, or the LO shift does not fit the Nyquist band of the radio at
            ``fs_sdr``
    """

    if bw == inf and shift:
        raise ValueError(
            'frequency shifting may only be applied when an analysis bandwidth is specified'
        )

    if window is None:
        window = 'hann'

    if window not in _COLA_WINDOW_SIZE_DIVISOR:
        raise ValueError(
            f'window must be one of {tuple(_COLA_WINDOW_SIZE_DIVISOR)}, not {window!r}'
        )

    if shift:
        # the output band is fs_target wide and centered on lo_offset
        fs_sdr_min = fs_target + min_oversampling * bw + bw_lo
    else:
        fs_sdr_min = fs_target

    if fs_sdr is not None:
        pass
    elif fs_base <= fs_target:
        fs_sdr = fs_base
    elif shift and fs_sdr_min > fs_base:
        msg = f"""LO frequency shift with the requested parameters
        requires running the radio at a minimum {fs_sdr_min / 1e6:0.2f} MS/s,
        but its maximum rate is {fs_base / 1e6:0.2f} MS/s"""

        raise ValueError(msg)
    else:
        decimation = int(fs_base / fs_sdr_min)
        fs_sdr = fs_base / decimation

    if bw != inf and bw > fs_base:
        raise ValueError(
            'passband bandwidth exceeds Nyquist bandwidth at maximum sample rate'
        )

    resample_ratio = fs_sdr / fs_target

    # isroundmod admits a float ratio that rounds to the fraction, which covers
    # downward rounding errors (e.g., 0.999)
    ratio = Fraction(resample_ratio).limit_denominator(OLA_MAX_FFT_SIZE)
    p, q = ratio.numerator, ratio.denominator
    if not isroundmod(resample_ratio * q, 1):
        raise ValueError('no rational FFT sizes satisfied design constraints')

    # the half-band shift that stft and istft apply is self-inverse only on an even
    # block, so both sizes are even multiples of the COLA divisor. p and q are
    # coprime, so the divisor divides k * p and k * q only when it divides k
    divisor = math.lcm(2, _COLA_WINDOW_SIZE_DIVISOR[window])
    k = divisor * _next_smooth_size(min_fft_size // (q * divisor) + 1)
    nfft_in = k * p
    nfft_out = k * q

    if shift == 'left':
        sign = -1
    elif shift == 'right':
        sign = +1
    elif shift in ('none', False, None):
        sign = 0
    else:
        raise ValueError(f'shift argument must be "left" or "right", not {shift!r}')

    if sign != 0 and bw == inf:
        raise ValueError('a passband bandwidth must be set to design a LO shift')

    if bw == inf:
        lo_offset = 0.0
        passband = (None, None)
    else:
        # records handed to `resample` are padded to a multiple of nfft_in, so an
        # offset on the fs_sdr / nfft_in grid is a whole number of record bins too.
        # `oaresample` demodulates each STFT frame by the shift, and consecutive
        # frames agree in phase only when the shift is a multiple of the frames per
        # hop
        frames_per_hop = _COLA_WINDOW_SIZE_DIVISOR[window]
        bin_size = fs_sdr / nfft_in
        bins = math.ceil((bw / 2 + bw_lo / 2) / bin_size)
        bins = math.ceil(bins / frames_per_hop) * frames_per_hop
        lo_offset = sign * bins * bin_size
        passband = (lo_offset - bw / 2, lo_offset + bw / 2)

    if sign != 0 and abs(lo_offset) + fs_target / 2 > fs_sdr / 2:
        raise ValueError(
            f'LO frequency shift of {lo_offset / 1e6:0.3f} MHz does not fit the '
            f'{fs_target / 1e6:0.2f} MS/s output band in the radio Nyquist band at '
            f'{fs_sdr / 1e6:0.2f} MS/s'
        )

    return ResamplerDesign(
        fs_sdr=fs_sdr,
        lo_offset=lo_offset,
        window=window,
        nfft=int(nfft_in),
        nfft_out=int(nfft_out),
        frequency_shift=shift,
        passband=passband,
        fs=fs_sdr,
    )


def design_fir_resampler(
    fs_base: float,
    fs_target: float,
    bw: float = inf,
    bw_lo: float = 0,
    min_oversampling: float = 1.04,
) -> tuple[float, dict]:
    """design the radio sample rate and the FIR rate-change factors of a resampler.

    The factors are the FFT sizes of `design_cola_resampler` with ``min_fft_size``
    of 1 and no LO shift.

    Args:
        fs_base: the master clock rate (in S/s) that the radio rate divides
        fs_target: the sample rate (in S/s) after resampling
        bw: the bandwidth (in Hz) to protect from LO leakage; ``inf`` leaves the
            passband unbounded
        bw_lo: the bandwidth (in Hz) of the LO leakage and phase noise kept out of
            the protected band
        min_oversampling: the factor applied to `bw` when sizing the radio rate

    Returns:
        the radio sample rate (in S/s), and the ``{'up': nfft_out, 'down': nfft}``
        keywords of ``scipy.signal.upfirdn``

    Raises:
        ValueError: if `bw` exceeds `fs_base`, or no fraction with denominator up
            to `OLA_MAX_FFT_SIZE` realizes the rate ratio
    """

    design = design_cola_resampler(
        fs_base,
        fs_target,
        bw=bw,
        bw_lo=bw_lo,
        min_oversampling=min_oversampling,
        min_fft_size=1,
    )

    fir_params = {
        'up': design['nfft_out'],
        'down': design['nfft'],
    }

    return design['fs'], fir_params


def resample_edges(
    nfft_in: int, nfft_out: int, shift: int = 0
) -> tuple[int, int] | None:
    """return the input bin range ``[edge_low, edge_high)`` kept when downsampling.

    The range indexes the `nfft_in`-bin spectrum in ascending frequency order. The
    range is `nfft_out` bins wide and centered `shift` bins above the input center.
    The result is None for a `shift` of 0.

    Raises:
        ValueError: if `nfft_in` is odd, if `shift` is nonzero while upsampling
            (``nfft_out > nfft_in``), or if the shifted band runs outside the input
            spectrum
    """
    if nfft_in % 2 != 0:
        raise ValueError(f'the input length must be even, not {nfft_in}')

    if shift == 0:
        return None
    if nfft_out > nfft_in:
        raise ValueError('shift is only supported when downsampling')

    edge_low = nfft_in // 2 - nfft_out // 2 + shift
    edge_high = edge_low + nfft_out

    if edge_low < 0:
        raise ValueError('shift is too small')
    if edge_high > nfft_in:
        raise ValueError('shift is too large')

    return edge_low, edge_high


def resample(
    x: _AT,
    num: int,
    axis: int = 0,
    window: None = None,
    domain: typing.Literal['time', 'frequency'] = 'time',
    overwrite_x: bool = False,
    scale: Array | float = 1,
    shift: int = 0,
) -> _AT:
    """resample `x` to `num` samples along `axis` by FFT, as `scipy.signal.resample`.

    Args:
        x: the waveform, or with ``domain='frequency'`` the spectrum of the waveform
            in ascending frequency order
        num: the number of output samples along `axis`
        axis: the axis to resample
        window: must be None
        domain: ``'time'`` takes `x` as a waveform; ``'frequency'`` takes `x` as a
            spectrum
        overwrite_x: True evaluates the forward transform in the buffer of `x`; the
            contents of `x` are undefined after the call
        scale: a gain applied to the output
        shift: the offset (in input bins) of the kept band above the input center
            when downsampling, as in `resample_edges`

    Returns:
        the resampled waveform with `num` samples on `axis`, in the dtype and array
        namespace of `x`; `x` itself when ``x.shape[axis] == num``

    Raises:
        ValueError: if `domain` is not ``'time'`` or ``'frequency'``, if `window` is
            not None, or if `resample_edges` rejects `shift`
    """
    if domain not in ('time', 'freq', 'frequency'):
        raise ValueError(
            f"Acceptable domain flags are 'time' or 'frequency', not domain={domain!r}"
        )

    if x.shape[axis] == num:
        return x

    xp = array_namespace(x)

    x = xp.asarray(x)
    nfft_in = x.shape[axis]
    nfft_out = num

    if window is not None:
        raise ValueError('window argument is not supported')

    edges = resample_edges(nfft_in, nfft_out, shift)
    if edges is None:
        edge_low = edge_high = None
    else:
        edge_low, edge_high = edges

    resample_scale = float(nfft_out) / float(nfft_in) * scale

    if domain == 'time':
        # with the fftshift in the time domain, downsampling is a slice of the
        # frequency axis and no fftshift copy is made
        x = time_fftshift(x, resample_scale, overwrite_x=overwrite_x, axis=axis)
        y = fft(x, axis=axis, overwrite_x=True, out=x)
    else:
        if overwrite_x:
            out = x
        else:
            out = None
        y = xp.multiply(x, resample_scale, out=out)

    del x

    in_place = True
    if nfft_out < nfft_in:
        # the slice has strided rows for an N-D `x`. pocketfft transforms the strided
        # rows without a copy, and the cupy path copies the rows into a contiguous
        # buffer of its own before an in-place transform
        bounds = _find_downsample_copy_range(nfft_in, nfft_out, edge_low, edge_high)[1]
        y = axis_slice(y, *bounds, axis=axis)
        in_place = False

    elif nfft_out > nfft_in:
        # the padded `y` is a new allocation
        pad_left = (nfft_out - nfft_in) // 2
        pad_right = pad_left + (nfft_out - nfft_in) % 2
        y = pad_along_axis(y, [[pad_left, pad_right]], axis=axis)

    if in_place:
        xout = ifft(y, axis=axis, overwrite_x=True, out=y)
    else:
        xout = ifft(y, axis=axis)

    return time_ifftshift(xout, overwrite_x=True, axis=axis)


def oaresample(
    x: Array,
    up,
    down,
    fs,
    *,
    window: str | tuple[str, float] = 'hann',
    overwrite_x: bool = False,
    axis: int = 1,
    frequency_shift: float = 0,
    filter_bandwidth: float | None = None,
    transition_bandwidth: float = 250e3,
    scale: Array | float = 1.0,
    out: Array | None = None,
):
    """resample `x` by ``up / down`` through STFT overlap-add.

    Each STFT block of `down` samples is cropped or zero-padded to `up` bins, scaled
    by the low-pass response and `scale`, and overlap-added at the output rate. The
    response has the band edges of `design_fir_lpf`: the gain is 1/2 at
    ``filter_bandwidth / 2`` and the transition is centered there.

    Args:
        x: the waveform, with time on `axis`; ``x.shape[axis]`` is a whole
            multiple of the hop, `down` divided by the COLA divisor of `window`
        up: the output block size (in samples), an even number and a multiple of
            the COLA divisor of `window`
        down: the input block size (in samples), an even number and a multiple of
            the COLA divisor of `window`
        fs: the sample rate (in S/s) of `x`
        window: the COLA window of the STFT, a key of the divisor table
        overwrite_x: True permits the STFT to consume the buffer of `x`; the
            contents of `x` are undefined after the call
        axis: the time axis of `x`
        frequency_shift: the frequency (in Hz) moved to the output DC, a multiple of
            ``fs / down`` times the frames per hop of `window`; 0 keeps the center
            frequency
        filter_bandwidth: the passband width (in Hz) of the low-pass; None or
            ``inf`` omits the low-pass
        transition_bandwidth: the width (in Hz) of the low-pass transition band
        scale: a voltage gain, a scalar or one value per entry of the axis before
            `axis`
        out: the output buffer, C-contiguous with at least ``x.size * up // down``
            elements in the dtype of `x`; `x` itself is accepted when `overwrite_x`
            is True and `window` is not ``'rect'``

    Returns:
        the waveform at ``fs * up / down`` on `axis`, of ``x.shape[axis] * up //
        down`` samples, in the dtype and array namespace of `x`; a view of `out`
        when `out` is given

    Raises:
        TypeError: if `window` is not a key of the COLA divisor table
        ValueError: if `frequency_shift` is nonzero while upsampling, is not a
            multiple of ``fs / down`` times the frames per hop, or moves the output
            band past an edge of the input band
        ValueError: if `up` or `down` is odd or not a multiple of the COLA divisor,
            or if ``x.shape[axis]`` is not a whole number of hops
        ValueError: if `filter_bandwidth` is finite and at most
            `transition_bandwidth`
        ValueError: if `out` is not C-contiguous, has another dtype, has fewer than
            ``x.size * up // down`` elements, or shares memory with `x` without
            `overwrite_x` or with the ``'rect'`` window
    """

    nfft = down
    nfft_out = up

    nfft_out, noverlap, overlap_scale, _ = design_oafilter(
        x.size,
        window=window,
        nfft_out=nfft_out,
        nfft=nfft,
        extend=True,
    )

    if frequency_shift == 0:
        edge_low = edge_high = None
    elif down < up:
        raise ValueError('frequency_shift is only supported when downsampling')
    elif isroundmod(frequency_shift, fs / nfft):
        shift = round(frequency_shift / (fs / nfft))
        frames_per_hop = _COLA_WINDOW_SIZE_DIVISOR[typing.cast('str', window)]
        if shift % frames_per_hop != 0:
            # the demodulation by `shift` bins advances 2π shift / frames_per_hop
            # per hop, so other shifts invert or rotate alternate frames
            raise ValueError(
                f'frequency_shift must be a multiple of {frames_per_hop} * fs/down '
                f'for the {window!r} window'
            )
        edge_low = nfft // 2 - nfft_out // 2 + shift
        edge_high = edge_low + nfft_out

        if edge_low < 0:
            raise ValueError('frequency_shift is too small')
        if edge_high > nfft:
            raise ValueError('frequency_shift is too large')
    else:
        raise ValueError('frequency_shift must be a multiple of fs/down')

    xp = array_namespace(x)
    noverlap_in = round(nfft * overlap_scale)
    if out is not None:
        if out.dtype != x.dtype:
            raise ValueError(f'out has dtype {out.dtype}, expected {x.dtype}')
        if not out.flags.c_contiguous:
            raise ValueError('out must be C-contiguous')
        if out.size < x.size * nfft_out // nfft:
            raise ValueError(
                f'out has {out.size} elements, fewer than the {x.size * nfft_out // nfft} '
                'of the output'
            )
        # without overlap the STFT frames would be `x` itself, and the overlap-add
        # would read the memory it writes
        if xp.may_share_memory(out, x) and not (overwrite_x and noverlap_in > 0):
            raise ValueError(
                'out may share the buffer of x only when overwrite_x is True'
            )

    y = typing.cast(
        'Array',
        stft(
            x,
            fs=fs,
            window=window,
            nperseg=nfft,
            noverlap=noverlap_in,
            axis=axis,
            truncate=False,
            overwrite_x=overwrite_x,
            return_axis_arrays=False,
        ),
    )
    del x

    if nfft_out <= nfft:
        bounds_out, bounds_in, _ = _find_downsample_copy_range(
            nfft, nfft_out, edge_low, edge_high
        )
    else:
        pad_left = (nfft_out - nfft) // 2
        bounds_in = (0, nfft)
        bounds_out = (pad_left, pad_left + nfft)

    # `gain` is the product of the low-pass response, the caller's scale, and a
    # 1 / nfft scale, and is applied in one multiply while the bins are copied. The
    # 1 / nfft scale is the product of the COLA rate scale nfft_out / nfft and the
    # 1 / nfft_out scale of the inverse FFT, so `istft` runs with norm='forward'
    if filter_bandwidth is not None and isfinite(filter_bandwidth):
        gain = _fir_lowpass_fft(
            nfft_out,
            sample_rate=fs * up / down,
            cutoff=filter_bandwidth / 2,
            transition=transition_bandwidth,
            dtype=typing.cast(str, y.dtype),
            window='rect',
            xp=xp,
        )
    else:
        gain = xp.ones(nfft_out, dtype=y.dtype)
    gain = _broadcast_onto(gain * (1 / nfft), y, axis=axis + 1)
    if np.ndim(scale) == 1:
        # one gain per entry of the axis that is not resampled, as in `resample`
        gain = gain * _broadcast_onto(xp.asarray(scale), y, axis=max(axis - 1, 0))
    else:
        gain = gain * scale

    y = _copy_bins_to_fftfreq_order(
        y,
        nfft_out,
        bounds_in,
        bounds_out,
        gain=gain.astype(y.dtype),
        axis=axis,
        overwrite_x=True,
    )

    return istft(
        y,
        nfft=nfft_out,
        noverlap=noverlap,
        axis=axis,
        out=out,
        overwrite_x=True,
        fftshift=False,
        norm='forward',
    )


def _copy_bins_to_fftfreq_order(
    y: Array,
    nfft_out: int,
    bounds_in: tuple[int, int],
    bounds_out: tuple[int, int],
    *,
    gain: Array,
    axis: int,
    overwrite_x: bool = False,
    block_rows: int | None = None,
) -> Array:
    """reorder a band of each segment of `y` into `nfft_out` bins in `fftfreq` order.

    `y` has segments on `axis` and bins in ascending frequency order on ``axis + 1``.
    The output bins outside the ascending-order range `bounds_out` are zero.

    Args:
        y: the STFT
        nfft_out: the even number of output bins
        bounds_in: the ``(start, stop)`` ascending-order bins of `y` that are copied
        bounds_out: the ``(start, stop)`` ascending-order output bins that receive
            the copy, of the same length as `bounds_in`
        gain: the multiplier of the copied bins, in ascending order on ``axis + 1``
            and broadcastable onto the output
        axis: the segment axis of `y`
        overwrite_x: True selects the head of the buffer of `y` as the output when
            `nfft_out` is at most the bin count of `y`, the bins are the last axis of
            `y`, and `y` is C-contiguous; the contents of `y` are then undefined
            after the call
        block_rows: the number of segments reordered per block in place; None selects
            a block of about 8 MiB

    Returns:
        a C-contiguous array allocated by the call, or under `overwrite_x` a
        C-contiguous view of the buffer of `y`, with `nfft_out` bins on ``axis + 1``
        and the dtype of `y`
    """
    xp = array_namespace(y)
    bin_axis = axis + 1
    nfft = y.shape[bin_axis]
    out_shape = y.shape[:bin_axis] + (nfft_out,) + y.shape[bin_axis + 1 :]
    half = nfft_out // 2
    offset = bounds_in[0] - bounds_out[0]

    def fftfreq_order_chunks(start: int, stop: int) -> Iterator[tuple[int, int, int]]:
        # each half of an ascending-order range split at the DC bin maps onto one
        # contiguous range of fftfreq-order bins
        for a, b in ((start, min(stop, half)), (max(start, half), stop)):
            if b > a:
                yield a, b, (a + half) % nfft_out

    def fill(target: Array, source: Array, g: Array, bin_axis: int) -> None:
        for a, b, dest in (
            *fftfreq_order_chunks(0, bounds_out[0]),
            *fftfreq_order_chunks(bounds_out[1], nfft_out),
        ):
            xp.copyto(axis_slice(target, dest, dest + b - a, axis=bin_axis), 0)
        for a, b, dest in fftfreq_order_chunks(*bounds_out):
            xp.multiply(
                axis_slice(source, a + offset, b + offset, axis=bin_axis),
                axis_slice(g, a, b, axis=bin_axis),
                out=axis_slice(target, dest, dest + b - a, axis=bin_axis),
            )

    in_place = (
        overwrite_x
        and nfft_out <= nfft
        and bin_axis == y.ndim - 1
        and y.flags.c_contiguous
    )
    if not in_place:
        out = xp.empty(out_shape, dtype=y.dtype)
        fill(out, y, gain, bin_axis)
        return out

    # the output rows are written into the head of the buffer of `y` in increasing
    # row order. Output row k lies at or before input row k, so a block of rows is
    # written directly when it ends before its first unread input row, and through
    # the scratch otherwise. cupy does not detect overlap, so this order is what
    # keeps the copy exact
    segments = y.shape[-2]
    rows = math.prod(y.shape[:-1])
    flat = y.reshape(-1)
    src = flat.reshape(rows, nfft)
    out = flat[: rows * nfft_out].reshape(out_shape)
    dst = out.reshape(rows, nfft_out)
    gain_b = xp.broadcast_to(gain, out_shape)
    if block_rows is None:
        block_rows = max(1, _REORDER_SCRATCH_BYTES // (nfft_out * y.dtype.itemsize))
    scratch = xp.empty((min(block_rows, segments), nfft_out), dtype=y.dtype)

    for base, index in zip(range(0, rows, segments), np.ndindex(y.shape[:-2])):
        for w0 in range(0, segments, block_rows):
            w1 = min(w0 + block_rows, segments)
            k0, k1 = base + w0, base + w1
            g = gain_b[index][w0:w1]
            if k1 * nfft_out <= k0 * nfft:
                fill(dst[k0:k1], src[k0:k1], g, -1)
            else:
                fill(scratch[: k1 - k0], src[k0:k1], g, -1)
                xp.copyto(dst[k0:k1], scratch[: k1 - k0])

    return out
