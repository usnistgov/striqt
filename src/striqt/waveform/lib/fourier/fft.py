"""FFT evaluation on numpy and cupy, the `fftfreq` grid with band selectors on that
grid, and the FFT roundoff model.

On cupy, `fft` and `ifft` honor the `out=` buffer and run the batched transform in
groups of at most `MAX_CUPY_FFT_SAMPLES` samples, or in one group when that limit is
None.
"""

from __future__ import annotations as __

import decimal
import typing
from os import cpu_count

import array_api_compat

from .. import util
from ..arrays import (
    array_namespace,
    axis_slice,
    axis_to_blocks,
    cp,
    grouped_views_along_axis,
    is_cupy_array,
    isroundmod,
    unit_roundoff,
)
from ..util import np, scipy

if typing.TYPE_CHECKING:
    from types import ModuleType

    from ..typing import _AT, Array, ArrayBackend, DTypeLike


CPU_COUNT = cpu_count() or 1

# cuFFT allocates a work area of about the size of each batch for a transform length
# that is not a power of 2, so the group size bounds that allocation. At 2**23 the
# resampler of a 2-port 0.1 s capture at 107.52 MS/s runs 8 groups in the time of 1
MAX_CUPY_FFT_SAMPLES: int | None = 2**23


# %% roundoff model
#
# The FFT roundoff models are rms models with fitted constants. FFT_ROUNDOFF_SAFETY is
# the margin applied to the tolerances built on the models. The errors of independent
# backends add in quadrature (measured 0.83-1.0).
FFT_ROUNDOFF_SAFETY = 3


def fft_roundoff_rms(
    dtype: DTypeLike,
    nffts: typing.Iterable[int],
    n_elementwise: int = 0,
    *,
    array_backend: ArrayBackend = 'numpy',
) -> float:
    """return the expected rms roundoff of one backend, relative to the output rms.

    Args:
        dtype: the working dtype; a complex dtype counts as the dtype of one component
        nffts: the size of each FFT pass in the computation
        n_elementwise: the number of elementwise roundings in the computation
        array_backend: ``'numpy'`` or ``'cupy'``; selects the FFT roundoff constant
            of that backend, which need not be installed

    Returns:
        a dimensionless fraction of the output rms, proportional to the unit
        roundoff of `dtype`, that grows with each FFT size in `nffts` and with
        `n_elementwise`
    """
    # Per FFT pass the rms error relative to the output rms is c*eps*sqrt(log2 N),
    # where eps is the unit roundoff (Gentleman & Sande 1966; FFTW accuracy notes).
    # Each elementwise rounding adds (eps/sqrt(3))**2 of error variance. c was
    # fitted with tests/fidelity/measure_fft_accuracy.py per backend. With pocketfft,
    # the fitted c is 0.55-0.65 (1.2 for sizes with a prime factor >= 128). With
    # cuFFT on a Jetson TX2i, the fitted c is 1.9 at N=512 and 2.1 for Bluestein
    # sizes. Each c below is at or above the largest fitted value for that backend.
    c = {'numpy': 1.2, 'cupy': 2.2}[array_backend]
    eps = unit_roundoff(dtype)
    var = n_elementwise * (eps / np.sqrt(3)) ** 2
    var += sum((c * eps * np.sqrt(np.log2(n))) ** 2 for n in nffts)
    return float(np.sqrt(var))


def fft_tolerance_rms(
    dtype: DTypeLike,
    nffts: typing.Iterable[int],
    n_elementwise: int = 0,
    *,
    array_backend: ArrayBackend = 'numpy',
) -> float:
    """return the rms tolerance on the error of one backend against an exact reference.

    The tolerance is relative to the output rms and is `fft_roundoff_rms` of the same
    arguments times `FFT_ROUNDOFF_SAFETY`.
    """
    return FFT_ROUNDOFF_SAFETY * fft_roundoff_rms(
        dtype, nffts, n_elementwise, array_backend=array_backend
    )


def peak_factor(size: int) -> float:
    """bound the max/rms ratio of `size` complex gaussian errors with 2x tail margin"""
    return float(2 * np.sqrt(np.log(size)))


def on_peak_roundoff(dtype: DTypeLike) -> float:
    """bound the structured roundoff in the matched-filter bin of the matched input.

    The bound is relative to the amplitude of that peak, is a multiple of the unit
    roundoff of `dtype`, and does not depend on the transform size. Roundoff
    concentrates in that bin: the bin of a tone in the frequency domain (an FFT), or
    the sample of an impulse in the time domain (a resampler or detector).
    """
    # an FFT of a tone measured up to 6.7 units of roundoff of the tone amplitude at
    # the tone (cuFFT, N=512) and 3.9 in a far bin (cuFFT, N=1024), against ~2 for
    # pocketfft
    on_peak_roundings = 8
    return FFT_ROUNDOFF_SAFETY * on_peak_roundings * unit_roundoff(dtype)


def rms_tolerance_dBc(sigma: float) -> float:
    """convert a relative rms amplitude tolerance `sigma` to error power in dBc.

    `sigma` is relative to the output rms. The result is the error power relative to
    the signal, negative for `sigma` below 1 and unbounded below as `sigma`
    approaches 0.
    """
    return float(20 * np.log10(sigma))


def off_peak_floor_dBc(
    sigma: float, nfft: int, size: int | None = None, dtype: DTypeLike = 'complex64'
) -> float:
    """return the roundoff floor (in dBc) in the off-peak bins of a matched-filter output.

    The matched input, a bin-centered tone, occupies one bin, and the roundoff of
    relative rms `sigma` spreads evenly over the `nfft` bins. The floor below the
    peak deepens by 10 dB per decade of `nfft`.

    Args:
        sigma: the rms roundoff relative to the output rms
        nfft: the number of bins the roundoff spreads over
        size: the number of off-peak bins checked; the result is then the larger of
            the white-noise tail over `size` bins and `on_peak_roundoff`, and None
            selects the rms floor
        dtype: the working dtype of `on_peak_roundoff`
    """
    if size is None:
        return rms_tolerance_dBc(sigma / np.sqrt(nfft))
    white = peak_factor(size) * sigma / np.sqrt(nfft)
    return rms_tolerance_dBc(max(white, on_peak_roundoff(dtype)))


# %% FFTs
def set_max_cupy_fft_chunk(count: int | None) -> None:
    """set the sample count per group of a cupy FFT into an ``out=`` buffer.

    The setting is global to the process.

    Args:
        count: the most samples transformed in one cuFFT call; None selects one
            group
    """
    global MAX_CUPY_FFT_SAMPLES
    MAX_CUPY_FFT_SAMPLES = count


def get_max_cupy_fft_chunk() -> int | None:
    """return the sample count per group of a cupy FFT into an ``out=`` buffer."""
    return MAX_CUPY_FFT_SAMPLES


def fft(
    x: _AT,
    n: int | None = None,
    axis: int = -1,
    out: _AT | None = None,
    overwrite_x: bool = False,
    plan: typing.Any = None,
    workers: int | None = None,
):
    """return the discrete Fourier transform of `x` along `axis`, on numpy or cupy.

    Args:
        x: the input array, real or complex
        n: the transform length on numpy, zero-padding or cropping `x` on `axis`;
            None selects ``x.shape[axis]``
        axis: the axis transformed
        out: on cupy, the buffer written, with the element count of the output and
            its complex dtype; None allocates the output, and numpy ignores a buffer
        overwrite_x: True allows the transform to use `x` as scratch space
        plan: on cupy, the cuFFT plan of the transform; numpy accepts and ignores a
            plan
        workers: on numpy, the thread count of `scipy.fft`; None selects half the
            CPU count, and cupy ignores the count

    Returns:
        the transform, in the complex dtype of the precision of `x` and the array
        namespace of `x`; on cupy with `out`, a view of `out` with the shape of `x`

    Raises:
        NotImplementedError: on cupy when `n` is not None
    """
    if is_cupy_array(x):
        assert cp is not None, ImportError('cupy is not installed')

        return _cupy_fftn_helper(
            x,
            n=n,
            axis=axis,
            direction=cp.cuda.cufft.CUFFT_FORWARD,
            out=out,
            overwrite_x=overwrite_x,
            plan=plan,
        )

    else:
        if workers is None:
            workers = max(1, CPU_COUNT // 2)
        return scipy.fft.fft(
            x, n=n, axis=axis, workers=workers, overwrite_x=overwrite_x, plan=plan
        )


def ifft(
    x: _AT,
    n: int | None = None,
    axis: int = -1,
    out: _AT | None = None,
    overwrite_x: bool = False,
    plan: typing.Any = None,
    workers: int | None = None,
    norm: typing.Literal['backward', 'forward'] = 'backward',
):
    """return the inverse of `fft` along `axis`, on numpy or cupy.

    Args:
        x: the input array, real or complex
        n: the transform length on numpy, zero-padding or cropping `x` on `axis`;
            None selects ``x.shape[axis]``
        axis: the axis transformed
        out: on cupy, the buffer written, with the element count of the output and
            its complex dtype; None allocates the output, and numpy ignores a buffer
        overwrite_x: True allows the transform to use `x` as scratch space
        plan: on cupy, the cuFFT plan of the transform; None on numpy
        workers: on numpy, the thread count of `scipy.fft`; None selects half the
            CPU count, and cupy ignores the count
        norm: ``'backward'`` scales the output by ``1 / n``, so that `ifft` inverts
            `fft`; ``'forward'`` applies no scale

    Returns:
        the transform, in the complex dtype of the precision of `x` and the array
        namespace of `x`; on cupy with `out`, a view of `out` with the shape of `x`

    Raises:
        NotImplementedError: on cupy when `n` is not None, and on numpy when `plan`
            is not None
    """
    if is_cupy_array(x):
        assert cp is not None, ImportError('cupy is not installed')

        return _cupy_fftn_helper(
            x,
            n=n,
            axis=axis,
            direction=cp.cuda.cufft.CUFFT_INVERSE,
            out=out,
            overwrite_x=overwrite_x,
            plan=plan,
            norm=norm,
        )
    else:
        if workers is None:
            workers = max(1, CPU_COUNT // 2)
        return scipy.fft.ifft(
            x,
            n=n,
            axis=axis,
            workers=workers,
            overwrite_x=overwrite_x,
            plan=plan,
            norm=norm,
        )


def _cupy_fftn_helper(
    x,
    n,
    axis,
    direction,
    out=None,
    overwrite_x=False,
    plan=None,
    norm=None,
):
    """run a cupy FFT along `axis` into `out`, in groups of `MAX_CUPY_FFT_SAMPLES`."""
    assert cp is not None, ImportError('cupy is not installed')
    from cupy.fft import _fft  # type: ignore

    if n is not None:
        raise NotImplementedError('implement n here')

    kws = {'overwrite_x': overwrite_x, 'plan': plan, 'order': 'C'}
    args = (None,), (axis,), norm, direction

    # `out=` is honored only by the private `_fft._fftn`, not the public `cupy.fft` API
    if out is None:
        return _fft._fftn(x, *args, out=out, **kws)
    else:
        out = out.reshape(x.shape)

    if MAX_CUPY_FFT_SAMPLES is None:
        return _fft._fftn(x, *args, out=out, **kws)

    x_views = grouped_views_along_axis(x, MAX_CUPY_FFT_SAMPLES, axis=axis)
    out_views = grouped_views_along_axis(out, MAX_CUPY_FFT_SAMPLES, axis=axis)

    # `_fftn` writes into `out_view`, and assigning its return value back would be a
    # second full pass over the data
    for x_view, out_view in zip(x_views, out_views):
        _fft._fftn(x_view, *args, out=out_view, **kws)

    return out


@util.lru_cache()
def fftfreq(
    nfft: int,
    fs: float,
    dtype='float64',
    as_index: bool = True,
    xp: ModuleType = np,
    bin_offset: float = 0.0,
) -> Array:
    """return the ascending `fftfreq` grid (in Hz) of `nfft` DFT bins at sample rate `fs`.

    The returned array is cached and must not be modified in place.

    Args:
        nfft: the number of DFT bins
        fs: the sample rate (in S/s)
        dtype: the floating-point dtype of the returned array
        as_index: True selects decimal arithmetic, exact to the rounding of `dtype`;
            False selects floating-point arithmetic
        xp: the array namespace of the returned array
        bin_offset: the displacement (in DFT bins of ``fs/nfft``) added to each
            center frequency

    Returns:
        a 1-D array of the `nfft` center frequencies (in Hz) in steps of
        ``fs/nfft``; with a `bin_offset` of 0, index ``nfft // 2`` is 0 Hz
    """

    if not as_index:
        dtype = np.dtype(dtype)
        fnyq = fs / 2
        shift = bin_offset * fs / nfft
        if nfft % 2 == 0:
            return xp.linspace(
                -fnyq + shift, fnyq - 2 * fnyq / nfft + shift, nfft, dtype=dtype
            )
        else:
            return xp.linspace(
                -fnyq + fnyq / nfft + shift,
                fnyq - fnyq / nfft + shift,
                nfft,
                dtype=dtype,
            )

    if not array_api_compat.is_numpy_namespace(xp):
        return xp.asarray(
            fftfreq(nfft, fs, dtype, as_index=as_index, bin_offset=bin_offset)
        )

    fres = decimal.Decimal(fs) / nfft
    first = -nfft // 2 if nfft % 2 == 0 else -nfft // 2 + 1
    displaced = decimal.Decimal(str(float(bin_offset)))
    values = [fres * (n + displaced) for n in range(first, first + nfft)]
    return xp.array(values, dtype=dtype)


def time_fftshift(x, scale: Array | float | None = None, overwrite_x=False, axis=0):
    if scale is None:
        if overwrite_x:
            xview = axis_slice(x, start=1, step=2, axis=axis)
            xview *= -1
            return x
        else:
            scale = 1

    xp = array_namespace(x)

    if overwrite_x:
        out = x
    else:
        out = xp.empty(x.shape, dtype=x.dtype)

    if np.ndim(scale) > 1:
        raise ValueError('scale must be 1-D or scalar')

    xview = axis_to_blocks(x, 2, axis=axis)
    outview = axis_to_blocks(out, 2, axis=axis)
    scale = _broadcast_onto(xp.atleast_1d(scale), outview, axis=max(axis - 1, 0))
    shift = _broadcast_onto(xp.array([1, -1]), outview, axis=axis + 1)
    xp.multiply(xview, scale * shift, out=outview)
    return out


time_ifftshift = time_fftshift


# %% Frequency grid selection
@util.lru_cache()
def slice_freqs(
    nfft: int,
    fs: float,
    bandwidth: float,
    *,
    offset: float = 0.0,
    bin_offset: float = 0.0,
) -> slice:
    """return the index slice that selects the band `bandwidth` wide about `offset` on a frequency axis of `nfft` DFT bins.

    The axis is the ascending `fftfreq` grid at sample rate `fs`, displaced by
    `bin_offset` DFT bins.

    Args:
        nfft: the number of DFT bins on the axis
        fs: the sample rate (in S/s)
        bandwidth: the width (in Hz) of the band
        offset: the center frequency (in Hz) of the band, a multiple of ``fs/nfft``
        bin_offset: 0 for a grid with a DFT bin center at `offset`, or 0.5 for a
            grid with a DFT bin edge at `offset`

    Returns:
        the slice of DFT bin indexes in the band; with a `bin_offset` of 0.5, a
        nonzero `bandwidth` is rounded to an even count of at least 2 DFT bins,
        half on each side of `offset`

    Raises:
        ValueError: if `bandwidth` is negative, if `offset` is off the ``fs/nfft``
            grid, if `bin_offset` is neither 0 nor 0.5, or if the band extends
            outside ``±fs/2``
    """
    if bandwidth < 0:
        raise ValueError('invalid negative bandwidth')
    if bin_offset not in {0, 0.5}:
        raise ValueError(f'bin_offset must be 0 or 0.5 (bin_offset: {bin_offset})')

    ic = nfft * (0.5 + offset / fs)
    if isroundmod(ic, 1):
        ic = round(ic)
    else:
        raise ValueError('offset center frequency is not a multiple of fs/nfft')

    if bin_offset == 0:
        count = round(nfft * (bandwidth / fs))
    elif bandwidth == 0:
        count = 0
    else:
        count = max(2, 2 * round(nfft * (bandwidth / fs) / 2))

    start = ic - count // 2
    stop = start + count
    if start < 0:
        raise ValueError('offset - bandwidth/2 < fs/2')
    if stop > nfft:
        raise ValueError('offset + bandwidth/2 > fs/2')

    return slice(start, stop)


def truncate_freqs(
    x: _AT,
    nfft: int,
    fs: float,
    bandwidth: float,
    *,
    offset: float = 0.0,
    axis: int = 0,
    bin_offset: float = 0.0,
) -> _AT:
    """return the DFT bins of `x` within `bandwidth` about `offset` on the frequency `axis`.

    Args:
        x: the spectrum, with frequency on `axis`
        nfft: the number of DFT bins on `axis`
        fs: the sample rate (in S/s)
        bandwidth: the width (in Hz) of the band
        offset: the center frequency (in Hz) of the band, a multiple of ``fs/nfft``
        axis: the frequency axis of `x`
        bin_offset: 0 for a grid with a DFT bin center at `offset`, or 0.5 for a
            grid with a DFT bin edge at `offset`

    Raises:
        ValueError: if `bandwidth` is negative, if `offset` is off the ``fs/nfft``
            grid, if `bin_offset` is neither 0 nor 0.5, or if the band extends
            outside ``±fs/2``
    """

    s = slice_freqs(nfft, fs, bandwidth, offset=offset, bin_offset=bin_offset)
    return typing.cast('_AT', axis_slice(x, s.start, s.stop, axis=axis))


def null_lo(
    x: Array,
    fs: float,
    bandwidth: float,
    *,
    offset: float = 0,
    axis: int = 0,
    bin_offset: float = 0.0,
) -> None:
    """set the bins of `x` within `bandwidth` about `offset` on `axis` to nan in place.

    The frequency grid is the ascending `fftfreq` axis of ``x.shape[axis]`` bins at
    sample rate `fs`, displaced by `bin_offset` bins.

    Args:
        x: the spectrum, with frequency on `axis`
        fs: the sample rate (in S/s)
        bandwidth: the width (in Hz) of the nulled band
        offset: the center frequency (in Hz) of the band, a multiple of
            ``fs / x.shape[axis]``
        axis: the frequency axis of `x`
        bin_offset: 0 for a grid with a DFT bin center at `offset`, or 0.5 for a
            grid with a DFT bin edge at `offset`

    Raises:
        ValueError: if `bandwidth` is negative, if `offset` is off the frequency
            grid, if `bin_offset` is neither 0 nor 0.5, or if the band extends
            outside ``±fs/2``
    """
    s = slice_freqs(x.shape[axis], fs, bandwidth, offset=offset, bin_offset=bin_offset)
    view = axis_slice(x, s.start, s.stop, axis=axis)
    view[:] = float('nan')


@util.lru_cache()
def _freq_band_edges(
    n: int, d: float, cutoff_low: float | None, cutoff_hi: float | None
) -> tuple[int | None, int | None]:
    """return the half-open index bounds of ``[cutoff_low, cutoff_hi)`` on an `fftfreq` grid.

    The grid is the ascending `fftfreq` axis of `n` bins at sample rate `d` (in S/s).
    The cutoffs are in Hz and need not fall on the grid. A bound is `None` when the
    corresponding cutoff is `None`.
    """
    freqs = fftfreq(n, d)

    if cutoff_low is None:
        ilo = None
    else:
        ilo = int(np.searchsorted(freqs, cutoff_low))

    if cutoff_hi is None:
        ihi = None
    elif cutoff_hi >= freqs[-1]:
        ihi = n
    else:
        ihi = int(np.searchsorted(freqs, cutoff_hi))

    return ilo, ihi


# %% Helpers
def _broadcast_onto(a: _AT, other: _AT, *, axis: int) -> _AT:
    """reshape the 1-D array `a` to broadcast along `axis` of `other`"""

    if a.ndim != 1:
        raise ValueError('input array a must be 1-D')

    xp = array_namespace(a)

    slices = [xp.newaxis] * int(other.ndim)
    slices[axis] = slice(None, None)
    return typing.cast('_AT', a[tuple(slices)])
