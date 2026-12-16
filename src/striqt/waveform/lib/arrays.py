from __future__ import annotations as __

import functools
import itertools
import math
from collections.abc import Generator, Sequence
from typing import TYPE_CHECKING, Any, Callable, TypeVar, cast

import array_api_compat

from . import util
from .util import cp, np

_TC = TypeVar('_TC', bound=Callable)


if TYPE_CHECKING:
    from types import ModuleType

    import cupy  # ty: ignore[import-not-found]

    from .typing import _AT, Array, ArrayLike, DTypeLike, TypeIsCupy


# %% rounding


def isroundmod(value: float | np.ndarray, div: float, atol: float = 1e-6) -> bool:
    """return whether `value` is within `atol` of a whole multiple of `div`.

    Args:
        value: the quantity tested, a float or a numpy array of floats
        div: the divisor, in the units of `value`
        atol: the largest distance of ``value / div`` from the nearest whole number
            that counts as a multiple

    Returns:
        a bool for a scalar `value`, or a bool array of the shape of `value` for an
        array; the result is False for a ratio that is not finite
    """
    ratio = value / div
    try:
        if not math.isfinite(ratio):
            return False
        return abs(math.remainder(ratio, 1)) <= atol
    except TypeError:
        return np.abs(np.rint(ratio) - ratio) <= atol


# %% dtype tricks
@util.lru_cache()
def dtype_change_float(
    dtype, float_basis_dtype
) -> type[np.complexfloating | np.floating]:
    """return a complex or float dtype similar to `dtype`, but
    with a float backing with size matching `float_basis_dtype`.

    Examples:
        dtype_change_float(np.complex128, np.float32) -> np.complex64
        dtype_change_float(np.float64, np.float32) -> np.float32
    """

    np_input_type = np.dtype(dtype).type
    np_float_type = np.finfo(np.dtype(float_basis_dtype)).dtype.type

    if np_input_type in (np.complex128, np.complex64):
        if np_float_type is np.float32:
            return np.complex64
        elif np_float_type is np.float64:
            return np.complex128
    elif np_input_type in (np.float16, np.float32, np.float64):
        return np_float_type

    raise ValueError(
        f'unable to identify output dtype similar to {dtype} matching floating point {float_basis_dtype}'
    )


def float_dtype_like(x: Array, min_dtype: Any | None = None):
    """return the real floating-point dtype at the precision of `x`.

    Args:
        x: an array or a Python number
        min_dtype: a float dtype returned in place of a dtype with a smaller item
            size; None selects the dtype derived only from `x`

    Returns:
        a numpy dtype: the dtype of a float `x`, the dtype of the real component of a
        complex `x`, and float32 for an `x` with any other dtype
    """

    if isinstance(x, (int, float)):
        x = np.asarray(x)
        xp = np
    else:
        try:
            xp = array_namespace(x)
        except TypeError:
            # array_namespace does not recognize dask arrays
            xp = np

    try:
        dtype = np.finfo(xp.asarray(x).dtype).dtype
    except ValueError:
        dtype = np.dtype('float32')

    if min_dtype is None:
        pass
    else:
        min_dtype = np.dtype(min_dtype)
        if min_dtype.itemsize > dtype.itemsize:
            dtype = min_dtype

    return dtype


# %% roundoff model
#
# Every tolerance in striqt.waveform is a count of the roundings a routine performs
# times the unit roundoff of the working dtype. A violation means the routine rounds
# worse than its model. ROUNDOFF_SAFETY is the margin applied to the elementwise
# budgets.
ROUNDOFF_SAFETY = 2


def unit_roundoff(dtype: DTypeLike) -> float:
    """return the unit roundoff of the real dtype underlying `dtype`.

    The unit roundoff is half the spacing between 1 and the next representable
    value of that dtype. A complex `dtype` selects the unit roundoff of the real
    component.
    """
    return float(np.finfo(np.dtype(dtype)).eps / 2)


def accum_rms(dtype: DTypeLike, n: int, n_impl: int = 1) -> float:
    """return the relative rms roundoff of a sum or mean over `n` terms of `dtype`.

    The roundoff is ``3 * sqrt(n_impl * (1 + n / 50000))`` unit roundoffs of `dtype`
    for a reduction along a contiguous axis.

    Args:
        dtype: the accumulation dtype; a complex dtype selects the real component
        n: the number of terms summed
        n_impl: the number of independent implementations compared: 1 for a comparison
            against an exact reference, and 2 for a comparison between 2
            implementations

    Returns:
        the rms roundoff error, as a fraction of the exact sum or mean
    """
    # A reduction over a contiguous axis is not summed in order. numpy sums it pairwise
    # (numpy/_core/src/umath/loops_utils.h.src; before numpy 2.3 per 8192-element
    # buffer, with the buffers summed in order), while cupy has each thread of a block
    # sum a strided subset in order before a shared-memory tree
    # (cupy/_core/_reduction.pyx). The sequential runs make the rms error grow as
    # sqrt(n), from a floor of about one roundoff for the tree (Higham, Accuracy and
    # Stability of Numerical Algorithms, 2nd ed., section 4.2). The rms error of the
    # float32 mean of |x|**2 over n gaussian samples was measured with
    # tests/fidelity/measure_db_accuracy.py. The rms errors in units of u at
    # n = 1e3, 1e4, 1e5, 1e6, 4e6 form 3 sets, one for each library version:
    # - with numpy 1.23: 0.8, 1.5, 1.1, 4.4, 5.7
    # - with numpy 2.5: near 0.7 at each n
    # - with cupy 12.3 on a Tegra X2: 1.0, 1.5, 1.1, 1.8, 2.4
    # `run` is fitted to the numpy 1.23 errors because those errors are the largest of
    # the 3 sets at n >= 1e6. `safety` equals `FFT_ROUNDOFF_SAFETY` in the FFT model.
    run = 50_000
    safety = 3
    u = unit_roundoff(dtype)
    return safety * math.sqrt(n_impl * (1 + n / run)) * u


def accum_rtol(dtype: DTypeLike, n: int, n_impl: int = 1) -> float:
    """bound the relative roundoff of a sum or mean over `n` terms of `dtype`.

    The bound is ``ROUNDOFF_SAFETY * n_impl * n`` unit roundoffs of `dtype` for a
    reduction along a strided axis.

    Args:
        dtype: the accumulation dtype; a complex dtype selects the real component
        n: the number of terms summed
        n_impl: the number of independent implementations compared: 1 for a comparison
            against an exact reference, and 2 for a comparison between 2
            implementations

    Returns:
        the bound on the roundoff error, as a fraction of the exact sum or mean
    """
    # a strided axis is summed in order. Measured at n = 1e6 in float32: 1600 u rms
    # and 2000 u max, against the 2e6 u of this bound
    return ROUNDOFF_SAFETY * n_impl * n * unit_roundoff(dtype)


def mean_atol(x: Array, count: int) -> float:
    """bound the absolute roundoff of the mean of `count` samples drawn from `x`.

    The bound is in the units of `x`, grows linearly with `count`, and scales with
    the largest magnitude in `x` at the precision of the dtype of `x`.
    """
    xp = array_namespace(x)
    return count * float(np.finfo(x.dtype).eps) * float(xp.abs(x).max())


# %% sliding or binned window operations
def binned_mean(
    x: Array,
    count,
    *,
    axis=0,
    truncate=True,
    fft=True,
) -> Array:
    """return the mean of `x` over consecutive blocks of `count` elements along `axis`.

    With `truncate` False, `fft` has no effect and the first block starts at index 0.

    Args:
        x: the array to average; NaN elements are excluded from each mean
        count: the number of elements per block
        axis: the axis of `x` to average
        truncate: True drops the elements at the ends of `axis` that fall outside the
            blocks; False requires ``x.shape[axis]`` to be a multiple of `count`
        fft: True places index ``x.shape[axis] // 2`` at offset ``count // 2`` in a
            block; False starts the first block at index 0

    Returns:
        the means, with one mean per block along `axis`, in the array namespace of `x`

    Raises:
        ValueError: if `truncate` is False and ``x.shape[axis]`` is not a multiple of
            `count`
    """

    xp = array_namespace(x)

    if not truncate:
        pass
    elif fft:
        # enforce that index 0 is a center bin
        center_bin = x.shape[axis] // 2
        size_left = center_bin - count // 2
        blocks_left = size_left // count
        block_count = 2 * blocks_left + 1
        # count 1 is exempt because every length is then block-aligned and truncating
        # would drop the -fs/2 bin from the fftshift layout
        while count > 1 and block_count > 1 and count * block_count > x.shape[axis]:
            block_count -= 2
        start = center_bin - (count * block_count) // 2
        stop = start + count * block_count

        if start > 0 or stop < x.shape[axis]:
            x = axis_slice(x, start, stop, axis=axis)
    else:
        trim = x.shape[axis] % (count)
        if trim:
            dimsize = (x.shape[axis] // count) * count
            x = axis_slice(x, 0, dimsize, axis=axis)

    x = axis_to_blocks(x, count, axis=axis)
    stat_axis = axis + 1 if axis >= 0 else axis

    blocks_last = stat_axis in (-1, x.ndim - 1)
    if (
        is_cupy_array(x)
        and blocks_last
        and x.strides[-1] == x.itemsize
        and x.dtype.kind == 'f'
    ):
        # the kernel reads each block through a pointer to its first element, so
        # the elements of a block must be adjacent in memory
        ret = xp.empty(x.shape[:-1], dtype=x.dtype)
        _block_nanmean_kernel()(x, np.int32(x.shape[-1]), ret)
        return ret

    return xp.nanmean(x, axis=stat_axis)


@functools.cache
def _block_nanmean_kernel() -> cupy.ElementwiseKernel:
    """return the cupy kernel for the mean of each block along the last axis.

    The kernel is called as ``kernel(x, n, out)`` with `x` in blocks of `n` elements
    along the last axis, and `out` with the shape of `x` without the last axis. The
    last axis of `x` must have a stride of one element. A NaN element is excluded
    from the mean of its block. A block of only NaN elements has a mean of NaN.
    """
    assert cp is not None
    return cp.ElementwiseKernel(
        'raw T x, int32 n',
        'T y',
        """
        const T* block = &x[i * n];
        T s = 0;
        int c = 0;
        for (int j = 0; j < n; j++) {
            T v = block[j];
            if (!isnan(v)) {
                s += v;
                c++;
            }
        }
        y = s / (T)c;
        """,
        'striqt_block_nanmean',
    )


def centered_pair_sum(x: Array, *, axis: int = 0) -> Array:
    """return the weighted sum of `x` about every second element along `axis`.

    Element ``x.shape[axis] // 2`` is a center for every even length, so the zero
    frequency of an fftshift layout is a center. Each returned value is the center
    plus half of each of the 2 adjacent elements. The neighbors are circular, so
    the first and last elements along `axis` are adjacent. Each element between 2
    centers has half of its value in each of the 2 adjacent sums, so the sum of the
    returned values along `axis` equals the sum of `x` when `x` has no NaN element.

    A NaN element is excluded from a sum. The sum of the remaining elements is then
    scaled by 2 over the total weight of those elements, with weight 1 for the
    center and 1/2 for each neighbor.

    Args:
        x: a real floating-point array with an even length along `axis`
        axis: the axis of `x` to sum

    Returns:
        the sums in the dtype and the array namespace of `x`, with the shape of `x`
        other than half the length along `axis`; a sum is NaN where the center and
        both neighbors are NaN

    Raises:
        ValueError: if ``x.shape[axis]`` is odd
    """
    xp = array_namespace(x)
    size = x.shape[axis]
    if size % 2 != 0:
        raise ValueError(f'the length along axis {axis} must be even (length: {size})')

    first_center = (size // 2) % 2
    center = axis_slice(x, first_center, None, 2, axis=axis)
    between = axis_slice(x, 1 - first_center, None, 2, axis=axis)
    if first_center == 0:
        below, above = xp.roll(between, 1, axis=axis), between
    else:
        below, above = between, xp.roll(between, -1, axis=axis)

    total = xp.zeros(center.shape, dtype=x.dtype)
    weight = xp.zeros(center.shape, dtype=x.dtype)
    for part, part_weight in ((below, 0.5), (center, 1.0), (above, 0.5)):
        valid = ~xp.isnan(part)
        total += part_weight * xp.where(valid, part, 0)
        weight += part_weight * valid.astype(x.dtype)

    # the divisor is set to NaN where the 3 elements are NaN, so the quotient is NaN
    # and numpy does not warn of a division by 0
    weight = xp.where(weight > 0, weight, float('nan'))
    total *= 2
    total /= weight
    return total


def nonnegative_quantile(x: Array, q: Sequence[float], *, axis: int) -> Array:
    """return the quantiles `q` of `x` along `axis`, for `x` without a negative or a
    NaN element.

    The quantiles are interpolated linearly between the 2 nearest order statistics,
    as the default method of `numpy.quantile` does. A negative zero in `x` counts as
    a negative element.

    Args:
        x: the array of values that are not negative and not NaN
        q: the quantiles, each in [0, 1]
        axis: the axis of `x` over which the quantiles are computed

    Returns:
        an array with the quantiles along axis 0, followed by the axes of `x` other
        than `axis`, in the dtype and the array namespace of `x`
    """
    xp = array_namespace(x)
    if not is_cupy_array(x) or x.dtype != xp.float32 or len(q) == 0:
        q_array = xp.asarray(q, dtype='float64')
        return xp.quantile(x, q_array, axis=axis).astype(x.dtype, copy=False)

    # `cupy.quantile` sorts an array of more than 1 dimension by comparison of
    # (row, value) pairs, while thrust sorts a 1-D array of uint64 with a radix
    # sort. Each uint64 key has the row in the high word and the float32 bits of the
    # value in the low word. The float32 bits of 2 values that are not negative have
    # the order of the values, so the sorted keys are ordered by row and then by
    # value. The uint64 sort takes 24 ms and `cupy.quantile` takes 57 ms, for a
    # (2, 2799, 277) spectrogram on a Tegra X2 with cupy 12.3.0.
    rows_last = xp.ascontiguousarray(xp.moveaxis(x, axis, -1))
    n = rows_last.shape[-1]
    row_count = rows_last.size // n
    keys = rows_last.reshape(row_count, n).view(xp.uint32).astype(xp.uint64)
    keys |= (xp.arange(row_count, dtype=xp.uint64) << xp.uint64(32))[:, None]
    flat = keys.ravel()
    flat.sort()
    low_words = (flat & xp.uint64(0xFFFFFFFF)).astype(xp.uint32)
    ordered = low_words.view(xp.float32).reshape(rows_last.shape)

    position = xp.asarray(q, dtype='float64') * (n - 1)
    below = xp.floor(position).astype('int64')
    above = xp.minimum(below + 1, n - 1)
    weight = position - below
    lower = xp.moveaxis(ordered[..., below], -1, 0).astype('float64')
    upper = xp.moveaxis(ordered[..., above], -1, 0).astype('float64')
    weight = weight.reshape((-1,) + (1,) * (lower.ndim - 1))
    return (lower + (upper - lower) * weight).astype(x.dtype)


@util.lru_cache()
def _sliding_window_output_shape(
    array_shape: tuple[int, ...] | int,
    window_shape: tuple[int, ...] | int,
    axis: int | tuple[int, ...] | None,
) -> tuple[int, ...]:
    """return the shape of the output of sliding_window_view, for example
    to pre-create an output buffer."""
    try:
        # numpy >= 2?
        from numpy.lib import _stride_tricks_impl as stride_tricks
    except ImportError:
        # numpy < 2?
        from numpy.lib import stride_tricks

    if isinstance(array_shape, int):
        array_shape = (array_shape,)
    if isinstance(window_shape, int):
        window_shape = (window_shape,)

    if min(window_shape) < 0:
        raise ValueError('`window_shape` cannot contain negative values')
    ndim = len(array_shape)
    if axis is None:
        axis = tuple(range(ndim))
        if len(window_shape) != len(axis):
            raise ValueError(
                f'Since axis is `None`, must provide window_shape for all dimensions of `x`; got {len(window_shape)} window_shape elements and `x.ndim` is {ndim}.'
            )
    else:
        axis = cast(
            'tuple[int, ...]',
            stride_tricks.normalize_axis_tuple(axis, ndim, allow_duplicate=True),  # ty: ignore[missing-attribute]
        )
        if len(window_shape) != len(axis):
            raise ValueError(
                f'Must provide matching length window_shape and axis; got {len(window_shape)} window_shape elements and {len(axis)} axes elements.'
            )

    x_shape_trimmed = list(array_shape)
    for ax, dim in zip(axis, window_shape):
        if x_shape_trimmed[ax] < dim:
            raise ValueError('window shape cannot be larger than input array shape')
        x_shape_trimmed[ax] -= dim - 1
    return tuple(x_shape_trimmed) + window_shape


def sliding_window_view(x, window_shape, axis=None, *, subok=False, writeable=False):
    """return a read-only view of `x` with a sliding window of `window_shape`.

    The view has the layout of `numpy.lib.stride_tricks.sliding_window_view`, in the
    array namespace of `x`.

    Args:
        x: the array to view
        window_shape: the window size over each axis in `axis`; an int is one axis
        axis: the axis or axes along which the window slides; None applies
            ``window_shape[i]`` to axis ``i`` of `x`
        subok: True passes an `ndarray` subclass through; False returns a base-class
            array
        writeable: must be False

    Returns:
        a view of shape ``x_shape_trimmed + window_shape``, where ``x_shape_trimmed``
        is ``x.shape`` with each windowed axis shortened by one less than its window
        size; the window axes are the trailing axes

    Raises:
        NotImplementedError: if `writeable` is True
        ValueError: if `window_shape` has a negative entry, exceeds the shape of
            `x`, or has a length different from the number of axes in `axis`
    """

    try:
        # numpy >= 2?
        from numpy.lib import _stride_tricks_impl as stride_tricks
    except ImportError:
        # numpy < 2?
        from numpy.lib import stride_tricks

    xp = array_namespace(x, use_compat=False)

    window_shape = tuple(window_shape) if np.iterable(window_shape) else (window_shape,)

    # writeable is not supported:
    if writeable:
        raise NotImplementedError('Writeable views are not supported.')

    x = xp.array(x, copy=False, subok=subok)

    out_shape = _sliding_window_output_shape(x.shape, window_shape, axis)
    if axis is None:
        axis = tuple(range(x.ndim))
    else:
        axis = stride_tricks.normalize_axis_tuple(axis, x.ndim)  # ty: ignore[missing-attribute]
    out_strides = x.strides + tuple(x.strides[ax] for ax in axis)

    return xp.lib.stride_tricks.as_strided(x, strides=out_strides, shape=out_shape)


def axis_to_blocks(y: Array, size: int, truncate=False, axis=0) -> Array:
    """return a view of `y` with `axis` split into blocks of `size` elements.

    Args:
        y: the array to split
        size: the number of elements per block
        truncate: True drops the trailing elements along `axis` that do not fill a
            block; False requires ``y.shape[axis]`` to be a multiple of `size`
        axis: the axis of `y` to split

    Returns:
        an array with the shape of `y`, except that `axis` of length ``n`` is
        replaced by 2 axes: the block axis of length ``n // size``, then the axis of
        length `size` for the elements within a block

    Raises:
        TypeError: if `size` is not an int
        IndexError: if `y` has no elements
        ValueError: if `truncate` is False and ``y.shape[axis]`` is not a multiple of
            `size`
    """

    if not isinstance(size, int):
        raise TypeError('block size must be integer')
    if y.size == 0:
        raise IndexError('cannot form blocks on arrays of size 0')

    # ensure the axis dimension is a multiple of the block size
    ax_size = y.shape[axis]
    if ax_size % size != 0:
        if not truncate:
            raise ValueError(
                f'axis {axis} size {ax_size} is not a multiple of block size {size}'
            )

        slices = len(y.shape) * [slice(None, None)]
        slices[axis] = slice(None, size * (ax_size // size))
        y = y[tuple(slices)]

    if axis == -1:
        shape_after = ()
    else:
        shape_after = y.shape[axis + 1 :]
    newshape = y.shape[:axis] + (ax_size // size, size) + shape_after

    return y.reshape(newshape)


def histogram_last_axis(
    x: Array, bins: int | Array, range: tuple | None = None
) -> Array:
    """count the values of `x` in each histogram interval along the last axis.

    A value ``v`` is counted in interval ``i`` when ``edges[i] <= v < edges[i + 1]``.
    A value equal to the last edge is counted in the last interval, and a value
    outside the edges is not counted.

    Args:
        x: the values, with one histogram for each index on the leading axes
        bins: the number of equal-width histogram intervals as an int, or a 1-D array
            of ascending interval edges
        range: the ``(low, high)`` pair of the first and last edge for an int `bins`;
            None selects the minimum and maximum of `x`

    Returns:
        ``(counts, edges)``: the integer counts with shape ``x.shape[:-1] + (n,)``
        for ``n`` histogram intervals, and the ``n + 1`` interval edges, in the array
        namespace of `x`
    """

    xp = array_namespace(x)

    # Setup bins and determine the bin location for each element for the bins
    hist_size = x.shape[-1]

    if isinstance(bins, int):
        if range is None:
            range = x.min(), x.max()
        bins = cast('Array', xp.linspace(range[0], range[1], bins + 1))
    else:
        bins = cast('Array', xp.asarray(bins))

    size = bins.size
    flat = x.reshape(-1, hist_size)
    idx = xp.searchsorted(bins, flat, 'right') - 1
    idx[flat == bins[-1]] = size - 2

    # Some elements would be off limits, so get a mask for those
    bad_mask = (idx == -1) | (idx == size)

    # bincount counts over a flat array, so each row is offset by a stride that keeps
    # its indices distinct from those of the other rows
    scaled_idx = size * xp.arange(flat.shape[0])[:, None] + idx

    # out-of-range elements go to index `limit`, one past the last bin, which is
    # dropped below
    limit = size * flat.shape[0]
    scaled_idx[bad_mask] = limit

    # Get the counts and reshape to multi-dim
    counts = xp.bincount(scaled_idx.ravel(), minlength=limit + 1)[:-1]
    counts = counts.reshape(x.shape[:-1] + (size,))
    return counts[..., :-1], bins


# %% slicing and indexing
def axis_index(a, index, axis=-1):
    """return the elements of `a` selected by `index` along `axis`.

    Args:
        a: the array to index
        index: an int, a slice, or a boolean or integer array, applied to `axis`
        axis: the axis of `a` indexed by `index`

    Returns:
        the selected elements, in the array namespace of `a`; `axis` is absent for an
        int `index`

    Raises:
        TypeError: if `axis` is not an int
        ValueError: if `axis` is below ``-a.ndim``
    """
    before, after = _pad_slices_to_dim(a.ndim, axis)
    return a[before + (index,) + after]


def axis_slice(a, start, stop=None, step=None, axis=-1):
    """return the view ``start:stop:step`` of `a` along `axis`.

    Args:
        a: the array to slice
        start: the first index of the slice
        stop: the index at which the slice ends, exclusive; None extends the slice
            to the last index in the direction of `step`
        step: the index increment; None selects 1
        axis: the axis of `a` to slice

    Returns:
        a view of `a`, restricted along `axis` to the indexes of the slice

    Raises:
        TypeError: if `axis` is not an int
        ValueError: if `axis` is below ``-a.ndim``
    """

    before, after = _pad_slices_to_dim(a.ndim, axis)
    sl = slice(start, stop, step)
    return a[before + (sl,) + after]


@util.lru_cache()
def grouped_slices_along_axis(shape: tuple[int, ...], max_size: int, axis: int):
    if axis < 0:
        axis = len(shape) + axis

    # tracks the size of all axes > iax
    size_rest = math.prod(shape)

    slices_per_ax: list[tuple[slice, ...]] = []
    for iax, n in enumerate(shape):
        if iax == axis or size_rest < max_size:
            slices_per_ax.append((slice(None, None),))
            continue

        want_count = max(util.ceildiv(size_rest, max_size), 1)
        count = min(want_count, n)
        step = n // count

        new = (slice(i, min(n, i + step)) for i in range(0, n, step))
        slices_per_ax.append(tuple(new))

        size_rest = size_rest // count

    return slices_per_ax


def grouped_views_along_axis(
    x: Array, max_size: int, axis: int = 0
) -> Generator[ArrayLike]:
    if x.size < max_size:
        yield x
        return

    ax_steps = grouped_slices_along_axis(x.shape, max_size, axis)

    slices = itertools.product(*ax_steps)

    empty = True
    for slice_ in slices:
        empty = False
        yield x[slice_]

    if empty:
        yield x


# %% padding
@functools.cache
def _pad_slices_to_dim(ndim: int, axis: int, /):
    if not isinstance(axis, int):
        raise TypeError('axis argument must be integer')

    if axis < 0:
        axis = ndim + axis

        if axis < 0:
            raise ValueError(f'axis {axis} exceeds the number of dimensions')

    if axis <= ndim // 2:
        before = (slice(None),) * (axis)
        after = ()
    else:
        before = (Ellipsis,)
        after = (slice(None),) * (ndim - axis - 1)

    return before, after


def pad_along_axis(
    a: _AT, pad_width: list, axis: int = 0, *args: Any, **kws: Any
) -> _AT:
    if axis < 0:
        axis += a.ndim

    # xp.pad broadcasts a pad list shorter than a.ndim onto every axis, so the
    # untouched axes need explicit zero padding on both sides of `axis`
    pre_pad = [[0, 0]] * axis
    post_pad = [[0, 0]] * (a.ndim - axis - 1)

    xp = array_namespace(a)
    return xp.pad(a, pre_pad + list(pad_width) + post_pad, *args, **kws)


# %% cupy configuration and memory management
def pinned_array_as_cupy(
    x: np.ndarray, stream: Any = None, *, out: cupy.ndarray | None = None
) -> cupy.ndarray:
    """copy the pinned host array `x` to the device on `stream`.

    The copy is asynchronous, so `stream` must be synchronized before `x` is
    rewritten or `out` is read. A C-contiguous `x` with the `nbytes` of a
    C-contiguous `out` is copied in one transfer. Otherwise `out` must be 2-D with
    the row count of `x`, contiguous rows, and a row pitch of at least the row bytes
    of `x`. Each row of `x` is then copied to the head of the matching row of `out`.

    Args:
        x: the pinned host array, C-contiguous or 2-D with contiguous rows such as
            a column slice
        stream: the cupy stream of the copy; `None` selects the current stream
        out: the device array to fill; `None` allocates one shaped like `x`

    Returns:
        `out`, or the allocated device array

    Raises:
        ValueError: if `x` is neither C-contiguous nor 2-D with contiguous rows
        ValueError: if `out` does not fit the copy of `x`
    """
    assert cp is not None
    if out is None:
        out = cp.empty_like(x)

    if x.flags.c_contiguous and out.flags.c_contiguous and out.nbytes == x.nbytes:
        out.data.copy_from_host_async(x.ctypes.data, x.nbytes, stream=stream)
    elif x.ndim == 2 and x.strides[1] == x.itemsize:
        row_bytes = x.shape[1] * x.itemsize
        row_fits = (
            out.ndim == 2
            and out.shape[0] == x.shape[0]
            and out.strides[1] == out.itemsize
            and out.shape[1] * out.itemsize >= row_bytes
        )
        if not row_fits:
            raise ValueError(
                'out must be 2-D with the row count of x, contiguous rows, '
                'and rows of at least the row bytes of x'
            )
        for row_out, row in zip(out, x):
            row_out.data.copy_from_host_async(row.ctypes.data, row_bytes, stream=stream)
    elif x.flags.c_contiguous:
        raise ValueError('out must be C-contiguous with the nbytes of x')
    else:
        raise ValueError(
            'the host array must be C-contiguous or 2-D with contiguous rows'
        )
    return out


def round_mantissa(x: Array, keepbits: int) -> Array:
    """return a copy of `x` with each float32 component rounded to `keepbits` mantissa bits.

    Each real and imaginary part is rounded to the nearest value with `keepbits`
    bits after the leading bit of the mantissa, with ties to the even value. A
    value that is not finite is copied unchanged.

    Args:
        x: array of dtype float32 or complex64
        keepbits: the number of mantissa bits kept, at least 1; 23 or more keeps
            every bit of float32

    Returns:
        an array with the shape and dtype of `x`; the array namespace follows `x`

    Raises:
        TypeError: when the dtype of `x` is not float32 or complex64
        ValueError: when `keepbits` is less than 1
    """
    xp = array_namespace(x)
    if x.dtype not in (xp.float32, xp.complex64):
        raise TypeError('x must have dtype float32 or complex64')
    if keepbits < 1:
        raise ValueError('keepbits must be at least 1')

    if keepbits >= 23:
        return xp.array(x, order='C', copy=True)
    if is_cupy_array(x):
        return _round_mantissa_cupy(x, keepbits)

    out = xp.array(x, order='C', copy=True)

    # the integer arithmetic of numcodecs.BitRound: add half of the dropped quantum,
    # less 1 when the last kept bit is 0 (ties to even), then clear the dropped bits
    drop = 23 - keepbits
    bits = out.view(xp.uint32)
    half = xp.uint32((1 << (drop - 1)) - 1)
    bits += ((bits >> xp.uint32(drop)) & xp.uint32(1)) + half
    bits &= xp.uint32((0xFFFFFFFF >> drop) << drop)

    # the addition changes the exponent bits of a NaN with every mantissa bit set
    finite = xp.isfinite(x)
    return xp.where(finite, out, x)


_ROUND_WORD = '{w} = ({w} + (({w} >> drop) & 1u) + half) & mask;'
_NOT_FINITE = '({w} & 0x7F800000u) == 0x7F800000u'


@functools.cache
def _round_mantissa_kernel(is_complex: bool) -> cupy.ElementwiseKernel:
    """return the cupy kernel that rounds the float32 words of one array element.

    Args:
        is_complex: True selects the kernel for the uint64 view of a complex64
            array, and False the kernel for the uint32 view of a float32 array
    """
    assert cp is not None
    params = 'uint32 drop, uint32 half, uint32 mask'
    if not is_complex:
        return cp.ElementwiseKernel(
            f'uint32 x, {params}',
            'uint32 y',
            f"""
            unsigned int b = x;
            if (!({_NOT_FINITE.format(w='b')})) {{
                {_ROUND_WORD.format(w='b')}
            }}
            y = b;
            """,
            'striqt_round_mantissa_float32',
        )

    # the numpy path copies a complex64 element unchanged when either part is not
    # finite, so the kernel copies both words of that element
    return cp.ElementwiseKernel(
        f'uint64 x, {params}',
        'uint64 y',
        f"""
        unsigned int lo = (unsigned int)(x & 0xFFFFFFFFull);
        unsigned int hi = (unsigned int)(x >> 32);
        if ({_NOT_FINITE.format(w='lo')} || {_NOT_FINITE.format(w='hi')}) {{
            y = x;
        }} else {{
            {_ROUND_WORD.format(w='lo')}
            {_ROUND_WORD.format(w='hi')}
            y = ((unsigned long long)hi << 32) | (unsigned long long)lo;
        }}
        """,
        'striqt_round_mantissa_complex64',
    )


def _round_mantissa_cupy(x: cupy.ndarray, keepbits: int) -> cupy.ndarray:
    """return the C-contiguous copy of `x` rounded to `keepbits` mantissa bits,
    for `keepbits` from 1 through 22."""
    assert cp is not None
    # the array operations of the numpy path take 93 ms and this kernel takes 9 ms,
    # for a 172 MB record on a Tegra X2 with cupy 12.3.0
    drop = 23 - keepbits
    is_complex = x.dtype == cp.complex64
    word = cp.uint64 if is_complex else cp.uint32
    out = cp.empty(x.shape, dtype=x.dtype)
    _round_mantissa_kernel(is_complex)(
        x.view(word),
        np.uint32(drop),
        np.uint32((1 << (drop - 1)) - 1),
        np.uint32((0xFFFFFFFF >> drop) << drop),
        out.view(word),
    )
    return out


def sync_if_cupy(x: Array):
    if is_cupy_array(x) and cp is not None:
        stream = cp.cuda.get_current_stream()
        stream.synchronize()


def is_cupy_array(x: object) -> TypeIsCupy:
    """return whether `x` is a `cupy.ndarray`, without importing cupy.

    Returns:
        True for a cupy array, and False otherwise, including when cupy is not
        installed; the result narrows the type of `x` for a type checker
    """
    return array_api_compat.is_cupy_array(x)


# %% Compatibility shims between array APIs
class NonStreamContext:
    """a do-nothing cupy.Stream duck type stand-in for array types that do not support synchronization"""

    def __init__(self, *args, **kws):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def synchronize(self):
        pass

    def use(self):
        pass


def array_stream(
    obj: Array, null: bool = False, non_blocking: bool = False, ptds: bool = False
) -> cupy.cuda.Stream | NonStreamContext:
    """return a `cupy.cuda.Stream` for a cupy `obj`, otherwise a `NonStreamContext`"""
    if is_cupy_array(obj) and cp is not None:
        return cp.cuda.Stream(null=null, non_blocking=non_blocking, ptds=ptds)
    else:
        return NonStreamContext()


def array_namespace(a: Array, use_compat: bool = False) -> ModuleType:
    """return the array API namespace of `a`.

    Args:
        a: a numpy or cupy array
        use_compat: True returns the `array_api_compat` wrapper of the namespace;
            False returns the `numpy` or `cupy` module itself

    Returns:
        the module that implements the array API for `a`

    Raises:
        TypeError: if `a` is not an array of a supported library
    """
    return array_api_compat.array_namespace(a, use_compat=use_compat)


def convert_np_to_xp(func: _TC) -> _TC:
    @functools.wraps(func)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        import array_api_compat.numpy as anp

        xp = kwargs.get('xp', anp)
        if xp is None or xp is np:
            xp = anp

        if xp is anp:
            return func(*args, **kwargs)

        kwargs_with_np = dict(kwargs, xp=anp)
        x = func(*args, **kwargs_with_np)
        if hasattr(xp, 'asarray'):
            x = xp.asarray(x)
        elif hasattr(xp, 'array'):
            x = xp.array(x)
        else:
            raise AttributeError(f'invalid array module {xp}')

        return x

    return cast(_TC, wrapped)


@functools.cache
def _get_dtype_tiny(dtype: np.dtype[Any]) -> np.floating[Any]:
    return np.finfo(dtype).tiny


def tiny_like(x: Array) -> np.floating[Any]:
    """return the smallest positive normal value of the real dtype underlying `x.dtype`.

    Returns:
        a numpy floating scalar of that dtype; a complex `x` selects the real
        component dtype
    """
    return _get_dtype_tiny(x.dtype)
