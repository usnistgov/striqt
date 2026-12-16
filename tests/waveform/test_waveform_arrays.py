"""striqt.waveform.lib.arrays: property tests of the array helpers against a plain
numpy reference.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import as_xp, float_arrays, gaussian_iq, shaped_arrays
from hypothesis import example, given, settings, strategies as st
from hypothesis.extra.numpy import array_shapes
from numeric_checks import assert_close, blocks, to_numpy
from numpy.testing import assert_array_equal

from striqt.waveform.lib import arrays


class TestIsRoundMod:
    @given(
        k=st.integers(min_value=-1000, max_value=1000),
        div=st.floats(min_value=1e-3, max_value=1e3, allow_nan=False),
    )
    def test_multiples_are_round_and_half_multiples_are_not(self, k, div):
        assert arrays.isroundmod(k * div, div)
        assert not arrays.isroundmod((k + 0.5) * div, div)
        values = np.array([k * div, (k + 0.5) * div])
        assert_array_equal(arrays.isroundmod(values, div), [True, False])

    def test_atol_controls_the_decision(self):
        assert not arrays.isroundmod(1.001, 1.0)
        assert arrays.isroundmod(1.001, 1.0, atol=1e-2)


class TestDtypeChangeFloat:
    @pytest.mark.parametrize(
        'dtype,basis,expected',
        [
            (np.complex128, np.float32, np.complex64),
            (np.complex64, np.float64, np.complex128),
            (np.complex64, np.float32, np.complex64),
            (np.float64, np.float32, np.float32),
            (np.float32, np.float64, np.float64),
            (np.float16, np.float64, np.float64),
        ],
    )
    def test_valid_pairs(self, dtype, basis, expected):
        assert arrays.dtype_change_float(dtype, basis) is expected

    @pytest.mark.parametrize(
        'dtype,basis',
        [(np.complex64, np.float16), (np.int32, np.float32), (np.float32, np.int32)],
    )
    def test_invalid_pairs_raise(self, dtype, basis):
        with pytest.raises(ValueError):
            arrays.dtype_change_float(dtype, basis)


class TestFloatDtypeLike:
    @pytest.mark.parametrize(
        'value,expected',
        [
            (np.zeros(3, dtype=np.complex64), np.float32),
            (np.zeros(3, dtype=np.complex128), np.float64),
            (np.zeros(3, dtype=np.float16), np.float16),
            (np.zeros(3, dtype=np.float32), np.float32),
            (np.zeros(3, dtype=np.float64), np.float64),
            (np.zeros(3, dtype=np.int32), np.float32),
            (3, np.float32),
            (2.0, np.float64),
            ([1.0, 2.0], np.float64),
            ([1, 2], np.float32),
        ],
        ids=[
            'complex64',
            'complex128',
            'float16',
            'float32',
            'float64',
            'int32',
            'int',
            'float',
            'float_list',
            'int_list',
        ],
    )
    def test_arrays_scalars_and_sequences(self, value, expected):
        assert arrays.float_dtype_like(value) == expected

    @pytest.mark.parametrize(
        'dtype,min_dtype,expected',
        [
            (np.float16, 'float32', np.float32),
            (np.float64, 'float32', np.float64),
            (np.complex64, 'float64', np.float64),
        ],
    )
    def test_min_dtype_is_a_floor(self, dtype, min_dtype, expected):
        x = np.zeros(3, dtype=dtype)
        assert arrays.float_dtype_like(x, min_dtype=min_dtype) == expected


class TestTinyLike:
    def test_is_finfo_tiny_of_the_real_component(self):
        tiny = arrays.tiny_like(np.zeros(3, dtype=np.complex64))
        assert type(tiny) is np.float32
        assert tiny == np.finfo(np.float32).tiny


@st.composite
def fft_bin_cases(draw):
    """draw (count, x) for the ``fft=True`` binning of a 1-D `x` of at least `count`
    samples."""
    count = draw(st.integers(min_value=2, max_value=8))
    n = draw(st.integers(min_value=count, max_value=64))
    return count, draw(float_arrays((n,)))


# %% binned_mean
class TestBinnedMean:
    def test_strided_axis_reduction_is_inside_the_in_order_bound(self):
        n = 100_000
        x = np.full((2, n, 8), 3e-4, dtype=np.float32)
        x[:, : n // 2] = 1.0
        result = arrays.binned_mean(x, n, axis=1, fft=False)
        err = float(np.abs(result / ((1.0 + 3e-4) / 2) - 1).max())
        assert err < arrays.accum_rtol(np.float32, n)

    @given(case=shaped_arrays(dtype=np.float64), data=st.data())
    def test_left_aligned_bins_match_reshape_mean(self, xp, case, data):
        x, axis = case
        count = data.draw(st.integers(min_value=1, max_value=x.shape[axis]))

        result = arrays.binned_mean(as_xp(xp, x), count, axis=axis, fft=False)
        ref = blocks(x, count, axis).mean(axis=axis % x.ndim + 1)

        assert result.shape == ref.shape
        assert_close(result, ref, atol=arrays.mean_atol(x, count))

    def test_truncate_false_rejects_partial_bins(self):
        x = np.zeros((2, 10))
        with pytest.raises(ValueError):
            arrays.binned_mean(x, 4, axis=1, fft=False, truncate=False)

    @example(case=(3, np.arange(8, dtype=np.float64)))
    @example(case=(3, np.arange(14, dtype=np.float64)))
    @example(case=(5, np.arange(1024, dtype=np.float64)))
    @given(case=fft_bin_cases())
    def test_fft_bins_center_on_the_middle_sample(self, xp, case):
        """with ``fft=True`` the sample at index n//2 is the center of the middle bin
        for either parity of n and count, the bin count is odd, and no further
        symmetric pair of bins fits"""
        count, x = case
        n = x.size

        result = to_numpy(arrays.binned_mean(as_xp(xp, x), count, fft=True))

        nblocks = result.shape[0]
        assert nblocks % 2 == 1
        assert (nblocks + 2) * count > n
        start = n // 2 - count // 2 - (nblocks // 2) * count
        ref = x[start : start + nblocks * count].reshape(nblocks, count).mean(axis=1)
        assert_close(result, ref, atol=arrays.mean_atol(x, count))

    @pytest.mark.filterwarnings('ignore:Mean of empty slice')
    @pytest.mark.parametrize('dtype', ['float32', 'float64'])
    def test_nan_samples_are_ignored(self, xp, dtype):
        x = np.arange(24, dtype=dtype).reshape(2, 12)
        x[0, 0] = np.nan
        x[1, 4:8] = np.nan

        result = to_numpy(arrays.binned_mean(as_xp(xp, x), 4, axis=1, fft=False))

        assert result.dtype == np.dtype(dtype)
        assert_array_equal(result, [[2.0, 5.5, 9.5], [13.5, np.nan, 21.5]])

    def test_blocks_of_a_sliced_array_match_the_blocks_of_its_copy(self, xp):
        x = gaussian_iq((3, 5, 64), dtype=np.float32)
        x[1, 2, 9] = np.nan
        view = as_xp(xp, x)[:, 1:4, 7:55]
        assert not view.flags.c_contiguous

        result = arrays.binned_mean(view, 12, axis=2, fft=False)

        ref = np.nanmean(x[:, 1:4, 7:55].reshape(3, 3, 4, 12), axis=3)
        assert result.shape == ref.shape
        assert_close(result, ref, atol=arrays.mean_atol(x[np.isfinite(x)], 12))

    def test_blocks_before_the_last_axis_match_the_last_axis(self, xp):
        x = gaussian_iq((12, 5), dtype=np.float32)

        first = to_numpy(arrays.binned_mean(as_xp(xp, x), 4, axis=0, fft=False))
        last = to_numpy(
            arrays.binned_mean(
                as_xp(xp, np.ascontiguousarray(x.T)), 4, axis=1, fft=False
            )
        )

        assert_close(first, last.T, atol=arrays.mean_atol(x, 4))


# %% centered_pair_sum
def centered_pair_weights(n: int) -> np.ndarray:
    # row i contains the weights of the input elements in output i: 1 for the center
    # element at index 2i + (n/2) % 2, and 1/2 for each circular neighbor
    weights = np.zeros((n // 2, n))
    for i in range(n // 2):
        center = 2 * i + (n // 2) % 2
        weights[i, center] = 1
        weights[i, (center - 1) % n] = 0.5
        weights[i, (center + 1) % n] = 0.5
    return weights


class TestCenteredPairSum:
    # the first center is index 0 for the length 8 (n/2 even), but index 1 for the
    # length 10 (n/2 odd)
    SIZES = (8, 10)

    @pytest.mark.parametrize('n', SIZES)
    def test_sum_along_the_axis_equals_the_sum_of_the_input(self, xp, n):
        x = gaussian_iq((5, n), dtype=np.float32) ** 2

        result = arrays.centered_pair_sum(as_xp(xp, x), axis=1)

        assert result.dtype == np.float32
        assert result.shape == (5, n // 2)
        assert_close(
            to_numpy(result).sum(axis=1),
            x.sum(axis=1, dtype=np.float64),
            rtol=arrays.accum_rtol(np.float32, 2 * n),
        )

    @pytest.mark.parametrize('n', SIZES)
    def test_impulse_at_each_index_has_the_weights_of_the_definition(self, xp, n):
        # row j of the identity is an impulse at index j. Each weight is exact in
        # float32
        impulses = np.eye(n, dtype=np.float32)

        result = to_numpy(arrays.centered_pair_sum(as_xp(xp, impulses), axis=1))

        assert_array_equal(result, centered_pair_weights(n).T)

    @pytest.mark.parametrize('n', SIZES)
    def test_middle_index_is_a_center_for_either_parity_of_the_half_length(self, xp, n):
        x = np.zeros(n, dtype=np.float32)
        x[n // 2] = 1

        result = to_numpy(arrays.centered_pair_sum(as_xp(xp, x)))

        expected = np.zeros(n // 2)
        expected[n // 4] = 1
        assert_array_equal(result, expected)

    def test_impulse_between_2_centers_is_halved_into_the_adjacent_sums(self, xp):
        x = np.zeros(8, dtype=np.float32)
        x[3] = 1

        result = to_numpy(arrays.centered_pair_sum(as_xp(xp, x)))

        assert_array_equal(result, [0, 0.5, 0.5, 0])

    def test_first_and_last_elements_are_adjacent(self, xp):
        # the lowest center in the 8-element array is index 0, while the highest
        # center in the 10-element array is index 9
        low = np.zeros(8, dtype=np.float32)
        low[7] = 1
        high = np.zeros(10, dtype=np.float32)
        high[0] = 1

        result_low = to_numpy(arrays.centered_pair_sum(as_xp(xp, low)))
        result_high = to_numpy(arrays.centered_pair_sum(as_xp(xp, high)))

        assert_array_equal(result_low, [0.5, 0, 0, 0.5])
        assert_array_equal(result_high, [0.5, 0, 0, 0, 0.5])

    def test_nan_elements_are_excluded_and_the_weights_rescaled(self, xp):
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
        x[[1, 3, 4, 5]] = np.nan

        result = to_numpy(arrays.centered_pair_sum(as_xp(xp, x)))

        # the centers are 1, 3, nan, and 7. Each output is 2 times the weighted sum
        # of the elements that are not nan, divided by the sum of those weights:
        # - output 0: 1 and half of the 8 at the circular neighbor, over 3/2
        # - output 1: 3, over 1
        # - output 2: nan, because the center and both neighbors are nan
        # - output 3: 7 and half of 8, over 3/2
        expected = np.array([2 * 5 / 1.5, 6, np.nan, 2 * 11 / 1.5])
        assert result.dtype == np.float32
        assert_array_equal(np.isnan(result), np.isnan(expected))
        assert_close(result, expected, rtol=4 * arrays.unit_roundoff(np.float32))

    @pytest.mark.parametrize('n', [1, 7])
    def test_odd_length_is_rejected(self, xp, n):
        with pytest.raises(ValueError):
            arrays.centered_pair_sum(
                as_xp(xp, np.zeros((2, n), dtype=np.float32)), axis=1
            )

    @pytest.mark.parametrize('axis', [0, 1, -1])
    def test_axis_selects_the_summed_dimension(self, xp, axis):
        x = gaussian_iq((4, 6, 8), dtype=np.float32) ** 2

        result = to_numpy(arrays.centered_pair_sum(as_xp(xp, x), axis=axis))

        n = x.shape[axis]
        ref = np.moveaxis(
            np.moveaxis(x, axis, -1).astype(np.float64) @ centered_pair_weights(n).T,
            -1,
            axis,
        )
        assert result.shape == ref.shape
        assert_close(result, ref, rtol=4 * arrays.unit_roundoff(np.float32))


class TestNonnegativeQuantile:
    Q = (0.0, 0.5, 0.9, 0.95, 0.99, 1.0)

    @pytest.mark.parametrize('axis', [0, 1, -1])
    def test_quantiles_equal_the_numpy_quantiles_of_the_squared_draws(self, xp, axis):
        x = gaussian_iq((3, 257, 5), dtype=np.float32) ** 2

        result = arrays.nonnegative_quantile(as_xp(xp, x), self.Q, axis=axis)

        ref = np.quantile(x.astype('float64'), self.Q, axis=axis)
        assert result.dtype == xp.float32
        assert result.shape == ref.shape
        assert_close(result, ref, atol=2 * float(np.finfo('float32').eps) * x.max())

    def test_equal_values_and_zeros_give_those_values(self, xp):
        x = np.zeros((2, 9), dtype=np.float32)
        x[1] = 3.5

        result = to_numpy(
            arrays.nonnegative_quantile(as_xp(xp, x), [0.25, 0.75], axis=1)
        )

        assert_array_equal(result, [[0.0, 3.5], [0.0, 3.5]])

    def test_a_single_element_axis_returns_the_element(self, xp):
        x = np.array([[1.0], [4.0]], dtype=np.float32)

        result = to_numpy(
            arrays.nonnegative_quantile(as_xp(xp, x), [0.0, 0.3, 1.0], axis=1)
        )

        assert_array_equal(result, [[1.0, 4.0]] * 3)

    def test_no_quantiles_returns_an_empty_leading_axis(self, xp):
        x = as_xp(xp, np.ones((2, 9, 3), dtype=np.float32))

        result = arrays.nonnegative_quantile(x, [], axis=1)

        assert result.shape == (0, 2, 3)

    def test_a_float64_input_keeps_its_dtype(self, xp):
        x = gaussian_iq((4, 33), dtype=np.float64) ** 2

        result = arrays.nonnegative_quantile(as_xp(xp, x), [0.5], axis=1)

        assert result.dtype == xp.float64
        assert_close(result, np.quantile(x, [0.5], axis=1), rtol=1e-12)


class TestSlidingWindowView:
    @given(case=shaped_arrays(max_side=6), data=st.data())
    def test_matches_numpy_for_integer_axis(self, case, data):
        x, axis = case
        window = data.draw(st.integers(min_value=1, max_value=x.shape[axis]))

        result = arrays.sliding_window_view(x, window, axis=axis)
        expected = np.lib.stride_tricks.sliding_window_view(x, window, axis=axis)

        assert result.shape == expected.shape
        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        'axis', [(0, 1), (1, 0), (-1, -2), None], ids=['0_1', '1_0', '-1_-2', 'none']
    )
    @given(case=shaped_arrays(min_dims=2, max_dims=2, max_side=6), data=st.data())
    def test_matches_numpy_for_tuple_axis(self, axis, case, data):
        """`axis` None windows every dimension in order"""
        x, _ = case
        w0 = data.draw(st.integers(min_value=1, max_value=x.shape[0]))
        w1 = data.draw(st.integers(min_value=1, max_value=x.shape[1]))
        window = (w0, w1) if axis is None or axis[0] in (0, -2) else (w1, w0)

        result = arrays.sliding_window_view(x, window, axis=axis)
        expected = np.lib.stride_tricks.sliding_window_view(x, window, axis=axis)

        assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        'array_shape,window_shape,axis',
        [
            ((3, 4), (-1,), 0),
            ((3, 4), (5,), 0),
            ((3, 4), (2,), None),
            ((3, 4), (2, 2), 0),
        ],
        ids=[
            'negative_window',
            'window_larger_than_input',
            'window_shorter_than_ndim',
            'window_longer_than_axis',
        ],
    )
    def test_invalid_shapes_raise(self, array_shape, window_shape, axis):
        with pytest.raises(ValueError):
            arrays.sliding_window_view(np.zeros(array_shape), window_shape, axis=axis)

    def test_writeable_is_not_supported(self):
        with pytest.raises(NotImplementedError):
            arrays.sliding_window_view(np.arange(4), 2, axis=0, writeable=True)


class TestAxisToBlocks:
    @given(case=shaped_arrays(), data=st.data())
    def test_blocks_reshape_back_to_the_truncated_input(self, case, data):
        x, axis = case
        n = x.shape[axis]
        size = data.draw(st.integers(min_value=1, max_value=n))
        pos = axis % x.ndim

        if n % size:
            with pytest.raises(ValueError):
                arrays.axis_to_blocks(x, size, axis=axis)
        result = arrays.axis_to_blocks(x, size, axis=axis, truncate=True)

        m = n // size
        assert result.shape == x.shape[:pos] + (m, size) + x.shape[pos + 1 :]
        truncated = np.take(x, np.arange(m * size), axis=axis)
        assert_array_equal(result.reshape(truncated.shape), truncated)

    @pytest.mark.parametrize(
        'shape, size, exc',
        [((4,), 2.0, TypeError), ((4,), '2', TypeError), ((0,), 2, IndexError)],
        ids=['float_size', 'str_size', 'empty_input'],
    )
    def test_argument_errors(self, shape, size, exc):
        with pytest.raises(exc):
            arrays.axis_to_blocks(np.zeros(shape), size)


class TestHistogramLastAxis:
    @settings(max_examples=30)
    @given(
        shape=array_shapes(min_dims=1, max_dims=3, min_side=1, max_side=4),
        nbins=st.integers(min_value=1, max_value=8),
        lo=st.floats(min_value=-12, max_value=-1),
        hi=st.floats(min_value=1, max_value=12),
        data=st.data(),
    )
    def test_integer_bins_with_range_match_numpy(self, shape, nbins, lo, hi, data):
        x = data.draw(float_arrays(shape + (16,)))

        counts, edges = arrays.histogram_last_axis(x, nbins, range=(lo, hi))

        assert counts.shape == shape + (nbins,)
        assert_array_equal(edges, np.linspace(lo, hi, nbins + 1))
        for row, row_counts in zip(x.reshape(-1, 16), counts.reshape(-1, nbins)):
            expected, _ = np.histogram(row, bins=nbins, range=(lo, hi))
            assert_array_equal(row_counts, expected)

    @given(
        nrows=st.integers(min_value=1, max_value=4),
        edges=st.lists(
            st.integers(min_value=-10, max_value=10),
            min_size=2,
            max_size=8,
            unique=True,
        ).map(sorted),
        data=st.data(),
    )
    def test_explicit_edges_match_numpy(self, nrows, edges, data):
        x = data.draw(float_arrays((2, nrows, 16)))
        edges = np.asarray(edges, dtype=np.float64)

        counts, returned_edges = arrays.histogram_last_axis(x, edges)

        assert counts.shape == (2, nrows, edges.size - 1)
        assert_array_equal(returned_edges, edges)
        for row, row_counts in zip(
            x.reshape(-1, 16), counts.reshape(-1, edges.size - 1)
        ):
            expected, _ = np.histogram(row, bins=edges)
            assert_array_equal(row_counts, expected)

    def test_values_outside_the_range_are_dropped(self):
        x = np.array([[-5.0, 0.5, 1.5, 7.0]])
        counts, _ = arrays.histogram_last_axis(x, 2, range=(0.0, 2.0))
        assert_array_equal(counts, [[1, 1]])

    def test_default_range_spans_the_data(self):
        x = np.array([[0.0, 1.0, 2.0, 3.0]])
        _, edges = arrays.histogram_last_axis(x, 3)
        assert_array_equal(edges, [0.0, 1.0, 2.0, 3.0])

    @pytest.mark.parametrize('bins', [3, [0.0, 1.0, 2.0, 3.0]])
    def test_upper_edge_is_inclusive(self, bins):
        x = np.array([[0.0, 1.0, 2.0, 3.0]])
        counts, _ = arrays.histogram_last_axis(x, bins)
        assert_array_equal(counts, [[1, 1, 2]])


class TestAxisSlicing:
    @given(case=shaped_arrays(max_dims=4, max_side=5), data=st.data())
    def test_axis_index_matches_take(self, case, data):
        a, axis = case
        n = a.shape[axis]
        index = np.asarray(
            data.draw(st.lists(st.integers(min_value=0, max_value=n - 1), max_size=6)),
            dtype=np.intp,
        )
        assert_array_equal(
            arrays.axis_index(a, index, axis=axis), np.take(a, index, axis)
        )

    @given(case=shaped_arrays(max_dims=4, max_side=5), data=st.data())
    def test_axis_index_with_mask_matches_compress(self, case, data):
        a, axis = case
        n = a.shape[axis]
        mask = np.asarray(data.draw(st.lists(st.booleans(), min_size=n, max_size=n)))
        assert_array_equal(
            arrays.axis_index(a, mask, axis=axis), np.compress(mask, a, axis=axis)
        )

    @given(case=shaped_arrays(max_dims=4, max_side=5), data=st.data())
    def test_axis_slice_matches_direct_slicing(self, case, data):
        a, axis = case
        n = a.shape[axis]
        bound = st.one_of(st.none(), st.integers(min_value=-n, max_value=n))
        start, stop = data.draw(bound), data.draw(bound)
        step = data.draw(st.one_of(st.none(), st.integers(min_value=1, max_value=3)))

        index = [slice(None)] * a.ndim
        index[axis] = slice(start, stop, step)
        assert_array_equal(
            arrays.axis_slice(a, start, stop, step, axis=axis), a[tuple(index)]
        )


class TestGroupedViews:
    @given(
        shape=array_shapes(min_dims=1, max_dims=3, min_side=1, max_side=8),
        max_size=st.integers(min_value=1, max_value=64),
        data=st.data(),
    )
    def test_views_partition_the_array(self, shape, max_size, data):
        axis = data.draw(st.integers(min_value=-len(shape), max_value=len(shape) - 1))
        x = np.arange(int(np.prod(shape))).reshape(shape)

        views = list(arrays.grouped_views_along_axis(x, max_size, axis=axis))

        if x.size < max_size:
            assert len(views) == 1 and views[0] is x
            return

        coverage = np.zeros(x.size, dtype=int)
        for view in views:
            assert view.size <= max(max_size, shape[axis])
            coverage[view.ravel()] += 1
        assert_array_equal(coverage, 1)

    def test_axis_dimension_is_never_split(self):
        for slices in arrays.grouped_slices_along_axis((4, 100), 10, axis=1)[1:]:
            assert slices == (slice(None, None),)
        assert arrays.grouped_slices_along_axis((4, 100), 10, axis=-1) == (
            arrays.grouped_slices_along_axis((4, 100), 10, axis=1)
        )


class TestPadAlongAxis:
    @given(
        shape=array_shapes(min_dims=1, max_dims=3, min_side=1, max_side=4),
        data=st.data(),
        before=st.integers(min_value=0, max_value=3),
        after=st.integers(min_value=0, max_value=3),
    )
    def test_pads_only_the_requested_axis(self, shape, data, before, after):
        axis = data.draw(st.integers(min_value=-len(shape), max_value=len(shape) - 1))
        a = np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape)
        pad_width = [(0, 0)] * len(shape)
        pad_width[axis] = (before, after)

        result = arrays.pad_along_axis(a, [[before, after]], axis=axis)
        assert_array_equal(result, np.pad(a, pad_width))


@arrays.convert_np_to_xp
def _arange_np(n, xp=None):
    return np.arange(n)


class _AsarrayNamespace:
    def asarray(self, x):
        return ('asarray', x)


class _ArrayOnlyNamespace:
    def array(self, x):
        return ('array', x)


class TestConvertNpToXp:
    def test_numpy_namespaces_pass_through(self, subtests):
        import array_api_compat.numpy as anp

        for xp in (None, np, anp):
            with subtests.test(msg=getattr(xp, '__name__', repr(xp))):
                result = _arange_np(3, xp=xp)
                assert type(result) is np.ndarray
                assert_array_equal(result, [0, 1, 2])
        assert_array_equal(_arange_np(3), [0, 1, 2])

    @pytest.mark.parametrize(
        'namespace,expected_tag',
        [(_AsarrayNamespace(), 'asarray'), (_ArrayOnlyNamespace(), 'array')],
        ids=['asarray', 'array'],
    )
    def test_other_namespace_converts_with_its_constructor(
        self, namespace, expected_tag
    ):
        tag, converted = _arange_np(3, xp=namespace)
        assert tag == expected_tag
        assert type(converted) is np.ndarray
        assert_array_equal(converted, [0, 1, 2])

    def test_namespace_without_constructors_raises(self):
        with pytest.raises(AttributeError):
            _arange_np(3, xp=object())

    def test_cupy_namespace_returns_cupy(self, cupy_available):
        result = _arange_np(3, xp=cupy_available)
        assert isinstance(result, cupy_available.ndarray)
        assert_array_equal(to_numpy(result), [0, 1, 2])


class TestCupyHelpers:
    def test_pinned_copy_round_trips(self, cupy_available):
        import cupyx

        cp = cupy_available
        host = cupyx.zeros_pinned(16, dtype=np.float32)
        host[:] = np.arange(16, dtype=np.float32)

        device = arrays.pinned_array_as_cupy(host)
        cp.cuda.get_current_stream().synchronize()

        assert isinstance(device, cp.ndarray)
        assert_array_equal(device.get(), host)

    def test_pinned_copy_of_a_column_slice_copies_each_row(self, cupy_available):
        """a column slice of a pinned 2-D buffer, with contiguous rows but a
        non-contiguous array, is copied to the device with its shape and values"""
        import cupyx

        cp = cupy_available
        host = cupyx.zeros_pinned((2, 8), dtype=np.complex64)
        host[:] = np.arange(16, dtype=np.float32).reshape(2, 8) * (1 + 1j)
        view = host[:, :5]
        assert not view.flags.c_contiguous

        device = arrays.pinned_array_as_cupy(view)
        cp.cuda.get_current_stream().synchronize()

        assert device.shape == (2, 5)
        assert_array_equal(device.get(), view)

    def test_pinned_copy_rejects_strided_rows(self, cupy_available):
        import cupyx

        host = cupyx.zeros_pinned((4, 4), dtype=np.float32)
        with pytest.raises(ValueError):
            arrays.pinned_array_as_cupy(host[::2, ::2])

    def test_pinned_copy_into_out_fills_the_head_of_each_row(self, cupy_available):
        import cupyx

        cp = cupy_available
        host = cupyx.zeros_pinned((2, 6), dtype=np.int16)
        host[:] = np.arange(12, dtype=np.int16).reshape(2, 6)
        out = cp.zeros((2, 8), dtype=np.int16)

        returned = arrays.pinned_array_as_cupy(host, out=out)
        cp.cuda.get_current_stream().synchronize()

        assert returned is out
        assert_array_equal(out.get()[:, :6], host)
        assert_array_equal(out.get()[:, 6:], 0)

    def test_pinned_copy_into_out_rejects_short_rows(self, cupy_available):
        import cupyx

        cp = cupy_available
        host = cupyx.zeros_pinned((2, 6), dtype=np.int16)
        with pytest.raises(ValueError):
            arrays.pinned_array_as_cupy(host, out=cp.zeros((2, 5), dtype=np.int16))


# %% round_mantissa


def _float32_bits(x) -> np.ndarray:
    return np.ascontiguousarray(to_numpy(x)).view(np.uint32)


class TestRoundMantissa:
    @pytest.mark.parametrize(
        ('value', 'expected'),
        [
            (1.125, 1.0),
            (1.375, 1.5),
            (1.625, 1.5),
            (1.875, 2.0),
            (1.0625, 1.0),
            (1.1875, 1.25),
            (-1.375, -1.5),
            (0.6875, 0.75),
            (88.0, 96.0),
        ],
        ids=[
            'tie_down_to_even',
            'tie_up_to_even',
            'tie_down_to_even_upper_half',
            'tie_carries_into_the_exponent',
            'below_half_rounds_down',
            'above_half_rounds_up',
            'negative_tie',
            'tie_in_a_lower_binade',
            'tie_in_a_higher_binade',
        ],
    )
    def test_two_kept_bits_round_to_quarters_of_the_binade(self, xp, value, expected):
        x = as_xp(xp, np.array([value], dtype='float32'))
        out = arrays.round_mantissa(x, 2)
        assert_array_equal(to_numpy(out), np.array([expected], dtype='float32'))

    def test_complex_parts_round_independently(self, xp):
        x = as_xp(xp, np.array([1.125 + 1.375j, -0.6875 + 88j], dtype='complex64'))
        out = arrays.round_mantissa(x, 2)
        expected = np.array([1.0 + 1.5j, -0.75 + 96j], dtype='complex64')
        assert out.dtype == xp.complex64
        assert_array_equal(to_numpy(out), expected)

    @pytest.mark.parametrize('keepbits', [1, 4, 10, 16, 22])
    def test_rounding_snr_of_noise_meets_the_uniform_error_bound(self, xp, keepbits):
        x_np = gaussian_iq((2, 4096))
        out = to_numpy(arrays.round_mantissa(as_xp(xp, x_np), keepbits))

        error = out.astype('complex128') - x_np.astype('complex128')
        signal = np.mean(np.abs(x_np.astype('complex128')) ** 2)
        snr_dB = 10 * np.log10(signal / np.mean(np.abs(error) ** 2))
        assert snr_dB >= 6.02 * keepbits + 10.79

        dropped = np.uint32((1 << (23 - keepbits)) - 1)
        assert not np.any(_float32_bits(out) & dropped)
        assert out.shape == x_np.shape
        assert out.dtype == x_np.dtype

    def test_values_that_are_not_finite_and_zeros_are_unchanged(self, xp):
        patterns = np.array(
            [0x7FC00000, 0x7FFFFFFF, 0xFFFFFFFF, 0x7F800000, 0xFF800000, 0, 0x80000000],
            dtype='uint32',
        )
        x_np = patterns.view('float32')
        out = arrays.round_mantissa(as_xp(xp, x_np), 2)
        assert_array_equal(_float32_bits(out), patterns)

    def test_a_complex_value_with_a_part_that_is_not_finite_is_unchanged(self, xp):
        """`round_mantissa` copies a complex64 element with a NaN or infinite part,
        but rounds both parts of a finite element."""
        x_np = np.array(
            [complex(np.nan, 1.375), complex(1.375, np.inf), 1.125 + 1.375j],
            dtype='complex64',
        )
        out = to_numpy(arrays.round_mantissa(as_xp(xp, x_np), 2))

        assert_array_equal(_float32_bits(out[:2]), _float32_bits(x_np[:2]))
        assert out[2] == np.complex64(1.0 + 1.5j)

    @pytest.mark.parametrize('keepbits', [23, 24, 64])
    def test_every_float32_bit_kept_returns_an_equal_copy(self, xp, keepbits):
        x_np = gaussian_iq((2, 64))
        x = as_xp(xp, x_np)
        out = arrays.round_mantissa(x, keepbits)

        assert_array_equal(_float32_bits(out), _float32_bits(x_np))
        out[0, 0] = 0
        assert_array_equal(to_numpy(x), x_np)

    def test_the_input_is_not_modified(self, xp):
        x_np = gaussian_iq((2, 64))
        x = as_xp(xp, x_np)
        out = arrays.round_mantissa(x, 3)

        assert_array_equal(to_numpy(x), x_np)
        assert np.any(to_numpy(out) != x_np)

    @pytest.mark.parametrize(
        'view',
        [lambda x: x[:, ::2], lambda x: x.T, lambda x: x[::-1, 3:40]],
        ids=['strided', 'transposed', 'reversed_slice'],
    )
    def test_a_view_rounds_as_its_contiguous_copy(self, xp, view):
        x_np = gaussian_iq((4, 64))
        expected = arrays.round_mantissa(np.ascontiguousarray(view(x_np)), 5)
        out = arrays.round_mantissa(view(as_xp(xp, x_np)), 5)

        assert out.shape == expected.shape
        assert_array_equal(to_numpy(out), expected)

    @pytest.mark.parametrize('dtype', ['float64', 'int32'])
    def test_another_dtype_raises(self, xp, dtype):
        x = as_xp(xp, np.ones(4, dtype=dtype))
        with pytest.raises(TypeError):
            arrays.round_mantissa(x, 4)

    @pytest.mark.parametrize('keepbits', [0, -1])
    def test_fewer_than_one_kept_bit_raises(self, xp, keepbits):
        x = as_xp(xp, np.ones(4, dtype='float32'))
        with pytest.raises(ValueError):
            arrays.round_mantissa(x, keepbits)
