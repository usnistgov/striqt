"""striqt.waveform.lib.arrays: property tests of the array helpers against a plain
numpy reference.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import as_xp, float_arrays, gaussian_iq, shaped_arrays
from hypothesis import example, given, strategies as st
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


# %% histogram_last_axis
HISTOGRAM_EDGES = np.array([-5, -1, -0.5, 0, 0.25, 2, 9], dtype=np.float32)


def _interval_counts(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    lower, upper = edges[:-1], edges[1:]
    values = x[..., np.newaxis]
    inside = (lower <= values) & (values < upper)
    inside[..., -1] |= values[..., 0] == edges[-1]
    return inside.sum(axis=-2)


class TestHistogramLastAxis:
    def test_counts_follow_the_interval_rule_for_each_leading_index(self, xp):
        rng = np.random.default_rng(7)
        x = rng.normal(0, 4, (2, 3, 500)).astype(np.float32)
        x[0, 0, :8] = [np.nan, np.inf, -np.inf, -5, 9, 0, -6, 9.5]
        x[1, 2] = np.nan
        x[1, 1] = 9

        counts, edges = arrays.histogram_last_axis(
            as_xp(xp, x), as_xp(xp, HISTOGRAM_EDGES)
        )

        counts = to_numpy(counts)
        assert counts.dtype.kind == 'i'
        assert_array_equal(counts, _interval_counts(x, HISTOGRAM_EDGES))
        assert_array_equal(counts[1, 2], 0)
        assert_array_equal(counts[1, 1], [0, 0, 0, 0, 0, 500])
        assert_array_equal(to_numpy(edges), HISTOGRAM_EDGES)

    def test_int_bins_divide_the_range_into_equal_intervals(self, xp):
        rng = np.random.default_rng(8)
        x = rng.uniform(-3, 3, (4, 200)).astype(np.float32)

        counts, edges = arrays.histogram_last_axis(as_xp(xp, x), 8, range=(-2, 2))

        expected_edges = np.linspace(-2, 2, 9)
        assert_array_equal(to_numpy(edges), expected_edges)
        assert_array_equal(to_numpy(counts), _interval_counts(x, expected_edges))

    def test_int_bins_without_range_count_every_value(self, xp):
        rng = np.random.default_rng(9)
        x = rng.normal(0, 1, (3, 100)).astype(np.float32)

        counts, edges = arrays.histogram_last_axis(as_xp(xp, x), 5)

        edges = to_numpy(edges)
        assert (edges[0], edges[-1]) == (x.min(), x.max())
        assert_array_equal(to_numpy(counts).sum(axis=-1), 100)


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
