"""striqt.analysis.specs.structs: SpecBase freezing and validation on construction"""

from __future__ import annotations

import fractions
import math

import pytest
from analysis_strategies import (
    descending_ranges,
    fractional_delay_kwargs,
    fractional_sample_captures,
    integer_delay_kwargs,
    integer_sample_captures,
    valid_frame_ranges,
    valid_symbol_ranges,
)
from conftest import raises_on_both_paths
from hypothesis import example, given

import striqt.analysis as sa

S = sa.specs
Capture = S.Capture
CCA = S.CellularCyclicAutocorrelator
CORRELATORS = (
    S.Cellular5GNRPSSCorrelator,
    S.Cellular5GNRSSSCorrelator,
    S.Cellular5GNPSSSync,
    S.Cellular5GNSSSSync,
)
SCS = 30e3
PERIOD_MSG = 'is not an integer multiple of sample period'
DELAY_MSG = r'delay \* sample_rate must be an integer'

by_correlator = pytest.mark.parametrize('cls', CORRELATORS, ids=lambda c: c.__name__)
# the delay check is inherited from one `__post_init__`, so one correlator and one
# synchronizer cover the 4 classes
by_correlator_and_sync = pytest.mark.parametrize(
    'cls',
    (S.Cellular5GNRPSSCorrelator, S.Cellular5GNPSSSync),
    ids=lambda c: c.__name__,
)


# %% SpecBase


class TestSpecBaseFreezing:
    def test_fixed_tuple_field_list_is_frozen_on_direct_construction(self):
        spec = CCA(frame_range=[1, 2])
        assert spec.frame_range == (1, 2)
        assert isinstance(spec.frame_range, tuple)
        hash(spec)

    def test_var_tuple_list_is_frozen_on_direct_construction(self):
        spec = CCA(subcarrier_spacings=[15e3, 30e3])
        assert spec.subcarrier_spacings == (15e3, 30e3)
        hash(spec)

    def test_var_tuple_list_is_frozen_by_from_dict(self):
        spec = CCA.from_dict({'subcarrier_spacings': [15e3, 30e3]})
        assert spec.subcarrier_spacings == (15e3, 30e3)
        hash(spec)

    def test_direct_struct_with_list_replaces(self):
        spec = CCA(subcarrier_spacings=[15e3])
        assert spec.replace(frame_range=(0, 2)).subcarrier_spacings == (15e3,)


def test_default_field_value_is_converted_to_the_field_type():
    """a default written as an int for a `Fraction` field is held and written in the
    same form as that value passed as a keyword."""
    default = S.Spectrogram(frequency_resolution=15e3, window='hamming')
    explicit = default.replace(fractional_overlap=0, window_fill=1)

    assert default.fractional_overlap == fractions.Fraction(0)
    assert type(default.fractional_overlap) is fractions.Fraction
    assert default.to_dict() == explicit.to_dict()
    assert default.to_dict()['window_fill'] == '1'
    assert S.Spectrogram.from_dict(default.to_dict()) == default


# %% Capture


class TestCapture:
    # the sample count check tolerates a microsample
    @example(kws={'duration': (1000 + 1e-7) / 1e6, 'sample_rate': 1e6})
    @given(kws=integer_sample_captures())
    def test_integer_sample_count_is_accepted(self, construct, kws):
        capture = construct(Capture, **kws)
        assert capture.duration == kws['duration']
        assert capture.sample_rate == kws['sample_rate']

    @given(kws=fractional_sample_captures())
    def test_fractional_sample_count_is_rejected(self, kws):
        raises_on_both_paths(Capture, ValueError, PERIOD_MSG, **kws)

    def test_replace_revalidates_duration(self):
        capture = Capture(duration=1e-3, sample_rate=1e6)
        with pytest.raises(ValueError, match=PERIOD_MSG):
            capture.replace(duration=1.5e-6)

    @pytest.mark.parametrize(
        ('sample_rate', 'from_dict', 'exc_type', 'match'),
        [
            (math.nan, False, sa.specs.ValidationError, 'sample_rate'),
            (math.nan, True, sa.specs.ValidationError, 'sample_rate'),
            (math.inf, False, ValueError, PERIOD_MSG),
            (-1e6, True, sa.specs.ValidationError, 'sample_rate'),
        ],
        ids=['nan_direct', 'nan_from_dict', 'inf_direct', 'negative_from_dict'],
    )
    def test_nonfinite_or_negative_sample_rate_is_rejected(
        self, sample_rate, from_dict, exc_type, match
    ):
        """`Capture` rejects a `sample_rate` that is nan, inf, or negative."""
        build = (lambda **kws: Capture.from_dict(kws)) if from_dict else Capture
        with pytest.raises(exc_type, match=match):
            build(duration=1e-3, sample_rate=sample_rate)


# %% CellularContext


def test_cellular_context_rejects_an_ssb_case_outside_the_4_values():
    with pytest.raises(sa.specs.ValidationError, match=r'\$\.ssb_case'):
        S.CellularContext(ssb_case='zzz')
    with pytest.raises(sa.specs.ValidationError, match=r'\$\.ssb_case'):
        S.CellularContext.from_dict({'ssb_case': 'zzz'})


# %% Cellular 5G NR SSB correlators


class TestSSBCorrelators:
    @by_correlator_and_sync
    @given(kws=integer_delay_kwargs())
    def test_integer_delay_samples_accepted(self, construct, cls, kws):
        spec = construct(cls, subcarrier_spacing=SCS, **kws)
        assert spec.delay == kws['delay']

    @by_correlator_and_sync
    @given(kws=fractional_delay_kwargs())
    def test_fractional_delay_samples_rejected(self, cls, kws):
        raises_on_both_paths(
            cls, sa.specs.ValidationError, DELAY_MSG, subcarrier_spacing=SCS, **kws
        )

    def test_subcarrier_spacing_is_required(self):
        raises_on_both_paths(CORRELATORS[0], TypeError, 'subcarrier_spacing')


# %% CellularCyclicAutocorrelator


class TestCellularCyclicAutocorrelator:
    @given(frame_range=valid_frame_ranges(), symbol_range=valid_symbol_ranges())
    def test_valid_ranges_accepted(self, construct, frame_range, symbol_range):
        spec = construct(CCA, frame_range=frame_range, symbol_range=symbol_range)
        assert spec.frame_range == frame_range
        assert spec.symbol_range == symbol_range
        assert isinstance(spec.frame_range, tuple)
        assert isinstance(spec.symbol_range, tuple)

    @pytest.mark.parametrize('field', ['frame_range', 'symbol_range'])
    @example(range_=(0, -5))
    @given(range_=descending_ranges())
    def test_descending_range_rejected(self, field, range_):
        raises_on_both_paths(
            CCA,
            S.helpers.SpecValidationError,
            rf'\$\.{field}: Expected an end value at or after `start`',
            **{field: range_},
        )

    def test_open_ended_symbol_range_needs_zero_start(self):
        raises_on_both_paths(
            CCA,
            S.helpers.SpecValidationError,
            r'\$\.symbol_range: Expected an end value, since `start` is greater than 0',
            symbol_range=(1, None),
        )
