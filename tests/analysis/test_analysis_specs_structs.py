"""striqt.analysis.specs.structs: SpecBase freezing and validation on construction"""

from __future__ import annotations

import fractions
import math
import os
import pickle
import subprocess
import sys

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
from hypothesis import example, given

import striqt.analysis as sa

S = sa.specs
Capture = S.Capture
CCA = S.CellularCyclicAutocorrelator
SCS = 30e3

by_correlator_and_sync = pytest.mark.parametrize(
    'cls',
    (S.Cellular5GNRPSSCorrelator, S.Cellular5GNPSSSync),
    ids=lambda c: c.__name__,
)


# %% SpecBase


def test_a_list_for_a_tuple_field_is_frozen() -> None:
    spec = CCA(frame_range=[1, 2], subcarrier_spacings=[15e3, 30e3])
    assert spec.frame_range == (1, 2)
    assert spec.subcarrier_spacings == (15e3, 30e3)
    assert spec.replace(frame_range=(0, 2)).subcarrier_spacings == (15e3, 30e3)
    hash(spec)


@pytest.mark.parametrize('seed', ['1', '2'])
def test_a_hashed_spec_unpickled_in_another_process_hashes_as_an_equal_spec(
    seed: str,
) -> None:
    spec = S.Capture(duration=1e-3, sample_rate=1e6)
    hash(spec)
    # `str` hashes differ between 2 processes with different hash seeds
    child = (
        'import pickle, sys\n'
        'import striqt.analysis as sa\n'
        'loaded = pickle.loads(sys.stdin.buffer.read())\n'
        'fresh = sa.specs.Capture(duration=1e-3, sample_rate=1e6)\n'
        'assert loaded == fresh\n'
        'assert {fresh: 1}[loaded] == 1\n'
    )
    result = subprocess.run(
        [sys.executable, '-c', child],
        input=pickle.dumps(spec),
        env={**os.environ, 'PYTHONHASHSEED': seed},
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode()


def test_a_nested_spec_field_accepts_a_dict() -> None:
    group = S.BuiltinAnalyses(iq_waveform={'stop_time_sec': 1e-3})
    assert group.iq_waveform == S.IQWaveform(stop_time_sec=1e-3)
    assert S.BuiltinAnalyses.from_dict(group.to_dict()) == group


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
    def test_integer_sample_count_is_accepted(self, kws):
        capture = Capture(**kws)
        assert capture.duration == kws['duration']
        assert capture.sample_rate == kws['sample_rate']

    @given(kws=fractional_sample_captures())
    def test_fractional_sample_count_is_rejected(self, kws):
        with pytest.raises(sa.specs.ValidationError):
            Capture(**kws)

    def test_replace_revalidates_duration(self):
        capture = Capture(duration=1e-3, sample_rate=1e6)
        with pytest.raises(sa.specs.ValidationError):
            capture.replace(duration=1.5e-6)

    # the sample count check rejects an infinite `sample_rate` without a field path
    @pytest.mark.parametrize(
        ('sample_rate', 'path'),
        [(math.nan, ('.sample_rate',)), (math.inf, ()), (-1e6, ('.sample_rate',))],
        ids=['nan', 'inf', 'negative'],
    )
    def test_nonfinite_or_negative_sample_rate_is_rejected(
        self, sample_rate: float, path: tuple[str, ...]
    ) -> None:
        with pytest.raises(sa.specs.ValidationError) as excinfo:
            Capture(duration=1e-3, sample_rate=sample_rate)
        assert excinfo.value.path == path


# %% CellularContext


def test_cellular_context_field_order() -> None:
    # the field order sets the key order of `to_dict` and the hash of a context
    expected = (
        'center_frequency',
        'trigger_strobe',
        'ssb_frequency_offset',
        'ssb_case',
        'guard_bandwidth_lower',
        'guard_bandwidth_upper',
        'frame_slots',
        'special_symbols',
    )
    assert S.helpers.field_names(S.CellularContext) == expected
    assert tuple(S.CellularContext().to_dict()) == expected
    assert S.helpers.field_names(S.CellChannelFields) == expected[2:]


# %% Cellular 5G NR SSB correlators


class TestSSBCorrelators:
    @by_correlator_and_sync
    @given(kws=integer_delay_kwargs())
    def test_integer_delay_samples_accepted(self, cls, kws):
        spec = cls(subcarrier_spacing=SCS, **kws)
        assert spec.delay == kws['delay']

    @by_correlator_and_sync
    @given(kws=fractional_delay_kwargs())
    def test_fractional_delay_samples_rejected(self, cls, kws):
        with pytest.raises(sa.specs.ValidationError):
            cls(subcarrier_spacing=SCS, **kws)


# %% CellularCyclicAutocorrelator


class TestCellularCyclicAutocorrelator:
    @given(frame_range=valid_frame_ranges(), symbol_range=valid_symbol_ranges())
    def test_valid_ranges_accepted(self, frame_range, symbol_range):
        spec = CCA(frame_range=frame_range, symbol_range=symbol_range)
        assert spec.frame_range == frame_range
        assert spec.symbol_range == symbol_range
        assert isinstance(spec.frame_range, tuple)
        assert isinstance(spec.symbol_range, tuple)

    @pytest.mark.parametrize('field', ['frame_range', 'symbol_range'])
    @example(range_=(0, -5))
    @given(range_=descending_ranges())
    def test_descending_range_rejected(self, field, range_):
        with pytest.raises(sa.specs.ValidationError) as excinfo:
            CCA(**{field: range_})
        assert excinfo.value.path == (f'.{field}',)

    def test_open_ended_symbol_range_needs_zero_start(self):
        with pytest.raises(sa.specs.ValidationError) as excinfo:
            CCA(symbol_range=(1, None))
        assert excinfo.value.path == ('.symbol_range',)
