"""striqt.analysis.specs.structs: SpecBase freezing and validation on construction"""

from __future__ import annotations

import fractions
import math
import os
import pickle
import subprocess
import sys
import typing

import pydantic
import pytest
from analysis_strategies import (
    POWER_BINS,
    descending_ranges,
    fractional_delay_kwargs,
    fractional_sample_captures,
    integer_delay_kwargs,
    integer_sample_captures,
    valid_frame_ranges,
    valid_symbol_ranges,
)
from conftest import error_locs
from hypothesis import example, given

import striqt.analysis as sa
from striqt.analysis.specs.helpers import frozendict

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


class _Leaf(S.SpecBase):
    ratio: sa.specs.helpers.Fraction = fractions.Fraction(1, 3)  # ty: ignore[invalid-assignment]
    points: tuple[int, ...] = (1, 2)


class _Tagged(S.SpecBase):
    __tag_field__: typing.ClassVar[typing.Optional[str]] = 'kind'

    leaf: _Leaf = _Leaf()
    lookup: frozendict[str, tuple[int, ...]] = pydantic.Field(
        default_factory=frozendict
    )
    kind: str = 'tagged'


TAGGED = _Tagged(lookup={'a': (3,)})
TO_DICT_CASES = {
    False: {
        'kind': 'tagged',
        'leaf': {'ratio': '1/3', 'points': [1, 2]},
        'lookup': {'a': [3]},
    },
    True: frozendict(
        kind='tagged',
        leaf=frozendict(ratio='1/3', points=(1, 2)),
        lookup=frozendict(a=(3,)),
    ),
}


def _container_types(tree: typing.Any) -> typing.Any:
    if isinstance(tree, (dict, frozendict)):
        return type(tree), {k: _container_types(v) for k, v in tree.items()}
    if isinstance(tree, (tuple, list)):
        return type(tree), [_container_types(v) for v in tree]
    return None


@pytest.mark.parametrize('frozen', TO_DICT_CASES)
def test_to_dict_returns_the_containers_selected_by_frozen(frozen) -> None:
    expected = TO_DICT_CASES[frozen]
    result = TAGGED.to_dict(frozen=frozen)

    assert result == expected
    assert _container_types(result) == _container_types(expected)
    assert next(iter(result)) == 'kind'
    assert _Tagged.from_dict(result) == TAGGED


def test_a_frozen_to_dict_is_hashable_and_built_once() -> None:
    spec = _Tagged(lookup={'a': (3,)})
    unpickled_size = len(pickle.dumps(spec))

    result = spec.to_dict()

    assert hash(result) == hash(sa.specs.helpers.freeze(spec.to_dict(frozen=False)))
    assert spec.to_dict(frozen=True) is result
    assert spec.to_dict(frozen=False) is not spec.to_dict(frozen=False)
    assert len(pickle.dumps(spec)) == unpickled_size


def test_to_dict_rejects_a_positional_argument() -> None:
    with pytest.raises(TypeError):
        TAGGED.to_dict(True)  # ty: ignore[too-many-positional-arguments]


@pytest.mark.parametrize('frozen', [False, True])
def test_an_analysis_group_to_dict_omits_the_disabled_measurements(frozen) -> None:
    group = S.BuiltinAnalyses(iq_waveform=S.IQWaveform())

    assert set(group.to_dict(frozen=frozen)) == {'iq_waveform'}
    assert S.BuiltinAnalyses.from_dict(group.to_dict(frozen=frozen)) == group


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
        ('sample_rate', 'loc'),
        [(math.nan, ('sample_rate',)), (math.inf, ()), (-1e6, ('sample_rate',))],
        ids=['nan', 'inf', 'negative'],
    )
    def test_nonfinite_or_negative_sample_rate_is_rejected(
        self, sample_rate: float, loc: tuple[str, ...]
    ) -> None:
        with pytest.raises(sa.specs.ValidationError) as excinfo:
            Capture(duration=1e-3, sample_rate=sample_rate)
        assert error_locs(excinfo) == [loc]


# %% CellChannelFields

# the slot count of a 10 ms radio frame at each subcarrier spacing in Hz (3GPP TS
# 38.211 §4.3.2)
FRAME_SLOT_COUNTS = {15e3: 10, 30e3: 20, 60e3: 40}
CHANNEL_TYPES = pytest.mark.parametrize(
    'cls', (S.CellChannelFields, S.CellularContext), ids=lambda c: c.__name__
)
# a row is (channel fields, loc of the rejected field)
CHANNEL_REJECTED = {
    'unknown_character': ({'frame_slots': 19 * 'd' + 'x'}, ('frame_slots',)),
    'unknown_single_character': ({'frame_slots': 'X'}, ('frame_slots',)),
    'special_slot_without_symbols': (
        {'frame_slots': 'dsu' + 17 * 'd'},
        ('special_symbols',),
    ),
    'uppercase_special_slot_without_symbols': (
        {'frame_slots': 'DSU' + 17 * 'D'},
        ('special_symbols',),
    ),
}
CHANNEL_ACCEPTED = {
    'unset': {},
    'one_character': {'frame_slots': 'u'},
    'uppercase_one_character': {'frame_slots': 'D'},
    'no_special_slot': {'frame_slots': 10 * 'du'},
    'special_slot_with_symbols': {
        'frame_slots': 'dsu' + 17 * 'd',
        'special_symbols': 'ddddddfffffffu',
    },
    'uppercase_special_slot_with_symbols': {
        'frame_slots': 'DSU' + 17 * 'D',
        'special_symbols': 'ddddddfffffffu',
    },
}


class TestCellChannelFields:
    @CHANNEL_TYPES
    @pytest.mark.parametrize('spacing', list(FRAME_SLOT_COUNTS))
    def test_15_khz_times_a_power_of_2_is_accepted(self, cls, spacing: float) -> None:
        assert cls(subcarrier_spacing=spacing).subcarrier_spacing == spacing

    @CHANNEL_TYPES
    @pytest.mark.parametrize('spacing', [0, 7.5e3, 20e3, 45e3, -15e3])
    def test_other_spacings_are_rejected(self, cls, spacing: float) -> None:
        with pytest.raises(sa.specs.ValidationError) as excinfo:
            cls(subcarrier_spacing=spacing)
        assert error_locs(excinfo) == [('subcarrier_spacing',)]

    @pytest.mark.parametrize('spacing', list(FRAME_SLOT_COUNTS))
    def test_frame_slots_has_the_slot_count_of_a_radio_frame(
        self, spacing: float
    ) -> None:
        count = FRAME_SLOT_COUNTS[spacing]
        channel = S.CellChannelFields(
            subcarrier_spacing=spacing, frame_slots=count * 'd'
        )
        assert channel.frame_slots == count * 'd'

        for other in (count - 1, count + 1, 2, 2 * count):
            with pytest.raises(sa.specs.ValidationError) as excinfo:
                channel.replace(frame_slots=other * 'd')
            assert error_locs(excinfo) == [('frame_slots',)], other

    @pytest.mark.parametrize('case', list(CHANNEL_REJECTED))
    def test_frame_rules_reject_the_field(self, case: str) -> None:
        fields, loc = CHANNEL_REJECTED[case]
        with pytest.raises(sa.specs.ValidationError) as excinfo:
            S.CellChannelFields(**fields)
        assert error_locs(excinfo) == [loc]

    @pytest.mark.parametrize('case', list(CHANNEL_ACCEPTED))
    def test_frame_rules_accept_the_fields(self, case: str) -> None:
        fields = CHANNEL_ACCEPTED[case]
        channel = S.CellChannelFields(**fields)
        assert channel.to_dict() == {**S.CellChannelFields().to_dict(), **fields}


# %% RadioContext

CONTEXT_TYPES = pytest.mark.parametrize(
    'cls', (S.RadioContext, S.CellularContext), ids=lambda c: c.__name__
)


@CONTEXT_TYPES
@pytest.mark.parametrize(
    'timebase', [None, *typing.get_args(typing.get_args(S.types.Timebase)[0])]
)
def test_a_radio_context_accepts_each_timebase_and_none(cls, timebase) -> None:
    assert cls().timebase is None
    assert cls(timebase=timebase).timebase == timebase


def test_the_timebase_values_are_the_4_references() -> None:
    values = typing.get_args(typing.get_args(S.types.Timebase)[0])
    assert set(values) == {'elapsed', 'pps_elapsed', 'host_utc', 'pps_utc'}


@CONTEXT_TYPES
@pytest.mark.parametrize('timebase', ['utc', 'host', 'ELAPSED', '', 0])
def test_a_radio_context_rejects_another_timebase(cls, timebase) -> None:
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        cls(timebase=timebase)
    assert error_locs(excinfo) == [('timebase',)]


# %% Cellular 5G NR SSB correlators


class TestSSBCorrelators:
    @by_correlator_and_sync
    @given(kws=integer_delay_kwargs())
    def test_integer_delay_samples_accepted(self, cls, kws):
        spec = cls(**kws)
        assert spec.delay == kws['delay']

    @by_correlator_and_sync
    @given(kws=fractional_delay_kwargs())
    def test_fractional_delay_samples_rejected(self, cls, kws):
        with pytest.raises(sa.specs.ValidationError):
            cls(**kws)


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
        assert error_locs(excinfo) == [(field,)]

    def test_open_ended_symbol_range_needs_zero_start(self):
        with pytest.raises(sa.specs.ValidationError) as excinfo:
            CCA(symbol_range=(1, None))
        assert error_locs(excinfo) == [('symbol_range',)]


# %% Cellular5GNRAnalysis


def _optional_inner(field: sa.specs.helpers.SpecField) -> type:
    (inner,) = set(typing.get_args(field.type)) - {type(None)}
    return inner


MEASUREMENT_TYPES = {
    f.name: _optional_inner(f)
    for f in sa.specs.helpers.spec_fields(sa.specs.BuiltinAnalyses)
}
CELLULAR_TYPES = {
    f.name: _optional_inner(f)
    for f in sa.specs.helpers.spec_fields(sa.specs.Cellular5GNRAnalysis)
}
# the cellular spec fields that are Optional where the measurement field is required
WIDENED = {
    'channel_power_time_series': {'detector_period'},
    'channel_power_histogram': {'detector_period'},
}


@pytest.mark.parametrize('name', list(CELLULAR_TYPES))
def test_cellular_spec_fields_are_those_of_the_measurement(name: str) -> None:
    spec_fields = {
        f.name: f for f in sa.specs.helpers.spec_fields(MEASUREMENT_TYPES[name])
    }
    cellular_fields = {
        f.name: f for f in sa.specs.helpers.spec_fields(CELLULAR_TYPES[name])
    }

    assert set(cellular_fields) <= set(spec_fields)
    for key, field in cellular_fields.items():
        ref = spec_fields[key]
        if key in WIDENED.get(name, ()):
            assert field.default is None
            assert set(typing.get_args(field.type)) == {ref.type, type(None)}
        else:
            assert (field.type, field.default) == (ref.type, ref.default)


@pytest.mark.parametrize('name', list(CELLULAR_TYPES))
def test_cellular_specs_leave_the_channel_parameters_to_the_context(name: str) -> None:
    channel = set(sa.specs.helpers.field_names(S.CellularContext)) - set(
        sa.specs.helpers.field_names(S.RadioContext)
    )

    fields = set(sa.specs.helpers.field_names(CELLULAR_TYPES[name]))
    assert not channel & fields


def test_cellular_analysis_round_trips_the_enabled_measurements() -> None:
    group = S.Cellular5GNRAnalysis(
        spectrogram=S.CellularSpectrogram(window='hann'),
        cellular_5g_pss_sync=S.Cellular5GNPSSSync(max_beams=4),
        channel_power_histogram=S.CellularChannelPowerHistogram(**POWER_BINS),
    )

    as_dict = group.to_dict()

    assert set(as_dict) == {
        'spectrogram',
        'cellular_5g_pss_sync',
        'channel_power_histogram',
    }
    assert S.Cellular5GNRAnalysis.from_dict(as_dict) == group
