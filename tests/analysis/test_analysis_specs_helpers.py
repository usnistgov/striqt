from __future__ import annotations

import fractions
import pickle
from typing import Annotated, Any, Literal, Optional, TypeVar, Union, get_args

import numpy as np
import pydantic
import pytest
from analysis_strategies import (
    frozendict_dicts,
    has_frozen_below,
    has_mutable_below,
    json_trees,
    listify,
    scalars,
)
from conftest import error_locs
from hypothesis import given, settings, strategies as st
from pydantic import Field, model_validator
from typing_extensions import Self

import striqt.analysis as sa
import striqt.sensor as ss
import striqt.waveform as sw
from striqt.analysis.specs.helpers import (
    Meta,
    convert,
    convert_spec_cached,
    error_at,
    error_prefix,
    field_owners,
    field_types,
    freeze,
    frozendict,
    get_capture_type_attrs,
    hint_attrs,
    infer_coord_info,
    lru_cache_on_converted,
    narrow_analysis_group,
    relocated,
    resolve_hint,
    to_builtins,
    to_jsonable,
)
from striqt.analysis.specs.types import PerPort

# the 4 `json_trees` properties cost 0.8 s at the default 100 examples; 25 examples
# still reach every container type at depth 4
JSON_TREE_EXAMPLES = settings(max_examples=25)


# %% frozendict


class TestFrozendict:
    @given(d=frozendict_dicts, data=st.data())
    def test_hash_is_order_independent(self, d, data):
        items = list(d.items())
        permuted = frozendict(data.draw(st.permutations(items)))
        assert hash(frozendict(items)) == hash(permuted)
        assert len({frozendict(items), permuted}) == 1

    def test_unhashable_value_raises(self):
        with pytest.raises(TypeError):
            hash(frozendict({'a': [1, 2]}))

    @given(a=frozendict_dicts, b=frozendict_dicts)
    def test_eq_compares_the_items_with_a_frozendict_and_with_a_dict(self, a, b):
        fa = frozendict(a)
        assert (fa == frozendict(b)) == (a == b)
        assert (fa == b) == (a == b)
        assert (b == fa) == (a == b)
        assert (fa != frozendict(b)) == (a != b)

    def test_eq_with_an_object_that_is_not_a_mapping_is_false(self):
        assert frozendict({'a': 1}) != [('a', 1)]
        assert frozendict() != ()

    @given(a=frozendict_dicts, b=frozendict_dicts)
    def test_or_returns_frozendict(self, a, b):
        fa = frozendict(a)
        merged = {**a, **b}
        for other in (b, frozendict(b)):
            result = fa | other
            assert isinstance(result, frozendict)
            assert result == merged
        with pytest.raises(TypeError):
            fa | 5

    @given(a=frozendict_dicts, b=frozendict_dicts)
    def test_ror_returns_plain_dict(self, a, b):
        fb = frozendict(b)
        merged = {**a, **b}
        result = a | fb
        assert type(result) is dict
        assert result == merged
        assert list(a.items()) | fb == merged
        with pytest.raises(TypeError):
            5 | fb

    def test_inplace_update_is_frozen(self):
        fd = frozendict({'a': 1})
        with pytest.raises(TypeError):
            fd |= {'b': 2}
        with pytest.raises(TypeError):
            fd.update({'b': 2})
        assert fd == {'a': 1}

    @given(d=frozendict_dicts)
    def test_pickle_roundtrip(self, d):
        fd = frozendict(d)
        restored = pickle.loads(pickle.dumps(fd))
        assert isinstance(restored, frozendict)
        assert restored == fd

    def test_constructors_copy(self):
        fd = frozendict(a=1, b=2)
        assert fd == {'a': 1, 'b': 2}
        assert frozendict.fromkeys('ab', 0) == {'a': 0, 'b': 0}
        copied = fd.copy()
        assert isinstance(copied, frozendict)
        assert copied == fd
        assert copied is not fd


# %% freeze


class TestFreeze:
    @JSON_TREE_EXAMPLES
    @given(tree=json_trees())
    def test_is_idempotent(self, tree):
        frozen = freeze(tree)
        refrozen = freeze(frozen)
        assert refrozen == frozen
        assert type(refrozen) is type(frozen)
        assert not has_mutable_below(refrozen)

    @given(x=scalars)
    def test_scalars_pass_through_by_identity(self, x):
        assert freeze(x) is x


class TestToBuiltinsOfAFrozenTree:
    @JSON_TREE_EXAMPLES
    @given(tree=json_trees())
    def test_roundtrip(self, tree):
        thawed = to_builtins(freeze(tree))
        assert thawed == listify(tree)
        assert not has_frozen_below(thawed)


# %% Meta and get_capture_type_attrs


@pytest.mark.parametrize('units', [None, 'Hz'])
def test_meta_units_key_only_when_given(units):
    meta = Meta('Center frequency', units, gt=0)
    assert meta.description == 'Center frequency'
    assert sa.specs.helpers.meta_constraints(meta) == {'gt': 0}
    expected = {'standard_name': 'Center frequency'}
    if units is not None:
        expected['units'] = units
    assert sa.specs.helpers.meta_extra(meta) == expected


class _TypedFields(sa.specs.SpecBase):
    rate: Annotated[float, Meta('Rate', 'S/s')] = 1.0
    label: Optional[str] = None


def test_capture_type_attrs_maps_each_field_to_the_attrs_of_its_meta() -> None:
    assert get_capture_type_attrs(_TypedFields) == {
        'rate': {'standard_name': 'Rate', 'units': 'S/s'},
        'label': {},
    }


# %% field_types


def test_field_types_keeps_the_annotated_hint_of_each_field_in_declaration_order():
    types = field_types(_TypedFields)
    assert list(types) == ['rate', 'label']
    assert types['label'] == Optional[str]
    base, meta = get_args(types['rate'])
    assert base is float
    assert sa.specs.helpers.meta_extra(meta) == {
        'standard_name': 'Rate',
        'units': 'S/s',
    }


# %% hint_attrs


@pytest.mark.parametrize(
    ('hint', 'expected'),
    [
        pytest.param(float, {}, id='bare'),
        pytest.param(
            Annotated[float, Meta('Rate', 'S/s')],
            {'standard_name': 'Rate', 'units': 'S/s'},
            id='one_meta',
        ),
        pytest.param(
            Optional[Annotated[float, Meta('Rate', 'S/s')]],
            {'standard_name': 'Rate', 'units': 'S/s'},
            id='under_optional',
        ),
        pytest.param(
            Annotated[Annotated[float, Meta('Inner', 'Hz')], Meta('Outer', 'kHz')],
            {'standard_name': 'Outer', 'units': 'kHz'},
            id='outer_sets_both_keys',
        ),
        pytest.param(
            Annotated[Optional[Annotated[float, Meta('Inner', 'Hz')]], Meta('Outer')],
            {'standard_name': 'Outer', 'units': 'Hz'},
            id='inner_fills_the_key_the_outer_leaves_unset',
        ),
        pytest.param(
            Annotated[PerPort[Annotated[float, Meta('Inner', 'Hz')]], Meta('Outer')],
            {'standard_name': 'Outer', 'units': 'Hz'},
            id='per_port_marker_is_not_an_attr',
        ),
    ],
)
def test_hint_attrs_keeps_the_outermost_value_of_each_key(
    hint: Any, expected: dict[str, Any]
) -> None:
    assert hint_attrs(hint) == expected


def test_hint_attrs_skips_a_none_value_of_an_outer_wrapper():
    outer = Field(json_schema_extra={'units': None, 'standard_name': 'Outer'})
    hint = Annotated[Optional[Annotated[float, Meta('Inner', 'Hz')]], outer]
    assert hint_attrs(hint) == {'standard_name': 'Outer', 'units': 'Hz'}


# %% resolve_hint


OUTER = Meta('outer', 'Hz')
INNER = Meta('inner', 's', gt=0)
_B = TypeVar('_B', bound=float)
_U = TypeVar('_U')
_UNKNOWN = TypeVar('_UNKNOWN', bound='sa.NotAName')


def test_resolve_hint_of_a_per_port_optional_scalar():
    r = resolve_hint(Optional[PerPort[Annotated[float, INNER]]])
    assert r.members == (float,)
    assert r.optional
    assert r.per_port
    assert r.metas == (INNER,)


def test_resolve_hint_keeps_the_variadic_tuple_without_a_scalar_member():
    r = resolve_hint(Optional[tuple[str, ...]])
    assert r.members == (tuple[str, ...],)
    assert r.optional
    assert not r.per_port


def test_resolve_hint_of_a_bool_literal_union():
    r = resolve_hint(Union[bool, Literal['half']])
    assert r.members == (bool, Literal['half'])
    assert not r.optional
    assert r.metas == ()


@pytest.mark.parametrize(
    'hint, expected',
    [
        (_B, float),
        (_U, Any),
        (Optional[_B], float),
        (ss.specs.SS, ss.specs.Source),
        (ss.specs.SA, sa.specs.AnalysisGroup),
        (_UNKNOWN, Any),
    ],
    ids=['bound', 'unbound', 'optional', 'string', 'dotted_string', 'unknown_string'],
)
def test_resolve_hint_replaces_a_typevar_by_its_bound(hint, expected):
    assert resolve_hint(hint).members == (expected,)


def test_resolve_hint_metas_are_outermost_first():
    """`typing` flattens nested `Annotated` with the innermost metadata first"""
    hint = Annotated[Annotated[float, INNER], OUTER]
    assert get_args(hint)[1:] == (INNER, OUTER)
    assert resolve_hint(hint).metas == (OUTER, INNER)

    nested = Annotated[Optional[Annotated[float, INNER]], OUTER]
    assert resolve_hint(nested).metas == (OUTER, INNER)


# %% field_owners


class OwnerBase(sa.specs.SpecBase):
    a: int = 0


class OwnerDerived(OwnerBase):
    b: int = 0
    a: int = 1


def test_field_owners_of_soapy_capture():
    owners = field_owners(ss.specs.SoapyCapture)
    assert owners['duration'] is sa.specs.structs.Capture
    assert owners['port'] is ss.specs.SensorCapture
    assert owners['gain'] is ss.specs.SoapyCapture
    assert list(owners) == list(sa.specs.helpers.field_names(ss.specs.SoapyCapture))


def test_field_owners_keeps_a_redeclared_field_with_its_first_declaring_class():
    assert field_owners(OwnerDerived) == {'a': OwnerBase, 'b': OwnerDerived}


# %% to_jsonable


@pytest.mark.parametrize(
    ('kws', 'expected'),
    [
        ({'nonfinite': 'null'}, [None, None, None]),
        ({'nonfinite': 'str'}, ['inf', '-inf', 'nan']),
        ({}, [None, None, None]),
    ],
    ids=['null', 'str', 'default'],
)
def test_to_jsonable_replaces_each_non_finite_float(
    kws: dict[str, Any], expected: list[Any]
) -> None:
    values = (float('inf'), float('-inf'), float('nan'))
    assert to_jsonable(values, **kws) == expected


@pytest.mark.parametrize('nonfinite', ['null', 'str'])
def test_to_jsonable_converts_tuples_and_keeps_other_values(nonfinite: Any) -> None:
    tree = {'a': (1, 2.5, ('x', True)), 3: [None, {'b': (np.inf,)}], 'c': 'inf'}
    replaced = None if nonfinite == 'null' else 'inf'
    result = to_jsonable(tree, nonfinite=nonfinite)
    assert result == {
        'a': [1, 2.5, ['x', True]],
        3: [None, {'b': [replaced]}],
        'c': 'inf',
    }
    assert type(result['a']) is list
    assert type(result['a'][2]) is list
    assert type(result['a'][2][1]) is bool


@given(tree=json_trees())
@JSON_TREE_EXAMPLES
def test_to_jsonable_of_a_finite_tree_only_converts_tuples(tree):
    result = to_jsonable(tree)
    assert result == listify(tree)
    assert not has_frozen_below(result)


# %% the JSON schema of a spec class


def test_json_schema_of_bound_sweep(synthetic_sweep):
    schema = type(synthetic_sweep).model_json_schema()
    name = schema['title']
    assert schema['properties']['binding']['const'] == name

    # the schema descriptions are the `Meta` standard names of the capture fields
    capture_ref = schema['properties']['captures']['items']['$ref']
    capture_props = schema['$defs'][capture_ref.rsplit('/', 1)[-1]]['properties']
    capture_attrs = get_capture_type_attrs(ss.specs.SingleToneCapture)
    for name in ('duration', 'port'):
        description = capture_props[name]['description']
        assert description == capture_attrs[name]['standard_name'], name


# %% convert


@given(x=st.fractions())
def test_convert_fraction_roundtrip(x):
    assert convert(str(x), sa.specs.types.Fraction) == x


@pytest.mark.parametrize(
    'value, expected',
    [(0.001, fractions.Fraction(1, 1000)), (13 / 28, fractions.Fraction(13, 28))],
    ids=['1e-3', '13/28'],
)
def test_convert_fraction_snaps_floats(value, expected):
    assert convert(value, sa.specs.types.Fraction) == expected


def test_convert_fraction_keeps_strings_and_ints_exact():
    big = fractions.Fraction(1152921504606847, 1152921504606846976)
    assert convert(str(big), sa.specs.types.Fraction) == big
    assert convert(1, sa.specs.types.Fraction) == fractions.Fraction(1)


class FrozendictField(sa.specs.SpecBase):
    gains: frozendict[str, float] = Field(default_factory=frozendict)
    nested: frozendict[str, frozendict[str, Any]] = frozendict()


def test_a_frozendict_field_converts_the_values_and_is_frozen():
    spec = FrozendictField(gains={'a': '1.5'}, nested={'x': {'y': [1, {'b': 2}]}})
    assert type(spec.gains) is frozendict
    assert spec.gains == {'a': 1.5}
    assert type(spec.nested['x']) is frozendict
    assert spec.nested['x']['y'] == (1, {'b': 2})
    assert type(spec.nested['x']['y'][1]) is frozendict
    assert FrozendictField().gains == frozendict()
    assert spec.to_dict() == {
        'gains': {'a': 1.5},
        'nested': {'x': {'y': (1, {'b': 2})}},
    }
    assert FrozendictField.from_dict(spec.to_dict()) == spec
    hash(spec)


@pytest.mark.parametrize(
    ('kws', 'loc'),
    [
        ({'gains': [1, 2]}, ('gains',)),
        ({'gains': {'a': 'x'}}, ('gains', 'a')),
        ({'gains': {'radio-03': 'x'}}, ('gains', 'radio-03')),
        ({'gains': {'a/b~c': 'x'}}, ('gains', 'a/b~c')),
    ],
    ids=['not_a_mapping', 'bad_value', 'key_with_a_hyphen', 'key_with_a_slash'],
)
def test_a_frozendict_field_rejects_a_value_at_its_loc(
    kws: dict[str, Any], loc: tuple[str, ...]
) -> None:
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        FrozendictField(**kws)
    assert error_locs(excinfo) == [loc]


def test_an_unknown_field_is_located_by_its_name() -> None:
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        FrozendictField(**{'radio-03': 1})
    assert error_locs(excinfo) == [('radio-03',)]


# %% infer_coord_info


@pytest.mark.parametrize(
    'type_, default',
    [(float, 0.0), (bool, False), (dict[str, Any], {})],
    ids=['float', 'bool', 'dict'],
)
def test_infer_coord_info_builtins(type_: Any, default: Any) -> None:
    attrs, value = infer_coord_info(type_)
    assert attrs == {}
    assert value == default
    assert type(value) is type(default)


def test_infer_coord_info_surfaces_meta_and_skips_tuple_union_members():
    attrs, value = infer_coord_info(ss.specs.types.Port)
    assert attrs == {'standard_name': 'Input port indices'}
    assert value == 0
    attrs, value = infer_coord_info(ss.specs.types.LOFrequency)
    assert 'standard_name' in attrs
    assert value == 0 and isinstance(value, float)


def test_infer_coord_info_unwraps_optional():
    attrs, value = infer_coord_info(Optional[ss.specs.types.BackendSampleRate])
    assert attrs['units'] == 'S/s'
    assert value == 0 and isinstance(value, float)


def test_infer_coord_info_literal_returns_a_type_object():
    _, value = infer_coord_info(ss.specs.types.LOShift)
    assert value is str


def test_infer_coord_info_timestamp_is_the_epoch_in_ns():
    value = infer_coord_info(Optional[ss.specs.types.StartTime])[1]
    assert value == np.datetime64(0, 'ns')
    assert value.dtype == np.dtype('datetime64[ns]')


@pytest.mark.parametrize(
    'hint',
    [sa.specs.types.WindowType, list[int], fractions.Fraction],
    ids=['ambiguous_union', 'list', 'Fraction'],
)
def test_infer_coord_info_rejects_a_hint_without_one_supported_member(
    hint: Any,
) -> None:
    with pytest.raises(TypeError):
        infer_coord_info(hint)


# %% convert_spec_cached

SOAPY_KWS = {
    'port': 0,
    'center_frequency': 3.5e9,
    'duration': 1e-3,
    'sample_rate': 1e6,
}


def test_convert_spec_cached_hands_back_an_exact_match_unchanged():
    """`lru_cache_on_converted` requires that projecting a spec already of the target
    type returns the same object. A second conversion then cannot add a second cache
    entry for one value."""
    capture = sa.specs.Capture(duration=1e-3, sample_rate=1e6)
    assert convert_spec_cached(capture, sa.specs.Capture) is capture


def test_convert_spec_cached_drops_sensor_only_fields():
    capture = ss.specs.SoapyCapture(
        port=0, center_frequency=3.5e9, gain=10.0, duration=1e-3, sample_rate=1e6
    )
    projected = convert_spec_cached(capture, sa.specs.Capture)

    assert type(projected) is sa.specs.Capture
    assert set(projected.to_dict()) == {
        'duration',
        'sample_rate',
        'analysis_bandwidth',
    }
    assert projected.duration == pytest.approx(1e-3)
    assert projected.sample_rate == pytest.approx(1e6)


# %% convert_spec


def test_convert_spec_sets_an_override_in_place_of_the_copied_value() -> None:
    capture = ss.specs.SoapyCapture(
        port=0, center_frequency=3.5e9, gain=10.0, duration=1e-3, sample_rate=1e6
    )
    projected = sa.specs.helpers.convert_spec(capture, sa.specs.Capture, duration=2e-3)
    assert projected == sa.specs.Capture(duration=2e-3, sample_rate=1e6)


def test_convert_spec_with_an_override_copies_a_spec_of_the_same_type() -> None:
    capture = sa.specs.Capture(duration=1e-3, sample_rate=1e6)
    changed = sa.specs.Capture.from_spec(capture, duration=2e-3)
    assert changed == capture.replace(duration=2e-3)
    assert capture.duration == pytest.approx(1e-3)


# %% lru_cache_on_converted


def test_converted_arguments_that_project_alike_share_one_entry():
    calls = []

    @lru_cache_on_converted(ss.specs.SensorCapture)
    def body(capture):
        calls.append(capture)
        return len(calls)

    low = ss.specs.SoapyCapture(gain=0.0, **SOAPY_KWS)
    high = ss.specs.SoapyCapture(gain=30.0, **SOAPY_KWS)
    assert low != high

    assert body(low) == 1
    assert body(high) == 1
    assert len(calls) == 1
    assert body.cache_info().hits == 1


def test_the_body_receives_each_projected_argument_as_the_target_type():
    @lru_cache_on_converted(sa.specs.Capture, sa.specs.Spectrogram)
    def body(capture, spec):
        return type(capture), type(spec), spec.frequency_resolution

    capture = ss.specs.SoapyCapture(gain=10.0, **SOAPY_KWS)
    spec = sa.specs.SpectrogramHistogram(
        frequency_resolution=10e3,
        window='hamming',
        power_low=-100.0,
        power_high=0.0,
        power_resolution=1.0,
    )

    assert body(capture, spec) == (sa.specs.Capture, sa.specs.Spectrogram, 10e3)


@pytest.mark.parametrize(
    'call',
    [lambda f, capture, n: f(capture, n), lambda f, capture, n: f(capture, nfft=n)],
    ids=['positional', 'keyword'],
)
def test_arguments_past_the_projected_prefix_still_key_the_cache(call):
    calls = []

    @lru_cache_on_converted(ss.specs.SensorCapture)
    def body(capture, nfft):
        calls.append(nfft)
        return 2 * nfft

    capture = ss.specs.SoapyCapture(gain=10.0, **SOAPY_KWS)

    assert call(body, capture, 8) == 16
    assert call(body, capture, 16) == 32
    assert call(body, capture, 8) == 16
    assert calls == [8, 16]
    assert body.cache_info().hits == 1


def test_a_projected_argument_passed_by_keyword_raises():
    @lru_cache_on_converted(ss.specs.SensorCapture)
    def body(capture):
        return capture

    with pytest.raises(TypeError):
        body(capture=ss.specs.SoapyCapture(gain=10.0, **SOAPY_KWS))


@pytest.mark.parametrize(
    'clear',
    [lambda f: sw.util.clear_caches(), lambda f: f.cache_clear()],
    ids=['clear_caches', 'cache_clear'],
)
def test_the_cache_is_reachable_through_the_wrapper(clear):
    """`functools.wraps` does not copy `cache_clear` or `cache_info` off an
    `lru_cache` wrapper, so the decorator re-exposes both."""
    calls = []

    @lru_cache_on_converted(ss.specs.SensorCapture)
    def body(capture):
        calls.append(capture)
        return len(calls)

    capture = ss.specs.SoapyCapture(gain=10.0, **SOAPY_KWS)

    assert body(capture) == 1
    assert body(capture) == 1
    assert body.cache_info().currsize == 1

    clear(body)

    assert body.cache_info().currsize == 0
    assert body(capture) == 2
    assert len(calls) == 2


# %% validation errors


def line_types(error: pydantic.ValidationError) -> list[str]:
    return [line['type'] for line in error.errors(include_url=False)]


class _CheckedSpec(sa.specs.SpecBase):
    nfft: int = 8

    @model_validator(mode='after')
    def _validate_checked_spec(self) -> Self:
        if self.nfft != 8:
            raise error_at('nfft must be 8', ('nfft',))
        return self


class _CheckedItems(sa.specs.SpecBase):
    items: tuple[_CheckedSpec, ...] = ()


def test_the_spec_error_names_are_the_pydantic_error() -> None:
    assert sa.specs.ValidationError is pydantic.ValidationError
    assert sa.specs.SpecValidationError is pydantic.ValidationError


@pytest.mark.parametrize(
    ('locs', 'expected'),
    [
        ((), [()]),
        ((('nfft',),), [('nfft',)]),
        (
            (('captures', 1, 'duration'), ('loops', 0)),
            [
                ('captures', 1, 'duration'),
                ('loops', 0),
            ],
        ),
    ],
    ids=['no_loc', 'one_loc', 'two_locs'],
)
def test_error_at_has_one_spec_check_line_per_loc(
    locs: tuple[tuple[Any, ...], ...], expected: list[tuple[Any, ...]]
) -> None:
    error = error_at('bad value', *locs)
    assert isinstance(error, sa.specs.ValidationError)
    assert error_locs(error) == expected
    assert line_types(error) == ['spec_check'] * len(expected)


@pytest.mark.parametrize(
    'decode',
    [
        lambda: _CheckedSpec(nfft=9),
        lambda: _CheckedSpec.from_dict({'nfft': 9}),
        lambda: convert({'nfft': 9}, _CheckedSpec),
    ],
    ids=['constructor', 'from_dict', 'convert'],
)
def test_error_at_raised_in_a_model_validator_is_located_from_the_model(
    decode: Any,
) -> None:
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        decode()
    assert error_locs(excinfo) == [('nfft',)]
    assert line_types(excinfo.value) == ['spec_check']


def test_error_at_raised_in_a_nested_model_validator_follows_the_outer_loc() -> None:
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        _CheckedItems(items=[{}, {'nfft': 9}])
    assert error_locs(excinfo) == [('items', 1, 'nfft')]


def test_relocated_applies_move_to_the_loc_of_each_line_error() -> None:
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        _CheckedItems(items=[{'nfft': 'x'}, {'nfft': 9}])
    original = excinfo.value
    assert error_locs(original) == [('items', 0, 'nfft'), ('items', 1, 'nfft')]

    moved = relocated(original, lambda loc: ('sweep', *loc[1:]))

    assert error_locs(moved) == [('sweep', 0, 'nfft'), ('sweep', 1, 'nfft')]
    assert error_locs(original) == [('items', 0, 'nfft'), ('items', 1, 'nfft')]
    assert moved.title == original.title


def test_relocated_keeps_the_type_and_the_message_of_each_line_error() -> None:
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        _CheckedItems(items=[{'nfft': 'x'}, {'nfft': 9}])
    original = excinfo.value.errors(include_url=False)
    assert [line['type'] for line in original] == ['int_parsing', 'spec_check']

    moved = relocated(excinfo.value, lambda loc: ('sweep', *loc)).errors(
        include_url=False
    )

    for key in ('type', 'msg', 'input'):
        assert [line[key] for line in moved] == [line[key] for line in original], key


def test_relocated_keeps_the_context_of_a_builtin_line_error() -> None:
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        sa.specs.Capture(duration=1e-3, sample_rate=-1e6)
    (original,) = excinfo.value.errors(include_url=False)
    assert original['type'] == 'greater_than'

    (moved,) = relocated(excinfo.value, lambda loc: loc).errors(include_url=False)

    assert moved['ctx'] == original['ctx']
    assert moved['msg'] == original['msg']


def test_error_prefix_writes_the_loc_before_each_line_error() -> None:
    with (
        pytest.raises(sa.specs.ValidationError) as excinfo,
        error_prefix('captures', 2),
    ):
        _CheckedItems(items=[{'nfft': 'x'}, {'nfft': 9}])
    assert error_locs(excinfo) == [
        ('captures', 2, 'items', 0, 'nfft'),
        ('captures', 2, 'items', 1, 'nfft'),
    ]
    assert line_types(excinfo.value) == ['int_parsing', 'spec_check']


@pytest.mark.parametrize(
    'exc_type', [ValueError, TypeError], ids=['ValueError', 'TypeError']
)
def test_error_prefix_wraps_the_validation_exception_types(
    exc_type: type[Exception],
) -> None:
    with pytest.raises(sa.specs.ValidationError) as excinfo, error_prefix('x', 3):
        raise exc_type('too large')
    assert error_locs(excinfo) == [('x', 3)]


def test_error_prefix_passes_through_other_exceptions() -> None:
    with pytest.raises(KeyError), error_prefix('x'):
        raise KeyError('nope')


# %% narrow_analysis_group

THREE_MEASUREMENTS = sa.specs.BuiltinAnalyses.from_dict({
    'iq_waveform': {},
    'power_spectral_density': {'window': 'hann', 'frequency_resolution': 8e3},
    'channel_power_time_series': {'detector_period': 1e-3},
})


def test_enabled_specs_returns_the_set_fields_in_declaration_order() -> None:
    enabled = sa.specs.helpers.enabled_specs(THREE_MEASUREMENTS)
    declared = sa.specs.helpers.field_names(THREE_MEASUREMENTS)
    assert list(enabled) == [name for name in declared if name in enabled]
    assert set(enabled) == {
        'iq_waveform',
        'power_spectral_density',
        'channel_power_time_series',
    }
    for name, spec in enabled.items():
        assert spec is getattr(THREE_MEASUREMENTS, name)


@pytest.mark.parametrize(
    'names',
    [
        ['iq_waveform'],
        ['channel_power_time_series', 'power_spectral_density'],
        [],
    ],
    ids=['one', 'two', 'none'],
)
def test_narrow_analysis_group_keeps_the_named_fields_at_their_values(names):
    narrowed = narrow_analysis_group(THREE_MEASUREMENTS, names)
    assert type(narrowed) is type(THREE_MEASUREMENTS)
    assert set(narrowed.to_dict()) == set(names)
    for name in names:
        assert getattr(narrowed, name) == getattr(THREE_MEASUREMENTS, name)


@pytest.mark.parametrize(
    'names',
    [['iq_waveform', 'spectrogram'], ['bogus']],
    ids=['disabled_field', 'unknown_name'],
)
def test_narrow_analysis_group_rejects_a_name_that_is_not_enabled(
    names: list[str],
) -> None:
    with pytest.raises(KeyError):
        narrow_analysis_group(THREE_MEASUREMENTS, names)
