"""striqt.analysis.specs.helpers: frozendict, freezing, Meta, conversion hooks,
json_schema, and coordinate inference."""

from __future__ import annotations

import fractions
import pickle
from typing import (
    Annotated,
    Any,
    Literal,
    Optional,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

import numpy as np
import pytest
from analysis_strategies import (
    frozendict_dicts,
    has_frozen_below,
    has_mutable_below,
    json_trees,
    listify,
    scalars,
)
from hypothesis import given, settings, strategies as st
from pydantic import Field, model_validator
from typing_extensions import Self

import striqt.analysis as sa
import striqt.sensor as ss
import striqt.waveform as sw
from striqt.analysis.specs.helpers import (
    Meta,
    SpecValidationError,
    convert,
    convert_spec,
    convert_spec_cached,
    field_owners,
    freeze,
    frozendict,
    get_capture_type_attrs,
    infer_coord_info,
    is_union_origin,
    json_schema,
    lru_cache_on_converted,
    narrow_analysis_group,
    qualname,
    resolve_hint,
    unfreeze,
    validation_path,
)
from striqt.analysis.specs.types import PerPort
from striqt.sensor.lib.actions import legacy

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

    @pytest.mark.parametrize('value', [[1, 2], {'b': 1}], ids=['list', 'dict'])
    def test_unhashable_value_raises(self, value):
        with pytest.raises(TypeError, match='unhashable frozendict entry'):
            hash(frozendict({'a': value}))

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
        with pytest.raises(TypeError, match='unsupported mapping'):
            5 | fb

    def test_inplace_update_is_frozen(self):
        fd = frozendict({'a': 1})
        with pytest.raises(TypeError, match='frozen'):
            fd |= {'b': 2}
        with pytest.raises(TypeError, match='frozen'):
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

    def test_nested_frozendict_is_hashable(self):
        nested = frozendict({'a': frozendict({'b': (1, 2)})})
        assert hash(nested) == hash(frozendict({'a': frozendict({'b': (1, 2)})}))


# %% freeze and unfreeze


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
        assert unfreeze(x) is x

    def test_recurses_into_frozendict(self):
        frozen = freeze({'x': frozendict({'y': [1]})})
        assert frozen['x']['y'] == (1,)
        assert not has_mutable_below(frozen)


class TestUnfreeze:
    @JSON_TREE_EXAMPLES
    @given(tree=json_trees())
    def test_roundtrip(self, tree):
        thawed = unfreeze(freeze(tree))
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


def test_capture_type_attrs():
    attrs = get_capture_type_attrs(ss.specs.SingleToneCapture)
    assert set(attrs) == set(sa.specs.helpers.field_names(ss.specs.SingleToneCapture))
    assert attrs['duration'] == {
        'standard_name': 'Duration of the analysis waveform',
        'units': 's',
    }
    assert attrs['port'] == {'standard_name': 'Input port indices'}
    assert attrs['host_resample'] == {}
    # the Optional[...] alias of a field must reach the attrs
    assert attrs['backend_sample_rate']['units'] == 'S/s'
    assert 'standard_name' in attrs['snr']


def test_capture_type_attrs_of_a_per_port_field_come_from_the_outer_meta():
    """`CenterFrequency` wraps `PerPort[CenterFrequencyScalar]` in a second `Meta`,
    and the attrs of the field are those of that outer `Meta`"""
    attrs = get_capture_type_attrs(ss.specs.SoapyCapture)
    assert attrs['center_frequency'] == {
        'standard_name': 'Center frequency for each port',
        'units': 'Hz',
    }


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


def test_resolve_hint_of_a_literal_keeps_declaration_order():
    hint = Annotated[Literal['left', 'right', 'none'], OUTER]
    (member,) = resolve_hint(hint).members
    assert get_args(member) == ('left', 'right', 'none')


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


def test_resolve_hint_is_frozen():
    r = resolve_hint(float)
    with pytest.raises(AttributeError):
        r.optional = True


@pytest.mark.parametrize(
    'hint, expected',
    [(Union[int, str], True), (Optional[int], True), (list[int], False), (int, False)],
    ids=str,
)
def test_is_union_origin(hint, expected):
    assert is_union_origin(get_origin(hint)) is expected


# %% field_owners and qualname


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


def test_field_owners_is_cached():
    assert field_owners(OwnerDerived) is field_owners(OwnerDerived)


def test_qualname():
    assert qualname(OwnerBase) == f'{__name__}.OwnerBase'
    assert qualname(ss.specs.SoapyCapture) == 'striqt.sensor.specs.SoapyCapture'


# %% json_schema


class SchemaProbe(sa.specs.SpecBase):
    f: sa.specs.types.Fraction
    z: complex


def test_json_schema_custom_types():
    props = json_schema(SchemaProbe)['properties']
    # pydantic 2.14 writes the JSON schema of a fraction field as an `anyOf` with a
    # number member before the string member
    string = props['f'].get('anyOf', [props['f']])[-1]
    assert (string['type'], string['format']) == ('string', 'fraction')
    assert props['z']['type'] == 'string'


def test_json_schema_of_bound_sweep(synthetic_sweep):
    schema = json_schema(type(synthetic_sweep))
    name = schema['title']
    assert schema['properties']['sensor_binding']['const'] == name

    # the schema descriptions are the `Meta` standard names of the capture fields
    capture_ref = schema['properties']['captures']['items']['$ref']
    capture_props = schema['$defs'][capture_ref.rsplit('/', 1)[-1]]['properties']
    capture_attrs = get_capture_type_attrs(ss.specs.SingleToneCapture)
    for name in ('duration', 'port'):
        description = capture_props[name]['description']
        assert description == capture_attrs[name]['standard_name'], name


# %% convert, convert_spec and the encode/decode hooks


def test_convert_lax_floats():
    # loop points arrive as strings from YAML, and strict=False coerces a string to
    # float
    assert convert('1e6', float) == pytest.approx(1e6)


@given(x=st.fractions())
def test_convert_fraction_roundtrip(x):
    assert convert(str(x), sa.specs.types.Fraction) == x


@pytest.mark.parametrize(
    'value, expected',
    [
        (0.001, fractions.Fraction(1, 1000)),
        (1 / 28000, fractions.Fraction(1, 28000)),
        (13 / 28, fractions.Fraction(13, 28)),
        (0.5, fractions.Fraction(1, 2)),
    ],
    ids=['1e-3', '1/28000', '13/28', '1/2'],
)
def test_convert_fraction_snaps_floats(value, expected):
    assert convert(value, sa.specs.types.Fraction) == expected


def test_convert_fraction_keeps_strings_and_ints_exact():
    big = fractions.Fraction(1152921504606847, 1152921504606846976)
    assert convert(str(big), sa.specs.types.Fraction) == big
    assert convert(1, sa.specs.types.Fraction) == fractions.Fraction(1)


class DictField(sa.specs.SpecBase):
    d: dict[str, Any] = Field(default_factory=dict)


def test_spec_dict_fields_are_frozen_below_the_annotated_depth(construct):
    spec = construct(DictField, d={'a': [1, {'b': 2}]})
    assert isinstance(spec.d, frozendict)
    assert type(spec.d['a']) is tuple
    assert spec.d == {'a': (1, {'b': 2})}
    assert type(spec.d['a'][1]) is frozendict
    hash(spec)


class FrozendictField(sa.specs.SpecBase):
    gains: frozendict[str, float] = Field(default_factory=frozendict)
    nested: frozendict[str, frozendict[str, Any]] = frozendict()


def test_a_frozendict_field_converts_the_values_and_is_frozen(construct):
    spec = construct(FrozendictField, gains={'a': '1.5'}, nested={'x': {'y': [1]}})
    assert type(spec.gains) is frozendict
    assert spec.gains == {'a': 1.5}
    assert type(spec.nested['x']) is frozendict
    assert spec.nested['x']['y'] == (1,)
    assert FrozendictField().gains == frozendict()
    assert spec.to_dict() == {'gains': {'a': 1.5}, 'nested': {'x': {'y': (1,)}}}
    assert FrozendictField.from_dict(spec.to_dict()) == spec
    hash(spec)


@pytest.mark.parametrize(
    ('kws', 'path'),
    [
        ({'gains': [1, 2]}, '$.gains'),
        ({'gains': {'a': 'x'}}, '$.gains.a'),
        ({'nested': {'x': 3}}, '$.nested.x'),
        # a key that is not an identifier cannot follow a `.`, so the key is quoted
        ({'gains': {'48b02d17a587': 'x'}}, "$.gains['48b02d17a587']"),
        ({'gains': {'radio-03': 'x'}}, "$.gains['radio-03']"),
        ({'nested': {'0': 3}}, "$.nested['0']"),
        ({'gains': {"it's": 'x'}}, '$.gains["it\'s"]'),
    ],
    ids=[
        'not_a_mapping',
        'bad_value',
        'bad_nested_mapping',
        'key_starts_with_a_digit',
        'key_with_a_hyphen',
        'key_of_digits',
        'key_with_a_quote',
    ],
)
def test_a_frozendict_field_rejects_a_value_at_its_path(construct, kws, path):
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        construct(FrozendictField, **kws)
    assert str(excinfo.value).startswith(path + ': ')


def test_an_unknown_field_that_is_no_identifier_is_named_without_quotes():
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        FrozendictField.from_dict({'radio-03': 1})
    assert excinfo.value.path == ()
    assert '`radio-03`' in excinfo.value.message


def test_convert_spec_downcasts_to_base_capture():
    tone = ss.specs.SingleToneCapture(port=0, frequency_offset=5.0)
    base = convert_spec(tone, ss.specs.SensorCapture)
    assert type(base) is ss.specs.SensorCapture
    assert base.port == 0
    assert not hasattr(base, 'frequency_offset')


def test_to_dict_without_tuple_keys_does_not_mutate():
    remap = legacy.CaptureRemap(key=('a', 'b'), lookup={(1, 2): 'x'})
    encoded = remap.to_dict(allow_tuple_keys=False)
    assert encoded['lookup'] == {'[1,2]': 'x'}
    assert remap.lookup == {(1, 2): 'x'}


def test_to_dict_without_tuple_keys_roundtrips_string_components():
    remap = legacy.CaptureRemap(key=('lo_shift', 'port'), lookup={('none', 0): 1.0})
    encoded = remap.to_dict(allow_tuple_keys=False)
    assert encoded['lookup'] == {'["none",0]': 1.0}
    assert legacy.CaptureRemap.from_dict(encoded) == remap
    assert remap.lookup == {('none', 0): 1.0}


# %% infer_coord_info


@pytest.mark.parametrize(
    'type_, default',
    [(float, 0.0), (bool, False), (int, 0), (str, ''), (dict[str, Any], {})],
)
def test_infer_coord_info_builtins(type_, default):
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


def test_infer_coord_info_rejects_ambiguous_union():
    with pytest.raises(TypeError, match='cannot determine xarray type'):
        infer_coord_info(sa.specs.types.WindowType)


def test_infer_coord_info_rejects_unsupported_types():
    with pytest.raises(TypeError, match='unsupported field type'):
        infer_coord_info(list[int])
    with pytest.raises(TypeError, match='unsupported field type'):
        infer_coord_info(fractions.Fraction)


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
    assert convert_spec_cached(sa.specs.Capture, capture) is capture


def test_convert_spec_cached_drops_sensor_only_fields():
    capture = ss.specs.SoapyCapture(
        port=0, center_frequency=3.5e9, gain=10.0, duration=1e-3, sample_rate=1e6
    )
    projected = convert_spec_cached(sa.specs.Capture, capture)

    assert type(projected) is sa.specs.Capture
    assert set(projected.to_dict()) == {
        'duration',
        'sample_rate',
        'analysis_bandwidth',
    }
    assert projected.duration == pytest.approx(1e-3)
    assert projected.sample_rate == pytest.approx(1e6)


def test_convert_spec_cached_collapses_fields_the_analysis_layer_ignores():
    """a sweep looping over a sensor-only field maps to one projected capture, so the
    validator cache has one key for the whole loop."""
    kws = {'port': 0, 'center_frequency': 3.5e9, 'duration': 1e-3, 'sample_rate': 1e6}
    low = convert_spec_cached(sa.specs.Capture, ss.specs.SoapyCapture(gain=0.0, **kws))
    high = convert_spec_cached(
        sa.specs.Capture, ss.specs.SoapyCapture(gain=30.0, **kws)
    )

    assert low == high
    assert hash(low) == hash(high)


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

    with pytest.raises(TypeError, match='passed by position'):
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


# %% SpecValidationError and validation_path


def derived_without_touching_the_original():
    exc = SpecValidationError('bad value', ('.spectrogram',), ('.captures[0]',))
    exc.at(".loops: {'repeat': 0}")
    exc.prepend('.analysis')
    return exc


LOOPS = ".loops: {'azimuth': 43}"

# (build the error, expected path, expected locations, expected str). `prepend` and
# `at` each add the outermost element last and return a new error.
VALIDATION_ERROR_RENDERINGS = {
    'bare': (lambda: SpecValidationError('bad value'), (), (), 'bad value'),
    'path': (
        lambda: SpecValidationError('bad value', ('.analysis', '.spectrogram')),
        ('.analysis', '.spectrogram'),
        (),
        '$.analysis.spectrogram: bad value',
    ),
    'locations': (
        lambda: SpecValidationError('bad value', (), ('a', 'b')),
        (),
        ('a', 'b'),
        'bad value - at $a on $b',
    ),
    'path_then_locations': (
        lambda: SpecValidationError(
            'bad value', ('.analysis', '.spectrogram'), (LOOPS, '.captures[0]')
        ),
        ('.analysis', '.spectrogram'),
        (LOOPS, '.captures[0]'),
        f'$.analysis.spectrogram: bad value - at ${LOOPS} on $.captures[0]',
    ),
    'at_with_path': (
        lambda: SpecValidationError('bad value', ('.spectrogram',)).at('a', 'b'),
        ('.spectrogram',),
        ('a', 'b'),
        '$.spectrogram: bad value - at $a on $b',
    ),
    'at_without_path': (
        lambda: SpecValidationError('bad value').at('a', 'b'),
        (),
        ('a', 'b'),
        'bad value - at $a on $b',
    ),
    'prepend_outermost_last': (
        lambda: SpecValidationError('bad value', ('.spectrogram',)).prepend(
            '.captures[4]', '.analysis'
        ),
        ('.captures[4]', '.analysis', '.spectrogram'),
        (),
        '$.captures[4].analysis.spectrogram: bad value',
    ),
    'at_outermost_last': (
        lambda: SpecValidationError('bad value').at(LOOPS).at('.captures[0]'),
        (),
        ('.captures[0]', LOOPS),
        f'bad value - at $.captures[0] on ${LOOPS}',
    ),
    'prepend_keeps_locations': (
        lambda: SpecValidationError(
            'bad value', ('.spectrogram',), ('.captures[0]',)
        ).prepend('.analysis'),
        ('.analysis', '.spectrogram'),
        ('.captures[0]',),
        '$.analysis.spectrogram: bad value - at $.captures[0]',
    ),
    'original_unchanged': (
        derived_without_touching_the_original,
        ('.spectrogram',),
        ('.captures[0]',),
        '$.spectrogram: bad value - at $.captures[0]',
    ),
}


@pytest.mark.parametrize(
    'case', list(VALIDATION_ERROR_RENDERINGS), ids=list(VALIDATION_ERROR_RENDERINGS)
)
def test_spec_validation_error_renders_the_path_then_the_locations(case):
    build, path, locations, expected = VALIDATION_ERROR_RENDERINGS[case]
    exc = build()
    assert (exc.path, exc.locations, str(exc)) == (path, locations, expected)


def test_spec_validation_error_at_and_prepend_are_independent():
    """`at` and `prepend` commute, so a validator may interleave the 2 calls while
    unwinding."""
    exc = SpecValidationError('bad value', ('.spectrogram',))
    interleaved = exc.prepend('.analysis').at(".loops: {'repeat': 0}")
    interleaved = interleaved.prepend('.nfft').at('.captures[0]')
    grouped = exc.prepend('.analysis').prepend('.nfft')
    grouped = grouped.at(".loops: {'repeat': 0}").at('.captures[0]')

    assert (interleaved.path, interleaved.locations) == (
        grouped.path,
        grouped.locations,
    )


def test_validation_path_prepends_to_a_spec_validation_error():
    match = r'\$\.captures\[2\]\.nfft'
    with (
        pytest.raises(SpecValidationError, match=match),
        validation_path('.captures[2]'),
    ):
        raise SpecValidationError('too large', ('.nfft',))


@pytest.mark.parametrize(
    'exc_type, match',
    [
        (ValueError, r'\$\.x: too large'),
        (TypeError, r'\$\.x'),
        (sa.specs.ValidationError, r'\$\.x'),
    ],
    ids=['ValueError', 'TypeError', 'ValidationError'],
)
def test_validation_path_wraps_the_validation_exception_types(exc_type, match):
    with pytest.raises(SpecValidationError, match=match), validation_path('.x'):
        raise exc_type('too large')


def test_validation_path_passes_through_other_exceptions():
    with pytest.raises(KeyError), validation_path('.x'):
        raise KeyError('nope')


class _RaisingSpec(sa.specs.SpecBase):
    nfft: int = 8

    @model_validator(mode='after')
    def _validate_raising_spec(self) -> Self:
        if self.nfft != 8:
            raise SpecValidationError('nfft must be 8', ('.nfft',))
        return self


class _RaisingLocatedSpec(sa.specs.SpecBase):
    nfft: int = 8

    @model_validator(mode='after')
    def _validate_raising_located_spec(self) -> Self:
        if self.nfft != 8:
            raise SpecValidationError('nfft must be 8', ('.nfft',), ('.captures[3]',))
        return self


@pytest.mark.parametrize(
    ('decode', 'expected_locations', 'expected_str'),
    [
        (
            lambda: _RaisingSpec.from_dict({'nfft': 9}),
            (),
            '$.nfft: nfft must be 8',
        ),
        (
            lambda: sa.specs.helpers.convert({'nfft': 9}, _RaisingSpec),
            (),
            '$.nfft: nfft must be 8',
        ),
        (
            lambda: _RaisingLocatedSpec.from_dict({'nfft': 9}),
            ('.captures[3]',),
            '$.nfft: nfft must be 8 - at $.captures[3]',
        ),
        (
            lambda: sa.specs.helpers.convert({'nfft': 9}, _RaisingLocatedSpec),
            ('.captures[3]',),
            '$.nfft: nfft must be 8 - at $.captures[3]',
        ),
    ],
    ids=['from_dict', 'convert', 'from_dict_located', 'convert_located'],
)
def test_spec_validation_error_survives_pydantic_validation(
    decode, expected_locations, expected_str
):
    """pydantic wraps a `SpecValidationError` raised by a validator in its own error.
    `from_pydantic` restores the path and the locations assembled by the validator."""
    with pytest.raises(SpecValidationError) as excinfo:
        decode()

    assert excinfo.value.path == ('.nfft',)
    assert excinfo.value.locations == expected_locations
    assert str(excinfo.value) == expected_str


# %% spec classes with 2 bases that declare fields


class _Grid(sa.specs.SpecBase):
    frequency_resolution: float
    fractional_overlap: sa.specs.types.Fraction = fractions.Fraction(0)

    @model_validator(mode='after')
    def _check_grid(self) -> Self:
        if self.frequency_resolution <= 0:
            raise ValueError('frequency_resolution must be positive')
        return self


class _Taper(sa.specs.SpecBase):
    window: str = 'hann'
    trim: bool = True


class _Spectrum(_Taper, _Grid):
    pass


def test_a_class_with_2_field_bases_has_the_fields_of_both_base_first():
    assert sa.specs.helpers.field_names(_Spectrum) == (
        'frequency_resolution',
        'fractional_overlap',
        'window',
        'trim',
    )
    spec = _Spectrum(frequency_resolution=2, window='hamming')
    assert isinstance(spec, _Grid) and isinstance(spec, _Taper)
    assert _Spectrum.from_dict(spec.to_dict()) == spec
    assert field_owners(_Spectrum)['window'] is _Taper


def test_a_class_with_2_field_bases_runs_the_validators_of_each_base(construct):
    with pytest.raises(sa.specs.ValidationError, match='must be positive'):
        construct(_Spectrum, frequency_resolution=-1)
    with pytest.raises(sa.specs.ValidationError, match='bogus'):
        construct(_Spectrum, frequency_resolution=1, bogus=1)


# %% narrow_analysis_group

THREE_MEASUREMENTS = sa.specs.BuiltinAnalyses.from_dict({
    'iq_waveform': {},
    'power_spectral_density': {'window': 'hann', 'frequency_resolution': 8e3},
    'channel_power_time_series': {'detector_period': 1e-3},
})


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
    'names, match',
    [
        (['iq_waveform', 'spectrogram'], r"\['spectrogram'\]"),
        (['bogus'], r"\['bogus'\]"),
    ],
    ids=['disabled_field', 'unknown_name'],
)
def test_narrow_analysis_group_rejects_a_name_that_is_not_enabled(names, match):
    with pytest.raises(KeyError, match=match):
        narrow_analysis_group(THREE_MEASUREMENTS, names)


# %% pointers_of


@pytest.mark.parametrize(
    ('path', 'pointer'),
    [
        ('.captures[0].gain', '/captures/0/gain'),
        ('.loops[2]', '/loops/2'),
        (".loops: {'repeat': 0, 'snr': 60.0}", '/loops'),
        ('', ''),
        (
            ".site_captures['48b02d17a587'][0].gain",
            '/site_captures/48b02d17a587/0/gain',
        ),
        (".site_captures['radio-03']", '/site_captures/radio-03'),
        # RFC 6901 section 3: `~` is written `~0` and `/` is written `~1`
        (".paths['a/b~c'][1]", '/paths/a~1b~0c/1'),
        ('.d["it\'s"].x', "/d/it's/x"),
        (".d['a\\'b']", "/d/a'b"),
        (".d['unterminated[0]", '/d'),
    ],
)
def test_json_pointer_of_path_reads_the_leading_tokens(path, pointer):
    assert sa.specs.helpers.json_pointer_of_path(path) == pointer


def test_pointers_of_a_spec_validation_error():
    error = sa.specs.helpers.SpecValidationError(
        'too long', ('.analysis', '.spectrogram'), ('.captures[0]', ".loops: {'a': 1}")
    )
    assert sa.specs.helpers.pointers_of(error) == (
        '/analysis/spectrogram',
        ['/captures/0', '/loops'],
    )


@pytest.mark.parametrize(
    'key', ['48b02d17a587', 'radio-03', 'radio', 'a/b~c', "it's", '0', 'a b', '']
)
def test_the_pointer_of_a_failure_under_a_mapping_key_ends_with_the_key(key):
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        FrozendictField.from_dict({'gains': {key: 'x'}})
    path, _ = sa.specs.helpers.pointers_of(excinfo.value)
    escaped = key.replace('~', '~0').replace('/', '~1')
    assert path == f'/gains/{escaped}'
