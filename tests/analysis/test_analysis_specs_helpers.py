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

import msgspec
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
from msgspec import inspect as mi

import striqt.analysis as sa
import striqt.sensor as ss
import striqt.waveform as sw
from striqt.analysis.specs.helpers import (
    Meta,
    SpecValidationError,
    compose,
    convert_dict,
    convert_spec,
    convert_spec_cached,
    field_owners,
    freeze,
    frozendict,
    get_capture_type_attrs,
    infer_coord_info,
    inspect_freeze_depths,
    is_union_origin,
    json_schema,
    lru_cache_on_converted,
    narrow_analysis_group,
    qualname,
    resolve_hint,
    spec_subset,
    subset_of,
    to_analysis_capture,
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

    @JSON_TREE_EXAMPLES
    @given(tree=json_trees(), max_depth=st.integers(min_value=-1, max_value=4))
    def test_depth_converts_only_shallower_levels(self, tree, max_depth):
        result = freeze(tree, max_depth)
        assert listify(result) == listify(tree)
        # any max_depth <= 1 converts only the root and leaves the rest of the tree
        # untouched
        assert has_mutable_below(result) == has_mutable_below(tree, max(max_depth, 1))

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

    @JSON_TREE_EXAMPLES
    @given(tree=json_trees(), max_depth=st.integers(min_value=-1, max_value=4))
    def test_depth_converts_only_shallower_levels(self, tree, max_depth):
        frozen = freeze(tree)
        result = unfreeze(frozen, max_depth)
        assert listify(result) == listify(tree)
        assert has_frozen_below(result) == has_frozen_below(frozen, max(max_depth, 1))


# %% inspect_freeze_depths


class DepthProbe(msgspec.Struct):
    a: dict[str, list[dict[str, int]]]
    b: Annotated[list[int], Meta('b')]
    c: tuple[int, ...]
    d: set[int]
    e: Optional[dict[str, Any]]
    f: tuple[str, float]
    g: Union[int, list[list[int]]]
    hh: int
    i: fractions.Fraction


def test_freeze_depths_count_dict_list_and_tuple_nesting():
    # sets and scalars contribute no depth, and freeze() does not convert sets
    assert inspect_freeze_depths(DepthProbe) == {
        'a': 3,
        'b': 1,
        'c': 1,
        'e': 1,
        'f': 1,
        'g': 2,
    }


def test_freeze_depths_of_real_specs(synthetic_sweep):
    assert inspect_freeze_depths(ss.specs.SingleToneCapture) == {
        'port': 1,
        'adjust_analysis': 1,
        'external_lo_frequency': 1,
    }
    assert inspect_freeze_depths(legacy.CaptureRemap) == {'key': 1, 'lookup': 1}
    assert inspect_freeze_depths(type(synthetic_sweep)) == {
        'captures': 1,
        'loops': 1,
        'adjust_captures': 2,
    }


# %% Meta and get_capture_type_attrs


@pytest.mark.parametrize('units', [None, 'Hz'])
def test_meta_units_key_only_when_given(units):
    meta = Meta('Center frequency', units, gt=0)
    assert meta.description == 'Center frequency'
    assert meta.gt == 0
    expected = {'standard_name': 'Center frequency'}
    if units is not None:
        expected['units'] = units
    assert meta.extra == expected


def test_capture_type_attrs():
    attrs = get_capture_type_attrs(ss.specs.SingleToneCapture)
    assert set(attrs) == set(ss.specs.SingleToneCapture.__struct_fields__)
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
    'hint, bounds, expected',
    [
        (_B, None, float),
        (_U, None, Any),
        (_U, {'_U': int}, int),
        (_B, {'_B': int}, int),
        (Optional[_B], {'_B': str}, str),
    ],
    ids=['bound', 'unbound', 'bounds_arg', 'bounds_over_bound', 'optional'],
)
def test_resolve_hint_replaces_a_typevar(hint, bounds, expected):
    r = resolve_hint(hint, bounds=bounds)
    assert r.members == (expected,)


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


class OwnerBase(msgspec.Struct):
    a: int = 0


class OwnerDerived(OwnerBase):
    b: int = 0
    a: int = 1


def test_field_owners_of_soapy_capture():
    owners = field_owners(ss.specs.SoapyCapture)
    assert owners['duration'] is sa.specs.structs.Capture
    assert owners['port'] is ss.specs.SensorCapture
    assert owners['gain'] is ss.specs.SoapyCapture
    assert list(owners) == list(ss.specs.SoapyCapture.__struct_fields__)


def test_field_owners_keeps_a_redeclared_field_with_its_first_declaring_class():
    assert field_owners(OwnerDerived) == {'a': OwnerBase, 'b': OwnerDerived}


def test_field_owners_is_cached():
    assert field_owners(OwnerDerived) is field_owners(OwnerDerived)


def test_qualname():
    assert qualname(OwnerBase) == f'{__name__}.OwnerBase'
    assert qualname(ss.specs.SoapyCapture) == 'striqt.sensor.specs.SoapyCapture'


# %% json_schema


class SchemaProbe(msgspec.Struct):
    f: fractions.Fraction
    d: frozendict


class SchemaUnknown(msgspec.Struct):
    z: complex


def _properties(schema: dict) -> dict:
    name = schema['$ref'].rsplit('/', 1)[-1]
    return schema['$defs'][name]['properties']


def test_json_schema_custom_types():
    props = _properties(json_schema(SchemaProbe))
    assert props['f'] == {'type': ['string', 'number']}
    assert props['d'] == {'type': 'object'}


def test_json_schema_unknown_type_raises():
    with pytest.raises(TypeError, match='no schema handler'):
        json_schema(SchemaUnknown)


def test_json_schema_of_bound_sweep(synthetic_sweep):
    schema = json_schema(type(synthetic_sweep))
    name = schema['$ref'].rsplit('/', 1)[-1]
    sweep_def = schema['$defs'][name]
    assert sweep_def['properties']['sensor_binding'] == {'enum': [name]}
    assert 'sensor_binding' in sweep_def['required']

    # the schema descriptions are the `Meta` standard names of the capture fields
    capture_ref = sweep_def['properties']['captures']['items']['$ref']
    capture_props = schema['$defs'][capture_ref.rsplit('/', 1)[-1]]['properties']
    capture_attrs = get_capture_type_attrs(ss.specs.SingleToneCapture)
    for name in ('duration', 'port'):
        description = capture_props[name]['description']
        assert description == capture_attrs[name]['standard_name'], name


# %% convert_dict, convert_spec and the encode/decode hooks


def test_convert_dict_lax_floats():
    # loop points arrive as strings from YAML, and strict=False coerces a string to
    # float
    assert convert_dict('1e6', float) == pytest.approx(1e6)


@given(x=st.fractions())
def test_convert_dict_fraction_roundtrip(x):
    assert convert_dict(str(x), fractions.Fraction) == x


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
def test_convert_dict_fraction_snaps_floats(value, expected):
    assert convert_dict(value, fractions.Fraction) == expected


def test_convert_dict_fraction_keeps_strings_and_ints_exact():
    big = fractions.Fraction(1152921504606847, 1152921504606846976)
    assert convert_dict(str(big), fractions.Fraction) == big
    assert convert_dict(1, fractions.Fraction) == fractions.Fraction(1)


class DictField(sa.specs.SpecBase, frozen=True):
    d: dict[str, Any] = msgspec.field(default_factory=dict)


def test_spec_dict_fields_are_frozen_below_the_annotated_depth(construct):
    spec = construct(DictField, d={'a': [1, {'b': 2}]})
    assert isinstance(spec.d, frozendict)
    assert type(spec.d['a']) is tuple
    assert spec.d == {'a': (1, {'b': 2})}
    assert type(spec.d['a'][1]) is frozendict
    hash(spec)


def test_three_deep_adjust_analysis_is_hashable():
    spec = ss.specs.SingleToneCapture(
        port=0, adjust_analysis={'spectrogram': {'window': ['kaiser', 8]}}
    )
    hash(spec)
    assert spec.adjust_analysis['spectrogram']['window'] == ('kaiser', 8)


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
    attrs, value = infer_coord_info(mi.type_info(type_))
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


def test_infer_coord_info_custom_types():
    import pandas as pd

    assert infer_coord_info(mi.type_info(pd.Timestamp))[1] == pd.Timestamp(0)
    # every custom type is presumed to be a timestamp when timestamps are allowed
    fraction = mi.type_info(fractions.Fraction)
    assert infer_coord_info(fraction)[1] == pd.Timestamp(0)
    assert infer_coord_info(fraction, allow_timestamps=False)[1] == fractions.Fraction(
        0
    )


def test_infer_coord_info_rejects_ambiguous_union():
    with pytest.raises(TypeError, match='cannot determine xarray type'):
        infer_coord_info(sa.specs.types.WindowType)


def test_infer_coord_info_rejects_unsupported_types():
    with pytest.raises(TypeError, match='unsupported msgspec field type'):
        infer_coord_info(mi.type_info(list[int]))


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
    capture = sa.specs.AnalysisCapture(duration=1e-3, sample_rate=1e6)
    assert convert_spec_cached(sa.specs.AnalysisCapture, capture) is capture


# %% to_analysis_capture


def test_to_analysis_capture_drops_sensor_only_fields():
    capture = ss.specs.SoapyCapture(
        port=0, center_frequency=3.5e9, gain=10.0, duration=1e-3, sample_rate=1e6
    )
    projected = to_analysis_capture(capture)

    assert type(projected) is sa.specs.AnalysisCapture
    assert set(msgspec.structs.asdict(projected)) == {
        'duration',
        'sample_rate',
        'analysis_bandwidth',
        'center_frequency',
    }
    assert projected.duration == pytest.approx(1e-3)
    assert projected.sample_rate == pytest.approx(1e6)
    assert projected.center_frequency == pytest.approx(3.5e9)


@pytest.mark.parametrize(
    ('capture_kws', 'expected'),
    [
        ({'center_frequency': 3.5e9}, 3.5e9),
        ({'center_frequency': (3.5e9, 3.6e9), 'port': (0, 1)}, (3.5e9, 3.6e9)),
    ],
    ids=['scalar', 'tuple'],
)
def test_to_analysis_capture_preserves_center_frequency(capture_kws, expected):
    kws = {'port': 0, 'gain': 10.0, **capture_kws}
    if isinstance(kws['port'], tuple):
        kws['gain'] = (10.0,) * len(kws['port'])
    capture = ss.specs.SoapyCapture(duration=1e-3, sample_rate=1e6, **kws)

    assert to_analysis_capture(capture).center_frequency == expected


def test_to_analysis_capture_defaults_absent_center_frequency_to_none():
    capture = ss.specs.NoiseCapture(port=0, duration=1e-3, sample_rate=1e6)
    assert not hasattr(capture, 'center_frequency')
    assert to_analysis_capture(capture).center_frequency is None


def test_to_analysis_capture_collapses_fields_the_analysis_layer_ignores():
    """a sweep looping over a sensor-only field maps to one projected capture, so the
    validator cache has one key for the whole loop."""
    kws = {'port': 0, 'center_frequency': 3.5e9, 'duration': 1e-3, 'sample_rate': 1e6}
    low = to_analysis_capture(ss.specs.SoapyCapture(gain=0.0, **kws))
    high = to_analysis_capture(ss.specs.SoapyCapture(gain=30.0, **kws))

    assert low == high
    assert hash(low) == hash(high)


def test_to_analysis_capture_is_idempotent():
    capture = sa.specs.Capture(duration=1e-3, sample_rate=1e6)
    once = to_analysis_capture(capture)
    assert to_analysis_capture(once) == once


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
        (msgspec.ValidationError, r'\$\.x'),
    ],
    ids=['ValueError', 'TypeError', 'ValidationError'],
)
def test_validation_path_wraps_the_validation_exception_types(exc_type, match):
    with pytest.raises(SpecValidationError, match=match), validation_path('.x'):
        raise exc_type('too large')


def test_validation_path_passes_through_other_exceptions():
    with pytest.raises(KeyError), validation_path('.x'):
        raise KeyError('nope')


class _RaisingSpec(sa.specs.SpecBase, frozen=True, kw_only=True):
    nfft: int = 8

    def __post_init__(self):
        super().__post_init__()
        if self.nfft != 8:
            raise SpecValidationError('nfft must be 8', ('.nfft',))


class _RaisingLocatedSpec(sa.specs.SpecBase, frozen=True, kw_only=True):
    nfft: int = 8

    def __post_init__(self):
        super().__post_init__()
        if self.nfft != 8:
            raise SpecValidationError('nfft must be 8', ('.nfft',), ('.captures[3]',))


@pytest.mark.parametrize(
    ('decode', 'expected_locations', 'expected_str'),
    [
        (
            lambda: _RaisingSpec.from_dict({'nfft': 9}),
            (),
            '$.nfft: nfft must be 8',
        ),
        (
            lambda: msgspec.json.decode(b'{"nfft": 9}', type=_RaisingSpec),
            (),
            '$.nfft: nfft must be 8',
        ),
        (
            lambda: _RaisingLocatedSpec.from_dict({'nfft': 9}),
            ('.captures[3]',),
            '$.nfft: nfft must be 8 - at $.captures[3]',
        ),
        (
            lambda: msgspec.json.decode(b'{"nfft": 9}', type=_RaisingLocatedSpec),
            ('.captures[3]',),
            '$.nfft: nfft must be 8 - at $.captures[3]',
        ),
    ],
    ids=['convert', 'json_decode', 'convert_located', 'json_decode_located'],
)
def test_spec_validation_error_survives_msgspec_decoding(
    decode, expected_locations, expected_str
):
    """msgspec re-raises a plain `ValueError` from `__post_init__` as a
    `msgspec.ValidationError`, but a `ValidationError` subclass propagates unchanged.
    The path assembled in `__post_init__` is preserved."""
    with pytest.raises(SpecValidationError) as excinfo:
        decode()

    assert excinfo.value.path == ('.nfft',)
    assert excinfo.value.locations == expected_locations
    assert str(excinfo.value) == expected_str


# %% compose


class _Grid(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    frequency_resolution: float
    window_fill: float = 1.0

    def __post_init__(self) -> None:
        if self.frequency_resolution <= 0:
            raise ValueError('frequency_resolution must be positive')


class _Taper(msgspec.Struct, frozen=True, kw_only=True):
    window: str
    tags: list[str] = msgspec.field(default_factory=list)
    trim_stopband: bool = msgspec.field(default=True, name='trim')


class _TaperAndAperture(_Taper, frozen=True, kw_only=True):
    time_aperture: Optional[float] = None


def test_compose_adds_the_mixin_fields_to_a_subclass_of_the_base():
    cls = compose(_Grid, _Taper)

    assert cls.__mro__[1] is _Grid
    assert not issubclass(cls, _Taper)
    assert cls.__module__ == _Grid.__module__
    assert cls.__struct_fields__ == (
        'frequency_resolution',
        'window_fill',
        'window',
        'tags',
        'trim_stopband',
    )
    expected = {f.name: f for f in msgspec.structs.fields(_Taper)}
    for field in msgspec.structs.fields(cls)[2:]:
        ref = expected[field.name]
        assert (
            field.type,
            field.default,
            field.default_factory,
            field.encode_name,
        ) == (
            ref.type,
            ref.default,
            ref.default_factory,
            ref.encode_name,
        )


def test_composed_struct_decodes_validates_and_runs_the_base_post_init():
    cls = compose(_Grid, _Taper)

    obj = msgspec.json.decode(
        b'{"frequency_resolution": 2, "window": "hann"}', type=cls
    )
    assert obj == cls(frequency_resolution=2.0, window='hann')
    assert (
        obj.tags == [] and obj.tags is not cls(frequency_resolution=1, window='x').tags
    )
    assert msgspec.json.decode(msgspec.json.encode(obj), type=cls) == obj
    assert msgspec.to_builtins(obj)['trim'] is True

    with pytest.raises(msgspec.ValidationError, match=r'\$\.window'):
        msgspec.json.decode(b'{"frequency_resolution": 2, "window": 1}', type=cls)
    with pytest.raises(msgspec.ValidationError, match='unknown field'):
        msgspec.json.decode(
            b'{"frequency_resolution": 2, "window": "hann", "bogus": 1}', type=cls
        )
    with pytest.raises(ValueError, match='must be positive'):
        cls(frequency_resolution=0.0, window='hann')
    with pytest.raises(TypeError):
        cls(2.0, 'hann')
    with pytest.raises(AttributeError):
        obj.window = 'boxcar'


def test_compose_declares_a_field_shared_with_the_base_once():
    first = compose(_Grid, _Taper)
    cls = compose(first, _TaperAndAperture)

    assert cls.__struct_fields__ == first.__struct_fields__ + ('time_aperture',)


@pytest.mark.parametrize(
    'fields',
    [
        [('window_fill', int, 1)],
        [('window_fill', float, 0.5)],
        [('window_fill', float, msgspec.field(default_factory=float))],
    ],
    ids=['type', 'default', 'default_factory'],
)
def test_compose_rejects_a_field_that_differs_from_the_base(fields):
    mixin = msgspec.defstruct('Mixin', fields, frozen=True, kw_only=True)
    with pytest.raises(TypeError, match=r'Mixin\.window_fill differs'):
        compose(_Grid, mixin)


def test_compose_rejects_a_mixin_with_a_method_or_post_init():
    class WithMethod(msgspec.Struct, frozen=True, kw_only=True):
        window: str

        def describe(self) -> str:
            return self.window

    class WithPostInit(msgspec.Struct, frozen=True, kw_only=True):
        window: str

        def __post_init__(self) -> None:
            pass

    with pytest.raises(TypeError, match=r"WithMethod defines \['describe'\]"):
        compose(_Grid, WithMethod)
    with pytest.raises(TypeError, match=r"WithPostInit defines \['__post_init__'\]"):
        compose(_Grid, WithPostInit)


# %% subset_of and spec_subset


class _Base(msgspec.Struct, frozen=True, kw_only=True):
    window: str
    frequency_resolution: float
    trim_stopband: bool = True
    detector_period: float = 1.0


def test_subset_of_accepts_matching_fields_and_records_the_relation():
    @subset_of(_Base, without=('frequency_resolution',), optional=('detector_period',))
    class Block(msgspec.Struct, frozen=True, kw_only=True):
        window: str
        trim_stopband: bool = True
        detector_period: Optional[float] = None

    relation = spec_subset(Block)
    assert relation is not None
    assert relation.base is _Base
    assert relation.without == {'frequency_resolution'}
    assert relation.optional == {'detector_period'}
    assert spec_subset(_Base) is None


@pytest.mark.parametrize(
    'body, match',
    [
        ({'window': (str, msgspec.NODEFAULT)}, r"missing fields \['trim_stopband'\]"),
        (
            {
                'window': (str, msgspec.NODEFAULT),
                'trim_stopband': (bool, True),
                'extra': (int, 0),
            },
            r"unexpected fields \['extra'\]",
        ),
        (
            {'window': (int, msgspec.NODEFAULT), 'trim_stopband': (bool, True)},
            r"'window' type .* differs",
        ),
        (
            {'window': (str, msgspec.NODEFAULT), 'trim_stopband': (bool, False)},
            r"'trim_stopband' default False differs from True",
        ),
    ],
)
def test_subset_of_rejects_a_drifted_block(body, match):
    fields = [(name, type_, default) for name, (type_, default) in body.items()]
    cls = msgspec.defstruct('Block', fields, frozen=True, kw_only=True)
    with pytest.raises(TypeError, match=match):
        subset_of(_Base, without=('frequency_resolution', 'detector_period'))(cls)
    assert spec_subset(cls) is None


def test_subset_of_requires_optional_fields_to_widen_to_none():
    class Block(msgspec.Struct, frozen=True, kw_only=True):
        window: str
        trim_stopband: bool = True
        detector_period: float = 1.0

    with pytest.raises(TypeError, match=r"'detector_period' is not Optional"):
        subset_of(
            _Base, without=('frequency_resolution',), optional=('detector_period',)
        )(Block)


@pytest.mark.parametrize(
    'kws, match',
    [
        ({'without': ('bogus',)}, r"unknown fields \['bogus'\]"),
        (
            {'without': ('detector_period',), 'optional': ('detector_period',)},
            r"outside the subset \['detector_period'\]",
        ),
    ],
)
def test_subset_of_rejects_names_that_do_not_apply(kws, match):
    class Block(msgspec.Struct, frozen=True, kw_only=True):
        window: str
        frequency_resolution: float
        trim_stopband: bool = True

    with pytest.raises(TypeError, match=match):
        subset_of(_Base, **kws)(Block)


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
