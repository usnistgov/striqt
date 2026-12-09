"""tests of `LegacySweep` and `LegacyManualYFactorCalibration`.

The site-shaped cases use the extension binding in ``sweeps/src/extensions.py`` and
the override files in ``sweeps/sites*``.
"""

from __future__ import annotations

import json
import math
import re
from types import ModuleType
from typing import Any, Callable

import msgspec
import pytest
from conftest import raises_on_both_paths
from hypothesis import given, strategies as st
from site_strategies import (
    ANTENNA_MODELS,
    OTHER_ID,
    RADIO_ID,
    SITE_ADJUST,
    SiteSweepCls,
    SurveyCaptureCls,
    make_site_capture,
    make_site_capture_kws,
    make_site_sweep,
)
from sweep_strategies import (
    RESOLUTION_MSG,
    SPG,
    CalSweepCls,
    PlanCls,
    SweepCls,
    cellular_sweep_cls,
    make_calibration_sweep_kws,
    make_capture,
    make_capture_kws,
    make_cellular_sweep_kws,
    make_sweep,
    make_sweep_kws,
    quick_binding,
)

import striqt.sensor as ss
from striqt.analysis.specs.helpers import frozendict
from striqt.sensor.lib.actions import legacy
from striqt.sensor.specs import frontend

S = ss.specs.sequencing
Remap = legacy.CaptureRemap
TONE = ss.bindings.single_tone

key_pairs = st.tuples(
    st.integers(min_value=-100, max_value=100),
    st.integers(min_value=-100, max_value=100),
)


def shiftable_capture(**kws):
    return make_capture(analysis_bandwidth=0.5e6, **kws)


def first_site_capture(sweep, source_id, **capture_kws):
    if capture_kws:
        sweep = sweep.replace(captures=(make_site_capture(**capture_kws),))
    return S.loop_captures(sweep, source_id=source_id)[0]


# %% CaptureRemap


class TestCaptureRemap:
    def test_multi_key_tuple_keys_pass_through(self):
        remap = Remap(key=('a', 'b'), lookup={(1, 2): 5})
        assert remap.lookup == {(1, 2): 5}

    @given(keys=st.lists(key_pairs, unique=True, max_size=6))
    def test_multi_key_roundtrip(self, construct, keys):
        lookup = {json.dumps(list(k)): i for i, k in enumerate(keys)}
        remap = construct(Remap, key=('a', 'b'), lookup=lookup)
        assert isinstance(remap.lookup, frozendict)
        assert remap.lookup == {k: i for i, k in enumerate(keys)}
        hash(remap)

    @pytest.mark.parametrize('key', ['a', ('a',)])
    def test_single_field_key_leaves_string_keys(self, construct, key):
        remap = construct(Remap, key=key, lookup={'[1]': 5})
        assert remap.lookup == {'[1]': 5}

    @pytest.mark.xfail(
        strict=True,
        reason=(
            'CaptureRemap.__post_init__ leaks msgspec.DecodeError/TypeError from '
            'json.decode instead of a ValidationError naming the lookup key'
        ),
    )
    @pytest.mark.parametrize('lookup', [{'foo': 5}, {1: 5}], ids=['text', 'int'])
    def test_multi_key_undecodable_key_is_a_validation_error(self, lookup):
        with pytest.raises(msgspec.ValidationError, match='lookup'):
            Remap(key=('a', 'b'), lookup=lookup)

    def test_nested_lookup_values_are_frozen(self, construct):
        remap = construct(Remap, key='a', lookup={'x': [1, 2]})
        assert remap.lookup == frozendict({'x': (1, 2)})

    def test_replace_reconverts_keys(self):
        remap = Remap(key=('a', 'b'), lookup={(1, 2): 5})
        assert remap.replace(lookup={'[3, 4]': 1}).lookup == {(3, 4): 1}


# %% LegacySweep, LegacyManualYFactorCalibration


class TestSweepAdjustCaptures:
    def test_lookup_keys_are_converted_before_freezing(self, construct):
        remap = Remap(key='frequency_offset', lookup={'1': 2.0})
        adjust = {'defaults': {'snr': remap}}
        sweep = construct(SweepCls, **make_sweep_kws(adjust_captures=adjust))
        assert isinstance(sweep.adjust_captures, frozendict)
        lookup = sweep.adjust_captures['defaults']['snr'].lookup
        assert lookup == {1.0: 2.0}
        assert isinstance(next(iter(lookup)), float)

    @pytest.mark.parametrize(
        'adjust, match',
        [
            (
                {'zz': {'snr': 1.0}},
                re.escape("$.adjust_captures['zz']"),
            ),
            (
                {'defaults': {'duration': 1.0}},
                re.escape('Object contains reserved capture field `duration`'),
            ),
            (
                {'defaults': {'port': 3}},
                re.escape('Object contains reserved capture field `port`'),
            ),
            (
                {'defaults': ['snr', 1.0]},
                # msgspec writes the path after the message, and SpecValidationError
                # writes the path before the message
                r'(?s)Expected `object`.*adjust_captures\[|adjust_captures\[.*Expected `object`',
            ),
        ],
        ids=[
            'unknown source id',
            'reserved field',
            'reserved port',
            'per-source list not mapping',
        ],
    )
    def test_invalid_adjustments_rejected(self, adjust, match):
        kws = make_sweep_kws(adjust_captures=adjust)
        raises_on_both_paths(SweepCls, msgspec.ValidationError, match, **kws)


def test_adjust_captures_section_is_opaque_and_read_only() -> None:
    section = {s.name: s for s in frontend.spec_schema(legacy.LegacySweep).sections}
    assert section['adjust_captures'].kind == 'opaque'
    assert section['adjust_captures'].read_only


@pytest.mark.parametrize(
    'spec_type, runner',
    [
        (legacy.LegacySweep, ss.lib.actions.SweepRunner),
        (legacy.LegacyManualYFactorCalibration, ss.lib.actions.ManualYFactorRunner),
    ],
    ids=['sweep', 'calibration'],
)
def test_action_registry_resolves_the_runner_of_the_base_action(
    spec_type: type, runner: type
) -> None:
    assert ss.lib.actions.registry.lookup(spec_type) is runner


def test_empty_adjust_captures_has_no_capture_adjuster() -> None:
    assert make_sweep(captures=(make_capture(),)).capture_adjuster() is None


FIXED_LO_SHIFT = {'defaults': {'lo_shift': 'left'}}


def test_unbound_sweep_rejects_adjust_captures() -> None:
    with pytest.raises(TypeError, match='adjust_captures'):
        ss.specs.Sweep(**make_sweep_kws(adjust_captures=FIXED_LO_SHIFT))


WITHOUT_THE_BLOCK: dict[str, tuple[type, dict[str, Any]]] = {
    'capture_plan': (PlanCls, make_sweep_kws()),
    'explicit_sweep_action': (quick_binding().sensor.sweep_spec_cls, make_sweep_kws()),
    'cellular': (cellular_sweep_cls(), make_cellular_sweep_kws()),
}


@pytest.mark.parametrize('case', list(WITHOUT_THE_BLOCK), ids=list(WITHOUT_THE_BLOCK))
def test_a_class_bound_from_another_action_rejects_adjust_captures(case: str) -> None:
    cls, kws = WITHOUT_THE_BLOCK[case]
    assert cls(**kws)
    raises_on_both_paths(
        cls, TypeError, 'adjust_captures', **kws, adjust_captures=FIXED_LO_SHIFT
    )


def tone_schema(**kws: Any) -> ss.bindings.Schema:
    return ss.bindings.Schema(
        source=TONE.schema.source,
        init_like=TONE.schema.source,
        capture=TONE.schema.capture,
        arm_like=TONE.schema.capture,
        peripherals=TONE.schema.peripherals,
        **kws,
    )


def test_a_schema_without_an_action_binds_a_sweep_that_applies_adjust_captures(
    isolated_bindings: ModuleType,
) -> None:
    ctrl_cls = ss.bindings.bind_sensor(
        'default_action_test', TONE.sensor, tone_schema(), register=False
    )
    kws = make_sweep_kws(
        captures=(shiftable_capture(),), adjust_captures=FIXED_LO_SHIFT
    )
    sweep = ctrl_cls.sensor.sweep_spec_cls(**kws)
    assert [c.lo_shift for c in S.loop_captures(sweep)] == ['left']


def test_an_explicit_sweep_action_binds_a_class_without_the_field(
    isolated_bindings: ModuleType,
) -> None:
    ctrl_cls = ss.bindings.bind_sensor(
        'explicit_action_test',
        TONE.sensor,
        tone_schema(action=ss.specs.Sweep),
        register=False,
    )
    sweep_cls = ctrl_cls.sensor.sweep_spec_cls
    assert not issubclass(sweep_cls, legacy.LegacySweep)
    assert 'adjust_captures' not in sweep_cls.__struct_fields__


def deprecated_helper_calibration() -> type:
    with pytest.warns(DeprecationWarning):
        ctrl_cls = ss.lib.bindings.bind_manual_yfactor_calibration(
            'helper_cal_test', ss.bindings.air7101b
        )
    return ctrl_cls.sensor.sweep_spec_cls


@pytest.mark.parametrize(
    'get_cls',
    [deprecated_helper_calibration, lambda: CalSweepCls],
    ids=['bind_manual_yfactor_calibration', 'air7101b_calibration'],
)
def test_calibration_binding_decodes_adjust_captures_for_the_sweep_of_its_runner(
    isolated_bindings: ModuleType, get_cls: Callable[[], type]
) -> None:
    cls = get_cls()
    tree = cls(**make_calibration_sweep_kws()).to_dict()
    remap = {'key': 'center_frequency', 'lookup': {'1e9': -10}}
    tree['adjust_captures'] = {'defaults': {'gain': remap}}
    spec = cls.from_dict(tree)
    sweep = ss.lib.actions.ManualYFactorRunner(spec).sweep
    assert sweep.adjust_captures == spec.adjust_captures
    assert {c.gain for c in S.loop_captures(sweep)} == {-10}


# %% remap_key_fields


def test_remap_key_fields_name_the_field_driven_by_a_key():
    remap = Remap(key='frequency_offset', lookup={100.0: 1.0}, default=-1.0)
    sweep = make_sweep(
        captures=(make_capture(frequency_offset=100.0),),
        adjust_captures={'defaults': {'snr': remap}},
    )
    for source_id in (None, 'ab12'):
        assert legacy.remap_key_fields(sweep, source_id) == {'frequency_offset': 'snr'}


# %% adjust_captures

SNR_BY_OFFSET = {'100': 1.0, '200': 2.0}
DEFAULT_SNR = Remap(key='frequency_offset', lookup=SNR_BY_OFFSET, default=-1.0)
AB12_SNR = Remap(key='frequency_offset', lookup={100: 11.0})
ADJUST = {
    'defaults': {'lo_shift': 'left', 'snr': DEFAULT_SNR},
    'ab12': {'snr': AB12_SNR, 'lo_shift': 'right'},
}
MODEL_FROM_NAME = Remap(key='antenna_name', lookup=ANTENNA_MODELS)
NAME_FROM_PORT = Remap(key='port', lookup={0: 'Omni'})


def test_adjust_captures_missing_required_source_lookup_raises():
    adjust = {'ab12': {'snr': Remap(key='frequency_offset', lookup={100: 1.0})}}
    spec = make_sweep(adjust_captures=adjust).adjust_captures
    match = re.escape(
        "$.adjust_captures['ab12'].snr.lookup: Object missing a lookup entry for key"
    )
    with pytest.raises(msgspec.ValidationError, match=match):
        legacy.adjust_captures(make_capture_kws(frequency_offset=300.0), spec, 'ab12')


@pytest.mark.xfail(
    strict=True,
    reason='do_lookup returns UNSET for a required defaults remap without a default, '
    'so the field is silently omitted; the required/not-required branches are inverted',
)
def test_adjust_captures_missing_required_default_lookup_raises():
    adjust = {'defaults': {'snr': Remap(key='frequency_offset', lookup={100: 1.0})}}
    spec = make_sweep(adjust_captures=adjust).adjust_captures
    with pytest.raises(
        msgspec.ValidationError, match='Object missing a lookup entry for key'
    ):
        legacy.adjust_captures(make_capture_kws(frequency_offset=300.0), spec, None)


SCALAR_HIT = {'frequency_offset': 100.0}
SCALAR_MISS = {'frequency_offset': 300.0}
PER_PORT = {'port': (0, 1), 'frequency_offset': (100.0, 200.0)}

REMAP_CASES = {
    'optional_scalar_hit': (
        {'lookup': {100: 1.0}, 'required': False},
        SCALAR_HIT,
        {'snr': 1.0},
    ),
    'optional_scalar_miss': (
        {'lookup': {100: 1.0}, 'required': False},
        SCALAR_MISS,
        {},
    ),
    'per_port_hits': ({'lookup': {100: 5.0, 200: 6.0}}, PER_PORT, {'snr': (5.0, 6.0)}),
    'per_port_miss_default': (
        {'lookup': {100: 5.0}, 'default': 0.0},
        PER_PORT,
        {'snr': (5.0, 0.0)},
    ),
    'per_port_miss_optional': ({'lookup': {100: 5.0}, 'required': False}, PER_PORT, {}),
}


@pytest.mark.parametrize('case', list(REMAP_CASES), ids=list(REMAP_CASES))
def test_adjust_captures_remap(case):
    remap_kws, capture_kws, expected = REMAP_CASES[case]
    remap = Remap(key='frequency_offset', **remap_kws)
    spec = make_sweep(adjust_captures={'defaults': {'snr': remap}}).adjust_captures
    capture = make_capture_kws(**capture_kws)
    assert legacy.adjust_captures(capture, spec, None) == expected


def test_adjust_captures_multi_field_key():
    remap = Remap(key=('frequency_offset', 'lo_shift'), lookup={'[100.0, "none"]': 7.0})
    spec = make_sweep(adjust_captures={'defaults': {'snr': remap}}).adjust_captures
    assert (100.0, 'none') in spec['defaults']['snr'].lookup
    capture = make_capture_kws(frequency_offset=100.0, lo_shift='none')
    assert legacy.adjust_captures(capture, spec, None) == {'snr': 7.0}


def test_adjust_captures_requires_a_mapping():
    spec = make_sweep(adjust_captures=ADJUST).adjust_captures
    match = 'Expected `capture` as a mapping, got `SingleToneCapture`'
    with pytest.raises(TypeError, match=re.escape(match)):
        legacy.adjust_captures(make_capture(), spec, None)


# %% adjust_captures: site override files on the extension binding


def test_yaml_and_direct_adjustments_agree(site_sweep):
    direct = make_site_sweep(adjust_captures=SITE_ADJUST)
    assert site_sweep.adjust_captures == direct.adjust_captures


def test_builtin_binding_rejects_site_fields():
    match = re.escape("$.adjust_captures['defaults']") + '.*`channel_name`'
    with pytest.raises(msgspec.ValidationError, match=match):
        make_sweep(adjust_captures={'defaults': {'channel_name': 'x'}})


def test_source_block_chains_through_defaults(site_sweep):
    c = first_site_capture(site_sweep, RADIO_ID, port=(0, 1))
    assert c.radio_name == 'radio02'
    assert c.site_name == 'WAPA-north'
    assert c.antenna_name == ('Omni', '1x32')
    assert c.antenna_polarization == ('Vertical', 'Linear +45')
    assert c.antenna_model == ('OmniModel', 'PanelModel')
    assert c.antenna_index == (0, 1)
    assert c.channel_name == '3750 MHz'
    assert c.gain == 0
    assert c.mast_height == pytest.approx(1.7)
    assert c.azimuth_offset == 150


def test_source_override_of_a_defaults_alias_keeps_its_evaluation_position():
    adjust = {
        'defaults': {'antenna_name': 'Unspecified', 'antenna_model': MODEL_FROM_NAME},
        RADIO_ID: {'antenna_model': MODEL_FROM_NAME, 'antenna_name': NAME_FROM_PORT},
    }
    sweep = make_site_sweep(adjust_captures=adjust)
    assert first_site_capture(sweep, RADIO_ID).antenna_model == 'OmniModel'


def test_scalar_miss_returns_the_null_default(site_sweep):
    c = first_site_capture(site_sweep, RADIO_ID, center_frequency=3960e6)
    assert c.channel_name is None


def test_nan_string_fixed_value_becomes_float_nan(site_survey_sweep):
    c = S.loop_captures(site_survey_sweep, source_id=RADIO_ID, limit=1)[0]
    assert isinstance(c, SurveyCaptureCls)
    assert math.isnan(c.tx1_power)
    assert c.test_case == 3


def test_per_port_miss_uses_the_default(site_sweep):
    capture = make_site_capture_kws(port=(0, 1), center_frequency=(7350e6, 7350e6))
    result = legacy.adjust_captures(capture, site_sweep.adjust_captures, RADIO_ID)
    assert result['channel_name'] == (None, None)


@pytest.mark.parametrize(
    'center_frequency, gain', [(3750e6, 0), (3900e6, -10)], ids=['hit', 'miss']
)
def test_single_element_tuple_key_remap_is_optional(site_sweep, center_frequency, gain):
    c = first_site_capture(site_sweep, OTHER_ID, center_frequency=center_frequency)
    assert c.gain == gain


def test_multi_field_key_with_per_port_values(site_sweep):
    c = first_site_capture(site_sweep, OTHER_ID, port=(0, 1), switch_input=1)
    assert c.antenna_index == (2, 3)


@pytest.mark.xfail(
    strict=True,
    reason='_convert_label_lookup_keys prunes remaps keyed on unknown fields with a '
    '`continue` that precedes the intended raise',
)
@pytest.mark.parametrize(
    'key, lookup_key',
    [('centre_frequency', 1.0), (('centre_frequency', 'port'), (1.0, 0))],
    ids=['scalar_key', 'tuple_key'],
)
def test_remap_keyed_on_an_unknown_field_is_rejected(key, lookup_key):
    remap = Remap(key=key, lookup={lookup_key: 'x'})
    with pytest.raises(msgspec.ValidationError, match='centre_frequency'):
        make_site_sweep(adjust_captures={'defaults': {'channel_name': remap}})


@pytest.mark.xfail(
    strict=True,
    raises=msgspec.ValidationError,
    reason='after a fixed value or remap is processed its lookup type is forced to '
    'str, so remaps keyed on numeric aliases reject numeric lookup keys',
)
def test_remap_keyed_on_a_fixed_numeric_alias_accepts_numeric_keys():
    index_from_switch = Remap(key='switch_input', lookup={1: 7})
    adjust = {'defaults': {'switch_input': 1, 'antenna_index': index_from_switch}}
    sweep = make_site_sweep(adjust_captures=adjust)
    assert first_site_capture(sweep, None).antenna_index == 7


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason='remaps are evaluated in declaration order, so a remap keyed on an alias '
    'declared after it sees the unadjusted capture value and is silently omitted',
)
def test_chained_remap_declared_before_its_key_resolves():
    adjust = {
        'defaults': {'antenna_model': MODEL_FROM_NAME, 'antenna_name': NAME_FROM_PORT}
    }
    sweep = make_site_sweep(adjust_captures=adjust)
    result = legacy.adjust_captures(
        make_site_capture_kws(), sweep.adjust_captures, None
    )
    assert result.get('antenna_model') == 'OmniModel'


def test_empty_string_source_key_is_valid_hex():
    sweep = make_site_sweep(adjust_captures={'': {'radio_name': 'anon'}})
    result = legacy.adjust_captures(make_site_capture_kws(), sweep.adjust_captures, '')
    assert result == {'radio_name': 'anon'}


# %% RemapAdjuster: adjust_captures in loop_captures, validate_sweep, and get_path_fields


def test_adjustments_apply_before_loops_take_priority():
    loops = (ss.specs.List(field='lo_shift', values=('right',)),)
    adjust = {'defaults': {'lo_shift': 'left'}}
    sweep = make_sweep(
        captures=(shiftable_capture(),), loops=loops, adjust_captures=adjust
    )
    assert S.loop_captures(sweep)[0].lo_shift == 'right'
    assert S.loop_captures(sweep.replace(loops=()))[0].lo_shift == 'left'


def test_source_specific_adjustments_in_loop_captures():
    captures = tuple(
        shiftable_capture(frequency_offset=fo) for fo in (100.0, 200.0, 300.0)
    )
    sweep = make_sweep(captures=captures, adjust_captures=ADJUST)

    def summary(source_id):
        result = S.loop_captures(sweep, source_id)
        return [(c.frequency_offset, c.snr, c.lo_shift) for c in result]

    assert summary('ab12') == [
        (100.0, 11.0, 'right'),
        (200.0, -1.0, 'right'),
        (300.0, -1.0, 'right'),
    ]
    assert summary(None) == [
        (100.0, 1.0, 'left'),
        (200.0, 2.0, 'left'),
        (300.0, -1.0, 'left'),
    ]


def test_site_adjustments_apply_to_calibration_points(site_calibration_sweep):
    sweep = ss.lib.actions.ManualYFactorRunner(site_calibration_sweep).sweep
    captures = S.loop_captures(sweep, source_id=RADIO_ID)
    assert {c.radio_name for c in captures} == {'radio02'}
    assert {c.site_name for c in captures} == {'WAPA-north'}
    assert {c.channel_name for c in captures} == {
        '3750 MHz',
        '3830 MHz',
        '3900 MHz',
        None,
    }


@pytest.mark.parametrize(
    'values', [[3750e6, 3900e6], ['3750e6', '3900e6']], ids=['numbers', 'yaml_strings']
)
def test_remaps_see_loop_values_as_the_field_type(site_sweep, values):
    loops = [{'kind': 'list', 'field': 'center_frequency', 'values': values}]
    sweep = SiteSweepCls.from_dict({**site_sweep.to_dict(), 'loops': loops})
    captures = S.loop_captures(sweep, source_id=RADIO_ID)
    assert [c.channel_name for c in captures] == ['3750 MHz', '3900 MHz']


BAD_RESOLUTION = Remap(
    key='frequency_offset',
    lookup={0.0: {'frequency_resolution': 1e4}, 1e5: {'frequency_resolution': 3e4}},
)


def test_validate_sweep_reports_a_per_source_override():
    sweep = make_sweep(
        captures=(make_capture(),),
        loops=(ss.specs.List(field='frequency_offset', values=(0.0, 1e5)),),
        adjust_captures={'ab12': {'adjust_analysis': BAD_RESOLUTION}},
        analysis=SPG,
    )

    assert ss.specs.action.validate_sweep(sweep) is None

    with pytest.raises(msgspec.ValidationError) as excinfo:
        ss.specs.action.validate_sweep(sweep, 'ab12')

    message = str(excinfo.value)
    assert RESOLUTION_MSG in message
    assert "$.loops: {'frequency_offset': 100000.0} on $.captures[0]" in message


def test_path_fields_include_fixed_adjustments_only():
    remap = Remap(key='frequency_offset', lookup={100: 1.0})
    sweep = make_sweep(adjust_captures={'defaults': {'lo_shift': 'left', 'snr': remap}})
    fields = ss.specs.paths.get_path_fields(sweep, source_id='abcd')
    assert fields['lo_shift'] == 'left'
    assert 'snr' not in fields


def test_path_fields_only_string_fixed_values_from_site_files(site_sweep):
    fields = ss.specs.paths.get_path_fields(site_sweep, source_id=RADIO_ID)
    assert fields['radio_name'] == 'radio02'
    assert fields['site_name'] == 'WAPA-north'
    assert not {'gain', 'mast_height', 'azimuth_offset'} & set(fields)
    assert 'mast_height' not in ss.specs.paths.get_path_fields(
        site_sweep, source_id=OTHER_ID
    )


# %% list_capture_adjustments


def test_list_capture_adjustments_by_source():
    loops = (ss.specs.List(field='frequency_offset', values=(100, 200, 300)),)
    sweep = make_sweep(
        captures=(shiftable_capture(),), loops=loops, adjust_captures=ADJUST
    )
    assert legacy.list_capture_adjustments(sweep, 'ffff') == {
        'lo_shift': ('left',),
        'snr': (1.0, 2.0, -1.0),
    }
    assert legacy.list_capture_adjustments(sweep, 'ab12') == {
        'lo_shift': ('right',),
        'snr': (11.0, -1.0),
    }


def test_list_capture_adjustments_empty():
    sweep = make_sweep(captures=(make_capture(),))
    assert legacy.list_capture_adjustments(sweep, 'ffff') == {}


def test_list_capture_adjustments_of_the_synthetic_sweep(synthetic_sweep):
    listed = legacy.list_capture_adjustments(synthetic_sweep, 'ffff')
    assert set(listed) == {'frequency_offset'}
    assert {float(v) for v in listed['frequency_offset']} == {-1e6, 1e6}


@pytest.mark.parametrize(
    'offsets, expected',
    [
        ((100.0,), (1.0,)),
        ((300.0, 100.0, 300.0, 200.0), (-1.0, 1.0, 2.0)),
        ((200.0, 100.0, 200.0, 100.0), (2.0, 1.0)),
    ],
    ids=['single', 'miss_first', 'repeated_pairs'],
)
def test_list_capture_adjustments_are_unique_in_first_seen_order(offsets, expected):
    loops = (ss.specs.List(field='frequency_offset', values=offsets),)
    sweep = make_sweep(
        captures=(shiftable_capture(),), loops=loops, adjust_captures=ADJUST
    )
    assert legacy.list_capture_adjustments(sweep, 'ffff')['snr'] == expected


def test_list_capture_adjustments_for_a_radio(site_sweep):
    listed = legacy.list_capture_adjustments(site_sweep, RADIO_ID)
    assert listed['radio_name'] == ('radio02',)
    assert listed['antenna_name'] == (('Omni', '1x32'),)
    assert listed['channel_name'] == ('3750 MHz',)


HOST_RESAMPLE_LOOP = ss.specs.List(field='host_resample', values=(True, False))


@pytest.mark.parametrize(
    'adjust, source_id',
    [
        ({'defaults': {'host_resample': False}}, 'ffff'),
        ({'ab12': {'host_resample': False}}, 'ab12'),
    ],
    ids=['defaults', 'source_block'],
)
def test_list_capture_adjustments_of_a_looped_field_lists_the_loop_values(
    adjust, source_id
):
    sweep = make_sweep(
        captures=(make_capture(),), loops=(HOST_RESAMPLE_LOOP,), adjust_captures=adjust
    )
    listed = legacy.list_capture_adjustments(sweep, source_id)
    assert listed == {'host_resample': HOST_RESAMPLE_LOOP.values}
    produced = (c.host_resample for c in S.loop_captures(sweep, source_id=source_id))
    assert listed['host_resample'] == tuple(dict.fromkeys(produced))


def test_list_capture_adjustments_of_unlooped_fields_beside_a_looped_one():
    offsets = (200.0, 100.0, 300.0)
    loops = (
        HOST_RESAMPLE_LOOP,
        ss.specs.List(field='frequency_offset', values=offsets),
    )
    adjust = {
        'defaults': {'lo_shift': 'none', 'snr': DEFAULT_SNR, 'host_resample': False}
    }
    sweep = make_sweep(captures=(make_capture(),), loops=loops, adjust_captures=adjust)
    snr_over_loop = (
        SNR_BY_OFFSET.get(f'{o:.0f}', DEFAULT_SNR.default) for o in offsets
    )
    assert legacy.list_capture_adjustments(sweep, 'ffff') == {
        'host_resample': HOST_RESAMPLE_LOOP.values,
        'lo_shift': ('none',),
        'snr': tuple(snr_over_loop),
    }
