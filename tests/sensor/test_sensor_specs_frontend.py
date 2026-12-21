"""striqt.sensor.specs.frontend: the editor schema of action spec classes"""

from __future__ import annotations

import dataclasses
import json
from typing import Optional

import striqt.analysis as sa
import striqt.sensor as ss
from striqt.analysis.specs.helpers import qualname
from striqt.sensor.specs import frontend as schema
from striqt.sensor.specs.types import PerPort


def by_name(fields) -> dict:
    return {f.name: f for f in fields}


def sections(spec_cls: type) -> dict:
    return {s.name: s for s in schema.spec_schema(spec_cls).sections}


class SiteCapture(ss.specs.SingleToneCapture):
    antenna_model: Optional[PerPort[str]] = None


class FieldProbe(sa.specs.SpecBase):
    average_rbs: sa.specs.types.CellularAverageRBs = False
    window: sa.specs.types.WindowType = 'hamming'
    offsets: sa.specs.frozendict[str, float] = sa.specs.frozendict()


# %% struct_schema


def test_soapy_capture_per_port_fields():
    fields = by_name(schema.struct_schema(ss.specs.SoapyCapture).fields)
    per_port = {name for name, f in fields.items() if f.per_port}
    assert per_port == {'port', 'center_frequency', 'gain', 'external_lo_frequency'}


def test_soapy_capture_owners():
    fields = by_name(schema.struct_schema(ss.specs.SoapyCapture).fields)
    assert fields['duration'].owner == qualname(sa.specs.structs.Capture)
    assert fields['gain'].owner == qualname(ss.specs.SoapyCapture)


def test_soapy_capture_field_kinds():
    fields = by_name(schema.struct_schema(ss.specs.SoapyCapture).fields)

    assert fields['lo_shift'].kind == 'literal'
    assert fields['lo_shift'].choices == ('left', 'right', 'none')
    assert fields['lo_shift'].default == 'none'

    assert fields['backend_sample_rate'].kind == 'number'
    assert fields['backend_sample_rate'].optional
    assert not fields['backend_sample_rate'].required
    assert fields['backend_sample_rate'].gt == 0

    assert fields['center_frequency'].kind == 'number'
    assert fields['center_frequency'].units == 'Hz'
    assert fields['center_frequency'].required
    assert fields['center_frequency'].default is None
    assert fields['center_frequency'].gt == 0

    assert fields['external_lo_frequency'].per_port
    assert fields['external_lo_frequency'].optional
    assert fields['external_lo_frequency'].kind == 'number'

    assert fields['port'].kind == 'integer'
    assert fields['port'].ge == 0
    assert fields['host_resample'].kind == 'boolean'
    assert fields['analysis_bandwidth'].default == 'inf'


def test_description_is_set_only_when_it_differs_from_standard_name():
    capture = by_name(schema.struct_schema(ss.specs.SoapyCapture).fields)
    assert capture['center_frequency'].standard_name == 'Center frequency for each port'
    assert capture['center_frequency'].description is None
    assert capture['host_resample'].standard_name is None
    assert capture['host_resample'].description is None

    diode = by_name(schema.struct_schema(ss.specs.NoiseDiodeInfo).fields)
    assert diode['enr'].standard_name == 'Excess noise ratio'
    assert diode['enr'].description.startswith('Excess noise ratio: ')


def test_downstream_optional_per_port_string():
    fields = by_name(schema.struct_schema(SiteCapture).fields)
    f = fields['antenna_model']
    assert f.owner == qualname(SiteCapture)
    assert f.per_port
    assert f.optional
    assert f.kind == 'string'
    assert not f.required


def test_struct_schema_of_a_tagged_loop():
    s = schema.struct_schema(ss.specs.Range)
    assert s.cls == qualname(ss.specs.Range)
    assert s.tag_value == 'range'
    assert [f.name for f in s.fields] == ['field', 'start', 'stop', 'step']


class _GuardBands(ss.specs.SpecBase):
    guard_bandwidths: tuple[float, float] = (0.0, 0.0)


def test_struct_schema_of_a_fraction_and_fixed_tuple():
    cal = by_name(schema.struct_schema(ss.specs.ManualYFactorSpec).fields)
    assert cal['detector_period'].kind == 'fraction'
    assert cal['detector_period'].optional
    assert cal['implied_loops'].kind == 'list'
    assert cal['implied_loops'].item.kind == 'string'
    assert cal['implied_loops'].length is None

    guard = by_name(schema.struct_schema(_GuardBands).fields)['guard_bandwidths']
    assert guard.kind == 'list'
    assert guard.length == 2
    assert guard.item.kind == 'number'
    assert guard.default == [0.0, 0.0]


def test_struct_schema_of_a_source():
    src = by_name(schema.struct_schema(ss.specs.SoapySource).fields)
    assert src['signal_trigger'].kind == 'opaque'
    assert src['signal_trigger'].optional
    assert src['bursts'].kind == 'struct'
    assert [f.name for f in src['bursts'].fields] == ['on_gap', 'buffers', 'trigger_on']
    assert src['bursts'].default == {
        'on_gap': 'skip',
        'buffers': 1,
        'trigger_on': 'first',
    }
    assert src['adc_overload_limit'].kind == 'number'
    assert src['adc_overload_limit'].le == 0
    assert src['adc_overload_limit'].units == 'dBFS'
    assert src['adc_overload_limit'].optional


def test_struct_schema_of_a_bool_literal_union():
    f = by_name(schema.struct_schema(FieldProbe).fields)['average_rbs']
    assert f.owner == qualname(FieldProbe)
    assert f.kind == 'literal'
    assert f.choices == (True, False, 'half')
    assert f.default is False


def test_struct_schema_of_a_window_union_is_opaque():
    f = by_name(schema.struct_schema(FieldProbe).fields)['window']
    assert f.kind == 'opaque'
    assert f.read_only


def test_struct_schema_of_a_frozendict_field():
    f = by_name(schema.struct_schema(FieldProbe).fields)['offsets']
    assert f.kind == 'dict'
    assert f.item.kind == 'number'
    assert f.default == {}


# %% spec_schema


def test_sweep_sections():
    secs = sections(ss.specs.Sweep)
    assert list(secs) == list(sa.specs.helpers.field_names(ss.specs.Sweep))

    assert secs['captures'].kind == 'struct_list'
    assert secs['captures'].schema.cls == qualname(ss.specs.SensorCapture)

    loops = secs['loops']
    assert loops.kind == 'tagged_list'
    assert loops.schema.tag == 'kind'
    assert [v.tag_value for v in loops.schema.variants] == [
        'repeat',
        'list',
        'range',
        'frequencybinrange',
    ]

    analysis = secs['analysis']
    assert analysis.kind == 'optional_struct_dict'
    assert analysis.schema.cls == qualname(sa.specs.BuiltinAnalyses)
    names = [f.name for f in analysis.schema.fields]
    assert names == list(sa.specs.helpers.field_names(sa.specs.BuiltinAnalyses))
    for f in analysis.schema.fields:
        assert f.kind == 'struct'
        assert f.optional
        assert f.fields

    sink = secs['sink']
    assert sink.kind == 'struct'
    store = by_name(sink.schema.fields)['store']
    assert store.kind == 'literal'
    assert store.choices == ('zip', 'directory')

    plot_hint = secs['plot_hint']
    assert (plot_hint.kind, plot_hint.read_only) == ('struct', False)
    hint_fields = by_name(plot_hint.schema.fields)
    assert hint_fields['data'].read_only
    assert not hint_fields['plotter'].read_only
    assert by_name(hint_fields['plotter'].fields)['col'].kind == 'string'

    for name in ('source', 'peripherals', 'description', 'extensions', 'options'):
        assert secs[name].kind == 'struct'


ENTRY_FIELDS = ('captures', 'ports', 'peripherals', 'sensor')


def test_a_plain_class_has_no_per_source_section():
    secs = sections(ss.specs.Sweep)
    assert 'by_source' not in secs
    assert not any(s.per_source for s in secs.values())
    kinds = {name: (secs[name].kind, secs[name].read_only) for name in ENTRY_FIELDS}
    assert kinds == {
        'captures': ('struct_list', False),
        'ports': ('tagged_list', False),
        'peripherals': ('struct', False),
        'sensor': ('struct', False),
    }


def test_a_deployed_class_has_the_plain_sections_of_the_entry_fields_per_source():
    plan_cls = ss.bindings.air7101b_cellular.implementation.action_cls
    deployed = schema.spec_schema(ss.specs.deployed(plan_cls))
    plain = schema.spec_schema(plan_cls)
    assert deployed.action_cls == qualname(ss.specs.deployed(plan_cls))
    assert deployed.binding == plain.binding == 'air7101b_cellular'

    secs = {s.name: s for s in deployed.sections}
    assert 'by_source' not in secs
    assert list(secs) == [s.name for s in plain.sections]
    assert {name for name, s in secs.items() if s.per_source} == set(ENTRY_FIELDS)
    for section in plain.sections:
        per_source = section.name in ENTRY_FIELDS
        expected = dataclasses.replace(section, per_source=per_source)
        assert secs[section.name] == expected
    assert secs['captures'].schema.cls == qualname(ss.specs.CellCapture)


def test_an_unbound_deployed_class_has_the_sections_of_the_plan_class():
    secs = sections(ss.specs.deployed(ss.specs.Sweep))
    plain = sections(ss.specs.Sweep)
    assert list(secs) == list(plain)
    assert [name for name, s in secs.items() if s.per_source] == [
        name for name in plain if name in ENTRY_FIELDS
    ]


def test_a_top_level_scalar_is_an_editable_field_section():
    spec_cls = ss.bindings.air7101b_cellular.implementation.action_cls
    secs = sections(spec_cls)
    spacing = secs['subcarrier_spacing']
    assert (spacing.kind, spacing.read_only) == ('field', False)
    assert spacing.schema == spacing.field
    assert spacing.field.kind == 'number'
    assert not spacing.field.read_only
    assert (secs['mock_source'].kind, secs['mock_source'].read_only) == (
        'opaque',
        True,
    )


class _ScalarList(ss.specs.Sweep):
    labels: tuple[str, ...] = ()
    table: tuple[tuple[int, str], ...] = ()


def test_a_top_level_list_of_scalars_is_a_field_section():
    secs = sections(_ScalarList)
    assert (secs['labels'].kind, secs['labels'].read_only) == ('field', False)
    assert secs['labels'].field.item.kind == 'string'
    assert (secs['table'].kind, secs['table'].read_only) == ('opaque', True)


def test_unbound_sweep_has_no_binding():
    s = schema.spec_schema(ss.specs.Sweep)
    assert s.binding is None
    assert s.action_cls == qualname(ss.specs.Sweep)


def test_bound_calibration_sections():
    spec_cls = ss.bindings.air7101b_calibration.implementation.action_cls
    s = schema.spec_schema(spec_cls)
    assert s.binding == 'air7101b_calibration'
    secs = {sec.name: sec for sec in s.sections}
    assert 'plot_hint' not in secs
    assert secs['calibration'].kind == 'struct'
    assert secs['calibration'].schema.cls == qualname(ss.specs.ManualYFactorSpec)
    assert secs['captures'].schema.cls == qualname(
        ss.specs.captures.get_capture_type(spec_cls)
    )
    assert 'analysis' not in secs
    assert secs['mock_source'].kind == 'opaque'


def test_bound_cellular_sections():
    spec_cls = ss.bindings.air7101b_cellular.implementation.action_cls
    secs = sections(spec_cls)
    assert secs['captures'].schema.cls == qualname(ss.specs.CellCapture)
    capture = by_name(secs['captures'].schema.fields)
    assert capture['ssb_frequency_offset'].units == 'Hz'
    owner = ss.specs.CellCapture.__mro__[1]
    assert owner.__name__.endswith('CellChannelFields')
    assert capture['ssb_frequency_offset'].owner == qualname(owner)
    assert 'subcarrier_spacing' in secs
    assert secs['analysis'].kind == 'optional_struct_dict'
    assert secs['analysis'].schema.cls == qualname(sa.specs.Cellular5GNRAnalysis)


# %% schema_json


def test_schema_json_round_trips():
    j = schema.schema_json(ss.specs.Sweep)
    assert json.loads(json.dumps(j)) == j
    assert not any(s['per_source'] for s in j['sections'])
    assert j['action_cls'] == qualname(ss.specs.Sweep)
    assert [s['name'] for s in j['sections']] == list(
        sa.specs.helpers.field_names(ss.specs.Sweep)
    )


def test_schema_json_of_a_deployed_class_marks_the_per_source_sections():
    j = schema.schema_json(ss.specs.deployed(ss.specs.Sweep))
    assert json.loads(json.dumps(j)) == j
    per_source = [s['name'] for s in j['sections'] if s['per_source']]
    assert sorted(per_source) == sorted(ENTRY_FIELDS)


def test_ports_is_a_tagged_list():
    secs = sections(ss.specs.Sweep)
    assert secs['ports'].kind == 'tagged_list'
    assert not secs['ports'].read_only
