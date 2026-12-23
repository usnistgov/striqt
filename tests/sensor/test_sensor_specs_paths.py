"""striqt.sensor.specs.paths: sink path formatting."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import pytest
from conftest import SITE_SPEC
from site_strategies import RADIO_ID
from sweep_strategies import (
    SOURCE,
    ActionCls,
    SweepCls,
    make_capture,
    make_deployed_sweep,
)

import striqt.sensor as ss
import striqt.waveform as sw

P = ss.specs.paths


# %% get_format_fields, get_path_fields and PathFormatter


def test_format_fields_are_extracted_in_order():
    assert P.get_format_fields('a{x}b{y!r}c{z:04d}{{}}') == ['x', 'y', 'z']
    assert P.get_format_fields('plain') == []


def test_path_fields_with_spec_path(synthetic_sweep, synthetic_spec_path):
    fields = P.get_path_fields(
        synthetic_sweep, source_id='abcd', spec_path=synthetic_spec_path
    )
    assert set(fields) == {
        'start_time',
        'binding',
        'spec_name',
        'parent_name',
        'source_id',
        'source_name',
    }
    assert fields['binding'] == 'single_tone'
    assert fields['spec_name'] == 'synthetic'
    assert fields['parent_name'] == 'sweeps'
    assert fields['source_id'] == 'abcd'
    assert re.fullmatch(r'\d{8}-\d{2}h\d{2}m\d{2}', fields['start_time'])


def test_path_fields_accept_a_callable_source_id(synthetic_sweep):
    fields = P.get_path_fields(synthetic_sweep, source_id=lambda: 'abcd')
    assert fields['source_id'] == 'abcd'


@pytest.mark.parametrize('name, expected', [('radio03', 'radio03'), (None, '')])
def test_path_fields_source_name_is_empty_without_a_name(
    synthetic_sweep, name, expected
):
    fields = P.get_path_fields(synthetic_sweep, source_id='abcd', source_name=name)
    assert fields['source_name'] == expected


def test_path_fields_of_an_action_spec_without_captures():
    fields = P.get_path_fields(ActionCls(source=SOURCE), source_id='abcd')
    assert set(fields) == {'start_time', 'binding', 'source_id', 'source_name'}
    assert fields['binding'] == 'ActionCls'


def test_the_binding_field_of_a_deployed_spec_is_the_name_of_the_plan_class():
    spec = make_deployed_sweep({RADIO_ID: {'captures': (make_capture(),)}})
    fields = P.get_path_fields(spec, source_id=RADIO_ID)
    assert fields['binding'] == SweepCls.__name__ == 'single_tone'


def test_formatter_passes_through_paths_without_fields(synthetic_sweep, monkeypatch):
    def fail(*args, **kws):
        raise AssertionError('lookup.id must not be called')

    monkeypatch.setattr(ss.lib.controller.lookup, 'id', fail)
    formatter = P.PathFormatter(synthetic_sweep)
    assert formatter('outputs/noformat.zarr') == 'outputs/noformat.zarr'


def test_formatter_substitutes_fields(
    synthetic_sweep, synthetic_spec_path, fake_source_id
):
    formatter = P.PathFormatter(synthetic_sweep, spec_path=synthetic_spec_path)
    result = formatter('outputs/{spec_name}-{source_id}.zarr')
    assert result == f'outputs/synthetic-{fake_source_id}.zarr'


@pytest.mark.parametrize('name, expected', [('radio03', 'radio03'), (None, '')])
def test_formatter_substitutes_the_source_name_from_the_lookup(
    synthetic_sweep, fake_source_id, monkeypatch, name, expected
):
    monkeypatch.setattr(
        ss.lib.controller.lookup, 'name', lambda spec, timeout=0.5: name
    )
    result = P.PathFormatter(synthetic_sweep)('{source_name}/{source_id}.zarr')
    assert result == f'{expected}/{fake_source_id}.zarr'


def test_formatter_start_time_is_unchanged_by_clear_caches(
    synthetic_sweep, fake_source_id
):
    formatter = P.PathFormatter(synthetic_sweep)
    formatter.start_time = datetime(2020, 1, 2, 3, 4, 5)
    assert formatter('{start_time}') == '20200102-03h04m05'
    sw.util.clear_caches()
    assert formatter('{start_time}') == '20200102-03h04m05'


def test_path_fields_format_the_given_start_time(synthetic_sweep):
    fields = P.get_path_fields(
        synthetic_sweep, source_id='abcd', start_time=datetime(2020, 1, 2, 3, 4, 5)
    )
    assert fields['start_time'] == '20200102-03h04m05'


def test_formatter_expands_user(synthetic_sweep, synthetic_spec_path, fake_source_id):
    result = P.PathFormatter(synthetic_sweep, spec_path=synthetic_spec_path)(
        '~/{parent_name}'
    )
    assert result == str(Path.home() / 'sweeps')


def test_formatter_rejects_an_unknown_field(synthetic_sweep, fake_source_id):
    with pytest.raises(KeyError, match="'nope'"):
        P.PathFormatter(synthetic_sweep)('{nope}')


def test_formatter_accepts_the_default_sink_path(
    synthetic_sweep, synthetic_spec_path, fake_source_id
):
    result = P.PathFormatter(synthetic_sweep, spec_path=synthetic_spec_path)(
        ss.specs.Sink().path
    )
    assert 'synthetic-' in result


def test_formatter_fills_the_site_sink_template(site_sweep, fake_radio_id):
    path = P.PathFormatter(site_sweep, spec_path=SITE_SPEC)(site_sweep.sink.path)
    assert path.startswith(f'../outputs/{RADIO_ID}/site-cpu_site_')
    assert path.endswith('.zarr.zip')
