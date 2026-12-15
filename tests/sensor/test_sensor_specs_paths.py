"""striqt.sensor.specs.paths: sink path formatting.

The site-shaped cases use the extension binding in ``sweeps/src/extensions.py`` and
the override files in ``sweeps/sites*``. Those files have the shape of the downstream
sensor configuration.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from conftest import SITE_SPEC
from hypothesis import given, strategies as st
from sweep_strategies import SOURCE, ActionCls

import striqt.sensor as ss

P = ss.specs.paths


# %% get_format_fields, get_path_fields and PathFormatter


def test_format_fields_are_extracted_in_order():
    assert P.get_format_fields('a{x}b{y!r}c{z:04d}{{}}') == ['x', 'y', 'z']
    assert P.get_format_fields('plain') == []


@given(names=st.lists(st.from_regex(r'\A[a-z][a-z0-9_]{0,8}\Z'), max_size=5))
def test_format_fields_roundtrip(names):
    template = ''.join(f'{{{name}}}' for name in names)
    assert P.get_format_fields(template) == names


def test_path_fields_with_spec_path(synthetic_sweep, synthetic_spec_path):
    fields = P.get_path_fields(
        synthetic_sweep, source_id='abcd', spec_path=synthetic_spec_path
    )
    assert set(fields) == {
        'start_time',
        'sensor_binding',
        'spec_name',
        'parent_name',
        'source_id',
        'source_name',
    }
    assert fields['sensor_binding'] == 'single_tone'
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
    assert set(fields) == {'start_time', 'sensor_binding', 'source_id', 'source_name'}
    assert fields['sensor_binding'] == 'ActionCls'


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


def test_formatter_expands_user(synthetic_sweep, synthetic_spec_path, fake_source_id):
    result = P.PathFormatter(synthetic_sweep, spec_path=synthetic_spec_path)(
        '~/{parent_name}'
    )
    assert result == str(Path.home() / 'sweeps')


def test_formatter_names_the_unknown_field_and_the_allowed_ones(
    synthetic_sweep, fake_source_id
):
    with pytest.raises(KeyError, match="'nope'") as info:
        P.PathFormatter(synthetic_sweep)('{nope}')
    assert 'source_id' in str(info.value)


def test_formatter_accepts_the_default_sink_path(
    synthetic_sweep, synthetic_spec_path, fake_source_id
):
    result = P.PathFormatter(synthetic_sweep, spec_path=synthetic_spec_path)(
        ss.specs.Sink().path
    )
    assert 'synthetic-' in result


def test_formatter_fills_the_site_sink_template(site_sweep, fake_radio_id):
    path = P.PathFormatter(site_sweep, spec_path=SITE_SPEC)(site_sweep.sink.path)
    assert path.startswith('../outputs/WAPA-north/site-cpu_site_')
    assert path.endswith('.zarr.zip')
