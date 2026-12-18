"""tests of the import and removal of the extension modules named by action specs.

Each test starts with no extension loaded (`isolated_extension_import`).
"""

from __future__ import annotations

import logging
import sys

import pytest

import striqt.analysis as sa
import striqt.sensor as ss

loader = ss.lib.extensions

# an extension that binds `site_sensor` with one capture field named `{field}`
EXTENSION = """
import dataclasses

import striqt.sensor as ss

TONE = ss.bindings.single_tone
MARKER = {tag!r}
TONE._test_executions = [*getattr(TONE, '_test_executions', []), MARKER]


class Capture(TONE.schema.capture):
    {field}: float = 0.0


site_sensor = ss.bindings.bind_action(
    'site_sensor',
    TONE.implementation,
    dataclasses.replace(TONE.schema, capture=Capture, arm_like=Capture),
)
{tail}
"""

SPEC = """
binding: site_sensor
extensions:
  import_path: ../ext
  import_name: site_ext
source:
  master_clock_rate: 125e6
  num_rx_ports: 2
captures:
  - port: 0
    duration: 1e-3
    sample_rate: 1e6
    {field}: 1.5
"""

pytestmark = pytest.mark.usefixtures('isolated_extension_import')


@pytest.fixture
def sites(write_yaml):
    """write 2 site directories and return the path of the spec in each, keyed by
    ``'a'`` and ``'b'``. The capture of site ``'a'`` has the field `alpha`, and the
    capture of site ``'b'`` has the field `beta`."""
    specs = {}
    for tag, field in (('a', 'alpha'), ('b', 'beta')):
        text = EXTENSION.format(tag=tag, field=field, tail='')
        write_yaml(f'{tag}/ext/site_ext.py', text)
        specs[tag] = write_yaml(f'{tag}/sub/spec.yaml', SPEC.format(field=field))
    yield specs
    if hasattr(ss.bindings.single_tone, '_test_executions'):
        del ss.bindings.single_tone._test_executions


def executions() -> list[str]:
    return list(ss.bindings.single_tone._test_executions)


# %% load_extension


def test_each_directory_decodes_with_its_own_capture_class(sites):
    a = ss.read_yaml_spec(sites['a'])
    b = ss.read_yaml_spec(sites['b'])
    again = ss.read_yaml_spec(sites['a'])

    assert (a.captures[0].alpha, b.captures[0].beta) == (1.5, 1.5)
    assert again.captures[0].alpha == 1.5
    assert type(again) is not type(a)
    assert executions() == ['a', 'b', 'a']
    assert sys.modules['site_ext'].MARKER == 'a'

    arms = ss.lib.bindings.get_tagged_sweep_type().__args__
    tags = [sa.specs.helpers.tag_of(cls)[1] for cls in arms]
    assert sorted(tags) == sorted(ss.lib.bindings.registry)


def test_a_spec_decoded_before_a_reload_keeps_its_controller(sites):
    a = ss.read_yaml_spec(sites['a'])
    controller = ss.lib.bindings.get_controller(a)
    ss.read_yaml_spec(sites['b'])

    assert ss.lib.bindings.get_controller(a) is controller
    assert ss.lib.bindings.registry['site_sensor'] is not controller


def test_the_same_directory_is_imported_once_without_a_warning(sites, caplog):
    with caplog.at_level(logging.WARNING, logger='striqt.sweep'):
        for _ in range(3):
            ss.read_yaml_spec(sites['a'])

    assert executions() == ['a']
    warnings = [
        r
        for r in caplog.records
        if r.name == 'striqt.sweep' and r.levelno >= logging.WARNING
    ]
    assert warnings == []
    entry = str(sites['a'].parent / '../ext')
    assert sys.path.count(entry) == 1


def test_a_reload_removes_the_path_entry_and_the_mock_binding(sites, write_yaml):
    mock_spec = write_yaml(
        'a/sub/mock.yaml', SPEC.format(field='alpha') + 'mock_source: warmup\n'
    )
    mock = ss.read_yaml_spec(mock_spec)
    mock_key = sa.specs.helpers.tag_of(type(mock))[1]
    assert mock_key in ss.lib.bindings.registry

    ss.read_yaml_spec(sites['b'])

    assert mock_key not in ss.lib.bindings.registry
    assert str(sites['a'].parent / '../ext') not in sys.path


def test_keep_leaves_the_loaded_extension_in_place(sites):
    ss.read_yaml_spec(sites['a'])

    with pytest.raises(sa.specs.ValidationError) as info:
        ss.read_yaml_spec(sites['b'], extensions='keep')
    # the capture class of the kept extension has no `beta` field, so entry 0 of
    # `captures` is rejected
    assert info.value.path == ('.captures', '[0]')

    assert executions() == ['a']
    assert (
        loader.loaded_extensions()['site_ext'].directory
        == (sites['a'].parent / '../ext').resolve()
    )


# %% failed imports

REGISTERS_THEN_RAISES = """

import numpy as np

import striqt.analysis as sa


@sa.register.coordinates(dtype='float32', standard_name='Site axis')
def site_axis(capture, spec):
    \"\"\"index of each site value\"\"\"
    return np.arange(2)


raise RuntimeError('the extension failed')
"""


REGISTERS_A_COORDINATE = REGISTERS_THEN_RAISES.rsplit('raise', 1)[0]


def test_a_reload_replaces_the_analysis_registrations(write_yaml):
    specs = {}
    for tag, field in (('a', 'alpha'), ('b', 'beta')):
        text = EXTENSION.format(tag=tag, field=field, tail=REGISTERS_A_COORDINATE)
        write_yaml(f'{tag}/ext/site_ext.py', text)
        specs[tag] = write_yaml(f'{tag}/sub/spec.yaml', SPEC.format(field=field))
    registry = sa.lib.register.registry

    for tag in 'aba':
        ss.read_yaml_spec(specs[tag])
        (site_axis,) = (f for f in registry.coordinates if f.__name__ == 'site_axis')
        assert site_axis.__module__ == 'site_ext'
        assert sys.modules['site_ext'].MARKER == tag

    del ss.bindings.single_tone._test_executions


def test_a_failed_import_leaves_no_registration_and_can_be_retried(sites, write_yaml):
    good = EXTENSION.format(tag='a', field='alpha', tail='')
    bad = EXTENSION.format(tag='a', field='alpha', tail=REGISTERS_THEN_RAISES)
    module = sites['a'].parent / '../ext/site_ext.py'
    module.write_text(bad)
    registry = sa.lib.register.registry
    coordinates = set(registry.coordinates)

    with pytest.raises(RuntimeError, match='the extension failed'):
        ss.read_yaml_spec(sites['a'])

    assert 'site_sensor' not in ss.lib.bindings.registry
    assert set(registry.coordinates) == coordinates
    assert 'site_ext' not in sys.modules
    assert 'site_ext' not in loader.loaded_extensions()

    module.write_text(good)
    assert ss.read_yaml_spec(sites['a']).captures[0].alpha == 1.5


def test_a_failed_reload_keeps_the_loaded_extension(sites):
    ss.read_yaml_spec(sites['a'])
    module = sites['b'].parent / '../ext/site_ext.py'
    module.write_text(module.read_text() + "\nraise RuntimeError('b failed')\n")

    with pytest.raises(RuntimeError, match='b failed'):
        ss.read_yaml_spec(sites['b'])

    assert sys.modules['site_ext'].MARKER == 'a'
    assert ss.read_yaml_spec(sites['a']).captures[0].alpha == 1.5


# %% unload_extension, reload_extension, pending_change


def test_unload_removes_the_bindings_and_the_module(sites):
    ss.read_yaml_spec(sites['a'])

    loader.unload_extension('site_ext')
    loader.unload_extension('site_ext')

    assert 'site_sensor' not in ss.lib.bindings.registry
    assert 'site_ext' not in sys.modules
    assert loader.loaded_extensions() == {}


RUNNER = """
from striqt.sensor.lib.actions import registry


class SiteSweep(TONE.implementation.action_cls):
    pass


@registry.runner(spec_type=SiteSweep)
class SiteRunner:
    pass
"""


def test_unload_removes_the_runner_of_a_module_imported_before_the_load(
    write_yaml, monkeypatch
):
    import importlib

    actions = ss.lib.actions.registry
    text = EXTENSION.format(tag='a', field='alpha', tail=RUNNER)
    ext = write_yaml('a/ext/site_ext.py', text).parent
    monkeypatch.syspath_prepend(str(ext))
    module = importlib.import_module('site_ext')
    assert module.SiteSweep in actions

    block = ss.specs.Extension(import_path=str(ext), import_name='site_ext')
    loader.load_extension(block, ext)
    loader.unload_extension('site_ext')

    assert module.SiteSweep not in actions
    assert 'site_sensor' not in ss.lib.bindings.registry
    del ss.bindings.single_tone._test_executions


def test_pending_change_names_another_directory_and_an_edited_file(sites):
    ss.read_yaml_spec(sites['a'])
    block = ss.specs.Extension(import_path='../ext', import_name='site_ext')

    assert loader.pending_change(block, sites['a'].parent) is None
    assert 'is loaded from' in loader.pending_change(block, sites['b'].parent)

    module = sites['a'].parent / '../ext/site_ext.py'
    module.write_text(module.read_text().replace("'a'", "'edited'"))
    assert 'changed after the import' in loader.pending_change(block, sites['a'].parent)
    assert sys.modules['site_ext'].MARKER == 'a'

    loader.reload_extension('site_ext')
    assert sys.modules['site_ext'].MARKER == 'edited'
    assert loader.pending_change(block, sites['a'].parent) is None


def test_reload_of_an_extension_that_is_not_loaded_raises():
    with pytest.raises(KeyError):
        loader.reload_extension('site_ext')
