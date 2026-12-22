"""striqt.sensor.lib.io: reading sweep specs from YAML, JSON, and zarr, including the
`extensions:` block
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest
import yaml
from conftest import FAKE_SOAPY_CELLULAR_SPEC, SITE_CELLULAR_SPEC, SITE_DIR, SWEEP_DIR
from hypothesis import given, settings
from site_strategies import EXT, SiteCaptureCls, make_site_sweep
from sweep_strategies import (
    CalSweepCls,
    loop_fields,
    make_calibration_sweep,
    make_capture,
    make_sweep,
    noise_diode_ports,
    sweeps,
)

import striqt.analysis as sa
import striqt.sensor as ss
from striqt.sensor.lib.io import _decode_spec_tree

FRAGMENTS = SWEEP_DIR / 'fragments'

INLINE_SPEC = """
binding: single_tone
extensions:
  import_path: {import_path}
  import_name: {import_name}
source:
  master_clock_rate: 125e6
  num_rx_ports: 2
captures:
  - port: 0
    duration: 1e-3
    sample_rate: 1e6
"""

INLINE_SITE_SPEC = f"""
binding: site_single_tone
extensions:
  import_path: {SWEEP_DIR / 'src'}
  import_name: extensions
source:
  master_clock_rate: 125e6
  num_rx_ports: 2
captures:
  - port: 0
    center_frequency: 3750e6
    gain: 0
    duration: 1e-3
    sample_rate: 1e6
"""


def _write_spec(write_yaml, relpath, import_path, import_name='extensions'):
    return write_yaml(
        relpath, INLINE_SPEC.format(import_path=import_path, import_name=import_name)
    )


def _sys_path_count(directory: Path) -> int:
    directory = directory.resolve()
    return sum(Path(p or '.').resolve() == directory for p in sys.path)


# %% built-in bindings


def test_mock_source_swaps_the_source_but_keeps_the_captures(write_yaml):
    spec = write_yaml('spec.yaml', INLINE_SITE_SPEC + 'mock_source: warmup\n')
    sweep = ss.read_yaml_spec(spec)
    assert isinstance(sweep.source, ss.specs.NoSource)
    assert isinstance(sweep.captures[0], SiteCaptureCls)


# %% the extensions: block


def test_an_unknown_extensions_key_is_rejected_before_import(
    write_yaml, isolated_extension_import
):
    text = INLINE_SITE_SPEC.replace(
        '  import_name: extensions\n', '  import_name: extensions\n  nope: x\n'
    )
    spec = write_yaml('spec.yaml', text)
    with pytest.raises(sa.specs.ValidationError, match='nope'):
        ss.read_yaml_spec(spec)
    assert 'extensions' not in sys.modules


def test_import_path_is_relative_to_the_spec_directory(
    write_yaml, isolated_extension_import, tmp_path
):
    write_yaml('ext/extensions.py', "MARKER = 'tmp'\n")
    spec = _write_spec(write_yaml, 'sub/spec.yaml', '../ext')

    ss.read_yaml_spec(spec)
    assert sys.modules['extensions'].MARKER == 'tmp'
    assert _sys_path_count(tmp_path / 'ext') == 1

    ss.read_yaml_spec(spec)
    assert _sys_path_count(tmp_path / 'ext') == 1


def test_import_name_null_only_extends_sys_path(write_yaml, isolated_extension_import):
    write_yaml('ext/placeholder.txt', '')
    spec = _write_spec(write_yaml, 'sub/spec.yaml', '../ext', import_name='null')

    ss.read_yaml_spec(spec)

    assert Path(sys.path[0]).resolve() == (spec.parent / '../ext').resolve()
    assert 'extensions' not in sys.modules


def test_missing_import_path_raises_file_not_found(
    write_yaml, isolated_extension_import
):
    spec = _write_spec(write_yaml, 'sub/spec.yaml', 'nope')
    with pytest.raises(FileNotFoundError, match='nope'):
        ss.read_yaml_spec(spec)


def test_second_directory_with_the_same_import_name_is_imported(
    write_yaml, isolated_extension_import
):
    specs = {}
    for tag in 'ab':
        write_yaml(f'{tag}/ext/extensions.py', f"MARKER = '{tag}'\n")
        specs[tag] = _write_spec(write_yaml, f'{tag}/sub/spec.yaml', '../ext')

    ss.read_yaml_spec(specs['a'])
    assert sys.modules['extensions'].MARKER == 'a'
    ss.read_yaml_spec(specs['b'])
    assert sys.modules['extensions'].MARKER == 'b'


# %% site-shaped sweep files


def test_site_sweep_decodes(site_sweep):
    (c,) = site_sweep.captures
    expected = {
        'port': (0, 1),
        'center_frequency': 3750e6,
        'gain': -10,
        'duration': 2e-3,
        'sample_rate': 53.76e6,
        'analysis_bandwidth': 40e6,
        'frequency_offset': -3e6,
        'snr': 80,
        'host_resample': True,
        'backend_sample_rate': None,
        'antenna_polarization': ('V', 'H'),
        'antenna_index': (0, 1),
    }
    assert {k: getattr(c, k) for k in expected} == expected
    # each field that fragments/captures/tone.yaml leaves out is at the default
    assert c == type(c)(**expected)

    a = site_sweep.analysis
    assert a.power_spectral_density.fractional_overlap == Fraction(13, 28)
    assert a.power_spectral_density.window_fill == Fraction(15, 28)
    assert a.power_spectral_density.window == ('kaiser', 11.884)
    assert a.channel_power_time_series.detector_period == Fraction(1, 28000)


def test_per_port_fragment_decodes():
    (tree,) = sa.lib.io.decode_from_yaml_file(FRAGMENTS / 'captures' / 'per_port.yaml')
    c = EXT.site_cellular.schema.capture.from_dict(tree)
    assert (c.port, c.channel_name) == ((0, 1), ('7350 MHz', '7350 MHz'))
    assert (c.ssb_frequency_offset, c.ssb_case) == (-40.08e6, 'auto')
    assert (c.guard_bandwidth_lower, c.guard_bandwidth_upper) == (875e3, 575e3)
    assert (c.frame_slots, c.special_symbols) == (
        'dddsuudddddddsuudddd',
        'ddddddfffffffu',
    )


def test_calibration_sweeps_decode(calibration_sweep, site_calibration_sweep):
    assert isinstance(calibration_sweep, CalSweepCls)

    sweep = site_calibration_sweep
    assert type(sweep).__name__ == 'site_single_tone_calibration'
    assert sweep.ports[0].enr == pytest.approx(20.9)
    assert sweep.source.calibration is None
    assert isinstance(sweep.captures[0], SiteCaptureCls)
    assert type(sweep).schema.capture is SiteCaptureCls
    assert loop_fields(sweep) == [
        'port',
        'sample_rate',
        'center_frequency',
        'gain',
        'analysis_bandwidth',
        'lo_shift',
    ]
    assert sweep.calibration.detector_period == pytest.approx(0.01)


# %% cellular sweep files

CELLULAR_SPECS = {
    'fake_soapy': FAKE_SOAPY_CELLULAR_SPEC,
    'site': SITE_CELLULAR_SPEC,
}


@pytest.mark.parametrize('name', list(CELLULAR_SPECS), ids=list(CELLULAR_SPECS))
def test_cellular_sweeps_decode(name):
    spec = ss.read_yaml_spec(CELLULAR_SPECS[name])
    cls = type(spec)
    assert issubclass(cls, ss.specs.Cellular5GNRSweep)
    assert not issubclass(cls, ss.specs.Sweep)
    assert issubclass(cls.sweep_cls, ss.specs.Sweep)
    assert cls.sweep_cls.schema.capture is cls.schema.capture
    assert all(isinstance(c, cls.schema.capture) for c in spec.captures)
    spacings = {'fake_soapy': [30e3, 30e3], 'site': [30e3, 15e3]}
    assert [c.subcarrier_spacing for c in spec.captures] == spacings[name]
    assert [c.ssb_frequency_offset for c in spec.captures] == [-40.08e6, -10.08e6]
    assert [c.analysis_bandwidth for c in spec.captures] == [100e6, 40e6]


def _write_cellular_variant(tmp_path, **replace) -> Path:
    """write the fake-soapy cellular YAML to `tmp_path` with the top-level blocks in
    `replace` substituted and `extensions.import_path` made absolute"""
    tree = dict(sa.lib.io.decode_from_yaml_file(FAKE_SOAPY_CELLULAR_SPEC))
    src_dir = FAKE_SOAPY_CELLULAR_SPEC.parent / tree['extensions']['import_path']
    tree['extensions'] = {**tree['extensions'], 'import_path': str(src_dir)}
    tree.update(replace)
    path = tmp_path / 'variant.yaml'
    # JSON is YAML, and the frozen loader's tuples have no safe_dump representer
    path.write_text(json.dumps(tree))
    return path


def test_cellular_hardware_loop_passes_through(tmp_path):
    loop = {'kind': 'list', 'field': 'gain', 'values': [0, -10]}
    path = _write_cellular_variant(tmp_path, loops=[loop])
    spec = ss.read_yaml_spec(path)
    assert [(lp.field, lp.values) for lp in spec.loops] == [('gain', (0, -10))]


# %% output_path and store_backend overrides


def test_store_backend_is_rejected_for_a_calibration_spec():
    with pytest.raises(TypeError, match='ZarrSink'):
        ss.read_yaml_spec(SITE_DIR / 'site-calibration.yaml', store_backend='zip')


# %% read_zarr_spec

ROUND_TRIP_SWEEPS = {
    'single_port': make_sweep(captures=(make_capture(),)),
    'tuple_port_list_loop': make_sweep(
        captures=(make_capture(port=(0, 1)),),
        loops=(ss.specs.List(field='frequency_offset', values=(0.0, 2e3)),),
    ),
    'fraction_analysis': make_sweep(
        captures=(make_capture(),),
        analysis=ss.specs.BundledAnalysis.from_dict({
            'channel_power_time_series': {'detector_period': 0.001},
            'power_spectral_density': {
                'frequency_resolution': 10e3,
                'window': ('kaiser', 11.884),
                'fractional_overlap': '13/28',
            },
        }),
    ),
}


def _json_round_trip(spec) -> dict:
    # zarr writes attrs with stdlib json, so an inf attr is written as Infinity
    return json.loads(json.dumps(spec.to_dict(frozen=False)))


def _write_spec_attrs(tmp_path, spec, **extra) -> Path:
    """write the JSON attrs of `spec`, plus `extra`, into an empty zarr group at
    ``tmp_path / 'out.zarr'``.

    Returns:
        the path of the group
    """
    import zarr

    path = tmp_path / 'out.zarr'
    attrs = {**_json_round_trip(spec), **extra}
    zarr.open(sa.open_store(path, mode='w'), mode='w').attrs.update(attrs)
    return path


@pytest.mark.parametrize(
    'sweep', ROUND_TRIP_SWEEPS.values(), ids=list(ROUND_TRIP_SWEEPS)
)
def test_read_zarr_spec_rebuilds_the_spec_from_the_attrs(tmp_path, sweep):
    rebuilt = ss.read_zarr_spec(_write_spec_attrs(tmp_path, sweep))
    assert type(rebuilt) is type(sweep)
    assert rebuilt == sweep


@settings(max_examples=25)
@given(sweep=sweeps())
def test_attrs_tree_rebuilds_any_sweep(sweep):
    assert _decode_spec_tree(_json_round_trip(sweep), SWEEP_DIR) == sweep


def test_unknown_store_attrs_are_ignored(tmp_path):
    spec = ROUND_TRIP_SWEEPS['single_port']
    path = _write_spec_attrs(tmp_path, spec, junk=1)
    assert ss.read_zarr_spec(path) == spec


def test_read_zarr_spec_keeps_the_fields_a_bound_sweep_adds(tmp_path):
    sweep = make_calibration_sweep(ports=noise_diode_ports(enr_dB=20.87, ambient=296.0))
    rebuilt = ss.read_zarr_spec(_write_spec_attrs(tmp_path, sweep))
    assert type(rebuilt) is CalSweepCls
    assert rebuilt.ports[0].enr == pytest.approx(20.87)
    assert rebuilt == sweep


def test_read_zarr_spec_keeps_the_analysis_group_of_the_binding(tmp_path):
    """the attrs of a store written by a binding over a restricted group decode
    `analysis` as that group"""
    cls = EXT.site_quick.implementation.action_cls
    analysis = EXT.SiteQuickAnalyses.from_dict({
        'channel_power_time_series': {'detector_period': 1e-4}
    })
    sweep = make_site_sweep(cls=cls, analysis=analysis)
    rebuilt = ss.read_zarr_spec(_write_spec_attrs(tmp_path, sweep))
    assert type(rebuilt) is cls
    assert type(rebuilt.analysis) is EXT.SiteQuickAnalyses
    assert rebuilt == sweep


def test_unknown_tree_keys_are_rejected():
    tree = _json_round_trip(ROUND_TRIP_SWEEPS['single_port'])
    with pytest.raises(sa.specs.ValidationError):
        _decode_spec_tree({**tree, 'junk': 1}, SWEEP_DIR)


def test_read_zarr_spec_output_overrides(tmp_path):
    path = _write_spec_attrs(tmp_path, ROUND_TRIP_SWEEPS['single_port'])
    spec = ss.read_zarr_spec(
        path, output_path='elsewhere.zarr.zip', store_backend='zip'
    )
    assert spec.sink.path == 'elsewhere.zarr.zip'
    assert spec.sink.store == 'zip'


def test_read_zarr_spec_extension_root(tmp_path, site_sweep):
    path = _write_spec_attrs(tmp_path, site_sweep)

    # the store is in tmp_path, so its relative import_path '../src' resolves nowhere
    with pytest.raises(FileNotFoundError):
        ss.read_zarr_spec(path)

    rebuilt = ss.read_zarr_spec(path, extension_root=SITE_DIR)
    assert type(rebuilt) is type(site_sweep)
    assert rebuilt == site_sweep


# %% resolve_store_path


@pytest.mark.parametrize(
    ('path', 'store', 'expected'),
    [
        ('out/run', 'directory', 'out/run.zarr'),
        ('out/run.zarr', 'directory', 'out/run.zarr'),
        ('out/run', 'zip', 'out/run.zarr.zip'),
        ('out/run.zip', 'directory', 'out/run.zarr.zip'),
        ('out/run.zarr.zip', 'zip', 'out/run.zarr.zip'),
    ],
)
def test_resolve_store_path_adds_the_store_suffix(path, store, expected):
    sink = ss.specs.ZarrSink(path=path, store=store)
    assert ss.lib.io.resolve_store_path(sink) == Path(expected)


def test_resolve_store_path_formats_the_template():
    sink = ss.specs.ZarrSink(path='{name}')
    assert ss.lib.io.resolve_store_path(sink, format_path=lambda p: 'run') == Path(
        'run.zarr'
    )


def test_resolve_store_path_rejects_a_null_path():
    with pytest.raises(ValueError):
        ss.lib.io.resolve_store_path(ss.specs.ZarrSink(path=None))


# %% read_spec


@pytest.mark.parametrize('suffix', ['.yaml', '.yml', '.json'])
def test_read_spec_dispatches_on_the_suffix(tmp_path, synthetic_sweep, suffix):
    """the one tree of `synthetic.yaml`, written under each suffix, decodes to the
    spec that `read_yaml_spec` reads from the original"""
    tree = sa.lib.io.decode_from_yaml_file(SWEEP_DIR / 'synthetic.yaml')
    path = tmp_path / f'spec{suffix}'
    if suffix == '.json':
        path.write_text(json.dumps(tree))
    else:
        path.write_text(yaml.safe_dump(tree))

    assert ss.read_spec(path) == synthetic_sweep


@pytest.mark.parametrize(
    ('path', 'tag', 'deployed'),
    [
        (SITE_DIR / 'site-captures.yaml', 'site_single_tone', True),
        (SITE_DIR / 'site-cpu.yaml', 'site_single_tone', False),
        (SWEEP_DIR / 'synthetic.yaml', 'single_tone', False),
    ],
    ids=['by_source', 'site_captures_key', 'synthetic'],
)
def test_a_by_source_key_selects_the_deployed_class_of_the_binding(path, tag, deployed):
    plan_cls = ss.lib.bindings.get_controller(tag).implementation.action_cls
    expected = ss.specs.deployed(plan_cls) if deployed else plan_cls

    assert type(ss.read_yaml_spec(path)) is expected

    tree = sa.lib.io.decode_from_yaml_file(path)
    assert ('by_source' in tree) == deployed
    assert type(_decode_spec_tree(tree, path.parent)) is expected


def test_read_spec_forwards_the_sink_overrides():
    spec = ss.read_spec(
        SWEEP_DIR / 'synthetic.yaml', output_path='out', store_backend='zip'
    )
    assert spec.sink.path == 'out'
    assert spec.sink.store == 'zip'


def test_read_spec_rejects_another_suffix(tmp_path):
    with pytest.raises(ValueError):
        ss.read_spec(tmp_path / 'spec.txt')
