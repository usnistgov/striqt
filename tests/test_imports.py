"""import-time side effects of the striqt packages"""

import json
import os
import subprocess
import sys
import textwrap

import pytest

LAZY_IMPORT_CHECK = textwrap.dedent(
    """
    import json
    import sys
    import striqt.cli
    import striqt.waveform
    import striqt.analysis
    import striqt.sensor
    import numpy as np

    # read before any spec is constructed, since construction builds the schema
    unbuilt_classes = (
        striqt.analysis.specs.Capture,
        striqt.analysis.specs.Analysis,
        striqt.sensor.specs.SoapyCapture,
        striqt.sensor.specs.Sweep,
    )
    built = [cls.__name__ for cls in unbuilt_classes if cls.__pydantic_complete__]

    class ToySpec(striqt.analysis.specs.Analysis):
        pass

    @striqt.analysis.register.dimension
    def toy_dim(capture, spec):
        return 2

    @striqt.analysis.register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_dim],
    )
    def toy(iq, capture, **kwargs):
        return np.zeros((1, 2), dtype='float32')

    capture = striqt.analysis.specs.Capture(duration=1e-4, sample_rate=1e6)
    toy(np.zeros((1, 100), dtype='complex64'), capture, as_xarray='delayed')

    # zarr is not checked because some pytest plugins reify it
    names = ('scipy', 'xarray', 'pandas', 'yaml', 'ruamel.yaml', 'dask', 'dask.array')
    types = {n: repr(type(sys.modules.get(n))) if n in sys.modules else None for n in names}
    # an extension module built without Py_mod_gil re-enables the GIL at import
    gil_enabled = getattr(sys, '_is_gil_enabled', lambda: True)()
    print(json.dumps({**types, 'built spec classes': built, 'gil_enabled': gil_enabled}))
    """
)

FIGURES_IMPORT_CHECK = textwrap.dedent(
    """
    import json
    import sys
    import striqt.figures

    names = (
        'scipy', 'xarray', 'pandas', 'matplotlib', 'dask.array',
        'striqt.figures.ticker', 'striqt.figures.notebook_env',
    )
    print(json.dumps({n: repr(type(sys.modules.get(n))) if n in sys.modules else None for n in names}))
    """
)


def module_types_in_fresh_interpreter(code: str) -> dict:
    # a fresh interpreter isolates the check from conftest imports, pytest
    # plugins, and (on python 3.9) linecache scanning sys.modules for __file__.
    # `PYTHON_GIL=0` in the environment would keep the GIL off after the import of a
    # module that does not declare Py_mod_gil
    env = {k: v for k, v in os.environ.items() if k != 'PYTHON_GIL'}
    result = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def assert_lazy(subtests, types: dict, names):
    for name in names:
        with subtests.test(msg=f'{name} stays lazy'):
            assert types[name] is not None and 'LazyModule' in types[name], (
                f'reified {name}: {types[name]}'
            )


def assert_absent(subtests, types: dict, names):
    for name in names:
        with subtests.test(msg=f'{name} is not imported'):
            assert types[name] is None, f'accidental import of {name}'


def test_lazy_import(subtests):
    types = module_types_in_fresh_interpreter(LAZY_IMPORT_CHECK)
    assert_lazy(subtests, types, ('scipy', 'xarray', 'pandas', 'yaml', 'ruamel.yaml'))
    assert_absent(subtests, types, ('dask', 'dask.array'))


def test_spec_schemas_are_not_built_at_import():
    # `SpecBase` defers the schema build of a spec class to the first validation,
    # so the import of the striqt packages does not build the schema of a class in
    # `unbuilt_classes`
    types = module_types_in_fresh_interpreter(LAZY_IMPORT_CHECK)
    assert types['built spec classes'] == []


@pytest.mark.free_threaded
def test_gil_stays_disabled_after_import():
    """on a free-threaded build, importing the four packages leaves the GIL off: every
    extension module they load declares Py_mod_gil"""
    types = module_types_in_fresh_interpreter(LAZY_IMPORT_CHECK)
    assert types['gil_enabled'] is False


def test_striqt_figures(subtests):
    types = module_types_in_fresh_interpreter(FIGURES_IMPORT_CHECK)
    assert_lazy(subtests, types, ('scipy', 'xarray', 'pandas', 'matplotlib'))
    # these modules import matplotlib and pandas eagerly, so the check above holds
    # only while striqt.figures does not import either
    assert_absent(
        subtests,
        types,
        ('striqt.figures.ticker', 'striqt.figures.notebook_env', 'dask.array'),
    )
