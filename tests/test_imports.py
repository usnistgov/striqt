"""import-time side effects of the striqt packages"""

import json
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

    # zarr is not checked because some pytest plugins reify it
    names = ('scipy', 'xarray', 'pandas', 'ruamel.yaml', 'dask', 'dask.array')
    types = {n: repr(type(sys.modules.get(n))) if n in sys.modules else None for n in names}
    # an extension module built without Py_mod_gil re-enables the GIL at import
    types['gil_enabled'] = getattr(sys, '_is_gil_enabled', lambda: True)()
    print(json.dumps(types))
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
    # plugins, and (on python 3.9) linecache scanning sys.modules for __file__
    result = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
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
    assert_lazy(subtests, types, ('scipy', 'xarray', 'pandas', 'ruamel.yaml'))
    assert_absent(subtests, types, ('dask', 'dask.array'))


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
