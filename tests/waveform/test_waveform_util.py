"""striqt.waveform.lib.util: lazy imports and the disk-backed call cache"""

from __future__ import annotations

import importlib
import json
import pathlib
import sys
import threading
import types
from collections import UserDict

import pytest
from conftest import disk_shelf_getter

from striqt.waveform.lib import util


class _Shelf(UserDict):
    """an in-memory shelf that raises from the operations named in `faults`"""

    def __init__(self, *faults: str):
        self.faults = set(faults)
        self.synced = 0
        super().__init__()

    def _check(self, op: str):
        if op in self.faults:
            # what the macOS dbm backend raises once the file is corrupt.
            # UnicodeDecodeError is a ValueError subclass, so a caller mistakes the
            # fault for a bad argument
            raise UnicodeDecodeError('utf-8', b'\x80', 0, 1, 'invalid start byte')

    def keys(self):
        self._check('keys')
        return super().keys()

    def __setitem__(self, key, value):
        self._check('setitem')
        super().__setitem__(key, value)

    def sync(self):
        self._check('sync')
        self.synced += 1


@pytest.fixture
def shelf(monkeypatch, tmp_path):
    """install a fresh `_Shelf` with its file path under `tmp_path` and return the
    shelf."""
    fake = _Shelf()
    monkeypatch.setattr(util, '_cache_shelf_path', lambda: str(tmp_path / 'calls.db'))
    monkeypatch.setattr(util, '_cache_shelf_disabled', False)
    monkeypatch.setattr(util, '_get_cache_shelf', lambda: (fake, threading.Lock()))
    return fake


# %% cache_dir


def test_cache_dir_follows_the_environment_override(monkeypatch, tmp_path):
    monkeypatch.setenv('STRIQT_CACHE_DIR', str(tmp_path / 'caches'))

    assert util.cache_dir() == tmp_path / 'caches'
    assert (tmp_path / 'caches').is_dir()


def test_cache_dir_defaults_to_the_platformdirs_user_cache(monkeypatch):
    import platformdirs

    monkeypatch.setenv('STRIQT_CACHE_DIR', '')

    assert str(util.cache_dir()) == platformdirs.user_cache_dir('striqt')


def test_shelf_path_is_per_python_version_under_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setenv('STRIQT_CACHE_DIR', str(tmp_path))

    path = util._cache_shelf_path()

    assert isinstance(path, str)  # python 3.9 shelve rejects Path
    assert pathlib.Path(path).parent == tmp_path
    pyver = f'{sys.version_info.major}.{sys.version_info.minor}'
    assert (
        pathlib.Path(path).name == f'calls-py{pyver}{getattr(sys, "abiflags", "")}.db'
    )


def test_shelf_path_separates_free_threaded_from_gil_builds(monkeypatch, tmp_path):
    """a free-threaded build (abiflags 't') and a GIL build of one version name
    different shelf files"""
    monkeypatch.setenv('STRIQT_CACHE_DIR', str(tmp_path))

    monkeypatch.setattr(sys, 'abiflags', '', raising=False)
    gil_path = util._cache_shelf_path()
    monkeypatch.setattr(sys, 'abiflags', 't', raising=False)
    ft_path = util._cache_shelf_path()

    assert gil_path != ft_path
    assert pathlib.Path(ft_path).name.endswith('t.db')


def test_get_cache_shelf_opens_once_across_threads(monkeypatch, tmp_path):
    """concurrent first calls share one shelf: `_open_cache_shelf` runs once"""
    import concurrent.futures

    # conftest replaces the module attribute with the in-memory shelf at import
    monkeypatch.setattr(util, '_get_cache_shelf', disk_shelf_getter)
    monkeypatch.setattr(util, '_cache_shelf', None)
    opened = []

    def fake_open():
        opened.append(threading.get_ident())
        return UserDict(), threading.Lock()

    monkeypatch.setattr(util, '_open_cache_shelf', fake_open)

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: util._get_cache_shelf(), range(32)))

    assert len(opened) == 1
    assert all(r is results[0] for r in results)


# %% persistent_cache


def test_a_hit_returns_the_cached_value_without_recomputing(shelf):
    calls = []

    @util.persistent_cache()
    def square(x):
        calls.append(x)
        return x * x

    assert square(3) == 9
    assert square(3) == 9
    assert calls == [3]


def test_the_shelf_keeps_at_most_maxsize_entries(shelf):
    @util.persistent_cache(maxsize=2)
    def square(x):
        return x * x

    for x in (1, 2, 3):
        square(x)

    assert len(shelf) == 2


def test_an_unreadable_shelf_falls_back_to_computing(shelf, tmp_path):
    shelf.faults.add('keys')
    corrupt = tmp_path / 'calls.db'
    corrupt.write_bytes(b'\x80 not a dbm file')

    @util.persistent_cache()
    def square(x):
        return x * x

    with pytest.warns(UserWarning):
        assert square(4) == 16

    # the file contains only recomputable results, so the file is deleted rather
    # than failing again
    assert not corrupt.exists()
    assert util._cache_shelf_disabled
    # later calls skip the shelf entirely instead of warning once per call
    assert square(5) == 25


def test_a_failing_write_still_returns_the_result(shelf):
    shelf.faults.add('setitem')

    @util.persistent_cache()
    def square(x):
        return x * x

    with pytest.warns(UserWarning):
        assert square(6) == 36


def test_a_failing_open_falls_back_to_computing(monkeypatch, shelf):
    def boom():
        raise OSError('no such directory')

    monkeypatch.setattr(util, '_get_cache_shelf', boom)

    @util.persistent_cache()
    def square(x):
        return x * x

    with pytest.warns(UserWarning):
        assert square(7) == 49


def test_the_wrapped_functions_own_error_propagates_unchanged(shelf):
    """a `ValueError` raised by the wrapped function propagates unchanged, and the
    shelf stays enabled and empty"""

    @util.persistent_cache()
    def get_window(name):
        raise ValueError('Unknown window type.')

    with pytest.raises(ValueError, match='Unknown window type'):
        get_window('nosuchwindow')

    assert not util._cache_shelf_disabled
    assert len(shelf) == 0


# %% lazy_import


def test_lazy_import_binds_a_submodule_onto_its_imported_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, 'json.tool', raising=False)
    monkeypatch.delattr(json, 'tool', raising=False)

    module = util.lazy_import('json.tool')

    assert json.tool is module
    assert importlib.import_module('json.tool') is module


def test_lazy_import_loads_once_under_concurrent_first_access(monkeypatch, tmp_path):
    """2 threads reading an attribute of an unloaded lazy module both see the loaded
    module. The module body blocks on an event until the second thread has asked for
    the attribute, so the second access lands during the load."""
    name = 'striqt_lazy_probe'
    gate = types.ModuleType(f'{name}_gate')
    gate.loading = threading.Event()
    gate.release = threading.Event()
    monkeypatch.setitem(sys.modules, gate.__name__, gate)
    (tmp_path / f'{name}.py').write_text(
        f'import {gate.__name__} as gate\n'
        'gate.loading.set()\n'
        'gate.release.wait()\n'
        'VALUE = 1\n'
        'LOADS = globals().get("LOADS", 0) + 1\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    module = util.lazy_import(name)

    seen = []
    errors = []
    reading = threading.Event()

    def read():
        try:
            reading.set()
            seen.append(module.VALUE)
        except Exception as ex:
            errors.append(ex)

    first = threading.Thread(target=read, daemon=True)
    first.start()
    assert gate.loading.wait(5)
    reading.clear()
    second = threading.Thread(target=read, daemon=True)
    second.start()
    assert reading.wait(5)
    gate.release.set()
    first.join(5)
    second.join(5)

    assert errors == []
    assert seen == [1, 1]
    assert module.LOADS == 1


# %% cache_info


def test_cache_info_counts_the_calls_since_clear_caches() -> None:
    @util.lru_cache()
    def negate(x: int) -> int:
        return -x

    name = f'{__name__}.negate'

    negate(1)
    util.clear_caches()
    assert util.cache_info()[name].currsize == 0

    negate(2)
    negate(2)
    info = util.cache_info()[name]
    assert (info.misses, info.hits, info.currsize) == (1, 1, 1)

    util.clear_caches()
    assert util.cache_info()[name].currsize == 0


# %% Registry


def test_register_raises_the_duplicate_type_and_keeps_the_first_value() -> None:
    registry = util.Registry(duplicate=KeyError)
    registry.register('a', 1)
    with pytest.raises(KeyError):
        registry.register('a', 2)
    assert registry == {'a': 1}

    registry.unregister(['a', 'not registered'])
    assert registry == {}


def test_a_second_registry_with_the_same_name_raises(monkeypatch) -> None:
    monkeypatch.setattr(util, '_registries', {})
    util.Registry('same')
    with pytest.raises(ValueError):
        util.Registry('same')


def test_added_keys_are_removed_and_a_snapshot_is_restored_in_place(
    monkeypatch,
) -> None:
    monkeypatch.setattr(util, '_registries', {})
    named = util.Registry('named')
    unnamed = util.Registry()
    named.register('kept', 0)

    snapshot = util.snapshot_registries()
    assert snapshot == {'named': {'kept': 0}}

    with util.registry_scope():
        named.register('added', 1)
        unnamed.register('added', 1)
        assert util.added_to_registries(snapshot) == {'named': ['added']}

        util.remove_from_registries({'named': ['added', 'not registered']})
        assert util.added_to_registries(snapshot) == {'named': []}

        del named['kept']
        named.register('second', 2)

    assert named == {'kept': 0}
    assert util.snapshot_registries()['named'] is not named
    assert unnamed == {'added': 1}
