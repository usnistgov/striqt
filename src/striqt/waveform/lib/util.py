from __future__ import annotations as __

import collections
import contextlib
import functools
import importlib.util
import os
import sys
import threading
import weakref
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional, TypeVar, cast

_lazy_import_locks = collections.defaultdict(threading.RLock)


# Python 3.9 to 3.11 swap the class of a lazy module before running the body, so a
# second thread that reads an attribute during the load sees a module with an empty
# namespace. Python 3.12 holds a lock through the load instead
class _LazyModule(ModuleType):
    """a module that runs its body on the first attribute access, once, under a lock.

    The module lock is held through the load, and the loading thread re-enters
    without a second load.
    """

    def __getattribute__(self, attr: str) -> Any:
        __spec__ = object.__getattribute__(self, '__spec__')
        loader_state = __spec__.loader_state
        with loader_state['lock']:
            if object.__getattribute__(self, '__class__') is _LazyModule:
                __class__ = loader_state['__class__']
                if loader_state['is_loading']:
                    return __class__.__getattribute__(self, attr)
                loader_state['is_loading'] = True

                __dict__ = __class__.__getattribute__(self, '__dict__')
                original_name = __spec__.name
                attrs_then = loader_state['__dict__']
                attrs_updated = {
                    key: value
                    for key, value in __dict__.items()
                    if key not in attrs_then or id(value) != id(attrs_then[key])
                }
                __spec__.loader.exec_module(self)
                if (
                    original_name in sys.modules
                    and sys.modules[original_name] is not self
                ):
                    raise ValueError(
                        f'module object for {original_name!r} substituted in '
                        'sys.modules during a lazy load'
                    )
                __dict__.update(attrs_updated)
                if isinstance(self, _LazyModule):
                    object.__setattr__(self, '__class__', __class__)

        return getattr(self, attr)

    def __delattr__(self, attr: str) -> None:
        self.__getattribute__(attr)
        delattr(self, attr)


class _LazyLoader(importlib.util.LazyLoader):
    """a `LazyLoader` that makes a module a `_LazyModule`, loaded under a lock."""

    def exec_module(self, module: ModuleType) -> None:
        spec = module.__spec__
        assert spec is not None
        spec.loader = self.loader
        module.__loader__ = self.loader
        spec.loader_state = {
            '__dict__': module.__dict__.copy(),
            '__class__': module.__class__,
            'lock': threading.RLock(),
            'is_loading': False,
        }
        module.__class__ = _LazyModule


def lazy_import(module_name: str, package: str | None = None) -> ModuleType:
    """return a module object that imports on first attribute access.

    The returned object is registered in ``sys.modules`` under `module_name`. A
    dotted `module_name` is also bound as an attribute of its parent package, as
    ``import a.b`` does.

    Args:
        module_name: the absolute module name, or a relative name with `package`
        package: the anchor package of a relative `module_name`, as for
            `importlib.util.find_spec`

    Returns:
        the lazy module, or the module already in ``sys.modules``

    Raises:
        ImportError: if no module spec is found for `module_name`
    """
    # see https://docs.python.org/3/library/importlib.html#implementing-lazy-imports

    # in case the lazy_import call itself happens in a thread
    with _lazy_import_locks[module_name]:
        try:
            ret = sys.modules[module_name]
            return ret
        except KeyError:
            pass

        spec = importlib.util.find_spec(module_name, package=package)
        if spec is None or spec.loader is None:
            raise ImportError(f'no module found named "{module_name}"')
        spec.loader = _LazyLoader(spec.loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        # the import system binds a submodule onto its parent package, but find_spec
        # plus module_from_spec does not. A later `import a.b` statement returns the
        # sys.modules entry without binding it either
        parent, _, child = module_name.rpartition('.')
        if parent and parent in sys.modules:
            setattr(sys.modules[parent], child, module)

    return module


if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from .typing import LRUWrapped, P, R

    try:
        import cupy as cp  # ty: ignore[import-not-found]
    except ModuleNotFoundError:
        cp = None

    import array_api_compat
    import numpy as np
    import pandas as pd
    import scipy
    import xarray as xr

else:
    np = lazy_import('numpy')
    pd = lazy_import('pandas')
    xr = lazy_import('xarray')
    scipy = lazy_import('scipy')
    array_api_compat = lazy_import('array_api_compat')
    try:
        cp = lazy_import('cupy')
    except ImportError:
        cp = None


# %% function call caching

# `_caches` holds weak references, so the cache of a function in an unloaded module
# is collected with the function
_caches: weakref.WeakSet[Any] = weakref.WeakSet()


@functools.wraps(functools.lru_cache)
def lru_cache(
    maxsize: int | None = 128, typed: bool = False
) -> Callable[[Callable[P, R]], LRUWrapped[P, R]]:
    # the type hint matches the wrapped function, which is assumed to take only
    # hashable arguments
    func = functools.lru_cache(maxsize, typed)

    @functools.wraps(func)
    def wrap(wrapee: Callable[P, R]) -> LRUWrapped[P, R]:
        wrapped = func(wrapee)
        _caches.add(wrapped)
        return cast('LRUWrapped[P, R]', wrapped)

    return wrap


def cache_dir() -> Path:
    """return the directory of the striqt on-disk caches.

    The directory is ``STRIQT_CACHE_DIR`` when that environment variable is set and
    not empty, otherwise the platformdirs user cache directory for ``striqt``. The
    directory is created if absent.

    Raises:
        OSError: if the directory cannot be created
    """
    override = os.environ.get('STRIQT_CACHE_DIR')
    if override:
        dir = Path(override)
    else:
        import platformdirs

        dir = Path(platformdirs.user_cache_dir('striqt'))
    dir.mkdir(parents=True, exist_ok=True)
    return dir


def _cache_shelf_path() -> str:
    # pickles written by one Python version may not load in another, and a GIL and a
    # free-threaded process of one version must not write one dbm file, so the cache
    # file is per version and ABI ('t' on a free-threaded build; unset on Windows)
    pyver = f'{sys.version_info.major}.{sys.version_info.minor}'
    abi = getattr(sys, 'abiflags', '')
    return str(cache_dir() / f'calls-py{pyver}{abi}.db')  # python 3.9 shelve needs str


_cache_shelf_disabled = False


# any exception from the shelf disables the cache for the process, because the macOS
# dbm backend corrupts the shelf under eviction and then raises UnicodeDecodeError, a
# ValueError that would otherwise be mistaken for a bad argument to the wrapped
# function
def _discard_cache_shelf(ex: BaseException) -> None:
    """disable the disk cache for this process and delete the cache files.

    A `UserWarning` names the deleted files and `ex`.
    """
    global _cache_shelf_disabled
    import glob
    import warnings

    _cache_shelf_disabled = True
    filename = _cache_shelf_path()

    for path in glob.glob(f'{filename}*'):
        Path(path).unlink(missing_ok=True)

    warnings.warn(f'deleted the unusable disk cache {filename!r} after {ex!r}')


_cache_shelf: Optional[tuple[Any, threading.Lock]] = None
_cache_shelf_open_lock = threading.Lock()


def _get_cache_shelf() -> tuple[Any, threading.Lock]:
    """open the disk shelf once per process and return it with its access lock.

    Raises:
        dbm.error: the shelf file cannot be opened after deleting a file written by
            another dbm backend
    """
    # functools.cache runs concurrent first calls in both threads on a free-threaded
    # build, and two shelve.open calls on one dbm file corrupt it on macOS, so the memo
    # is a module global behind a lock
    global _cache_shelf

    with _cache_shelf_open_lock:
        if _cache_shelf is None:
            _cache_shelf = _open_cache_shelf()
        return _cache_shelf


def _open_cache_shelf() -> tuple[Any, threading.Lock]:
    import dbm
    import glob
    import shelve

    filename = _cache_shelf_path()

    try:
        shelf = shelve.open(filename, writeback=True)  # noqa: SIM115
    except dbm.error:
        # Cache file was created with a different dbm backend (e.g., different
        # Python version). Delete and recreate.
        for path in glob.glob(f'{filename}*'):
            Path(path).unlink(missing_ok=True)
        shelf = shelve.open(filename, writeback=True)  # noqa: SIM115

    # sync is forced on each operation already
    shelf.__del__ = lambda: None
    return shelf, threading.Lock()


def _make_lru_key(func, args, kwargs) -> str:
    import base64
    import pickle

    def fix_arg(obj):
        if isinstance(obj, ModuleType):
            return repr(obj)
        else:
            return obj

    p = pickle.dumps((
        (func.__name__,),
        tuple(fix_arg(v) for v in args),
        tuple((k, fix_arg(v)) for k, v in kwargs.items()),
    ))

    # Use base64 encoding to avoid key collisions from decode(errors='replace')
    return base64.b64encode(p).decode('ascii')


def persistent_cache(
    maxsize: int = 128,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """memoize the results of a function in a disk shelf shared across processes.

    The shelf holds at most `maxsize` entries. The entry evicted past that limit is
    unspecified. A fault reading or writing the shelf disables the cache for the
    process, deletes the cache files with a `UserWarning`, and lets the call proceed
    uncached. An unpicklable result counts as a write fault. Only the exceptions of
    the wrapped function reach the caller.

    Args:
        maxsize: the number of entries kept in the shelf

    Returns:
        a decorator that returns a wrapper with the signature of the wrapped function
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            if _cache_shelf_disabled:
                return func(*args, **kwargs)

            try:
                shelf, lock = _get_cache_shelf()
            except Exception as ex:
                _discard_cache_shelf(ex)
                return func(*args, **kwargs)

            key = _make_lru_key(func, args, kwargs)

            with lock:
                try:
                    access_order = collections.OrderedDict().fromkeys(shelf.keys())
                    if key in shelf:
                        access_order.move_to_end(key)
                        hit = shelf[key]
                        # a read populates shelve's writeback cache, so skipping the
                        # sync defers the write to interpreter shutdown, where the
                        # pickle import it needs is no longer available
                        shelf.sync()
                        return hit
                except Exception as ex:
                    _discard_cache_shelf(ex)
                    return func(*args, **kwargs)

                # outside the try, where the exceptions of `func` would be mistaken
                # for shelf faults
                result = func(*args, **kwargs)

                try:
                    # Add to cache
                    shelf[key] = result
                    access_order[key] = None
                    access_order.move_to_end(key)

                    # Evict if over limit
                    if len(access_order) > maxsize:
                        oldest_key, _ = access_order.popitem(last=False)
                        del shelf[oldest_key]

                    shelf.sync()
                except Exception as ex:
                    _discard_cache_shelf(ex)

            return result

        wrapper.__wrapped__ = func
        return wrapper

    return decorator


def clear_caches():
    for cache in list(_caches):
        cache.cache_clear()


def qualified_name(obj: Any) -> str:
    """return the module-qualified name of a class or function"""
    return f'{obj.__module__}.{obj.__name__}'


class CacheInfo(NamedTuple):
    """the counts returned by the `cache_info` of an `lru_cache`"""

    hits: int
    misses: int
    maxsize: Optional[int]
    currsize: int


def cache_info() -> dict[str, Any]:
    """return the `cache_info` of each cache cleared by `clear_caches`, keyed by the
    module-qualified name of the cached function."""
    caches = list(_caches)
    return {
        qualified_name(getattr(c, '__wrapped__', c)): c.cache_info() for c in caches
    }


# %% registries

K = TypeVar('K')
V = TypeVar('V')

_registry_lock = threading.RLock()
_registries: dict[str, Registry[Any, Any]] = {}


class Registry(dict[K, V]):
    """a mapping of the objects registered in a process.

    The methods `register` and `unregister` hold a module-level lock.
    """

    def __init__(
        self, name: str | None = None, *, duplicate: type[Exception] = TypeError
    ) -> None:
        """store `name` and `duplicate`, and list a named instance for the module
        functions.

        Args:
            name: the key of the instance in the return value of
                `snapshot_registries`; None leaves the instance out
            duplicate: the exception type raised by `register` for a registered key

        Raises:
            ValueError: if another instance has the same `name`
        """
        super().__init__()
        self.name = name
        self.duplicate = duplicate
        if name is not None:
            with _registry_lock:
                if name in _registries:
                    raise ValueError(f'a registry named {name!r} already exists')
                _registries[name] = self

    def register(self, key: K, value: V) -> None:
        """set `value` under `key`.

        Raises:
            Exception: the `duplicate` type, if `key` is already registered
        """
        with _registry_lock:
            if key in self:
                raise self.duplicate(f'{key!r} is already registered')
            self[key] = value

    def unregister(self, keys: Iterable[K]) -> None:
        """remove `keys`; a key that is not registered is skipped."""
        with _registry_lock:
            for key in keys:
                self.pop(key, None)


def snapshot_registries() -> dict[str, dict[Any, Any]]:
    """return a copy of the contents of each named `Registry`, keyed by the name."""
    with _registry_lock:
        return {name: dict(registry) for name, registry in _registries.items()}


def restore_registries(snapshot: dict[str, dict[Any, Any]]) -> None:
    """set the contents of each `Registry` named in `snapshot` to the saved contents.

    Each instance is modified in place.

    Args:
        snapshot: a return value of `snapshot_registries`
    """
    with _registry_lock:
        for name, saved in snapshot.items():
            _registries[name].clear()
            _registries[name].update(saved)


def added_to_registries(snapshot: dict[str, dict[Any, Any]]) -> dict[str, list[Any]]:
    """return the keys of each named `Registry` that are not in `snapshot`.

    Args:
        snapshot: a return value of `snapshot_registries`

    Returns:
        the keys registered since `snapshot`, keyed by the name of the `Registry`
    """
    with _registry_lock:
        return {
            name: [key for key in registry if key not in snapshot.get(name, {})]
            for name, registry in _registries.items()
        }


def remove_from_registries(added: dict[str, list[Any]]) -> None:
    """remove the keys listed under each name in `added` from the `Registry` with
    that name.

    Args:
        added: keys to remove, keyed by the name of the `Registry`
    """
    with _registry_lock:
        for name, keys in added.items():
            _registries[name].unregister(keys)


@contextlib.contextmanager
def registry_scope() -> Generator[None, None, None]:
    """restore the contents of each named `Registry` at the exit of the context."""
    snapshot = snapshot_registries()
    try:
        yield
    finally:
        restore_registries(snapshot)


# %% numbers
def ceildiv(a: int, b: int) -> int:
    """return the ceiling of ``a / b`` by integer arithmetic"""
    return -(-a // b)


@lru_cache()
def find_float_inds(seq: tuple[str | float, ...]) -> list[bool]:
    """return a list to flag whether each element can be converted to float"""

    ret = []
    for s in seq:
        try:
            float(s)
        except ValueError:
            ret.append(False)
        else:
            ret.append(True)
    return ret
