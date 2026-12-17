"""import and removal of the extension modules named by action specs."""

from __future__ import annotations as __

import dataclasses
import hashlib
import importlib
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib import register

from . import bindings
from .actions.registry import registry as action_registry

if TYPE_CHECKING:
    from .. import specs

OnChange = Literal['reload', 'keep']


@dataclasses.dataclass(frozen=True)
class LoadedExtension:
    """an imported extension module and the registrations made by its import."""

    import_name: str
    """the `import_name` of the `extensions` block"""
    directory: Path
    """the resolved directory that holds the module file or the package directory"""
    path_entry: str | None
    """the entry inserted into ``sys.path`` for the import, or None without one"""
    fingerprint: str
    """the SHA-256 hex digest of the ``.py`` files of the module"""
    modules: tuple[str, ...]
    """the names of the modules under `directory` that an unload removes from
    ``sys.modules``"""
    binding_keys: tuple[str, ...]
    """the sensor binding keys registered by the import"""
    analysis: dict[str, list[Any]]
    """the entries added to each container of the analysis registry by the import, keyed
    by the name of the container"""
    action_types: tuple[Any, ...]
    """the action spec types with a runner registered by the import"""


_lock = threading.RLock()
_loaded: dict[str, LoadedExtension] = {}


def loaded_extensions() -> dict[str, LoadedExtension]:
    """return the loaded extensions, keyed by `import_name`."""
    with _lock:
        return dict(_loaded)


def load_extension(
    spec: specs.Extension, root_dir: str | Path, *, on_change: OnChange = 'reload'
) -> LoadedExtension | None:
    """import the module named by `spec`, in place of one loaded from another directory.

    The return value is selected by 4 cases:

    - `spec.import_name` is None: a module is not imported, but a
      `spec.import_path` other than the first entry of ``sys.path`` is inserted
      first.
    - No module is loaded under `spec.import_name`: the module is imported.
    - The module is loaded, and `spec.import_path` is None or names the directory
      of the loaded module: a module is not imported.
    - The module is loaded from another directory: `on_change` selects the import.

    When an import raises, `load_extension` removes what the import added: the
    registrations, the ``sys.path`` entry, and the modules under the directory of
    `spec`. A module unloaded for that import is then imported again
    from its directory. The function logs on the ``sweep`` logger at WARNING when
    an imported module does not bind a sensor.

    Args:
        spec: the `extensions` block of an action spec
        root_dir: the directory against which a relative `spec.import_path` is
            resolved
        on_change: ``'reload'`` unloads the loaded module and imports the module in
            the directory of `spec`; ``'keep'`` leaves the loaded module in place

    Returns:
        the record of the module loaded under `spec.import_name`, or None when
        `spec.import_name` is None

    Raises:
        FileNotFoundError: if `spec.import_path` is relative and `root_dir` does not
            exist, or if the resolved `spec.import_path` is not a directory
        OSError: if `spec.import_path` is relative and `root_dir` is not a directory
        ImportError: if the module cannot be imported
    """
    with _lock:
        path = _resolve_import_path(spec, root_dir)

        if spec.import_name is None:
            if path is not None:
                _insert_path(path)
            return None

        loaded = _loaded.get(spec.import_name)
        if loaded is None:
            return _import(spec.import_name, path)

        if path is None or path.resolve() == loaded.directory or on_change == 'keep':
            return loaded

        unload_extension(spec.import_name)
        try:
            return _import(spec.import_name, path)
        except BaseException:
            # the unloaded module is imported from `loaded.directory` again, so the
            # bindings removed by the unload are registered when the caller handles
            # the exception
            _import(loaded.import_name, loaded.directory)
            raise


def unload_extension(import_name: str) -> None:
    """remove the module loaded under `import_name` and the registrations of its import.

    The sensor bindings, the mock bindings derived from those bindings, the
    measurements, the coordinates, the dimensions, the signal triggers, and the
    action runners registered by the import are removed. The module and each module
    imported from the same directory during the import are removed from
    ``sys.modules``. The ``sys.path`` entry inserted for the import is removed. The
    cache of each function decorated with `sw.util.lru_cache` in a module that
    remains loaded is emptied. A spec decoded
    before the call keeps its class and its controller.

    Args:
        import_name: the `import_name` of a loaded extension; a name that is not
            loaded is skipped
    """
    with _lock:
        loaded = _loaded.pop(import_name, None)
        if loaded is not None:
            _remove(loaded)


def reload_extension(import_name: str) -> LoadedExtension:
    """unload the module loaded under `import_name` and import it from the same directory.

    Raises:
        KeyError: if an extension is not loaded under `import_name`
        ImportError: if the module cannot be imported; the extension is then not
            loaded
    """
    with _lock:
        loaded = _loaded[import_name]
        unload_extension(import_name)
        return _import(import_name, loaded.directory)


def pending_change(spec: specs.Extension, root_dir: str | Path) -> str | None:
    """return how the extension named by `spec` differs from the loaded module.

    Returns:
        a sentence that names `spec.import_name` and the loaded directory, when
        `spec` names another directory or a ``.py`` file of the loaded module
        differs from its content at the import; None when `spec.import_name` is
        None, is not loaded, or is loaded unchanged

    Raises:
        FileNotFoundError: if `spec.import_name` is loaded and either
            `spec.import_path` is relative and `root_dir` does not exist, or the
            resolved `spec.import_path` is not a directory
        OSError: if `spec.import_name` is loaded, `spec.import_path` is relative, and
            `root_dir` is not a directory
    """
    with _lock:
        if spec.import_name is None or spec.import_name not in _loaded:
            return None
        loaded = _loaded[spec.import_name]

        path = _resolve_import_path(spec, root_dir)
        if path is not None and path.resolve() != loaded.directory:
            return (
                f'the extension {spec.import_name!r} is loaded from '
                f'{str(loaded.directory)!r}, not from {str(path.resolve())!r}'
            )

        module = sys.modules.get(spec.import_name)
        if module is not None and _fingerprint(module) != loaded.fingerprint:
            return (
                f'a file of the extension {spec.import_name!r} in '
                f'{str(loaded.directory)!r} changed after the import'
            )
        return None


def _resolve_import_path(spec: specs.Extension, root_dir: str | Path) -> Path | None:
    """return `spec.import_path` joined to `root_dir`, or None for a None path."""
    if spec.import_path is None:
        return None

    path = Path(spec.import_path)
    if not path.is_absolute():
        root = Path(root_dir)
        if not root.exists():
            raise FileNotFoundError(f'root_path {str(root_dir)!r} does not exist')
        if not root.is_dir():
            raise OSError(f'root_path {str(root_dir)!r} is not a directory')
        path = root / path

    if not path.is_dir():
        raise FileNotFoundError(
            f'extension import_path {str(path)!r} is not a directory'
        )
    return path


def _insert_path(path: Path) -> str | None:
    """insert `path` first in ``sys.path`` unless `path` is the first entry.

    Returns:
        the inserted entry, or None when `path` is not inserted
    """
    if sys.path and path == Path(sys.path[0]):
        return None
    sys.path.insert(0, str(path))
    return str(path)


def _module_files(module: Any) -> list[Path]:
    """return the ``.py`` files of `module`: the file, or the files under a package."""
    search = getattr(module, '__path__', None)
    if search:
        return sorted(p for entry in search for p in Path(entry).rglob('*.py'))
    file = getattr(module, '__file__', None)
    return [] if file is None else [Path(file)]


def _fingerprint(module: Any) -> str:
    """return the SHA-256 hex digest computed over the name and the content of each
    file listed by `_module_files` for `module`."""
    digest = hashlib.sha256()
    for file in _module_files(module):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def _added_modules(before: set[str], directory: Path | None) -> tuple[str, ...]:
    """return the names of the modules under `directory` that are in ``sys.modules``
    and not in `before`."""
    added = []
    for name in sys.modules.keys() - before:
        file = getattr(sys.modules[name], '__file__', None)
        if file is None or directory is None:
            continue
        if directory in Path(file).resolve().parents:
            added.append(name)
    return tuple(sorted(added))


def _module_directory(module: Any) -> Path:
    """return the resolved directory that holds the file or the package of `module`."""
    file = Path(module.__file__).resolve()
    return file.parents[1] if file.name == '__init__.py' else file.parent


def _registered_by(names: set[str]) -> tuple[list[str], dict[str, list[Any]]]:
    """return the keys of the bindings and the analysis registry entries for the
    classes and functions defined in the modules named by `names`."""
    keys = [k for k, cls in bindings.registry.items() if cls.__module__ in names]

    registry = register.registry
    analysis: dict[str, list[Any]] = {}
    for field in dataclasses.fields(registry):
        container = getattr(registry, field.name)
        analysis[field.name] = [
            key for key in container if getattr(key, '__module__', None) in names
        ]
    funcs = [registry.measurements[t].func for t in analysis['measurements']]
    func_names = {func.__name__ for func in funcs}
    analysis['names'] = [n for n in registry.names if n in func_names]
    analysis['caches'] = [f for f in registry.caches if f in funcs]
    analysis['signal_trigger'] = [
        key for key in registry.signal_trigger if key in funcs or key in func_names
    ]
    return keys, analysis


def _import(import_name: str, path: Path | None) -> LoadedExtension:
    """import `import_name` with `path` first in ``sys.path``, and store the
    `LoadedExtension` record of the import in `_loaded`."""
    directory = None if path is None else path.resolve()
    path_entry = None if path is None else _insert_path(path)

    modules_before = set(sys.modules)
    bindings_before = set(bindings.registry)
    analysis_before = register.registry_snapshot()
    actions_before = set(action_registry)

    def added(directory: Path | None, fingerprint: str = '') -> LoadedExtension:
        return LoadedExtension(
            import_name=import_name,
            directory=Path.cwd() if directory is None else directory,
            path_entry=path_entry,
            fingerprint=fingerprint,
            modules=_added_modules(modules_before, directory),
            binding_keys=tuple(
                k for k in bindings.registry if k not in bindings_before
            ),
            analysis=register.registry_added(analysis_before),
            action_types=tuple(t for t in action_registry if t not in actions_before),
        )

    importlib.invalidate_caches()
    try:
        module = importlib.import_module(import_name)
    except BaseException:
        _remove(added(directory))
        raise

    loaded = added(_module_directory(module), _fingerprint(module))
    if import_name in modules_before:
        # the module was imported before this call, so its registrations are found
        # by the module name of each registered object
        keys, analysis = _registered_by({import_name})
        loaded = dataclasses.replace(
            loaded, modules=(import_name,), binding_keys=tuple(keys), analysis=analysis
        )
    _loaded[import_name] = loaded

    if not loaded.binding_keys:
        sa.util.get_logger('sweep').warning(
            f'imported extension module {import_name!r}, but it did not bind a sensor'
        )
    return loaded


def _remove(loaded: LoadedExtension) -> None:
    """remove the registrations, modules, and ``sys.path`` entry recorded in `loaded`."""
    bindings.unregister(loaded.binding_keys)
    register.registry_remove(loaded.analysis)
    for action_type in loaded.action_types:
        action_registry.pop(action_type, None)

    for func in list(sw.util._caches):
        if getattr(func, '__module__', None) in loaded.modules:
            del sw.util._caches[func]
    sw.util.clear_caches()
    sa.specs.doc.describe_spec_fields.cache_clear()

    for name in loaded.modules:
        sys.modules.pop(name, None)
    sys.modules.pop(loaded.import_name, None)
    if loaded.path_entry is not None and loaded.path_entry in sys.path:
        sys.path.remove(loaded.path_entry)
