"""file I/O for action specs, calibration data, and zarr stores"""

from __future__ import annotations as __

import contextlib
import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Optional, overload

from pydantic import Field

import striqt.analysis as sa
from striqt.analysis.lib.util import np, xr

from .. import specs

if TYPE_CHECKING:
    from .typing import ZarrStore


def resolve_store_path(
    spec: specs.ZarrSink,
    *,
    format_path: specs.paths.PathFormatter | None = None,
) -> Path:
    """return the path of the zarr store that `open_store` opens for `spec`.

    The path ends in ``.zarr.zip`` when `spec.path` ends in ``.zip`` or `spec.store`
    is ``'zip'``, and otherwise in ``.zarr``.

    Args:
        spec: the sink block with the `path` and `store` type
        format_path: expands the ``{fields}`` of `spec.path`; None leaves the path
            as is

    Raises:
        ValueError: if `spec.path` is None
    """
    if spec.path is None:
        raise ValueError('sink.path is null, but a zarr store needs a path')
    spec_path = spec.path

    if format_path is not None:
        spec_path = format_path(spec_path)

    spec_path = Path(spec_path)
    name = spec_path.name.lower()

    if spec.store == 'zip' or name.endswith('.zip'):
        if name.endswith('.zarr.zip'):
            return spec_path
        if name.endswith('.zip'):
            return spec_path.with_name(spec_path.name[: -len('.zip')] + '.zarr.zip')
        return spec_path.with_name(spec_path.name + '.zarr.zip')
    if name.endswith('.zarr'):
        return spec_path
    return spec_path.with_name(spec_path.name + '.zarr')


def open_store(
    spec: specs.ZarrSink,
    *,
    format_path: specs.paths.PathFormatter | None = None,
    force=False,
) -> ZarrStore:
    """open a new zarr store at `spec.path` for writing.

    A zip store is opened at a ``.zarr.zip`` path when `spec.path` ends in ``.zip``
    or `spec.store` is ``'zip'``. Otherwise a directory store is opened at a
    ``.zarr`` path. Missing parent directories are created.

    Args:
        spec: the sink block with the `path` and `store` type
        format_path: expands the ``{fields}`` of `spec.path`; None leaves the path
            as is
        force: if True, a store already at the path is removed; if False, an
            occupied path is rejected

    Raises:
        ValueError: if `spec.path` is None
        FileExistsError: if a non-empty store is at the path and `force` is False
    """
    fixed_path = resolve_store_path(spec, format_path=format_path)
    fixed_path.parent.mkdir(parents=True, exist_ok=True)
    occupied = fixed_path.is_file() or (
        fixed_path.is_dir() and any(fixed_path.iterdir())
    )
    if occupied and not force:
        raise FileExistsError(f'a store is already at {str(fixed_path)!r}')
    if occupied:
        if fixed_path.is_dir():
            shutil.rmtree(fixed_path)
        else:
            fixed_path.unlink()
    return sa.open_store(fixed_path, mode='w')


def read_yaml_spec(
    path: str | Path,
    *,
    type: type[specs.ActionBase] | None = None,
    output_path: Optional[str] = None,
    store_backend: Optional[str] = None,
    extensions: Literal['reload', 'keep'] = 'reload',
) -> specs.ActionBase:
    """decode the action spec in the yaml file at `path`.

    The `extensions` block of the file is imported before decoding. A relative
    `extensions.import_path` is resolved against the directory of the file.

    Args:
        path: the yaml file
        type: the action spec class of the returned spec; None selects the class
            bound under the ``binding`` tag
        output_path: replaces `sink.path` in the returned spec when given
        store_backend: replaces `sink.store` of a `Sweep` spec when given
        extensions: ``'reload'`` imports the `extensions` block in place of a module
            loaded under the same name from another directory; ``'keep'`` leaves
            the loaded module in place

    Returns:
        an instance of `type`, of the bound class when `type` is None, or of the
        mock class of the binding when the file has a ``mock_source`` entry

    Raises:
        ValidationError: if the file does not validate as the spec class, or
            if `type` is None and the tag is not the key of a registered binding
        TypeError: if `store_backend` is given and the `sink` of the spec is not a
            `ZarrSink`
        FileNotFoundError: if `extensions.import_path` does not exist
    """

    tree = sa.lib.io.decode_from_yaml_file(path)
    return _decode_spec_tree(
        tree,
        Path(path).resolve().parent,
        type=type,
        output_path=output_path,
        store_backend=store_backend,
        extensions=extensions,
    )


def read_json_spec(
    path: str | Path,
    *,
    type: type[specs.ActionBase] | None = None,
    output_path: Optional[str] = None,
    store_backend: Optional[str] = None,
    extensions: Literal['reload', 'keep'] = 'reload',
) -> specs.ActionBase:
    """decode the action spec in the json file at `path`.

    The file has the schema of a yaml spec without ``!include`` directives. The
    `extensions` block of the file is imported before decoding. A relative
    `extensions.import_path` is resolved against the directory of the file.

    Args:
        path: the json file
        type: the action spec class of the returned spec; None selects the class
            bound under the ``binding`` tag
        output_path: replaces `sink.path` in the returned spec when given
        store_backend: replaces `sink.store` of a `Sweep` spec when given
        extensions: ``'reload'`` imports the `extensions` block in place of a module
            loaded under the same name from another directory; ``'keep'`` leaves
            the loaded module in place

    Returns:
        an instance of `type`, of the bound class when `type` is None, or of the
        mock class of the binding when the file has a ``mock_source`` entry

    Raises:
        ValidationError: if the file does not validate as the spec class, or
            if `type` is None and the tag is not the key of a registered binding
        TypeError: if `store_backend` is given and the `sink` of the spec is not a
            `ZarrSink`
        FileNotFoundError: if `extensions.import_path` does not exist
    """
    with open(path, 'rb') as buf:
        tree = json.loads(buf.read())

    return _decode_spec_tree(
        tree,
        Path(path).resolve().parent,
        type=type,
        output_path=output_path,
        store_backend=store_backend,
        extensions=extensions,
    )


def read_spec(
    path: str | Path,
    *,
    type: type[specs.ActionBase] | None = None,
    output_path: Optional[str] = None,
    store_backend: Optional[str] = None,
    extensions: Literal['reload', 'keep'] = 'reload',
) -> specs.ActionBase:
    """decode the action spec in the yaml or json file at `path` by its suffix.

    A ``.yaml`` or ``.yml`` suffix selects `read_yaml_spec`, and ``.json`` selects
    `read_json_spec`. The suffix comparison ignores case.

    Args:
        path: the yaml or json file
        type: the action spec class of the returned spec; None selects the class
            bound under the ``binding`` tag
        output_path: replaces `sink.path` in the returned spec when given
        store_backend: replaces `sink.store` of a `Sweep` spec when given
        extensions: ``'reload'`` imports the `extensions` block in place of a module
            loaded under the same name from another directory; ``'keep'`` leaves
            the loaded module in place

    Returns:
        an instance of `type`, of the bound class when `type` is None, or of the
        mock class of the binding when the file has a ``mock_source`` entry

    Raises:
        ValueError: if the suffix of `path` is none of ``.yaml``, ``.yml``, or
            ``.json``
        ValidationError: if the file does not validate as the spec class, or
            if `type` is None and the tag is not the key of a registered binding
        TypeError: if `store_backend` is given and the `sink` of the spec is not a
            `ZarrSink`
        FileNotFoundError: if `extensions.import_path` does not exist
    """
    suffix = Path(path).suffix
    if suffix.lower() in ('.yaml', '.yml'):
        reader = read_yaml_spec
    elif suffix.lower() == '.json':
        reader = read_json_spec
    else:
        raise ValueError(f'expected a .yaml, .yml, or .json spec file, not {suffix!r}')
    return reader(
        path,
        type=type,
        output_path=output_path,
        store_backend=store_backend,
        extensions=extensions,
    )


def read_zarr_spec(
    path: str | Path,
    *,
    type: type[specs.ActionBase] | None = None,
    output_path: Optional[str] = None,
    store_backend: Optional[str] = None,
    extension_root: str | Path | None = None,
    extensions: Literal['reload', 'keep'] = 'reload',
) -> specs.ActionBase:
    """decode the sweep spec saved in the attrs of the zarr store at `path`.

    The `extensions` block of the attrs is imported before decoding. The spec is
    decoded from the ``binding`` attr, the ``mock_source`` attr, and the attrs
    that name fields of the sweep class.

    Args:
        path: the zarr store, a ``.zarr`` directory or ``.zarr.zip`` archive
        type: the sweep class of the returned spec; None selects the class bound
            under the saved ``binding`` tag, and a saved ``mock_source``
            attr selects the mock class of that binding
        output_path: replaces `sink.path` in the returned spec when given
        store_backend: replaces `sink.store` of a `Sweep` spec when given
        extension_root: the directory against which a relative
            `extensions.import_path` is resolved; None selects the directory that
            contains the store
        extensions: ``'reload'`` imports the `extensions` block in place of a module
            loaded under the same name from another directory; ``'keep'`` leaves
            the loaded module in place

    Returns:
        an instance of `type`, of the bound sweep class when `type` is None, or of
        the mock class of the binding when the store has a ``mock_source`` attr

    Raises:
        ValidationError: if the attrs do not validate as the sweep class, or
            if `type` is None and the tag is not the key of a registered binding
        TypeError: if `store_backend` is given and the `sink` of the spec is not a
            `ZarrSink`
        FileNotFoundError: if `extensions.import_path` or `extension_root` does not
            exist
    """
    attrs = sa.lib.io.load_attrs(path)

    if extension_root is None:
        extension_root = Path(path).resolve().parent

    sweep_cls = _resolve_sweep_cls(
        attrs, extension_root, type=type, extensions=extensions
    )

    # without a registered binding, the `Sweep` fields select the attrs and the
    # tagged union decode reports the unknown tag
    fields_cls = specs.Sweep if sweep_cls is None else sweep_cls
    fields = set(sa.specs.helpers.field_names(fields_cls))
    fields |= {specs.structs.BINDING_TAG_FIELD, 'mock_source'}
    tree = {k: v for k, v in attrs.items() if k in fields}

    return _decode_sweep(
        tree, sweep_cls, output_path=output_path, store_backend=store_backend
    )


def _decode_spec_tree(
    tree: dict[str, Any],
    extension_root: str | Path,
    *,
    type: type[specs.ActionBase] | None = None,
    output_path: Optional[str] = None,
    store_backend: Optional[str] = None,
    extensions: Literal['reload', 'keep'] = 'reload',
) -> specs.ActionBase:
    """decode an action spec from the dict form of a YAML or JSON file.

    The `extensions` block of `tree` is imported before decoding.
    ``tree['binding']`` is set in place to the name of the class returned by
    `_resolve_sweep_cls` when `tree` has a ``mock_source`` entry other than None and
    the ``binding`` value of `tree` is a registry key.
    """
    sweep_cls = _resolve_sweep_cls(
        tree, extension_root, type=type, extensions=extensions
    )
    return _decode_sweep(
        tree, sweep_cls, output_path=output_path, store_backend=store_backend
    )


def _resolve_sweep_cls(
    tree: dict[str, Any],
    extension_root: str | Path,
    *,
    type: type[specs.ActionBase] | None = None,
    extensions: Literal['reload', 'keep'] = 'reload',
) -> type[specs.ActionBase] | None:
    """return the spec class of `tree` after importing the `extensions` block of `tree`.

    The tag of `tree` is looked up in the registry after the import. The return
    value is selected by 4 rules, applied in order:

    - the ``binding`` value of `tree` is not a registry key: `type`, which is None
      when `type` is not given;
    - `tree` has a ``mock_source`` entry other than None: the mock class of the
      binding;
    - `type` is given: `type`;
    - otherwise: the class bound under the tag.

    ``tree['binding']`` is set in place to the name of the mock class when the mock
    class is returned.

    Raises:
        ValidationError: if the `extensions` block of `tree` does not validate as
            `specs.Extension`
        FileNotFoundError: if `extensions.import_path` is relative and
            `extension_root` does not exist, or if the resolved
            `extensions.import_path` is not a directory
        OSError: if `extensions.import_path` is relative and `extension_root` is not
            a directory
        ImportError: if the extension module cannot be imported
    """
    from .bindings import get_controller, get_registry
    from .extensions import load_extension

    if 'extensions' in tree:
        ext = specs.Extension.from_dict(tree['extensions'])
        load_extension(ext, extension_root, on_change=extensions)

    tag = tree.get(specs.structs.BINDING_TAG_FIELD, None)
    mock_source = tree.get('mock_source', None)

    if not isinstance(tag, str) or tag not in get_registry():
        bound_cls = None
    elif mock_source is not None:
        bound_cls = get_controller(tag, mock_source).implementation.action_cls
        # `tree` validates as `bound_cls` only when the tag field of `tree` equals
        # the class name
        tree[specs.structs.BINDING_TAG_FIELD] = bound_cls.__name__
        return _class_for_shape(bound_cls, tree)
    else:
        bound_cls = get_controller(tag).implementation.action_cls

    return _class_for_shape(bound_cls if type is None else type, tree)


def _class_for_shape(
    spec_cls: type[specs.ActionBase] | None, tree: dict[str, Any]
) -> type[specs.ActionBase] | None:
    """return the class for the shape of `tree`: `spec_cls`, or its deployed class.

    The return value is ``specs.deployed(spec_cls)`` when `tree` has a ``by_source``
    key and `spec_cls` is a `CapturePlan` subclass, and `spec_cls` otherwise.
    """
    if (
        spec_cls is not None
        and 'by_source' in tree
        and issubclass(spec_cls, specs.CapturePlan)
    ):
        return specs.deployed(spec_cls)
    return spec_cls


def _decode_sweep(
    tree: dict[str, Any],
    sweep_cls: type[specs.ActionBase] | None,
    *,
    output_path: str | None = None,
    store_backend: str | None = None,
) -> specs.ActionBase:
    """decode `tree` as `sweep_cls` and apply the sink path and store overrides.

    When `sweep_cls` is None, `tree` is decoded against the tagged union of all
    registered bindings.

    Raises:
        ValidationError: if `tree` does not validate as `sweep_cls`, or if
            `sweep_cls` is None and no binding is registered under the tag of `tree`
        TypeError: if `store_backend` is given and the decoded `sink` is not a
            `ZarrSink`
    """
    if sweep_cls is None:
        from .bindings import get_tagged_sweep_type

        sweep_cls = get_tagged_sweep_type()

    if isinstance(sweep_cls, type):
        spec = sweep_cls.from_dict(tree)
    else:
        tagged = Annotated[
            sweep_cls, Field(discriminator=specs.structs.BINDING_TAG_FIELD)
        ]
        spec = sa.specs.helpers.convert(tree, tagged)

    sink = spec.sink
    if store_backend is not None:
        if not isinstance(sink, specs.ZarrSink):
            raise TypeError(
                'store_backend applies only to a Sweep spec with a ZarrSink'
            )
        sink = sink.replace(store=store_backend)
    if output_path is not None:
        sink = sink.replace(path=output_path)

    if sink is spec.sink:
        return spec
    return spec.replace(sink=sink)


def read_tdms_iq(
    path: Path | str,
    duration: float | None = None,
    *,
    master_clock_rate,
    dtype='complex64',
    skip_samples=0,
    array_backend: specs.types.ArrayBackend,
) -> tuple[np.ndarray, specs.FileCapture]:
    from ..bindings import tdms_file

    source_spec = tdms_file.schema.source(
        master_clock_rate=master_clock_rate, path=str(path)
    )
    with tdms_file.from_source_spec(source_spec) as source:
        source.arm(**source.capture_spec.to_dict())
        iq, _ = source.read_iq()
        capture = source.capture_spec

    return iq, capture


@overload
def read_calibration(
    path: None, format_path: specs.paths.PathFormatter | None = None
) -> None: ...


@overload
def read_calibration(
    path: str | Path, format_path: specs.paths.PathFormatter | None = None
) -> xr.Dataset: ...


@sa.util.lru_cache()
def read_calibration(
    path: str | Path | None, format_path: specs.paths.PathFormatter | None = None
) -> xr.Dataset | None:
    """read the Y-factor corrections dataset at `path` into memory.

    The dataset is loaded and the file handle is closed before return. Repeated
    calls with equal arguments return the cached dataset.

    Args:
        path: the netCDF file written by `save_calibration`, or None
        format_path: the formatter of the ``{field}`` templates in `path`, or None to
            open `path` as written

    Returns:
        the loaded `Dataset`, or None when `path` is None

    Raises:
        FileNotFoundError: if the formatted path does not exist
    """
    if path is None:
        return None

    # `format_path` blocks on the source id until the radio opens, so the modules
    # that the read needs are loaded during that wait
    _ = xr.__version__
    with contextlib.suppress(ImportError):
        import netCDF4  # noqa: F401

    if format_path is not None:
        path = format_path(path)

    # the cached result is read from several threads. The HDF5 library is not thread
    # safe in every build, so the netCDF handle is closed before return
    with xr.open_dataset(path) as dataset:
        return dataset.load()


def save_calibration(path: str | Path, corrections: xr.Dataset) -> None:
    """write the Y-factor corrections dataset to the netCDF file at `path`.

    The parent directory is created if absent. The caches of `read_calibration` and
    of the calibration lookups are cleared, so a later read returns `corrections`.
    """
    from .compute import cal_lookups

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    corrections.to_netcdf(path)
    # the overloads of `read_calibration` hide the `lru_cache` wrapper from ty
    cached_read: Any = read_calibration
    cached_read.cache_clear()
    cal_lookups.lookup_power_correction.cache_clear()
    cal_lookups.lookup_system_noise_power.cache_clear()
