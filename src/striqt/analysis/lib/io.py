from __future__ import annotations as __

import contextlib
import functools
import importlib
import math
import re
import typing
import warnings
from collections import defaultdict
from collections.abc import Hashable, Mapping
from pathlib import Path

import striqt.waveform as sw

from . import dataarrays, register, util
from .util import np, pd, xr

# re-exported: `striqt.sensor.lib.io` and `striqt.sensor.io` import the decoder from here
from .yaml import decode_from_yaml_file as decode_from_yaml_file

if typing.TYPE_CHECKING:
    import numcodecs
    import zarr
    from typing_extensions import TypeIs

    from .typing import Array, ChunksSize, FileStream, ZarrFormat, ZarrStore

else:
    numcodecs = util.lazy_import('numcodecs')
    zarr = util.lazy_import('zarr')

warnings.filterwarnings(
    'ignore', '.*removed in a Zarr-Python version 3.*', FutureWarning
)


def is_zip_store(path: str | Path) -> bool:
    """return True when `path` ends in ``.zip`` in any letter case, the suffix of a
    zarr zip store."""
    return str(path).lower().endswith('.zip')


def open_store(target: str | Path, *, mode: typing.Literal['r', 'w', 'a']) -> ZarrStore:
    """return the zarr store at `target`.

    `mode` applies to a ``.zip`` path: with ``'r'`` the archive is opened read-only,
    with ``'w'`` the archive is replaced, and with ``'a'`` the archive is created or
    extended. A directory path is opened read-write in every mode. With a URL that
    contains ``simplecache``, `open_store` sets the cache storage of the fsspec
    filesystem to the ``fsspec`` directory under the directory returned by
    `striqt.waveform.util.cache_dir`. `open_store` creates the ``fsspec`` directory
    when absent.

    Args:
        target: a directory path, a path ending in ``.zip``, an fsspec URL, or an
            open store
        mode: the access mode of a ``.zip`` path

    Returns:
        a `ZipStore` for a ``.zip`` path, an fsspec mapper for a URL, `target` for
        a store, and otherwise a directory store (`DirectoryStore` on zarr 2,
        `LocalStore` on zarr 3)

    Raises:
        ValueError: when `target` is not a string, `Path`, or store
    """
    # the zarr 2 and zarr 3 stubs each lack the names of the other version
    storage: typing.Any = importlib.import_module('zarr.storage')
    if _zarr_version() < (3, 0, 0):
        StoreBase = storage.Store
        DirectoryStore = storage.DirectoryStore
    else:
        StoreBase = importlib.import_module('zarr.abc.store').Store
        DirectoryStore = storage.LocalStore

    if isinstance(target, StoreBase):
        store = target
    elif not isinstance(target, (str, Path)):
        raise ValueError('must pass a string or Path savefile or zarr Store')
    elif _is_fsspec_url(target):
        import fsspec

        if 'simplecache' in target:
            p = sw.util.cache_dir() / 'fsspec'
            p.mkdir(exist_ok=True)
            kws = {'cache_storage': str(p)}
        else:
            kws = {}
        fs, _ = fsspec.url_to_fs(target, asynchronous=True, **kws)
        return fs.get_mapper('')
    elif is_zip_store(target):
        store = storage.ZipStore(target, mode=mode, compression=0)
    else:
        store = DirectoryStore(target)

    return store


def dump(
    store: ZarrStore,
    data: xr.DataArray | xr.Dataset,
    *,
    append_dim: str = 'capture',
    compression: bool = True,
    zarr_format: ZarrFormat = 'auto',
    compute: bool = True,
    chunk_bytes: ChunksSize = 50_000_000,
    max_threads: int | None = None,
    **kwargs,
) -> ZarrStore:
    """serialize a dataset into a zarr directory or zipfile"""

    if max_threads is not None:
        numcodecs.blosc.set_nthreads(max_threads)

    # prefer the variable-length string dtype from numpy 2, if available
    string_dtype = getattr(np.dtype, 'StrDType', 'str')

    for name in dict(data.coords):
        if data[name].size == 0:
            continue

        values = data[name].data
        first = values[()] if values.ndim == 0 else values[0]
        if isinstance(first, pd.Timestamp):
            target_dtype = 'datetime64[ns]'
        elif _xarray_version() < (2025, 7, 1) and isinstance(first, str):
            # `string_dtype` replaces a fixed-length string dtype, which may truncate
            # the longer strings of a later append; no test reproduces the truncation
            target_dtype = string_dtype
        else:
            continue

        data = data.assign({name: data[name].astype(target_dtype)})

    exists, kws = _get_store_info(store, zarr_format)
    kws['compute'] = compute

    if exists:
        kws['mode'] = 'a'
        kws['append_dim'] = append_dim

    else:
        # the first write sets the chunking and encodings of every later append
        kws['mode'] = 'w'

        if isinstance(chunk_bytes, int):
            chunks = _choose_chunk_sizes(data, dim=append_dim, data_bytes=chunk_bytes)
            data = data.chunk(chunks)
        elif chunk_bytes == 'auto':
            data = data.chunk('auto')
        else:
            raise TypeError(f'invalid chunk_bytes argument {chunk_bytes!r}')

        if _zarr_version() >= (3, 0, 0):
            kws['encoding'] = _build_encodings_zarr_v3(data, compression=compression)
        else:
            kws['encoding'] = _build_encodings_zarr_v2(data, compression=compression)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', xr.SerializationWarning)
        warnings.simplefilter('ignore', UserWarning)

        return data.to_zarr(store, **kws, **kwargs)


def allocate_store(
    store: ZarrStore,
    template: xr.Dataset,
    *,
    rows: int,
    chunks: Mapping[str, tuple[int, ...]],
    encoding: Mapping[str, Mapping[str, typing.Any]] = {},
    compression: bool = True,
) -> dict[str, typing.Any]:
    """create the arrays of `template` in `store` with `rows` along the `capture` dimension.

    With `compression` True, a variable with a `mantissa_bits` attr is stored with
    the codec returned by `bitshuffle_encoding`.

    Args:
        store: the open zarr store in which the arrays are created
        template: a dataset with ``sizes['capture'] == 0`` and the other coordinates
            populated
        rows: the length of the `capture` dimension in the allocated arrays
        chunks: the chunk shape of each variable, keyed by name, in dimension order
        encoding: xarray encoding entries per variable, applied over the compression
            and chunk entries
        compression: True selects Blosc zstd at clevel 1 for each variable of a
            measurement registered with `compressible` hooks; False selects no
            compression

    Returns:
        the zarr array of each variable with the `capture` dimension, keyed by name

    Raises:
        ValueError: when `template` has no `capture` dimension or a nonzero length
            along it
    """
    if template.sizes.get('capture', None) != 0:
        raise ValueError('template must have length 0 along the capture dimension')

    if _zarr_version() >= (3, 0, 0):
        encodings = _build_encodings_zarr_v3(template, compression=compression)
    else:
        encodings = _build_encodings_zarr_v2(template, compression=compression)

    for name, shape in chunks.items():
        encodings[name]['chunks'] = tuple(shape)
    for name, entries in encoding.items():
        encodings[name].update(entries)

    kws: dict[str, typing.Any] = {
        'mode': 'a',
        'consolidated': False,
        'encoding': dict(encodings),
        **zarr_format_kws(),
    }

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', xr.SerializationWarning)
        warnings.simplefilter('ignore', UserWarning)

        template.to_zarr(store, **kws)

    arrays: dict[str, typing.Any] = {}
    with _write_empty_chunks():
        for name, var in template.variables.items():
            if 'capture' not in var.dims:
                continue
            array = zarr.open_array(store=store, path=str(name), mode='r+')
            shape = list(array.shape)
            shape[var.dims.index('capture')] = rows
            array.resize(tuple(shape))
            arrays[str(name)] = array

    return arrays


def bitshuffle_encoding() -> dict[str, typing.Any]:
    """return the xarray encoding entry that selects Blosc zstd at clevel 1 with bit shuffle.

    Returns:
        ``{'compressor': codec}`` with a `numcodecs.Blosc` under zarr 2, or
        ``{'compressors': [codec]}`` with a `zarr.codecs.BloscCodec` under zarr 3
    """
    if _zarr_version() >= (3, 0, 0):
        codecs: typing.Any = importlib.import_module('zarr.codecs')
        codec = codecs.BloscCodec(cname='zstd', clevel=1, shuffle='bitshuffle')
        return {'compressors': [codec]}
    codec = numcodecs.Blosc(cname='zstd', clevel=1, shuffle=numcodecs.Blosc.BITSHUFFLE)
    return {'compressor': codec}


def _write_empty_chunks() -> typing.ContextManager[typing.Any]:
    """return a context in which an opened zarr array writes its all-fill chunks."""
    if _zarr_version() < (3, 0, 0):
        # zarr 2 defaults to write_empty_chunks=True; zarr 3 defaults to False
        return contextlib.nullcontext()

    config = importlib.import_module('zarr.core.config').config
    return config.set({'array.write_empty_chunks': True})


def load(path: str | Path, chunks: ChunksSize = None, **kwargs) -> xr.Dataset:
    """load and return a dataset or data array.

    Args:
        path: location of the data store, potentially an fsspec string
        chunks: None to load the file without dask, or 'auto' to return a dask
            array with automatically selected chunk sizes
        kwargs: Additional arguments passed into `xr.open_dataset`
    Returns:
        The opened dataset object.
    """

    # the xarray annotation does not admit the store objects of the zarr engine
    store: typing.Any = open_store(path, mode='r')

    result = xr.open_dataset(store, chunks=chunks, engine='zarr', **kwargs)
    result = repair_legacy_attrs(result)

    if chunks is None:
        return result
    else:
        return result.unify_chunks()


_BANDWIDTH_UNITS = re.compile(r'^(dBm|dB|√mW)/(.+)$')
_BANDWIDTH_SUFFIX = re.compile(r' \((dBm|dBW|dB|√mW)/[^)]+\)$')
_POWER_BIN_SUFFIX = '_power_bin'
_CAPTURE_BANDWIDTH_NAMES = frozenset({
    'channel_power_time_series',
    'channel_power_histogram',
    'cyclic_channel_power',
    'channel_power_bin',
    'iq_waveform',
})


def _owner_noise_bandwidth(data: xr.Dataset, coord_name: str) -> float | None:
    """return the `noise_bandwidth` attr of a data variable on the dimension of `coord_name`.

    Returns:
        the attr of the first such data variable, in Hz, or None when `coord_name`
        is a scalar coordinate or no data variable on the dimension has the attr
    """
    coord = data[coord_name]
    if coord.ndim == 0:
        return None
    dim = coord.dims[0]
    for var in data.data_vars.values():
        if dim in var.dims and 'noise_bandwidth' in var.attrs:
            return float(var.attrs['noise_bandwidth'])
    return None


def repair_legacy_attrs(data: xr.Dataset) -> xr.Dataset:
    """return `data` with the power-unit and bandwidth attrs rewritten by the rules below.

    The attrs are rewritten in place. The data values are unchanged. The rewrite
    applies to every variable and coordinate that matches one of these conditions:

    * `channel_power_time_series`, `channel_power_histogram`, `cyclic_channel_power`,
      `iq_waveform`, and the `channel_power_bin` coordinate: `noise_bandwidth` is
      removed, and `long_name` is removed when the text ends in
      ``' (<unit>/<bandwidth>)'``.
    * `long_name` or `standard_name` ending in ``' (<unit>/<bandwidth>)'``: the
      suffix is removed.
    * A variable with `units` starting in ``'√mW'``, a `subcarrier_spacing` attr, and
      equal `noise_bandwidth` and `sample_rate` attrs: `noise_bandwidth` is set to
      the `subcarrier_spacing` attr of the variable.
    * A ``*_power_bin`` coordinate without `noise_bandwidth` and with `units` not
      starting in ``'dB/'``: `noise_bandwidth` is copied from a data variable on the
      dimension of the coordinate.
    * `units` of the form ``'<unit>/<bandwidth>'`` with ``<unit>`` one of ``dBm``,
      ``dB``, or ``√mW`` and ``<bandwidth>`` other than ``Hz``: `units` is set to
      ``'<unit>'``.
    * A data variable on a ``*_power_bin`` dimension, where the coordinate of the
      dimension has `units` equal to ``'dB'``: `noise_bandwidth` is removed.
    * `system_noise` without `standard_name`: `standard_name` is set to
      ``'System noise'``.

    A dataset that matches none of the conditions is returned unchanged.

    Returns:
        the same dataset object
    """
    for name in _CAPTURE_BANDWIDTH_NAMES.intersection(map(str, data.variables)):
        attrs = data[name].attrs
        attrs.pop('noise_bandwidth', None)
        long_name = attrs.get('long_name')
        if isinstance(long_name, str) and _BANDWIDTH_SUFFIX.search(long_name):
            del attrs['long_name']

    for var in data.variables.values():
        for key in ('long_name', 'standard_name'):
            text = var.attrs.get(key)
            if isinstance(text, str):
                var.attrs[key] = _BANDWIDTH_SUFFIX.sub('', text)

    for var in data.variables.values():
        attrs = var.attrs
        units = str(attrs.get('units', ''))
        is_correlator = (
            units.startswith('√mW')
            and 'subcarrier_spacing' in attrs
            and 'sample_rate' in attrs
            and attrs.get('noise_bandwidth') == attrs['sample_rate']
        )
        if is_correlator:
            attrs['noise_bandwidth'] = float(attrs['subcarrier_spacing'])

    for name in data.coords:
        if (
            str(name).endswith(_POWER_BIN_SUFFIX)
            and 'noise_bandwidth' not in data[name].attrs
        ):
            if str(data[name].attrs.get('units', '')).startswith('dB/'):
                continue
            bandwidth = _owner_noise_bandwidth(data, str(name))
            if bandwidth is not None:
                data[name].attrs['noise_bandwidth'] = bandwidth

    for var in data.variables.values():
        match = _BANDWIDTH_UNITS.match(str(var.attrs.get('units', '')))
        if match is None or match.group(2) == 'Hz':
            # a unit per Hz denotes a spectral density and is kept
            continue
        var.attrs['units'] = match.group(1)

    for var in data.data_vars.values():
        for dim in var.dims:
            if not str(dim).endswith(_POWER_BIN_SUFFIX) or dim not in data.coords:
                continue
            if data[dim].attrs.get('units') == 'dB':
                var.attrs.pop('noise_bandwidth', None)

    if 'system_noise' in data.variables:
        data['system_noise'].attrs.setdefault('standard_name', 'System noise')

    return data


def load_attrs(path: str | Path) -> dict[str, typing.Any]:
    """load and return the attrs metadata dictionary from the given zarr store"""

    with open_store(path, mode='r') as store:
        array = zarr.open(store)
        return array.attrs.asdict()


class _FileStreamBase:
    _refs: list[typing.Any]
    _pending: list[typing.Any]
    _loop: bool = False

    def __init__(
        self,
        path,
        *,
        skip_samples=0,
        dtype='complex64',
        xp=np,
        **capture_dict: typing.Any,
    ):
        self._leftover = None
        self._position = None
        self._skip_samples = skip_samples
        self.dtype = dtype
        self._xp = xp
        self._capture_dict = capture_dict
        self.seek(0)

    def close(self):
        pass

    def _cast_ref(self, ref: typing.Any) -> Array:
        """convert one array reference from the file into a (port, sample) array"""
        raise NotImplementedError

    def read(self, count: int | None = None) -> Array | None:
        if count == 0:
            return None

        if self._leftover is None:
            tally = 0
            array_list: list[Array] = []
        else:
            tally = self._leftover.shape[1]
            array_list = [self._leftover]

        while count is None or tally < count:
            try:
                ref = self._pending.pop(0)
            except IndexError:
                if count is None:
                    break
                elif self._loop and len(self._refs) > 0:
                    self._pending = list(self._refs)
                    ref = self._pending.pop(0)
                else:
                    raise ValueError('too few samples in the file')

            if not hasattr(ref, 'shape') or ref.ndim != 2:
                continue

            x = self._cast_ref(ref)
            array_list.append(x)
            tally += x.shape[1]

        iq = self._xp.concatenate(array_list, axis=1)
        self._capture_dict[dataarrays.PORT_DIM] = list(range(iq.shape[0]))

        if count is None:
            self._leftover = None
            return iq

        self._leftover = iq[:, count:]
        if self._position is None:
            self._position = count
        else:
            self._position += count
        return iq[:, :count]

    def seek(self, pos):
        self._leftover = None
        self._position = pos

    def get_capture_fields(self) -> dict:
        return self._capture_dict


class MATNewFileStream(_FileStreamBase):
    def __init__(
        self,
        path,
        *,
        backend_sample_rate: float,
        key: str | None = None,
        skip_samples=0,
        dtype='complex64',
        loop=False,
        xp=np,
        **meta,
    ):
        kws = {
            'backend_sample_rate': backend_sample_rate,
            'skip_samples': skip_samples,
            'dtype': dtype,
            'xp': xp,
        }

        import h5py  # type: ignore

        self._fd = h5py.File(path, 'r')
        self._loop = loop
        self._key = key

        super().__init__(path, **(kws | meta))

    def close(self):
        self._fd.close()

    def _cast_ref(self, ref: typing.Any) -> Array:
        raw = np.asarray(ref)
        input_dtype = np.result_type(raw.dtype[0], complex)
        return raw.view(input_dtype).astype(self.dtype)

    def seek(self, pos):
        if pos == self._position:
            return

        super().seek(pos)

        if self._key:
            iq = np.atleast_2d(self._fd[self._key])
            self._refs = [iq]
        elif '#refs#' in self._fd:
            self._refs = list(self._fd['#refs#'].values())
        else:
            raise OSError('no data references found in file')

        self._pending = list(self._refs)
        self.read(self._skip_samples + pos)


class MATLegacyFileStream(_FileStreamBase):
    def __init__(
        self,
        path,
        backend_sample_rate: float,
        key: str = 'waveform',
        skip_samples=0,
        dtype='complex64',
        xp=np,
        loop=False,
        **meta,
    ):
        from scipy import io as sio

        available = self.list_variables(path)

        if key not in available:
            raise KeyError(
                f'key {key!r} does not point to array data. valid array keys: {available!r}'
            )

        self._fd = sio.loadmat(path, variable_names=[key], squeeze_me=True)
        self._key = key
        self._loop = loop

        super().__init__(
            path,
            skip_samples=skip_samples,
            dtype=dtype,
            xp=xp,
            backend_sample_rate=backend_sample_rate,
            **meta,
        )

    @staticmethod
    def list_variables(path: str) -> list[str]:
        from scipy import io as sio

        return [name for (name, shape, _) in sio.whosmat(path) if len(shape) > 0]

    def close(self):
        pass

    def _cast_ref(self, ref: typing.Any) -> Array:
        return self._xp.asarray(ref, ref.dtype).astype(self.dtype)

    def seek(self, pos):
        if pos == self._position:
            return

        super().seek(pos)

        iq = np.atleast_2d(self._fd[self._key])
        self._refs = [iq]
        self._pending = list(self._refs)
        self.read(self._skip_samples + pos)


class NPYFileStream(_FileStreamBase):
    def __init__(
        self,
        path,
        backend_sample_rate: float,
        skip_samples=0,
        dtype='complex64',
        loop=False,
        xp=np,
        **meta,
    ):
        self._data = xp.asarray(np.atleast_2d(np.load(path))).astype(dtype, copy=False)
        self._loop = loop

        self.meta = meta

        super().__init__(
            path,
            skip_samples=skip_samples,
            dtype=dtype,
            xp=xp,
            backend_sample_rate=backend_sample_rate,
            **meta,
        )

    def close(self):
        pass

    def read(self, count: int | None = 0) -> Array | None:
        if count == 0:
            return None

        xp = self._xp

        if self._leftover is None:
            tally = 0
            array_list = []
        else:
            tally = self._leftover.shape[1]
            array_list = [self._leftover]

        while count is None or tally < count:
            try:
                ref = self._refs.pop(0)
            except IndexError:
                if count is None:
                    break
                elif self._loop:
                    ref = self._data
                else:
                    raise ValueError('too few samples in the file')

            if not hasattr(ref, 'shape') or ref.ndim < 2:
                continue

            array_list.append(ref)
            tally += ref.shape[1]

        iq = xp.concatenate(array_list, axis=1)
        self._capture_dict[dataarrays.PORT_DIM] = list(range(iq.shape[0]))

        if count is None:
            self._leftover = None
            return iq

        self._leftover = iq[:, count:]
        if self._position is None:
            self._position = count
        else:
            self._position += count
        return iq[:, :count]

    def seek(self, pos):
        if pos == self._position:
            return

        super().seek(pos)

        self._refs = [self._data]
        self.read(self._skip_samples + pos)


class TDMSFileStream(_FileStreamBase):
    def __init__(
        self,
        path,
        skip_samples=0,
        dtype='complex64',
        loop=False,
        xp=np,
        **meta,
    ):
        try:
            from nptdms import TdmsFile
        except ImportError:
            raise ImportError('install nptdms to open TDMS file streams')

        self._fd = TdmsFile.read(path)
        self._header_fd, self._iq_fd = self._fd.groups()

        super().__init__(
            path,
            skip_samples=skip_samples,
            dtype=dtype,
            xp=xp,
            **meta,
        )

        self._position = 0

    def close(self):
        self._fd.close()

    def read(self, count: int | None = None):
        xp = self._xp

        offset = self._position or 0

        size = int(self._fd['header_fd']['total_samples'][0])
        ref_level = self._fd['header_fd']['reference_level_dBm'][0]

        if count is None:
            count = size

        if size < count:
            raise ValueError(
                f'requested {count} samples but file capture length is {size} samples'
            )

        scale = 10 ** (float(ref_level) / 20.0) / np.iinfo(xp.int16).max
        i, q = self._fd['iq_fd'].channels()
        iq = xp.empty((2 * count,), dtype=xp.int16)
        iq[offset * 2 :: 2] = xp.asarray(i[offset : count + offset])
        iq[1 + offset * 2 :: 2] = xp.asarray(q[offset : count + offset])

        self._position = (self._position or 0) + count

        float_dtype = np.finfo(np.dtype(self.dtype)).dtype
        iq = (iq * float_dtype.type(scale)).view(self.dtype)

        return iq[np.newaxis, :].copy()

    def get_capture_fields(self):
        fs = self._header_fd['IQ_samples_per_second'][0]
        fc = self._header_fd['carrier_frequency'][0]
        duration = self._header_fd['header_fd']['total_samples'][0] * fs

        return dict(
            self._capture_dict,
            backend_sample_rate=fs,
            center_frequency=fc,
            duration=duration,
        )


def open_bare_iq(
    path,
    *args,
    format='auto',
    skip_samples=0,
    dtype='complex64',
    loop: bool = False,
    xp=np,
    **kws,
) -> FileStream:
    if format in ('auto', None):
        format = Path(path).suffix

    if format == '.tdms':
        cls = TDMSFileStream
    elif format == '.mat':
        try:
            MATLegacyFileStream.list_variables(path)
        except NotImplementedError:
            cls = MATNewFileStream
        else:
            cls = MATLegacyFileStream
    elif format == '.npy':
        cls = NPYFileStream
    else:
        raise ValueError(f'unsupported file format "{format}"')

    return cls(
        path,
        *args,
        loop=loop,
        skip_samples=skip_samples,
        dtype=dtype,
        xp=xp,
        **kws,
    )


def _is_fsspec_url(url_string: Path | str) -> TypeIs[str]:
    if isinstance(url_string, Path):
        return False

    import fsspec.core

    protocol, _ = fsspec.core.split_protocol(url_string)
    return protocol is not None


def release_version(version: str) -> tuple[int, ...]:
    """return the release segment of the PEP 440 string `version`.

    Returns:
        the release numbers, without the pre-release, post-release, development,
        and local segments

    Raises:
        packaging.version.InvalidVersion: when `version` is not a PEP 440 version
    """
    from packaging.version import Version

    return Version(version).release


@functools.cache
def _zarr_version() -> tuple[int, ...]:
    return release_version(zarr.__version__)


@functools.cache
def _xarray_version() -> tuple[int, ...]:
    return release_version(xr.__version__)


def zarr_format_kws(zarr_format: ZarrFormat = 'auto') -> dict[str, int]:
    """return the `to_zarr` keyword argument that selects the zarr format.

    Args:
        zarr_format: 2, 3, or ``'auto'`` for the major version of the installed zarr

    Returns:
        ``{'zarr_version': 2}`` or ``{'zarr_format': 3}``

    Raises:
        TypeError: when `zarr_format` is not 2, 3, or ``'auto'``
    """
    if isinstance(zarr_format, str):
        zarr_format = zarr_format.lower()

    if zarr_format == 'auto':
        zarr_format = 2 if _zarr_version() < (3, 0, 0) else 3
    elif zarr_format not in (2, 3):
        raise TypeError('zarr_format must be one of (2,3,"auto")')

    if zarr_format == 2:
        return {'zarr_version': 2}
    else:
        return {'zarr_format': 3}


def _get_store_info(store, zarr_format: ZarrFormat = 'auto') -> tuple[bool, dict]:
    kws = zarr_format_kws(zarr_format)

    if _zarr_version() < (3, 0, 0):
        exists = len(store) > 0
    else:
        sync = importlib.import_module('zarr.core.sync').sync
        exists = not sync(store.is_empty(''))

    return exists, kws


def _choose_chunk_sizes(
    ds: xr.Dataset | xr.DataArray, data_bytes=100_000_000, dim: str = 'capture'
) -> dict[str, int]:
    """pick chunk and chunk sizing for each data variable in data"""
    chunks = {dim: ds.sizes[dim]}

    if data_bytes is None:
        return chunks

    for da in ds.data_vars.values():
        if da.nbytes < data_bytes:
            continue
        else:
            reduction = math.ceil(da.nbytes / data_bytes)

        reduce_dim = str(da.dims[-1])
        if reduce_dim == dim:
            continue

        chunk_size = max(1, da.sizes[reduce_dim] // reduction)

        if reduce_dim not in chunks or chunk_size < chunks[reduce_dim]:
            chunks[reduce_dim] = chunk_size

    return chunks


def _is_compressible(
    name: Hashable, info_map: dict[str, register.AnalysisInfo]
) -> bool:
    """return True when `name` is a registered measurement with compressible output."""
    meas_info = info_map.get(name)
    return meas_info is not None and meas_info.hooks.compressible


def _build_encodings_zarr_v3(data, compression=True):
    # zarr 3 modules, absent from the zarr 2 stubs
    codec_pipeline: typing.Any = importlib.import_module('zarr.core.codec_pipeline')
    if isinstance(compression, codec_pipeline.Codec):
        compressors = [compression]
    elif compression:
        codecs: typing.Any = importlib.import_module('zarr.codecs')
        compressors = [codecs.BloscCodec(cname='zstd', clevel=1, shuffle='shuffle')]
    else:
        compressors = None

    encodings = defaultdict(dict)
    info_map = register.measurements_by_name()

    for name, var in data.variables.items():
        if compression is True and 'mantissa_bits' in var.attrs:
            encodings[name].update(bitshuffle_encoding())
        elif not _is_compressible(name, info_map) or issubclass(
            var.dtype.type, np.str_
        ):
            encodings[name]['compressors'] = None
        else:
            encodings[name]['compressors'] = compressors

    return encodings


def _build_encodings_zarr_v2(data, compression=True):
    if isinstance(compression, numcodecs.abc.Codec):  # type: ignore
        compressor = compression
    elif compression:
        compressor = numcodecs.Blosc('zstd', clevel=1)
    else:
        compressor = None

    encodings = defaultdict(dict)
    info_map = register.measurements_by_name()

    for name in data.data_vars:
        if compression is True and 'mantissa_bits' in data[name].attrs:
            encodings[name].update(bitshuffle_encoding())
        elif not _is_compressible(name, info_map):
            encodings[name]['compressor'] = None
        else:
            encodings[name]['compressor'] = compressor

    return encodings
