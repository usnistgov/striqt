"""sinks that write or collect the analyzed dataset of each acquisition.

Every sink is constructed from a `Sweep` and reads the `sink` block of that sweep.
A sink receives one dataset per burst segment of a capture with `burst` above 1.
"""

from __future__ import annotations as __

import itertools as itertools
import math
import os
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, cast

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib.util import np, xr

from .. import specs as specs
from . import compute, controller, io, util

if TYPE_CHECKING:
    import shutil
    import zipfile

    import zarr

    from striqt.analysis.lib.stores import StagedMetadataStore
else:
    shutil = sa.util.lazy_import('shutil')
    zipfile = sa.util.lazy_import('zipfile')
    zarr = sa.util.lazy_import('zarr')


class Zipper:
    """archive a ``.zarr`` directory into a ``.zarr.zip`` file of stored entries."""

    BUFFER_SIZE = 10 * 1024 * 1024
    temp_dir: str

    def __init__(self, zip_path: str | Path, force: bool = False):
        self.zip_path = Path(zip_path)

        if self.zip_path.exists() and not force:
            raise OSError(f'file "{self.zip_path!s}" already exists')
        elif force:
            logger = sa.util.get_logger('sink')
            logger.warning(f'will overwrite existing "{self.zip_path!s}"')

        self.temp_dir = str(self.zip_path.with_suffix(''))

    @classmethod
    def from_zarr(
        cls,
        input_dir: str | Path,
        out_file: str | Path | None = None,
        force: bool = False,
    ) -> Zipper:
        """return a `Zipper` for the existing zarr directory `input_dir`.

        Args:
            input_dir: the ``.zarr`` directory to archive
            out_file: the zip path; None selects `input_dir` with ``.zip`` appended
            force: if True, an existing `out_file` is overwritten

        Raises:
            IOError: if `input_dir` does not exist, or if `out_file` exists and
                `force` is False
        """
        input_dir = Path(input_dir)

        if not input_dir.exists():
            raise OSError(f'no such directory {input_dir!s}')

        if out_file is None:
            out_file = input_dir.parent / (input_dir.name + '.zip')

        zipper = cls(out_file, force=force)
        zipper.temp_dir = str(input_dir)

        return zipper

    def archive(self, remove=True):
        """archive the .zarr directory and return the path to the zipfile"""
        if not Path(self.temp_dir).exists():
            return

        zip_stage = sa.util.stage(
            'zip store', log_level=sa.util.PERFORMANCE_INFO, logger_suffix='sink'
        )

        stream = open(self.zip_path, 'wb', self.BUFFER_SIZE)  # noqa: SIM115
        zf = zipfile.ZipFile(
            stream, 'w', compression=zipfile.ZIP_STORED, allowZip64=True
        )

        with zip_stage, stream, zf:
            for root, _, files in os.walk(self.temp_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, self.temp_dir)
                    with open(file_path, 'rb', buffering=self.BUFFER_SIZE) as zstream:
                        zf.writestr(arcname, zstream.read())
            stream.flush()
            os.fsync(stream.fileno())

        if remove:
            shutil.rmtree(self.temp_dir)

        return str(self.zip_path)


class SinkBase(Generic[specs.SC]):
    """base sink that accepts the analyzed dataset of one acquisition at a time.

    A sink is constructed from a `Sweep`, reads the `sink` block of that sweep, and
    is entered as a context manager before the first `append`. Writes run on 1
    worker thread.
    """

    def __init__(
        self,
        sweep_spec: specs.Sweep[Any, Any, specs.SC, Any],
        format_path: specs.paths.PathFormatter | None = None,
        *,
        force: bool = False,
    ):
        from concurrent.futures import ThreadPoolExecutor

        self._spec = sweep_spec.sink
        self.acquisitions_elapsed = 0
        self._format_path = format_path

        self.store = None
        self.force = force
        self._future = None
        self._pending_data: list[xr.Dataset] = []
        self._executor = ThreadPoolExecutor(1)

    def pop(self) -> list[xr.Dataset]:
        result = self._pending_data
        self._pending_data = []
        self.acquisitions_elapsed += len(result)
        return result

    def submit(self, func, *args, **kws):
        self.wait()
        self._future = self._executor.submit(func, *args, **kws)

    def __enter__(self):
        self.open()
        self._executor.__enter__()
        return self

    def __exit__(self, *exc_info):
        self.close(*exc_info)

    def close(self, *exc_info):
        try:
            self.wait()
        finally:
            self._executor.__exit__(*exc_info)

    def append(
        self, capture_result: compute.DelayedDataset
    ) -> xr.Dataset | compute.DelayedDataset:
        """materialize `capture_result` and keep the dataset for `pop`.

        The call blocks until a pending peripheral read of the acquisition completes.
        """
        from . import compute

        if capture_result is None:
            return

        ds = compute.from_delayed(capture_result)
        self._pending_data.append(ds)
        return ds

    def open(self) -> None:
        raise NotImplementedError

    def flush(self):
        pass

    def wait(self):
        if self._future is None:
            return
        self._future.result()
        self._future = None


class NoSink(SinkBase):
    """a sink that discards the dataset analyzed from each acquisition"""

    def open(self):
        pass

    def close(self, *exc_info):
        pass

    def flush(self):
        """log the acquisition count on the ``sink`` logger at INFO"""
        count = self.acquisitions_elapsed
        with util.log_capture_context(
            'sink', capture_index=count - 1, capture_count=count
        ):
            sa.util.get_logger('sink').info('done')

    def append(self, capture_result) -> compute.DelayedDataset:
        """count the acquisition and return `capture_result` unchanged"""
        self.acquisitions_elapsed += 1
        return capture_result

    def wait(self):
        pass


class MemoryCacheSink(SinkBase):
    """collect the dataset of every acquisition in memory until `pop` is called.

    Nothing is written. `close` leaves the collected datasets in place.
    """

    def open(self) -> None:
        pass

    def close(self, *exc_info):
        pass


class ZarrSinkBase(SinkBase):
    """open the zarr store at `sink.path` and log the written path at close.

    Raises:
        ValueError: if `sweep_spec.sink.path` is None
    """

    def __init__(
        self,
        sweep_spec: specs.Sweep[Any, Any, specs.SC, Any],
        format_path: specs.paths.PathFormatter | None = None,
        *,
        force: bool = False,
    ):
        if sweep_spec.sink.path is None:
            raise ValueError('sink.path is null, but a zarr sink needs an output path')

        super().__init__(sweep_spec, format_path, force=force)
        self._sweep = sweep_spec

    def open(self):
        self.store = io.open_store(
            self._spec, format_path=self._format_path, force=self.force
        )

    def close(self, *exc_info):
        super().close(*exc_info)

        path = self.get_root_path() if self.store is not None else None
        if self.store is not None and getattr(self.store, '_is_open', True):
            self.store.close()

        if path is not None and Path(path).exists():
            sa.util.get_logger('sink').info(f'wrote "{path!s}"')
        else:
            sa.util.get_logger('sink').info('no data was written')

    def get_root_path(self) -> str:
        if self.store is None:
            raise OSError('store is not open')

        # a staging store wraps the store that holds the path
        for store in (
            self.store,
            getattr(self.store, '_inner', None),
            getattr(self.store, '_store', None),
        ):
            if store is None:
                continue
            if hasattr(store, 'path'):
                return str(store.path)
            if hasattr(store, 'root'):
                return str(store.root)
        raise OSError('the store has no path')


# %% Chunk geometry of the capture sink
def chunk_shape(
    rows: int, row_shape: tuple[int, ...], itemsize: int, budget: int
) -> tuple[int, ...]:
    """return a chunk shape of at most `budget` bytes for an array of `rows` rows.

    A row is one entry along ``capture`` with shape `row_shape`. When a row fits in
    `budget`, the chunk is as many whole rows as fit, and at least 1. Otherwise the
    chunk is one row, cut along the leading axes until the trailing block fits.
    """
    row_bytes = max(1, math.prod(row_shape) * itemsize)
    if row_bytes <= budget:
        return (max(1, min(rows, budget // row_bytes)), *row_shape)
    chunk = list(row_shape)
    for i in range(len(row_shape)):
        tail = max(1, math.prod(row_shape[i + 1 :]) * itemsize)
        chunk[i] = max(1, budget // tail)
        if tail <= budget:
            break
    return (1, *chunk)


def trailing_regions(
    row_shape: tuple[int, ...], chunk: tuple[int, ...]
) -> list[tuple[slice, ...]]:
    """return the chunk-aligned regions of the trailing axes of one row block."""
    grid = [range(0, n, c) for n, c in zip(row_shape, chunk[1:])]
    return [
        tuple(slice(s, min(s + c, n)) for s, c, n in zip(starts, chunk[1:], row_shape))
        for starts in itertools.product(*grid)
    ]


class _RowQueue:
    """rows of one variable not yet written, in arrival order"""

    def __init__(self) -> None:
        self.parts: list[np.ndarray] = []
        self.count = 0

    def push(self, rows: np.ndarray) -> None:
        self.parts.append(rows)
        self.count += rows.shape[0]

    def take(self, n: int) -> np.ndarray:
        taken = []
        got = 0
        while got < n:
            part = self.parts[0]
            need = n - got
            if part.shape[0] <= need:
                taken.append(self.parts.pop(0))
            else:
                taken.append(part[:need])
                self.parts[0] = part[need:]
            got += taken[-1].shape[0]
        self.count -= n
        return taken[0] if len(taken) == 1 else np.concatenate(taken, axis=0)


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _body_attrs(delayed: sa.dataarrays.DelayedDataArray) -> dict[str, Any]:
    """return the attrs from the measurement body, with power-form `units` resolved."""
    attrs = dict(delayed.attrs)
    units = attrs.get('units')
    if isinstance(units, str) and sw.units.has_power_form(units):
        attrs['units'] = sw.units.resolve_power_units(units, delayed.power_units)
    return attrs


class ZarrCaptureSink(ZarrSinkBase):
    """write the dataset of each acquisition into a zarr store allocated for the whole sweep.

    `open` allocates every data variable and coordinate of the store from the sweep
    spec, with the `compute.datasets.sweep_row_count` rows of the sweep along
    ``capture``, and keeps the metadata in memory until each `append` for a
    directory store or until `close` for a zip store. The power `units` attrs of the
    allocated variables and coordinates are in the power family of the source.
    `append` queues the arrays of a `DelayedDataset` for writing on the union grid
    of the sweep. Each chunk is written once. `close` writes the partial chunks,
    trims the store to the rows written, and consolidates the metadata.
    """

    def __init__(
        self,
        sweep_spec: specs.Sweep[Any, Any, specs.SC, Any],
        format_path: specs.paths.PathFormatter | None = None,
        *,
        force: bool = False,
        action_spec: specs.ActionSpec | None = None,
    ):
        super().__init__(sweep_spec, format_path, force=force)
        self._action_spec = sweep_spec if action_spec is None else action_spec

        # the imports are reified before the wait on the source id, which blocks
        # until the radio opens
        from striqt.analysis.lib import stores  # noqa: F401
        from striqt.analysis.lib.util import pd

        _ = (pd.__version__, xr.__version__)

        self._source_id = controller.lookup.id(sweep_spec.source)
        self._source_name = controller.lookup.name(sweep_spec.source) or ''
        self._power_units = controller.lookup.power_units(sweep_spec.source)
        self._layout = compute.datasets.port_layout(sweep_spec)
        self._planned_rows = compute.datasets.sweep_row_count(sweep_spec)
        self._rows_total = 0
        self._row = 0
        self._grids: dict[str, compute.datasets.VariableGrid] = {}
        self._coord_names: list[str] = []
        self._encoders: dict[str, Any] = {}
        self._arrays: dict[str, Any] = {}
        self._chunks: dict[str, tuple[int, ...]] = {}
        self._regions: dict[str, list[tuple[slice, ...]]] = {}
        self._queues: dict[str, _RowQueue] = {}
        self._next_row: dict[str, int] = {}
        self._extra_fill: dict[str, np.ndarray] = {}
        self._dropped_attrs: dict[str, set[str]] = {}
        self._root_attrs: dict[str, Any] = {}
        self._flush_each = True
        self._deferred: deque[compute.DelayedDataset] = deque()

    @property
    def rows_written(self) -> int:
        """the number of rows written so far"""
        return self._row

    def _acquisition_info_cls(self) -> type[specs.AcquisitionInfo]:
        from .sources.base import acquisition_info_cls

        implementation = getattr(type(self._sweep), 'implementation', None)
        if implementation is None:
            implementation = controller.lookup.instance(
                self._sweep.source
            ).implementation
        return acquisition_info_cls(implementation.source_cls)

    def open(self):
        from striqt.analysis.lib import stores

        super().open()
        # a zip entry cannot be rewritten, so the metadata of a zip store is written
        # at close
        self._flush_each = not sa.lib.io.is_zip_store(self.get_root_path())
        self.store = stores.staged_metadata_store(self.store)

        if self._spec.max_threads is not None:
            import numcodecs

            numcodecs.blosc.set_nthreads(self._spec.max_threads)

        with sa.util.stage(
            'allocate store', log_level=sa.util.PERFORMANCE_INFO, logger_suffix='sink'
        ):
            template, grids, encoding, encoders = compute.datasets.sweep_template(
                self._sweep,
                self._source_id,
                self._acquisition_info_cls(),
                attrs=self._action_spec.to_dict(frozen=False),
                power_units=self._power_units,
                source_name=self._source_name,
            )
            self._grids = grids
            self._encoders = encoders
            self._coord_names = list(encoders)
            self._root_attrs = dict(template.attrs)
            self._rows_total = max(self._planned_rows, 1)
            self._allocate(template, encoding)
        self._flush()

    def _allocate(self, template: xr.Dataset, encoding: dict[str, dict[str, Any]]):
        """allocate the arrays of the zero-row `template` at the current row count."""
        chunks: dict[str, tuple[int, ...]] = {}
        row_shapes: dict[str, tuple[int, ...]] = {}
        for key, var in template.variables.items():
            name = str(key)
            if compute.CAPTURE_DIM not in var.dims:
                continue
            row_shape = tuple(var.shape[1:])
            itemsize = 8 if var.dtype.kind == 'M' else var.dtype.itemsize
            chunks[name] = chunk_shape(
                self._rows_total, row_shape, itemsize, self._spec.max_chunk_bytes
            )
            row_shapes[name] = row_shape
        arrays = sa.lib.io.allocate_store(
            self.store,
            template,
            rows=self._rows_total,
            chunks=chunks,
            encoding=encoding,
        )
        for name, array in arrays.items():
            self._arrays[name] = array
            self._chunks[name] = chunks[name]
            self._regions[name] = trailing_regions(row_shapes[name], chunks[name])
            self._queues[name] = _RowQueue()
            self._next_row[name] = 0

    def _grow(self, rows: int):
        """resize every array so that `rows` rows fit."""
        new_total = max(rows, self._rows_total + max(self._planned_rows, 1))
        for array in self._arrays.values():
            array.resize((new_total, *array.shape[1:]))
        self._rows_total = new_total

    def _trim(self):
        """resize every array to the rows written."""
        if self._row == self._rows_total:
            return
        for array in self._arrays.values():
            array.resize((self._row, *array.shape[1:]))
        self._rows_total = self._row

    def _push(self, name: str, rows: np.ndarray):
        self._queues[name].push(rows)
        self._drain(name, final=False)

    def _drain(self, name: str, final: bool):
        queue = self._queues[name]
        k = self._chunks[name][0]
        array = self._arrays[name]
        while queue.count >= k or (final and queue.count > 0):
            n = min(k, queue.count)
            block = queue.take(n)
            r0 = self._next_row[name]
            rows = slice(r0, r0 + n)
            for region in self._regions[name]:
                array[(rows, *region)] = block[(slice(None), *region)].astype(
                    array.dtype, copy=False
                )
            self._next_row[name] += n

    def _update_attrs(self, name: str, incoming: dict[str, Any]) -> None:
        """merge the attrs returned by a measurement body into the attrs of the array `name`.

        A key is removed and not added again when the value differs between 2
        captures or from the value written at open.
        """
        array = self._arrays[name]
        dropped = self._dropped_attrs.setdefault(name, set())
        current = dict(array.attrs)
        changes: dict[str, Any] = {}
        removals: list[str] = []
        for key, value in incoming.items():
            if key in dropped:
                continue
            value = _json_value(value)
            if key not in current:
                changes[key] = value
            elif not compute.datasets._equivalent(current[key], value):
                removals.append(key)
                dropped.add(key)
        if removals:
            for key in removals:
                del current[key]
            array.attrs.put(current)
        if changes:
            array.attrs.update(changes)

    def _add_extra_data(self, extra: dict[str, xr.DataArray]):
        """allocate the `extra_data` variables not yet in the store.

        An allocated variable has the fill value in each row that precedes the
        allocation: NaN (float and complex), NaT (datetime), an empty string, or 0.
        """
        new = {k: v for k, v in extra.items() if k not in self._arrays}
        if not new:
            return
        # xarray replaces the root attrs of the store on every write, so the template
        # is built with `_root_attrs`
        template = xr.Dataset(attrs=self._root_attrs)
        encoding: dict[str, dict[str, Any]] = {}
        for name, var in new.items():
            dtype, enc, encoder = compute.datasets.capture_coord_storage(var.values)
            self._encoders[name] = encoder
            if enc:
                encoding[name] = enc
            template[name] = var.isel({compute.CAPTURE_DIM: slice(0, 0)}).astype(dtype)
            fill = '' if dtype.kind in 'US' else compute.datasets._fill_value(dtype)
            self._extra_fill[name] = encoder(
                np.full((1, *var.shape[1:]), fill, dtype=dtype)
            )
        self._allocate(template, encoding)
        if self._row > 0:
            for name in new:
                self._push(name, np.repeat(self._extra_fill[name], self._row, axis=0))

    def _push_extra_data(self, extra: dict[str, xr.DataArray], rows: int) -> None:
        """queue `rows` rows of each `extra_data` variable in the store.

        The fill value is queued for a variable that is not in `extra`, and for a
        variable without an entry along ``capture``. A variable with 1 entry along
        ``capture`` is repeated for each row.

        Raises:
            ValueError: if a variable in `extra` has a number of entries along
                ``capture`` other than 0, 1, or `rows`
        """
        for name, fill in self._extra_fill.items():
            var = extra.get(name)
            if var is None or var.sizes[compute.CAPTURE_DIM] == 0:
                self._push(name, np.repeat(fill, rows, axis=0))
                continue
            values = self._encoders[name](var.values)
            if values.shape[0] == 1:
                values = np.repeat(values, rows, axis=0)
            elif values.shape[0] != rows:
                raise ValueError(
                    f'extra data {name!r} has {values.shape[0]} entries along '
                    f'`capture` for {rows} rows'
                )
            self._push(name, values)

    def _flush(self):
        if self._flush_each:
            cast('StagedMetadataStore', self.store).flush_metadata()

    def append(self, capture_result: compute.DelayedDataset) -> compute.DelayedDataset:
        """queue the rows of `capture_result` for writing.

        The queued rows are written from the head while the head is ready. A row is
        ready when the acquisition has no pending peripheral read or the read has
        completed. The rows behind a pending row wait, so the store keeps the
        acquisition order.
        """
        self._deferred.append(capture_result)
        self._write_ready(block=False)
        return capture_result

    def _write_ready(self, block: bool) -> None:
        """write the ready rows from the head of the queue, or every row with `block`.

        The rows of an acquisition with a failed peripheral read are written without
        the peripheral entries, with a WARNING on the ``sink`` logger.
        """
        while self._deferred:
            dd = self._deferred[0]
            pending = dd.pending_extra_data
            if pending is None:
                extra_data = dd.extra_data
            elif not block and not pending.peripherals.done():
                return
            elif pending.peripherals.exception() is None:
                extra_data = compute.datasets.resolve_extra_data(dd)
            else:
                sa.util.get_logger('sink').warning(
                    'the peripheral read of capture '
                    f'{dd.extra_coords.capture_index} failed; writing the rows '
                    'without the peripheral data'
                )
                extra_data = dd.extra_data | pending.override
            self._deferred.popleft()
            self._write_rows(dd, extra_data)

    def _write_rows(
        self, dd: compute.DelayedDataset, extra_data: dict[str, Any]
    ) -> None:
        ports = specs.captures.port_count(dd.capture)
        # one acquisition is one ``capture`` entry in a store with a ``port`` dimension
        rows = ports if self._layout is None else 1
        missing = sorted(self._grids.keys() - dd.delayed.keys())
        if missing:
            raise ValueError(
                f'the dataset lacks the variables {missing!r} that the store allocated'
            )
        if self._row + rows > self._rows_total:
            self._grow(self._row + rows)

        for name, grid in self._grids.items():
            delayed = dd.delayed[name]
            result = np.asarray(delayed.result)
            if grid.mixed:
                index = compute.datasets.row_index(
                    grid, dd.capture, delayed.spec, delayed.radio
                )
                result = compute.datasets.scatter_rows(grid, result, index)
            if self._layout is not None:
                result = result[np.newaxis]
            self._push(name, result)
            self._update_attrs(name, _body_attrs(delayed))

        coords = compute.datasets.build_capture_coords(
            dd.capture, dd.extra_coords, self._sweep.ports, self._layout
        )
        if coords is not None:
            for name in self._coord_names:
                self._push(name, self._encoders[name](coords[name].values))

        extra = compute.datasets.extra_data_arrays(extra_data, ports, self._layout)
        self._add_extra_data(extra)
        self._push_extra_data(extra, rows)

        self._row += rows
        self.acquisitions_elapsed += 1
        self._flush()

        with util.log_capture_context(
            'sink', capture_index=self.acquisitions_elapsed - 1
        ):
            sa.util.get_logger('sink').info('💾')

    def close(self, *exc_info):
        if self.store is not None and self._arrays:
            self._write_ready(block=True)
            for name in self._arrays:
                self._drain(name, final=True)
            self._trim()
            zarr.consolidate_metadata(self.store)
            cast('StagedMetadataStore', self.store).flush_metadata()
        super().close(*exc_info)
