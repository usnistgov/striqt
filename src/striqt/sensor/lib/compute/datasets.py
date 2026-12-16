"""evaluate xarray datasets from sensor (meta)data and calibrations"""

from __future__ import annotations as __

import dataclasses
from collections import defaultdict
from collections.abc import Mapping
from typing import Any, Literal

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib import register as sa_register
from striqt.analysis.lib.dataarrays import CAPTURE_DIM
from striqt.analysis.lib.util import np, pd, xr

from ... import specs
from ..typing import TAR, Callable, Sequence

SOURCE_ID_NAME = 'source_id'


@dataclasses.dataclass
class EvaluationOptions(sa.EvaluationOptions[TAR]):
    # python 3.9 has no keyword-only dataclass fields, so a field after the
    # defaulted fields of the base needs a default
    sweep_spec: specs.Sweep = None  # ty: ignore[invalid-assignment]
    extra_attrs: dict[str, Any] = dataclasses.field(default_factory=dict)
    cache_callback: Callable | None = None
    select_analysis: (
        Callable[[specs.SensorCapture, specs.AnalysisGroup], specs.AnalysisGroup] | None
    ) = None
    expand_dims: Sequence[str] = (CAPTURE_DIM,)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sweep_spec is None:
            raise TypeError("missing the keyword argument 'sweep_spec'")


@dataclasses.dataclass
class DelayedDataset:
    delayed: dict[str, sa.dataarrays.DelayedDataArray]
    capture: specs.SensorCapture
    extra_coords: specs.AcquisitionInfo
    extra_data: dict[str, Any]
    config: EvaluationOptions
    pending_extra_data: specs.PendingExtraData | None = None
    """the peripheral read of the capture while the read runs, or None when
    `extra_data` is complete"""


def peripheral_result(pending: specs.PendingExtraData) -> dict[str, Any]:
    """return the dict of the peripheral read of `pending`.

    The call blocks until the read completes.

    Raises:
        TypeError: if the peripheral read returned an object other than a dict
        Exception: the exception raised by the peripheral read
    """
    result = pending.peripherals.result()
    if not isinstance(result, dict):
        raise TypeError(f'peripheral acquire() returned {type(result)!r}, not dict')
    return result


def resolve_extra_data(dd: DelayedDataset) -> dict[str, Any]:
    """return the complete `extra_data` of `dd`.

    Where several sources set the same key, the value from the last source is kept,
    in the order `dd.extra_data`, the peripheral read, and the `override` of the
    pending read. The call
    blocks until a pending peripheral read completes.

    Raises:
        TypeError: if the peripheral read returned an object other than a dict
        Exception: the exception raised by the peripheral read
    """
    pending = dd.pending_extra_data
    if pending is None:
        return dd.extra_data
    return dd.extra_data | peripheral_result(pending) | pending.override


def from_delayed(dd: DelayedDataset) -> xr.Dataset:
    """return the materialized dataset of the capture in `dd`.

    The dataset has 4 parts:

    - one ``capture`` entry per port of `dd.capture`;
    - the coordinates returned by `build_capture_coords` for the `port_info` of
      ``dd.config.sweep_spec``;
    - one variable per measurement and per key of the dict returned by
      `resolve_extra_data`;
    - ``dd.config.extra_attrs`` among the attrs.

    The call blocks until a pending peripheral read completes.

    Raises:
        ValueError: if the first axis of an `extra_data` array has a size other
            than 0, 1, or the port count
        TypeError: if the peripheral read returned an object other than a dict
    """

    with sa.util.stage('package xarray'):
        analysis = sa.dataarrays.package_analysis(
            dd.capture, dd.delayed, expand_dims=(CAPTURE_DIM,)
        )

    with sa.util.stage('build coords'):
        coords = build_capture_coords(
            dd.capture, dd.extra_coords, dd.config.sweep_spec.port_info
        )

        analysis = analysis.assign_coords(coords)

    # don't duplicate coords as attrs
    if coords is not None:
        for name in coords:
            analysis.attrs.pop(name, None)

    analysis.attrs.update(dd.config.extra_attrs)

    with sa.util.stage('add peripheral data'):
        extra_data = resolve_extra_data(dd)
        if extra_data:
            analysis = analysis.assign(
                extra_data_arrays(extra_data, analysis.capture.size)
            )

    return analysis


def extra_data_arrays(
    extra_data: dict[str, Any], port_count: int
) -> dict[str, xr.DataArray]:
    """return the data variables of the `extra_data` of one capture.

    A scalar is broadcast to a ``capture`` vector of `port_count` copies. An array of
    ``ndim`` axes takes the dims ``capture`` and ``<key>_dim1`` through
    ``<key>_dim<ndim-1>``. An `xarray.DataArray` keeps its dims and coordinates and
    is expanded along a leading ``capture`` axis of `port_count` entries unless the
    first dim is ``capture``.

    Raises:
        ValueError: if the ``capture`` axis of a value has a size other than 0, 1,
            or `port_count`
    """
    allowed_capture_shapes = (0, 1, port_count)
    arrays = {}

    for k, v in extra_data.items():
        ndim = getattr(v, 'ndim', 0)

        if not isinstance(v, xr.DataArray):
            if ndim > 0:
                dims = [CAPTURE_DIM] + [f'{k}_dim{n}' for n in range(1, ndim)]
            else:
                dims = []
            v = xr.DataArray(v, dims=dims)

        if ndim == 0 or v.dims[0] != CAPTURE_DIM:
            v = v.expand_dims({CAPTURE_DIM: port_count})

        if v.sizes[CAPTURE_DIM] not in allowed_capture_shapes:
            raise ValueError(
                f'size of first axis of extra data "{k}" must be one of {allowed_capture_shapes}'
            )

        arrays[k] = v

    return arrays


def concat_time_dim(datasets: list[xr.Dataset], time_dim: str) -> xr.Dataset:
    """concatenate the datasets of consecutive captures along `time_dim`.

    Every dataset must share the dimensions and dtypes of the first and have a
    uniformly spaced `time_dim` coordinate. The `time_dim` coordinate of the result
    starts at 0 with the step of the first dataset.
    """
    pad_dims = {time_dim: (0, len(datasets[0][time_dim]) * (len(datasets) - 1))}
    ds = datasets[0].pad(pad_dims, constant_values=float('nan'))

    for data_name, var in ds.data_vars.items():
        if time_dim not in var.dims:
            continue
        axis = var.dims.index(time_dim)
        np.concatenate(
            [sub[data_name].data for sub in datasets], axis=axis, out=var.data
        )

    for coord_name, coord in ds.coords.items():
        if time_dim not in coord.dims:
            continue
        time_step = float(coord[1] - coord[0])
        ds[coord_name] = pd.RangeIndex(ds.sizes[coord_name]) * time_step

    return ds


def build_capture_coords(
    capture: specs.SensorCapture,
    extras: specs.AcquisitionInfo,
    port_info: tuple[specs.PortInfoBase | None, ...] = (),
) -> xr.Coordinates | None:
    """return the ``capture`` coordinates of one acquisition of `capture`.

    The coordinates have one entry per port of `capture`, in the order of
    `capture.port`. Where `capture` and `extras` have a field with the same name,
    the coordinate is set to the value from `extras`.

    Args:
        capture: the capture with the fields that become coordinates
        extras: the acquisition info with the fields that become coordinates
        port_info: the description of each receiver port, by port index; selects
            the coordinates returned by `specs.captures.port_info_coords`, with the
            values returned by `specs.captures.port_info_values` for `capture.port`

    Returns:
        one coordinate per field of `capture` and of `extras`, and per `port_info`
        coordinate; None for a capture without ports
    """
    captures = specs.captures.split_capture_ports(capture)

    if len(captures) == 0:
        return None

    coords = _coords_template(
        type(captures[0]), type(extras), port_info, port_count=len(captures)
    )
    coords = coords.copy(deep=True)
    changes = defaultdict(list)

    extra_coords = extras.to_dict()

    for c in captures:
        capture_entries = c.to_dict() | extra_coords

        for name, value in capture_entries.items():
            if name not in coords:
                continue
            changes[name].append(value)

    ports = specs.captures.ensure_tuple(capture.port)
    changes.update(specs.captures.port_info_values(port_info, ports))

    for name, values in changes.items():
        if name in coords:
            coords[name].data[:] = np.array(values)
        else:
            raise KeyError(f'unsupported field name {name!r}')
    return coords


def get_looped_coords(ds: xr.Dataset, include_repeats: bool = False) -> list[str]:
    """return the names of the coordinates of `ds` that distinguish its rows.

    The list is the `field` of each loop in the ``loops`` attr of `ds`, in loop
    order, followed by ``'burst_index'`` when the ``burst`` coordinate of `ds` is
    above 1 on any row.

    Args:
        ds: a sensor dataset with the ``loops`` attr of a sweep
        include_repeats: True keeps the `Repeat` loops, each listed as None

    Raises:
        AttributeError: if `ds` has no ``loops`` attr
    """
    if 'loops' not in ds.attrs:
        raise AttributeError('no loops metadata in data attributes')
    names = [
        l['field']
        for l in ds.attrs['loops']
        if include_repeats or l['kind'] != 'repeat'
    ]
    if _has_bursts(ds):
        names.append('burst_index')
    return names


def _has_bursts(ds: xr.Dataset) -> bool:
    return 'burst' in ds.coords and ds['burst'].size > 0 and int(ds['burst'].max()) > 1


def index_dataset(
    ds: xr.Dataset,
    index_coords: Sequence[str] = ('start_time', 'port'),
    *,
    chunks: int | Literal['auto'] | None = None,
) -> xr.Dataset:
    """return `ds` with a multi-index over `index_coords`.

    With xarray older than 2024.9.0 the uniqueness check is skipped and a WARNING is
    logged on the ``analysis`` logger.

    Args:
        ds: the sensor dataset to index
        index_coords: capture field names, or ``'sweep_start_time'``, that together
            select exactly one capture
        chunks: a chunk size or ``'auto'`` backs the result with dask arrays
            (`xarray.Dataset.chunk`), and None keeps the arrays of `ds`

    Returns:
        the data and coordinates of `ds` with the multi-index set

    Raises:
        ValueError: if `index_coords` do not select exactly one capture
    """

    index_coords = list(index_coords)
    _check_coord_indexes(ds, index_coords)  # must be before ds.chunk(...)
    if chunks is not None:
        ds = ds.chunk(chunks)
    return ds.set_xindex(index_coords)


def unstack_dataset(
    ds: xr.Dataset,
    dim_coords: Sequence[str] = ('start_time', 'port'),
    *,
    chunks: int | Literal['auto'] | None = None,
) -> xr.Dataset:
    """return `ds` with the ``capture`` dimension unstacked into `dim_coords`.

    When `dim_coords` includes ``'sweep_start_time'`` or ``'sweep_index'``, a
    coordinate that spans the other new dimensions is replaced by its values at
    index 0 of that sweep dimension.

    Args:
        ds: the sensor dataset to unstack
        dim_coords: the coordinate names that become dimensions; the names together
            must select exactly one capture
        chunks: the chunk size of the dask arrays in the returned dataset, or
            ``'auto'`` for the size chosen by `xarray.Dataset.chunk`; None keeps the
            arrays of `ds`

    Returns:
        the dataset with one dimension per entry of `dim_coords` in place of
        ``capture``

    Raises:
        ValueError: if `dim_coords` do not select exactly one capture
    """
    dim_coords = list(dim_coords)
    idx_ds = index_dataset(ds, dim_coords, chunks=chunks)
    unstacked = idx_ds.unstack()

    if 'sweep_start_time' in dim_coords:
        sweep_dim = 'sweep_start_time'
    elif 'sweep_index' in dim_coords:
        sweep_dim = 'sweep_index'
    else:
        sweep_dim = None

    if sweep_dim is not None:
        # the sweep dimension is for repeats. assume capture coordinates
        # are invariant and remove this dimension
        other_dims = [d for d in dim_coords if d != sweep_dim]
        for name, coord in unstacked.isel({sweep_dim: 0}).coords.items():
            if name == sweep_dim:
                continue
            elif any(d in coord.dims for d in other_dims):
                unstacked[name] = coord

    return unstacked


@sa.util.lru_cache()
def _coords_template(
    capture_cls: type[specs.SensorCapture],
    info_cls: type[specs.AcquisitionInfo],
    port_info: tuple[specs.PortInfoBase | None, ...] = (),
    *,
    port_count: int,
) -> xr.Coordinates:
    """return `port_count` rows of ``capture`` coordinates filled with defaults.

    The coordinates are the fields of `capture_cls` and `info_cls`, followed by the
    coordinates returned by `specs.captures.port_info_coords` for `port_info`. The
    returned object is cached and must be copied before modification.
    """

    coord_vars = {}

    def make_var(attrs: dict[str, Any], default: Any) -> xr.Variable:
        v = xr.Variable(
            (CAPTURE_DIM,), data=port_count * [default], attrs=attrs, fastpath=True
        )

        if isinstance(default, str):
            return v.astype(object)
        else:
            return v

    for spec_cls in (capture_cls, info_cls):
        for field in sa.specs.helpers.spec_fields(spec_cls):
            if field.name.startswith('_'):
                continue
            coord_vars[field.name] = make_var(
                *sa.specs.helpers.infer_coord_info(field.type)
            )

    for coord in specs.captures.port_info_coords(port_info):
        coord_vars[coord.name] = make_var(coord.attrs, coord.fill)

    return xr.Coordinates(coord_vars)


def _check_coord_indexes(ds: xr.Dataset, index_coords: list[str]) -> None:
    if _xarray_version() < (2024, 9, 0):
        sa.util.get_logger('analysis').warning(
            'xarray is too old to validate coord indexes'
        )
        return

    coords_ds = ds.capture.coords.to_dataset()
    for _, coords_group in coords_ds.groupby(index_coords):
        break
    else:
        raise ValueError(f'no groups matched groupby fields {index_coords}')

    sub = coords_group.reset_coords()  # .drop_vars('start_time')
    if sub.sizes['capture'] == 1:
        return

    counts = {n: np.unique(da).tolist() for n, da in sub.data_vars.items()}
    counts = {n: c for n, c in counts.items() if len(c) == sub.sizes['capture']}
    suggest = set(counts.keys())
    if _has_bursts(ds) and 'burst_index' not in index_coords:
        suggest.add('burst_index')

    if len(suggest) == 0:
        raise ValueError(
            f'coords {index_coords} are insufficient to unstack and least two more may be needed'
        )
    else:
        raise ValueError(
            f'coords {index_coords} are insufficient to unstack. consider adding one of {suggest}'
        )


def _xarray_version() -> tuple[int, int, int]:
    maj, min, rel = tuple(int(v) for v in xr.__version__.split('.'))
    return maj, min, rel


# %% Store templates without data
MIN_STRING_WIDTH = 16
TIME_ENCODING = {
    'units': 'nanoseconds since 1970-01-01',
    'dtype': 'int64',
    '_FillValue': np.iinfo(np.int64).min,
}


@dataclasses.dataclass(frozen=True)
class VariableGrid:
    """the output geometry of one measurement over every capture of a sweep."""

    name: str
    """the measurement name, which is the data variable name"""
    dims: tuple[str, ...]
    """the dims of one row, after the ``capture`` axis"""
    shape: tuple[int, ...]
    """the length of each of `dims`: the length of the union coordinate, or the
    longest length over the captures for a dim without a coordinate"""
    dtype: np.dtype
    """the storage dtype: the registered dtype, promoted to a float when `mixed`
    and the registered dtype is an integer or bool"""
    coords: dict[str, np.ndarray]
    """the coordinate values of each of `dims` that has a coordinate, the union over
    the captures"""
    coord_attrs: dict[str, dict[str, Any]]
    """the attrs of each coordinate in `coords`, without the attrs that differ between
    captures"""
    attrs: dict[str, Any]
    """the registered attrs and the fields of the measurement spec"""
    mixed: bool
    """True when the coordinate values of a dim, or the length of a dim without a
    coordinate, differ between 2 captures"""


def _equivalent(a: Any, b: Any) -> bool:
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except (TypeError, ValueError):
        return False


def drop_conflicts(attrs_list: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """return the union of the attrs, without a key that differs between 2 mappings.

    The rule is ``combine_attrs='drop_conflicts'`` of `xarray.concat`: a key present
    in some mappings keeps its value, and a key with 2 unequal values is removed.
    """
    result: dict[str, Any] = {}
    dropped: set[str] = set()
    for attrs in attrs_list:
        for key, value in attrs.items():
            if key in dropped:
                continue
            if key not in result:
                result[key] = value
            elif not _equivalent(result[key], value):
                del result[key]
                dropped.add(key)
    return result


def sweep_row_count(sweep: specs.Sweep, source_id: str) -> int:
    """return the row count of a store of `sweep`, one row per port per burst segment.

    The captures are those of `specs.sequencing.repeat_captures`, so a leading
    `Repeat` loop multiplies the count. Each capture counts `burst` acquisitions per
    port.
    """
    captures = specs.sequencing.repeat_captures(sweep, source_id)
    return sum(len(specs.captures.split_capture_ports(c)) * c.burst for c in captures)


def _fill_value(dtype: np.dtype) -> Any:
    if dtype.kind in 'fc':
        return np.nan
    if dtype.kind in 'mM':
        return np.datetime64('NaT')
    return 0


def measurement_grids(
    sweep: specs.Sweep,
    captures: Sequence[specs.SensorCapture],
    power_units: sw.units.PowerUnits,
) -> dict[str, VariableGrid]:
    """return the output geometry of each enabled measurement over `captures`.

    The coordinate factories of each measurement run once per distinct capture. The
    grid coordinate and the grid length along each dim are set by one of 2 rules:

    - a dim with a coordinate: where the coordinate values differ between 2
      captures, the grid coordinate is the sorted union of the values (the outer
      join of `xarray.concat`), so the grid is `mixed`
    - a dim registered with `striqt.analysis.register.dimension`: the dim has no
      coordinate, the grid length is the longest length over the captures, and the
      grid is `mixed` when the lengths differ

    The attrs returned by the measurement body are not in the grid attrs.

    Args:
        sweep: the sweep with the enabled measurements in `analysis`
        captures: the expanded captures of the sweep
        power_units: the unit of the squared magnitude of the source IQ

    Returns:
        one `VariableGrid` per enabled measurement, keyed by measurement name

    Raises:
        NotImplementedError: if a coordinate with more than one dim differs between
            captures, or if a dim of a measurement has neither a coordinate with the
            name of the dim nor a length registered with
            `striqt.analysis.register.dimension`
    """
    distinct = list(dict.fromkeys(captures))
    radios = [sweep.source.radio_context(capture) for capture in distinct]
    names = [name for name, kws in sweep.analysis.to_dict().items() if kws]
    grids: dict[str, VariableGrid] = {}

    for name in names:
        spec = getattr(sweep.analysis, name)
        info = sa_register.registry.measurements[type(spec)]
        per_capture = []
        for capture, radio in zip(distinct, radios):
            coords = sa.dataarrays.measurement_coords(
                info, capture, spec, power_units, radio
            )
            sizes = sa.dataarrays.measurement_dim_sizes(info, capture, spec)
            per_capture.append((coords, sizes))
        dims = sa.dataarrays.measurement_dims(info)

        union: dict[str, np.ndarray] = {}
        coord_attrs: dict[str, dict[str, Any]] = {}
        lengths: dict[str, int] = {}
        mixed = False
        for dim in dims:
            if dim in per_capture[0][1]:
                sizes = [capture_sizes[dim] for _, capture_sizes in per_capture]
                lengths[dim] = max(sizes)
                mixed = mixed or min(sizes) != max(sizes)
                continue
            if dim not in per_capture[0][0]:
                raise NotImplementedError(
                    f'dimension {dim!r} of measurement {name!r} has neither a '
                    'coordinate factory with that name nor a registered length'
                )
            arrays = [coords[dim][0] for coords, _ in per_capture]
            if all(_equivalent(arrays[0], a) for a in arrays[1:]):
                union[dim] = arrays[0]
            elif any(a.ndim != 1 for a in arrays):
                raise NotImplementedError(
                    f'coordinate {dim!r} of measurement {name!r} differs between '
                    'captures and has more than one dim'
                )
            else:
                union[dim] = np.unique(np.concatenate(arrays))
                mixed = True
            lengths[dim] = len(union[dim])
            coord_attrs[dim] = drop_conflicts([
                coords[dim][1] for coords, _ in per_capture
            ])

        dtype = np.dtype(info.dtype)
        if mixed and dtype.kind in 'biu':
            dtype = np.promote_types(dtype, np.float32)
        grids[name] = VariableGrid(
            name=name,
            dims=dims,
            shape=tuple(lengths[d] for d in dims),
            dtype=dtype,
            coords=union,
            coord_attrs=coord_attrs,
            attrs=sa.dataarrays.measurement_attrs(info, spec, {}, power_units),
            mixed=mixed,
        )

    return grids


def row_index(
    grid: VariableGrid,
    capture: specs.SensorCapture,
    spec: sa.specs.Analysis,
    radio: sa.specs.RadioContext | None = None,
) -> tuple[slice | np.ndarray, ...]:
    """return the index into `grid` for the measurement of `capture` with `spec`.

    The index along a dim is selected by 3 rules:

    - the coordinate values or the length computed from `capture` and `spec` equal
      those of `grid`: ``slice(None)``
    - a dim with a coordinate: an integer array with the position of each
      coordinate value in the coordinate of `grid`
    - a dim without a coordinate: ``numpy.arange(n)``, with `n` the length
      computed from `capture` and `spec`

    Args:
        radio: the radio context of the capture, an instance of the `radio_context`
            type of the measurement; None selects that type with each field at the
            default

    Returns:
        one entry per dim of `grid`

    Raises:
        ValueError: if a coordinate value computed from `capture` and `spec` is
            not in the coordinate of `grid`, or if the length of a dim without a
            coordinate exceeds the length of that dim in `grid`
    """
    info = sa_register.registry.measurements[type(spec)]
    coords = sa.dataarrays.measurement_coords(info, capture, spec, radio=radio)
    sizes = sa.dataarrays.measurement_dim_sizes(info, capture, spec)
    index: list[slice | np.ndarray] = []
    for dim, grid_size in zip(grid.dims, grid.shape):
        if dim in sizes:
            if sizes[dim] > grid_size:
                raise ValueError(
                    f'the length {sizes[dim]} of {dim!r} exceeds the grid length '
                    f'{grid_size}'
                )
            if sizes[dim] == grid_size:
                index.append(slice(None))
            else:
                index.append(np.arange(sizes[dim]))
            continue
        values = coords[dim][0]
        union = grid.coords[dim]
        if _equivalent(values, union):
            index.append(slice(None))
            continue
        if union.dtype.kind in 'OUS':
            lookup = {v: i for i, v in enumerate(union.tolist())}
            try:
                pos = np.array([lookup[v] for v in values.tolist()], dtype=np.intp)
            except KeyError as ex:
                raise ValueError(
                    f'coordinate value {ex.args[0]!r} of {dim!r} is not on the grid'
                ) from None
        else:
            pos = np.searchsorted(union, values)
            pos = np.minimum(pos, len(union) - 1)
            if not _equivalent(union[pos], values):
                raise ValueError(f'coordinate values of {dim!r} are not on the grid')
        index.append(pos)
    return tuple(index)


def scatter_rows(
    grid: VariableGrid, result: Any, index: tuple[slice | np.ndarray, ...]
) -> np.ndarray:
    """return the rows of one capture placed on the union grid of `grid`.

    `result` has one leading axis of rows (ports) followed by the dims of `grid`.
    When every entry of `index` is ``slice(None)``, `result` is returned as an
    array without a copy. Otherwise the rows are placed into a block of the grid
    shape filled with NaN (float and complex), NaT (datetime), or 0.
    """
    result = np.asarray(result)
    if all(isinstance(i, slice) for i in index):
        return result
    block = np.full((result.shape[0], *grid.shape), _fill_value(grid.dtype), grid.dtype)
    axes = [
        np.arange(n) if isinstance(i, slice) else i for i, n in zip(index, grid.shape)
    ]
    block[(slice(None), *np.ix_(*axes))] = result
    return block


def _encode_times(values: np.ndarray) -> np.ndarray:
    """return `values` as int64 epoch nanoseconds, with NaT as the int64 minimum."""
    arr = np.asarray(values)
    if arr.dtype.kind != 'M':
        # numpy's conversion of Timestamp objects truncates to microseconds
        arr = pd.to_datetime(arr.ravel().tolist()).values.reshape(arr.shape)
    return arr.astype('datetime64[ns]').view('int64')


def capture_coord_storage(
    values: np.ndarray, known: Sequence[Any] = ()
) -> tuple[np.dtype, dict[str, Any], Callable[[np.ndarray], np.ndarray]]:
    """return the storage dtype, encoding, and row encoder of a per-capture coordinate.

    Strings are stored as fixed-width unicode wide enough for `values` and `known`,
    and at least `MIN_STRING_WIDTH` characters. Timestamps are stored as int64
    nanoseconds with `TIME_ENCODING`. Any other dtype is stored unchanged.

    Returns:
        the storage dtype, the xarray encoding of the variable (empty when none is
        needed), and a function from the values of one capture to storage values
    """
    sample = np.asarray(values)
    if sample.dtype.kind == 'O':
        items = sample.tolist()
        if any(isinstance(v, (pd.Timestamp, np.datetime64)) for v in items):
            sample = np.array(items, dtype='datetime64[ns]')
        else:
            sample = np.array(items)
            if sample.dtype.kind == 'O':
                sample = np.array([str(v) for v in items])
    if sample.dtype.kind in 'US':
        widths = [len(str(v)) for v in (*sample.tolist(), *known)]
        width = max((*widths, MIN_STRING_WIDTH))
        dtype = np.dtype(f'<U{width}')
        return dtype, {}, lambda v: np.asarray(v).astype(dtype)
    if sample.dtype.kind == 'M':
        return np.dtype('datetime64[ns]'), dict(TIME_ENCODING), _encode_times
    return sample.dtype, {}, lambda v: np.asarray(v, dtype=sample.dtype)


def capture_coords_template(
    captures: Sequence[specs.SensorCapture],
    source_id: str,
    info_cls: type[specs.AcquisitionInfo],
    port_info: tuple[specs.PortInfoBase | None, ...] = (),
) -> tuple[xr.Coordinates, dict[str, dict[str, Any]], dict[str, Callable]]:
    """return the zero-row per-capture coordinates, xarray encodings, and row encoders for `captures`.

    The coordinates are those returned by `build_capture_coords` for a capture of
    the type of ``captures[0]``, an acquisition info of the type `info_cls`, and
    `port_info`. The width of each string coordinate is at least the length of the
    longest value of that coordinate in `captures`, `source_id`, and `port_info`.

    Returns:
        the coordinates with no entries along ``capture``, the xarray encoding per
        coordinate that needs one, and the row encoder per coordinate
    """
    template = _coords_template(type(captures[0]), info_cls, port_info, port_count=1)
    known: dict[str, list[Any]] = defaultdict(list)
    all_ports = tuple(range(len(port_info)))
    known.update(specs.captures.port_info_values(port_info, all_ports))
    for capture in captures:
        for name, value in capture.to_dict().items():
            if name in template:
                known[name].extend(value if isinstance(value, tuple) else [value])
    known[SOURCE_ID_NAME].append(source_id)

    coords: dict[str, Any] = {}
    encoding: dict[str, dict[str, Any]] = {}
    encoders: dict[str, Callable] = {}
    for key, var in template.items():
        name = str(key)
        dtype, enc, encoder = capture_coord_storage(var.values, known.get(name, ()))
        coords[name] = (var.dims, np.empty((0,), dtype=dtype), dict(var.attrs))
        if enc:
            encoding[name] = enc
        encoders[name] = encoder
    return xr.Coordinates(coords), encoding, encoders


def rounded_output_encoding(sweep: specs.Sweep) -> dict[str, dict[str, Any]]:
    """return the xarray encoding of each rounded measurement output in `sweep`.

    A measurement has a rounded output when 2 conditions hold. The `rounds_output`
    method of the hooks registered with the measurement returns True for the spec of
    the measurement in `sweep.analysis`. Further, `specs.structs.has_dynamic_range`
    returns True for `sweep.source`.

    Returns:
        the xarray encoding entry that selects Blosc zstd with bit shuffle, keyed by
        the name of each enabled measurement with a rounded output
    """
    encoding: dict[str, dict[str, Any]] = {}
    if not specs.structs.has_dynamic_range(sweep.source):
        return encoding
    for name, kws in sweep.analysis.to_dict().items():
        if not kws:
            continue
        spec = getattr(sweep.analysis, name)
        info = sa_register.registry.measurements.get(type(spec))
        if info is not None and info.hooks.rounds_output(spec):
            encoding[name] = sa.lib.io.bitshuffle_encoding()
    return encoding


def sweep_template(
    sweep: specs.Sweep,
    source_id: str,
    info_cls: type[specs.AcquisitionInfo],
    *,
    attrs: Mapping[str, Any],
    power_units: sw.units.PowerUnits,
) -> tuple[
    xr.Dataset, dict[str, VariableGrid], dict[str, dict[str, Any]], dict[str, Callable]
]:
    """return the zero-row dataset of a sweep.

    The data variable of each enabled measurement has a leading ``capture`` axis of
    length 0 and the dims, dtype, coordinates, and attrs returned by
    `measurement_grids`. A dim without a coordinate in the grids has no coordinate
    variable. The dataset has the per-capture coordinates returned by
    `capture_coords_template` for `sweep.port_info`. The returned encodings are the entries returned by
    `capture_coords_template` and `rounded_output_encoding`. The dataset attrs are
    `attrs` and the capture fields that are equal on every capture and are not
    coordinates. Where `attrs` and a capture field have the same key, the value
    from `attrs` is kept.

    Args:
        sweep: the sweep with the captures, loops, and enabled measurements
        source_id: the source id that selects the captures returned by
            `loop_captures`
        info_cls: the `AcquisitionInfo` subclass with the fields that become
            per-capture coordinates
        attrs: attrs added to the dataset attrs
        power_units: the power unit of the acquisition, into which a power-form
            `units` attr is resolved

    Returns:
        the dataset, the `VariableGrid` of each data variable keyed by name, the
        xarray encodings keyed by variable name, and the row encoders keyed by
        per-capture coordinate name

    Raises:
        NotImplementedError: if a coordinate with more than one dim differs between
            captures
        ValueError: if 2 measurements share a dim with different union coordinates,
            or share a dim without a coordinate at different grid lengths
    """
    captures = specs.sequencing.loop_captures(sweep, source_id=source_id)
    grids = measurement_grids(sweep, captures, power_units)

    coords: dict[str, Any] = {}
    data_vars: dict[str, Any] = {}
    lengths: dict[str, int] = {}
    for name, grid in grids.items():
        for dim, size in zip(grid.dims, grid.shape):
            length_only = dim not in grid.coords or dim not in coords
            if lengths.setdefault(dim, size) != size and length_only:
                raise ValueError(f'measurements disagree on the length of {dim!r}')
            if dim not in grid.coords:
                continue
            entry = (dim, grid.coords[dim], grid.coord_attrs[dim])
            if dim in coords and not _equivalent(coords[dim][1], entry[1]):
                raise ValueError(f'measurements disagree on the coordinate {dim!r}')
            coords.setdefault(dim, entry)
        data_vars[name] = (
            (CAPTURE_DIM, *grid.dims),
            np.empty((0, *grid.shape), dtype=grid.dtype),
            grid.attrs,
        )
    capture_coords, encoding, encoders = capture_coords_template(
        captures, source_id, info_cls, sweep.port_info
    )
    encoding.update(rounded_output_encoding(sweep))

    capture_attrs = drop_conflicts([
        {
            **c.to_dict(),
            **(
                {'analysis_filter': c.analysis_filter.to_dict()}
                if isinstance(c, sa.specs.FilteredCapture)
                else {}
            ),
        }
        for c in captures
    ])
    for name in capture_coords:
        capture_attrs.pop(str(name), None)

    ds = xr.Dataset(data_vars, coords=coords, attrs={**capture_attrs, **attrs})
    ds = ds.assign_coords(capture_coords)
    return ds, grids, encoding, encoders
