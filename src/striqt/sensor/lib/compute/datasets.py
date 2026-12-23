"""evaluate xarray datasets from sensor (meta)data and calibrations"""

from __future__ import annotations as __

import dataclasses
from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib import register as sa_register
from striqt.analysis.lib.dataarrays import CAPTURE_DIM, PORT_DIM
from striqt.analysis.lib.util import np, pd, xr

from ... import specs
from ..typing import TAR, Callable, Sequence

if TYPE_CHECKING:
    # `dataclasses.dataclass` on Python 3.15 imports xarray for a field annotation
    # that starts with ``xr.``
    from xarray import Coordinates, Dataset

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


@dataclasses.dataclass(frozen=True)
class PortLayout:
    """the receiver ports and the per-port fields of a dataset with a ``port`` dimension"""

    ports: tuple[int, ...]
    """the receiver port indexes along ``port``, in the order of the `port` field
    of each capture"""

    per_port_fields: frozenset[str]
    """the names of the capture fields, other than `port`, that have the dims
    ``(capture, port)``"""


@sa.util.lru_cache()
def port_layout(sweep: specs.Sweep[Any, Any, Any, Any]) -> PortLayout | None:
    """return the `PortLayout` of the datasets computed from `sweep`, or None.

    The return value is a `PortLayout` when `specs.sequencing.port_values` returns
    one tuple of 2 or more receiver port indexes for `sweep`, and None otherwise.
    `per_port_fields` has each capture field other than `port` that a capture
    returned by `specs.sequencing.loop_captures` sets to a tuple.
    """
    captures = specs.sequencing.loop_captures(sweep)
    values = specs.sequencing.port_values(sweep)
    if len(values) != 1 or not isinstance(values[0], (tuple, list)):
        return None
    ports = tuple(int(port) for port in values[0])
    if len(ports) < 2:
        return None

    per_port = {
        name
        for capture in captures
        for name, value in capture.to_dict().items()
        if isinstance(value, tuple) and name != PORT_DIM
    }
    return PortLayout(ports, frozenset(per_port))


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


def sensor_coords(sweep: specs.Sweep) -> dict[str, xr.Variable]:
    """return the coordinates without a dimension for the `sensor` block of `sweep`.

    Returns:
        one variable per coordinate returned by `specs.captures.sensor_info_coords`,
        keyed by coordinate name, with a str value as a numpy unicode scalar; an
        empty dict when the return value of `specs.captures.sensor_info_values` is
        empty
    """
    values = specs.captures.sensor_info_values(sweep.sensor)
    if not values:
        return {}
    return {
        coord.name: xr.Variable((), np.asarray(values[coord.name]), dict(coord.attrs))
        for coord in specs.captures.sensor_info_coords(type(sweep.sensor))
    }


def from_delayed(dd: DelayedDataset) -> xr.Dataset:
    """return the materialized dataset of the capture in `dd`.

    The dataset has 5 parts:

    - one ``capture`` entry per port of `dd.capture`, or one ``capture`` entry and
      a ``port`` dimension when `port_layout` returns a layout for
      ``dd.config.sweep_spec``;
    - the coordinates returned by `build_capture_coords` for the `ports` field, the
      layout, and the timebase of the source of ``dd.config.sweep_spec``;
    - the coordinates returned by `sensor_coords` for ``dd.config.sweep_spec``;
    - one variable per measurement and per key of the dict returned by
      `resolve_extra_data`;
    - ``dd.config.extra_attrs`` among the attrs.

    The call blocks until a pending peripheral read completes.

    Raises:
        ValueError: if `extra_data_arrays` or `build_capture_coords` rejects the
            extra data or the capture
        TypeError: if the peripheral read returned an object other than a dict
    """
    layout = port_layout(dd.config.sweep_spec)

    with sa.util.stage('package xarray'):
        if layout is None:
            analysis = sa.dataarrays.package_analysis(
                dd.capture, dd.delayed, expand_dims=(CAPTURE_DIM,)
            )
        else:
            analysis = sa.dataarrays.package_analysis(
                dd.capture, dd.delayed, expand_dims=(PORT_DIM,)
            ).expand_dims(CAPTURE_DIM, axis=0)

    with sa.util.stage('build coords'):
        coords = build_capture_coords(
            dd.capture,
            dd.extra_coords,
            dd.config.sweep_spec.ports,
            layout,
            timebase=specs.structs.source_timebase(dd.config.sweep_spec.source),
        )

        analysis = analysis.assign_coords(coords)
        analysis = analysis.assign_coords(sensor_coords(dd.config.sweep_spec))

    # don't duplicate coords as attrs
    if coords is not None:
        for name in coords:
            analysis.attrs.pop(name, None)

    analysis.attrs.update(dd.config.extra_attrs)

    with sa.util.stage('add peripheral data'):
        extra_data = resolve_extra_data(dd)
        if extra_data:
            port_dim = CAPTURE_DIM if layout is None else PORT_DIM
            analysis = analysis.assign(
                extra_data_arrays(extra_data, analysis.sizes[port_dim], layout)
            )

    return analysis


# `refillable` stores the positions of the variable `name` in a variable named
# ``_POSITION + name``
_POSITION = '__position__.'


@dataclasses.dataclass
class RefillableDataset:
    """a selected dataset of one capture, updated by `refill` at each acquisition.

    An instance is built by `refillable`.
    """

    dataset: Dataset
    """the selected dataset, with the values of the acquisition given to
    `refillable` or of the last acquisition accepted by `refill`"""
    static: tuple[Any, ...]
    """the return value of `_static_part` for the acquisition given to
    `refillable`"""
    positions: dict[str, np.ndarray]
    """for each variable of `dataset` that changes with the acquisition, the flat
    index into the unselected array for each selected value"""
    shapes: dict[str, tuple[int, ...]]
    """the shape of the unselected array of each variable in `positions`"""
    coords: Coordinates | None
    """the unselected ``capture`` coordinates filled with defaults, or None for a
    capture without ports"""


def _static_part(dd: DelayedDataset) -> tuple[Any, ...]:
    """return the part of `dd` that is equal for every acquisition of one capture.

    The call blocks until a pending peripheral read completes.
    """
    variables = tuple(
        (name, res.spec, res.info, res.power_units, res.radio, dict(res.attrs))
        for name, res in dd.delayed.items()
    )
    return (
        dd.capture,
        dd.config.sweep_spec,
        dict(dd.config.extra_attrs),
        type(dd.extra_coords),
        variables,
        tuple(sorted(resolve_extra_data(dd))),
    )


def _equal(a: Any, b: Any) -> bool:
    """return whether ``a == b``, and False for a comparison without one answer."""
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        # the `==` of 2 dicts raises `ValueError` when both hold a numpy array with
        # 2 or more elements under the same key
        return False


def _acquisition_arrays(
    dd: DelayedDataset, coords: xr.Coordinates | None
) -> dict[str, np.ndarray]:
    """return the unselected values of each variable that changes with the acquisition.

    Args:
        dd: the acquisition
        coords: the return value of `_capture_coords_template` for `dd`; None omits
            the fields of ``dd.extra_coords``

    Returns:
        the arrays keyed by the name of each measurement in `dd`, each field of
        ``dd.extra_coords`` among `coords` other than ``port``, and each key of the
        extra data; a measurement array has the dtype of `DelayedDataArray.result`
    """
    layout = port_layout(dd.config.sweep_spec)
    port_count = len(specs.captures.ensure_tuple(dd.capture.port))
    arrays = {
        name: np.asarray(res.compute().result) for name, res in dd.delayed.items()
    }

    if coords is not None:
        for name, value in _info_values(dd.extra_coords).items():
            if name not in coords or name == PORT_DIM:
                continue
            data = coords.variables[name].values.copy()
            if layout is None:
                data[:] = np.array([value] * port_count)
            elif PORT_DIM in coords.variables[name].dims:
                data[0, :] = _port_values(name, value, port_count)
            else:
                data[:] = np.array([_scalar_value(name, value)])
            arrays[name] = data

    extra_data = resolve_extra_data(dd)
    for name, value in extra_data_arrays(extra_data, port_count, layout).items():
        arrays[name] = value.values
    return arrays


def refillable(
    dd: DelayedDataset, select: Callable[[xr.Dataset], xr.Dataset] | None = None
) -> RefillableDataset | None:
    """return ``select(from_delayed(dd))`` with the position of each value that
    changes with the acquisition.

    `select` is applied to the dataset of `dd`, and to a second dataset that holds
    the position of each value. The return value is None when the positions do not
    reproduce the selected values, for example when `select` computes values or
    selects by a field of ``dd.extra_coords``.

    Args:
        dd: the acquisition with the values of the returned dataset
        select: a selection from the dataset, such as `Dataset.sel` and
            `Dataset.isel` calls; None selects the whole dataset

    Returns:
        the selected dataset with the positions of its values, or None when `refill`
        cannot update the selection

    Raises:
        ValueError: if `from_delayed` rejects `dd`
        TypeError: if the peripheral read returned an object other than a dict
    """
    full = from_delayed(dd)
    selected = full if select is None else select(full)

    layout = port_layout(dd.config.sweep_spec)
    template = _capture_coords_template(dd, layout)
    arrays = _acquisition_arrays(dd, template)

    probe = full.copy(deep=False)
    for name, values in arrays.items():
        variable = full.variables[name]
        if variable.size != values.size:
            return None
        # `variable` holds the elements of `values` in the same flat order. In a
        # dataset with a ``port`` dimension, `variable` has a leading ``capture``
        # axis of 1 entry.
        index = np.arange(values.size).reshape(variable.shape)
        probe[_POSITION + name] = (variable.dims, index)
    picked = probe if select is None else select(probe)

    positions: dict[str, np.ndarray] = {}
    for name, values in arrays.items():
        if name not in selected.variables:
            continue
        if name in selected.xindexes or _POSITION + name not in picked.variables:
            return None
        index = picked.variables[_POSITION + name].values
        variable = selected.variables[name]
        if index.dtype.kind != 'i' or index.shape != variable.shape:
            return None
        if index.size and not 0 <= index.min() <= index.max() < values.size:
            return None
        gathered = np.asarray(values.reshape(-1)[index], dtype=variable.dtype)
        if not _same_values(gathered, variable.values):
            return None
        positions[name] = index

    shapes = {name: arrays[name].shape for name in positions}
    return RefillableDataset(selected, _static_part(dd), positions, shapes, template)


def refill(target: RefillableDataset, dd: DelayedDataset) -> xr.Dataset | None:
    """assign the values of the acquisition `dd` to the dataset of `target`.

    The dataset then equals the selection from ``from_delayed(dd)``. Each variable
    in ``target.positions`` is assigned a new array, so an array of an earlier
    acquisition is not modified. The call
    blocks until a pending peripheral read of `dd` completes.

    Args:
        target: the return value of `refillable` for an acquisition of the capture
        dd: another acquisition of the same capture

    Returns:
        ``target.dataset``, or None with `target` unchanged when the return value
        of `_static_part` or the shape of a result differs between `dd` and the
        acquisition of `target`
    """
    if not _equal(target.static, _static_part(dd)):
        return None

    arrays = _acquisition_arrays(dd, target.coords)
    for name in target.positions:
        if name not in arrays or arrays[name].shape != target.shapes[name]:
            return None

    for name, index in target.positions.items():
        variable = target.dataset.variables[name]
        values = arrays[name].reshape(-1)[index]
        variable.data = np.asarray(values, dtype=variable.dtype)
    return target.dataset


def _same_values(a: np.ndarray, b: np.ndarray) -> bool:
    """return whether `a` and `b` have equal values, with NaN equal to NaN."""
    if a.shape != b.shape:
        return False
    if a.dtype.kind in 'fc':
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def _capture_coords_template(
    dd: DelayedDataset, layout: PortLayout | None
) -> xr.Coordinates | None:
    """return the ``capture`` coordinates of `dd` filled with defaults, or None for a
    capture without ports."""
    port_info = dd.config.sweep_spec.ports
    timebase = specs.structs.source_timebase(dd.config.sweep_spec.source)
    ports = specs.captures.ensure_tuple(dd.capture.port)
    if layout is not None:
        return _coords_template(
            type(dd.capture),
            type(dd.extra_coords),
            port_info,
            port_count=len(ports),
            layout=layout,
            timebase=timebase,
        )
    captures = specs.captures.split_capture_ports(dd.capture)
    if len(captures) == 0:
        return None
    return _coords_template(
        type(captures[0]),
        type(dd.extra_coords),
        port_info,
        port_count=len(captures),
        timebase=timebase,
    )


def _port_values(name: str, value: Any, port_count: int) -> np.ndarray:
    """return the value of the field `name` at each of `port_count` ports.

    Raises:
        ValueError: if `value` is a tuple with a length other than 1 or `port_count`
    """
    values = specs.captures.ensure_tuple(value, size=port_count)
    if len(values) != port_count:
        raise ValueError(
            f'the field {name!r} has {len(values)} values for {port_count} ports'
        )
    return np.array(values)


def _scalar_value(name: str, value: Any) -> Any:
    """return `value`.

    Raises:
        ValueError: if `value` is a tuple
    """
    if isinstance(value, tuple):
        raise ValueError(
            f'the field {name!r} is a tuple, but no capture of the sweep '
            'sets the field for each port'
        )
    return value


def extra_data_arrays(
    extra_data: dict[str, Any], port_count: int, layout: PortLayout | None = None
) -> dict[str, xr.DataArray]:
    """return the data variables of the `extra_data` of one capture.

    A scalar is broadcast to a ``capture`` vector of `port_count` copies. An array of
    ``ndim`` axes takes the dims ``capture`` and ``<key>_dim1`` through
    ``<key>_dim<ndim-1>``. An `xarray.DataArray` keeps its dims and coordinates and
    is expanded along a leading ``capture`` axis of `port_count` entries unless the
    first dim is ``capture``.

    With a `layout`, each variable has a leading ``capture`` axis of 1 entry. A
    first axis named ``capture`` with `port_count` entries is renamed ``port``. A
    first axis named ``capture`` with 1 entry is that leading axis.

    Raises:
        ValueError: if the ``capture`` axis of a value has a size other than 0, 1,
            or `port_count`, or other than 1 or `port_count` with a `layout`
    """
    if layout is not None:
        return {k: _port_extra_data(k, v, port_count) for k, v in extra_data.items()}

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


def _port_extra_data(key: str, value: Any, port_count: int) -> xr.DataArray:
    """return `value` as a `DataArray` with a leading ``capture`` axis of 1 entry.

    Raises:
        ValueError: if the first axis of `value` is named ``capture`` and has a size
            other than 1 or `port_count`
    """
    ndim = getattr(value, 'ndim', 0)
    if not isinstance(value, xr.DataArray):
        dims = [CAPTURE_DIM] + [f'{key}_dim{n}' for n in range(1, ndim)]
        value = xr.DataArray(value, dims=dims[:ndim])

    if ndim > 0 and value.dims[0] == CAPTURE_DIM:
        size = value.sizes[CAPTURE_DIM]
        if size == 1:
            return value
        if size != port_count:
            raise ValueError(
                f'size of first axis of extra data "{key}" must be one of '
                f'{(1, port_count)}'
            )
        value = value.rename({CAPTURE_DIM: PORT_DIM})
    return value.expand_dims(CAPTURE_DIM, axis=0)


def build_capture_coords(
    capture: specs.SensorCapture,
    extras: specs.AcquisitionInfo,
    port_info: tuple[specs.PortInfoBase | None, ...] = (),
    layout: PortLayout | None = None,
    *,
    timebase: specs.types.Timebase | None = None,
) -> xr.Coordinates | None:
    """return the ``capture`` coordinates of one acquisition of `capture`.

    Without a `layout`, the coordinates have one entry per port of `capture`, in the
    order of `capture.port`. Where `capture` and `extras` have a field with the same
    name, the coordinate is set to the value from `extras`.

    With a `layout`, the coordinates have one ``capture`` entry. The ``port``
    coordinate and the `port_info` coordinates have the dim ``port``. A field in
    ``layout.per_port_fields`` has the dims ``(capture, port)``, and so does a
    field of `extras` with a `PerPort` type.

    Args:
        capture: the capture with the fields that become coordinates
        extras: the acquisition info with the fields that become coordinates
        port_info: the description of each receiver port, by port index; selects
            the coordinates returned by `specs.captures.port_info_coords`, with the
            values returned by `specs.captures.port_info_values` for `capture.port`
        layout: the `PortLayout` of the dataset; None selects one entry per port
            along ``capture``
        timebase: the ``timebase`` attr of each coordinate in `TIMEBASE_COORDS`;
            None omits the attr

    Returns:
        one coordinate per field of `capture` and of `extras`, and per `port_info`
        coordinate; None for a capture without ports

    Raises:
        ValueError: with a `layout`, if `capture.port` differs from
            ``layout.ports``, if a field outside the per-port fields is a tuple, or
            if a per-port field has a number of values other than 1 or the port
            count
    """
    if layout is not None:
        return _build_port_coords(capture, extras, port_info, layout, timebase)

    captures = specs.captures.split_capture_ports(capture)

    if len(captures) == 0:
        return None

    coords = _coords_template(
        type(captures[0]),
        type(extras),
        port_info,
        port_count=len(captures),
        timebase=timebase,
    )
    coords = coords.copy(deep=True)
    changes = defaultdict(list)

    extra_coords = _info_values(extras)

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


def _build_port_coords(
    capture: specs.SensorCapture,
    extras: specs.AcquisitionInfo,
    port_info: tuple[specs.PortInfoBase | None, ...],
    layout: PortLayout,
    timebase: specs.types.Timebase | None = None,
) -> xr.Coordinates:
    """return the coordinates of one acquisition in a dataset with a ``port`` dimension."""
    ports = specs.captures.ensure_tuple(capture.port)
    if ports != layout.ports:
        raise ValueError(
            f'the ports {ports!r} of the capture differ from the ports '
            f'{layout.ports!r} of the sweep'
        )

    coords = _coords_template(
        type(capture),
        type(extras),
        port_info,
        port_count=len(ports),
        layout=layout,
        timebase=timebase,
    )
    coords = coords.copy(deep=True)

    for name, value in (capture.to_dict() | _info_values(extras)).items():
        if name not in coords or name == PORT_DIM:
            continue
        if PORT_DIM in coords[name].dims:
            coords[name].data[0, :] = _port_values(name, value, len(ports))
        else:
            coords[name].data[:] = np.array([_scalar_value(name, value)])

    for name, values in specs.captures.port_info_values(port_info, ports).items():
        coords[name].data[:] = np.array(values)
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

    Args:
        ds: the sensor dataset to index
        index_coords: capture field names, or ``'sweep_start_time'``, that together
            select exactly one capture; a name that is a dimension of `ds`, such as
            ``'port'`` in the dataset of a multi-port sweep, is skipped
        chunks: the chunk size of the dask arrays in the returned dataset, or
            ``'auto'`` for the size chosen by `xarray.Dataset.chunk`; None keeps the
            arrays of `ds`

    Returns:
        the data and coordinates of `ds` with the multi-index set

    Raises:
        ValueError: if `index_coords` do not select exactly one capture
    """

    index_coords = [name for name in index_coords if name not in ds.dims]
    if len(index_coords) > 0:
        _check_coord_indexes(ds, index_coords)  # must be before ds.chunk(...)
    if chunks is not None:
        ds = ds.chunk(chunks)
    if len(index_coords) == 0:
        return ds
    return ds.set_xindex(index_coords)


def unstack_dataset(
    ds: xr.Dataset,
    dim_coords: Sequence[str] = ('start_time', 'port'),
    *,
    chunks: int | Literal['auto'] | None = None,
) -> xr.Dataset:
    """return `ds` with the ``capture`` dimension unstacked into `dim_coords`.

    When `dim_coords` includes ``'sweep_start_time'`` or ``'sweep_index'``, a
    coordinate that spans another dimension named in `dim_coords` is replaced by its
    values at index 0 of that sweep dimension. A name in `dim_coords` that is a
    dimension of `ds` stays that dimension (``'port'`` in the dataset of a
    multi-port sweep).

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
    capture_coords = [name for name in dim_coords if name not in ds.dims]
    if len(capture_coords) == 1:
        # `unstack` leaves the plain index of one coordinate on ``capture``
        _check_coord_indexes(ds, capture_coords)
        if chunks is not None:
            ds = ds.chunk(chunks)
        unstacked = ds.swap_dims({CAPTURE_DIM: capture_coords[0]})
    else:
        unstacked = index_dataset(ds, dim_coords, chunks=chunks).unstack()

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


TIMEBASE_COORDS = ('start_time', 'sweep_start_time')


def _info_values(extras: specs.AcquisitionInfo) -> dict[str, Any]:
    """return the field values of `extras`, keyed by field name.

    A field named in `TIMEBASE_COORDS` has the `numpy.datetime64` value of the
    field. Any other field has the value from ``extras.to_dict()``.
    """
    values = dict(extras.to_dict())
    for name in TIMEBASE_COORDS:
        if name in values:
            # `to_dict` returns a timestamp as a float, with a spacing of 256 ns
            # at a time of 1.7e18 ns
            values[name] = getattr(extras, name)
    return values


@sa.util.lru_cache()
def _coords_template(
    capture_cls: type[specs.SensorCapture],
    info_cls: type[specs.AcquisitionInfo],
    port_info: tuple[specs.PortInfoBase | None, ...] = (),
    *,
    port_count: int,
    layout: PortLayout | None = None,
    timebase: specs.types.Timebase | None = None,
) -> xr.Coordinates:
    """return `port_count` rows of ``capture`` coordinates filled with defaults.

    The coordinates are the fields of `capture_cls` and `info_cls`, followed by the
    coordinates returned by `specs.captures.port_info_coords` for `port_info`. The
    returned object is cached and must be copied before modification.

    With a `layout`, the coordinates have one ``capture`` entry and `port_count`
    ``port`` entries. The dims are ``(port,)`` for `port` and the `port_info`
    coordinates, ``(capture, port)`` for a field in ``layout.per_port_fields`` and
    for a field of `info_cls` with a `PerPort` type, and ``(capture,)`` for every
    other field.

    The ``timebase`` attr of each coordinate in `TIMEBASE_COORDS` is `timebase`, and
    is omitted when `timebase` is None.
    """

    coord_vars = {}

    def make_var(
        attrs: dict[str, Any], default: Any, dims: tuple[str, ...] = (CAPTURE_DIM,)
    ) -> xr.Variable:
        data: Any = port_count * [default]
        if dims == (CAPTURE_DIM, PORT_DIM):
            data = [data]
        elif layout is not None and dims == (CAPTURE_DIM,):
            data = [default]
        v = xr.Variable(dims, data=data, attrs=attrs, fastpath=True)

        if isinstance(default, str):
            return v.astype(object)
        else:
            return v

    def field_dims(name: str, hint: Any, is_info: bool) -> tuple[str, ...]:
        if layout is None:
            return (CAPTURE_DIM,)
        if name == PORT_DIM:
            return (PORT_DIM,)
        if name in layout.per_port_fields:
            return (CAPTURE_DIM, PORT_DIM)
        if is_info and sa.specs.types.is_per_port(hint):
            return (CAPTURE_DIM, PORT_DIM)
        return (CAPTURE_DIM,)

    for spec_cls in (capture_cls, info_cls):
        for field in sa.specs.helpers.spec_fields(spec_cls):
            if field.name.startswith('_'):
                continue
            attrs, default = sa.specs.helpers.infer_coord_info(field.type)
            if timebase is not None and field.name in TIMEBASE_COORDS:
                attrs = {**attrs, 'timebase': timebase}
            coord_vars[field.name] = make_var(
                attrs,
                default,
                field_dims(field.name, field.type, spec_cls is info_cls),
            )

    port_dims = (CAPTURE_DIM,) if layout is None else (PORT_DIM,)
    for coord in specs.captures.port_info_coords(port_info):
        coord_vars[coord.name] = make_var(coord.attrs, coord.fill, port_dims)

    if layout is not None:
        coord_vars[PORT_DIM].data[:] = np.array(layout.ports)

    return xr.Coordinates(coord_vars)


def _check_coord_indexes(ds: xr.Dataset, index_coords: list[str]) -> None:
    index = pd.MultiIndex.from_arrays([ds[name].values for name in index_coords])
    if index.is_unique:
        return

    # NaN keys have equal level codes, but the NaN values compare unequal
    codes = np.array(index.codes).T
    first = codes[index.duplicated(keep=False)][0]
    rows = np.flatnonzero((codes == first).all(axis=1))
    sub = ds[CAPTURE_DIM].coords.to_dataset().isel({CAPTURE_DIM: rows}).reset_coords()

    counts = {n: np.unique(da).tolist() for n, da in sub.data_vars.items()}
    counts = {n: c for n, c in counts.items() if len(c) == rows.size}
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


def sweep_row_count(sweep: specs.Sweep) -> int:
    """return the number of ``capture`` entries in a store written for `sweep`.

    The count is the sum of `burst` over the captures returned by
    `specs.sequencing.repeat_captures`, with `burst` multiplied by the number of
    receiver ports of the capture when `port_layout` returns None for `sweep`.
    """
    captures = specs.sequencing.repeat_captures(sweep)
    if port_layout(sweep) is not None:
        return sum(c.burst for c in captures)
    return sum(specs.captures.port_count(c) * c.burst for c in captures)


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
    grids: dict[str, VariableGrid] = {}

    for name, spec, info in sa_register.enabled_measurements(sweep.analysis):
        per_capture = []
        capture_attrs: list[dict[str, Any]] = []
        for capture, radio in zip(distinct, radios):
            base_info, base_spec = sa_register.resolve(info, spec, radio)
            coords = sa.dataarrays.measurement_coords(
                base_info, capture, base_spec, power_units, radio
            )
            sizes = sa.dataarrays.measurement_dim_sizes(base_info, capture, base_spec)
            per_capture.append((coords, sizes))
            capture_attrs.append(
                sa.dataarrays.measurement_attrs(base_info, base_spec, {}, power_units)
            )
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
            attrs=drop_conflicts(capture_attrs),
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
    layout: PortLayout | None = None,
    *,
    source_name: str = '',
    timebase: specs.types.Timebase | None = None,
) -> tuple[xr.Coordinates, dict[str, dict[str, Any]], dict[str, Callable]]:
    """return the zero-row per-capture coordinates, xarray encodings, and row encoders for `captures`.

    The coordinates are those returned by `build_capture_coords` for a capture of
    the type of ``captures[0]``, an acquisition info of the type `info_cls`,
    `port_info`, `layout`, and `timebase`. The width of each string coordinate is at least the
    length of the longest value of that coordinate in `captures`, `source_id`,
    `source_name`, and `port_info`. With a `layout`, a coordinate without the ``capture`` dim has the
    values for ``layout.ports`` and no row encoder.

    Returns:
        the coordinates with no entries along ``capture``, the xarray encoding per
        coordinate that needs one, and the row encoder per coordinate with the
        ``capture`` dim
    """
    port_count = 1 if layout is None else len(layout.ports)
    template = _coords_template(
        type(captures[0]),
        info_cls,
        port_info,
        port_count=port_count,
        layout=layout,
        timebase=timebase,
    )
    known: dict[str, list[Any]] = defaultdict(list)
    all_ports = tuple(range(len(port_info)))
    known.update(specs.captures.port_info_values(port_info, all_ports))
    port_values: dict[str, Any] = {}
    if layout is not None:
        port_values = specs.captures.port_info_values(port_info, layout.ports)
        port_values[PORT_DIM] = list(layout.ports)
    for capture in captures:
        for name, value in capture.to_dict().items():
            if name in template:
                known[name].extend(specs.captures.ensure_tuple(value))
    known[SOURCE_ID_NAME].append(source_id)
    known['source_name'].append(source_name)

    coords: dict[str, Any] = {}
    encoding: dict[str, dict[str, Any]] = {}
    encoders: dict[str, Callable] = {}
    for key, var in template.items():
        name = str(key)
        dtype, enc, encoder = capture_coord_storage(
            var.values.ravel(), known.get(name, ())
        )
        if CAPTURE_DIM not in var.dims:
            values = encoder(np.array(port_values[name]))
            coords[name] = (var.dims, values, dict(var.attrs))
            continue
        empty = np.empty((0, *var.shape[1:]), dtype=dtype)
        coords[name] = (var.dims, empty, dict(var.attrs))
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
    enabled = sa_register.enabled_measurements(sweep.analysis, registered_only=True)
    for name, spec, info in enabled:
        if info.hooks.rounds_output(spec):
            encoding[name] = sa.lib.io.bitshuffle_encoding()
    return encoding


def sweep_template(
    sweep: specs.Sweep,
    source_id: str,
    info_cls: type[specs.AcquisitionInfo],
    *,
    attrs: Mapping[str, Any],
    power_units: sw.units.PowerUnits,
    source_name: str = '',
) -> tuple[
    xr.Dataset, dict[str, VariableGrid], dict[str, dict[str, Any]], dict[str, Callable]
]:
    """return the zero-row dataset of a sweep.

    The data variable of each enabled measurement has a leading ``capture`` axis of
    length 0 and the dims, dtype, coordinates, and attrs returned by
    `measurement_grids`. When `port_layout` returns a layout for `sweep`, a ``port``
    axis follows the ``capture`` axis. A dim without a coordinate in the grids has no coordinate
    variable. The dataset has the per-capture coordinates returned by
    `capture_coords_template` for `sweep.ports` and the timebase of `sweep.source`, and the coordinates returned by
    `sensor_coords` for `sweep`. The returned encodings are the entries returned by
    `capture_coords_template` and `rounded_output_encoding`. The dataset attrs are
    `attrs` and the capture fields that are equal on every capture and are not
    coordinates. Where `attrs` and a capture field have the same key, the value
    from `attrs` is kept.

    Args:
        sweep: the sweep with the captures, loops, and enabled measurements
        source_id: the source id; the string width of the ``source_id`` coordinate
            is at least the length of the id
        info_cls: the `AcquisitionInfo` subclass with the fields that become
            per-capture coordinates
        source_name: the name of the source; the string width of the
            ``source_name`` coordinate is at least the length of the name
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
    captures = specs.sequencing.loop_captures(sweep)
    grids = measurement_grids(sweep, captures, power_units)
    layout = port_layout(sweep)
    if layout is None:
        row_dims: tuple[str, ...] = (CAPTURE_DIM,)
        row_shape: tuple[int, ...] = (0,)
    else:
        row_dims = (CAPTURE_DIM, PORT_DIM)
        row_shape = (0, len(layout.ports))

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
            (*row_dims, *grid.dims),
            np.empty((*row_shape, *grid.shape), dtype=grid.dtype),
            grid.attrs,
        )
    capture_coords, encoding, encoders = capture_coords_template(
        captures,
        source_id,
        info_cls,
        sweep.ports,
        layout,
        source_name=source_name,
        timebase=specs.structs.source_timebase(sweep.source),
    )
    encoding.update(rounded_output_encoding(sweep))

    capture_attrs = drop_conflicts([c.to_dict() for c in captures])
    for name in capture_coords:
        capture_attrs.pop(str(name), None)

    ds = xr.Dataset(data_vars, coords=coords, attrs={**capture_attrs, **attrs})
    ds = ds.assign_coords(capture_coords)
    ds = ds.assign_coords(sensor_coords(sweep))
    return ds, grids, encoding, encoders
