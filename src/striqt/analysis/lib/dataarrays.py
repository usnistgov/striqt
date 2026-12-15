"""wrap lower-level striqt.waveform DSP calls to accept physical inputs and return xarray.DataArray"""

from __future__ import annotations as __

import collections
import dataclasses
import typing
import weakref

import msgspec

import striqt.waveform as sw
from striqt.waveform.lib import tuning

from .. import specs
from . import register, util
from .typing import TAR
from .util import array_api_compat, cached_property, np, xr

if typing.TYPE_CHECKING:
    from striqt.waveform.lib.typing import DTypeLike

    from .typing import AnyCoordFunc, Array


CAPTURE_DIM = 'capture'
PORT_DIM = 'port'


class Preprocessor:
    """the conditioned-waveform selector of one acquisition.

    A subclass that conditions the waveform overrides `__call__`.
    """

    def __init__(self, iq: AcquiredIQ) -> None:
        """store a weak reference to `iq`."""
        self._iq_ref: weakref.ref[AcquiredIQ] = weakref.ref(iq)

    @property
    def iq(self) -> AcquiredIQ:
        """the acquisition for which the preprocessor selects a waveform.

        Raises:
            RuntimeError: when the acquisition has been garbage collected
        """
        iq = self._iq_ref()
        if iq is None:
            raise RuntimeError('the acquisition of this preprocessor was released')
        return iq

    def __call__(
        self, *, prefer_filtered: bool = True, prefer_aligned: bool = True
    ) -> Array:
        """return the waveform selected by `prefer_filtered` and `prefer_aligned`.

        The base implementation returns `x` of the acquisition for every preference.

        Args:
            prefer_filtered: True prefers the waveform low-passed to the
                `analysis_bandwidth` of the capture over the unfiltered waveform
            prefer_aligned: True prefers the waveform shifted by the signal trigger
                over the unaligned waveform

        Returns:
            the shape (port, sample) array in the namespace of `x`

        Raises:
            RuntimeError: when the acquisition has been garbage collected
        """
        return self.iq.x


@dataclasses.dataclass
class AcquiredIQ:
    """an acquired IQ waveform with the parameters and power unit of the acquisition."""

    x: Array
    """the acquired waveform with shape (port, sample)"""
    capture: specs.Capture | None
    """the acquisition parameters of `x`, or None when not known"""
    power_units: sw.units.PowerUnits
    """the unit of the squared magnitude of `x`: ``'mW'`` when calibrated, ``'FS'``
    for full scale, ``'a.u.'`` for arbitrary units"""
    dynamic_range_dB: typing.Optional[float]
    """the ratio (dB) of the largest sample power of `x` to the noise power in the
    capture bandwidth; None when not known, which disables the mantissa rounding of
    measurement outputs"""

    @cached_property
    def preprocess(self) -> Preprocessor:
        """return the `Preprocessor` of this acquisition.

        The `Preprocessor` is created on the first access and kept on the instance.
        A copy from `dataclasses.replace` is a separate instance with a
        `Preprocessor` of its own.
        """
        return Preprocessor(self)


def _results_as_arrays(
    obj: Array | dict[str, Array] | xr.Dataset | dict[str, DelayedDataArray],
) -> Array:
    """return `obj` as a numpy array.

    A cupy or torch array is copied from the device. A numpy array is returned
    unchanged.

    Raises:
        TypeError: when `obj` is not a numpy, cupy, or torch array
    """
    # the array predicates narrow the type only when the backend is importable
    array: typing.Any = obj
    if array_api_compat.is_torch_array(obj):
        return array.cpu()
    elif sw.is_cupy_array(obj):
        return array.get()
    elif array_api_compat.is_numpy_array(obj):
        return obj
    raise TypeError(f'obj type {type(obj)} is unrecognized')


def _empty_stub(dims, dtype, attrs: dict[str, typing.Any] | None = None):
    x = np.empty(len(dims) * (1,), dtype=dtype)
    return xr.DataArray(x, dims=dims, attrs=attrs)


@util.lru_cache()
def dataarray_stub(
    dims: tuple[str, ...],
    coord_factories: tuple[AnyCoordFunc, ...],
    dtype: str,
    expand_dims: tuple[str, ...] | None = None,
) -> xr.DataArray:
    """return a `DataArray` with length 0 along each dimension of a measurement.

    Args:
        dims: the dimension names of the measurement after the port axis
        coord_factories: the registered coordinate factories, each of which sets
            the name, dims, dtype, and attrs of one coordinate
        dtype: numpy dtype name of the data
        expand_dims: names of leading dimensions inserted before `dims`; None
            inserts no dimension

    Returns:
        an array of dims `expand_dims` then `dims`, with a coordinate for each
        entry of `coord_factories`; the same object is returned for equal arguments
    """

    coord_stubs = {}
    for func in coord_factories:
        info = register.registry.coordinates[func]
        coord_stubs[info.name] = _empty_stub(info.dims, info.dtype, attrs=info.attrs)

    data_stub = _empty_stub(dims, dtype)
    stub = xr.DataArray(data=data_stub, dims=dims, coords=coord_stubs)

    slices = dict.fromkeys(stub.dims, slice(None, 0))
    stub = stub.isel(slices)

    if expand_dims is not None:
        stub = stub.expand_dims(dict.fromkeys(expand_dims, 0), axis=0)

    return stub


def _reraise_coord_error(
    *,
    exc: ValueError,
    sizes: typing.Mapping[typing.Hashable, int],
    factory_info: register.CoordInfo,
    data: np.ndarray,
    name: str,
) -> typing.NoReturn:
    template_shape = tuple(sizes[d] for d in factory_info.dims)

    data_shape = np.array(data).shape

    if template_shape == data_shape:
        exc.args = (f'in coordinate {name!r}, {exc.args[0]}',) + exc.args[1:]
        raise exc
    else:
        problem = f'unexpected shape in coordinate {name!r}: data dimensions {factory_info.dims!r} have shape {template_shape}, but coordinate factory gave {data_shape}'
        raise ValueError(problem) from exc


def _restore_padded_coord_dtype(da: xr.DataArray, info: register.CoordInfo) -> None:
    """restore the integer or bool dtype declared for coordinate `info.name` of `da`.

    The coordinate is replaced in place with zeros of `info.dtype` when `info.dtype`
    is an integer or bool dtype and the coordinate dtype differs.
    """

    dtype = np.dtype(info.dtype)
    coord = da[info.name]

    if dtype.kind not in 'iub' or coord.dtype == dtype:
        return

    # `DataArray.pad` fills with nan and promotes integer and bool coordinates to float
    da[info.name] = xr.zeros_like(coord, dtype=dtype)


def _coord_storage_dtype(dtype: DTypeLike) -> np.dtype:
    """return the dtype of the stored values of a coordinate registered with `dtype`.

    A bool, integer, float, or complex `dtype` is returned unchanged. Any other
    registered dtype, such as ``'str'`` or `object`, is stored as `object`.
    """
    dtype = np.dtype(dtype)
    if dtype.kind in 'biufc':
        return dtype
    return np.dtype(object)


def measurement_dims(info: register.AnalysisInfo) -> tuple[str, ...]:
    """return the dimension names of the measurement `info` after the port axis.

    Returns:
        the dimensions declared by the `coord_factories` argument of the
        registration, each at the first entry that declares it
    """
    return info.dims


def measurement_dim_sizes(
    info: register.AnalysisInfo, capture: specs.Capture, spec: specs.Analysis
) -> dict[str, int]:
    """return the lengths of the dimensions of `info` that have no coordinate.

    Args:
        info: the registration of the measurement
        capture: the acquisition parameters that set the lengths
        spec: the measurement parameters that set the lengths

    Returns:
        the length of each dimension registered with `register.dimension`, keyed
        by dimension name
    """
    sizes = {}
    for func in info.dimension_funcs:
        sizes[register.registry.dimensions[func].name] = int(func(capture, spec))
    return sizes


def measurement_attrs(
    info: register.AnalysisInfo,
    spec: specs.Analysis,
    body_attrs: typing.Mapping[str, typing.Any],
    power_units: sw.units.PowerUnits,
) -> dict[str, typing.Any]:
    """return the attrs of the output of the measurement `info` for one acquisition.

    The registered attrs of `info`, the fields of `spec`, and `body_attrs` are merged
    in that order. A key set in several sources takes the value from the last source.
    A `units` entry in a power form (`striqt.waveform.units.DB_POWER`, `POWER`, or
    `AMPLITUDE`) is resolved into `power_units`.

    Args:
        info: the registration of the measurement
        spec: the measurement parameters
        body_attrs: the attrs returned by the measurement body
        power_units: the power unit of the acquisition

    Returns:
        a new dict of the merged attrs, with the inputs unchanged
    """
    attrs = {**info.attrs, **spec.to_dict(), **body_attrs}
    return _resolve_units(attrs, power_units)


def _resolve_units(
    attrs: dict[str, typing.Any], power_units: sw.units.PowerUnits
) -> dict[str, typing.Any]:
    units = attrs.get('units', None)
    if not isinstance(units, str) or not sw.units.has_power_form(units):
        return attrs
    return {**attrs, 'units': sw.units.resolve_power_units(units, power_units)}


def measurement_coords(
    info: register.AnalysisInfo,
    capture: specs.Capture,
    spec: specs.Analysis,
    power_units: sw.units.PowerUnits | None = None,
    radio: specs.RadioContext | None = None,
) -> dict[str, tuple[np.ndarray, dict[str, typing.Any]]]:
    """return the coordinate values and attrs of the measurement `info` for one capture.

    The values of each coordinate take the registered coordinate dtype when that
    dtype is a bool, integer, float, or complex dtype, and the `object` dtype
    otherwise. The attrs of each coordinate are the registered attrs of the
    coordinate, updated by the attrs returned by the coordinate factory.

    Args:
        info: the registration of the measurement, with one returned coordinate
            per entry of `coord_factories`
        capture: the acquisition parameters that set the coordinate values
        spec: the measurement parameters that set the coordinate values
        power_units: the power unit into which a power-form `units` attr is
            resolved; with None, a power-form `units` attr is not resolved
        radio: the radio context of the capture, an instance of
            `info.radio_context`; None selects that type with each field at the
            default

    Returns:
        a dict of ``(values, attrs)`` tuples of a numpy array and a dict, keyed by
        coordinate name in the order of `info.coord_factories`

    Raises:
        TypeError: when a factory returns a tuple that is not ``(values, attrs)``,
            or when `radio` is not None and not an instance of `info.radio_context`
        ValueError: when the values of a factory cannot be cast to the registered
            coordinate dtype
    """
    if info.radio_context is not None:
        radio = register.as_radio_context(radio, info.radio_context)
    return _measurement_coords(info, capture, spec, power_units, radio)


def _measurement_coords(
    info: register.AnalysisInfo,
    capture: specs.Capture,
    spec: specs.Analysis,
    power_units: sw.units.PowerUnits | None,
    radio: specs.RadioContext | None,
) -> dict[str, tuple[np.ndarray, dict[str, typing.Any]]]:
    """return the coordinates of `measurement_coords` for a `radio` that is an
    instance of `info.radio_context`.
    """
    coords: dict[str, tuple[np.ndarray, dict[str, typing.Any]]] = {}
    for factory in info.coord_factories:
        coord_info = register.registry.coordinates[factory]
        qualname = f'{info.name}.{coord_info.name}'
        ret, attrs = register.normalize_factory_return(
            register._call_with_context(
                factory, coord_info.radio_context, radio, capture, spec
            ),
            qualname,
        )

        try:
            values = np.asarray(ret, dtype=_coord_storage_dtype(coord_info.dtype))
        except (TypeError, ValueError) as ex:
            raise ValueError(f'in coordinate {qualname!r}, {ex}') from ex

        merged = coord_info.attrs | attrs
        if power_units is not None:
            merged = _resolve_units(merged, power_units)
        coords[coord_info.name] = (values, merged)

    return coords


def measurement_shape(
    info: register.AnalysisInfo,
    capture: specs.Capture,
    spec: specs.Analysis,
    radio: specs.RadioContext | None = None,
) -> tuple[int, ...]:
    """return the shape of the measurement `info` after the port axis for one capture.

    Args:
        info: the registration of the measurement
        capture: the acquisition parameters that set the coordinate values
        spec: the measurement parameters that set the coordinate values
        radio: the radio context of the capture, an instance of
            `info.radio_context`; None selects that type with each field at the
            default

    Returns:
        one length per dimension of `measurement_dims(info)`, taken from the shape
        of the coordinate values along that dimension, or from
        `measurement_dim_sizes` for a dimension without a coordinate

    Raises:
        TypeError: when a factory returns a tuple that is not ``(values, attrs)``,
            or when `radio` is not None and not an instance of `info.radio_context`
        ValueError: when the values of a factory cannot be cast to the registered
            coordinate dtype
    """
    coords = measurement_coords(info, capture, spec, radio=radio)

    sizes = measurement_dim_sizes(info, capture, spec)
    for factory in info.coord_factories:
        coord_info = register.registry.coordinates[factory]
        values, _ = coords[coord_info.name]
        sizes.update(zip(coord_info.dims, values.shape))

    return tuple(sizes[dim] for dim in measurement_dims(info))


def build_dataarray(
    delayed: DelayedDataArray,
    *,
    expand_dims: tuple[str, ...] | None = None,
) -> xr.DataArray:
    """return the `xarray.DataArray` built from the measurement result in `delayed`.

    Args:
        delayed: the measurement result as a numpy array, with the registration,
            capture, spec, and attrs of the measurement
        expand_dims: the names of the leading dimensions of `delayed.result`, before
            the registered dims of the measurement; None selects no leading
            dimension

    Raises:
        TypeError: if `delayed.result` is a dict
        ValueError: if the number of dimensions of `delayed.result` is not 1 more
            than the number of registered dims, unless both numbers are 0
        ValueError: if the length of `delayed.result` along a dim registered with
            `register.dimension` differs from the registered length
        ValueError: if the values from a coordinate factory cannot be cast to the
            registered dtype, or differ in shape from the dims of the coordinate
        msgspec.ValidationError: if a field of `delayed.spec` does not satisfy the
            annotated type or constraints
    """

    template = dataarray_stub(
        measurement_dims(delayed.info),
        delayed.info.coord_factories,
        delayed.info.dtype,
        expand_dims=expand_dims,
    )

    data = np.asarray(delayed.result)
    delayed.spec.validate()

    _validate_delayed_ndim(delayed)
    _validate_delayed_dim_sizes(delayed, data.shape)

    # grow from the empty template to bypass initialization overhead
    pad = {dim: (0, data.shape[i]) for i, dim in enumerate(template.dims)}
    da = template.pad(pad)

    try:
        if da.values.ndim == 0:
            da.data = data
        else:
            da.data[:] = data
    except ValueError:
        exc = ValueError(
            f'{delayed.info.name} measurement data has unexpected '
            f'shape {data.shape} -- expected {da.data.shape}'
        )
    else:
        exc = None

    if exc is not None:
        raise exc

    coords = _measurement_coords(
        delayed.info, delayed.capture, delayed.spec, delayed.power_units, delayed.radio
    )

    for coord_factory in delayed.info.coord_factories:
        factory_info = register.registry.coordinates[coord_factory]
        _restore_padded_coord_dtype(da, factory_info)
        coord = da[factory_info.name]
        values, attrs = coords[factory_info.name]
        qualname = f'{delayed.info.name}.{factory_info.name}'

        try:
            if factory_info.dims == (factory_info.name,):
                # xarray builds an index for a coordinate assigned with the name of
                # its dim, so the values are written into the index of the padded
                # template
                coord.indexes[factory_info.name]._values[:] = values
                da[factory_info.name] = coord.assign_attrs(attrs)
            else:
                da.coords[factory_info.name] = (factory_info.dims, values, attrs)
        except ValueError as ex:
            _reraise_coord_error(
                exc=ex,
                sizes=da.sizes,
                factory_info=factory_info,
                data=values,
                name=qualname,
            )

    return da.assign_attrs(
        measurement_attrs(
            delayed.info, delayed.spec, delayed.attrs, delayed.power_units
        )
    )


def _validate_delayed_dim_sizes(
    delayed: DelayedDataArray, shape: tuple[int, ...]
) -> None:
    dims = measurement_dims(delayed.info)
    sizes = measurement_dim_sizes(delayed.info, delayed.capture, delayed.spec)
    for dim, size in sizes.items():
        actual = shape[1 + dims.index(dim)]
        if actual != size:
            raise ValueError(
                f'measurement {delayed.info.name!r} returned {actual} values along '
                f'{dim!r}, but the dimension is registered with length {size}'
            )


def _validate_delayed_ndim(delayed: DelayedDataArray) -> None:
    expect_dims = measurement_dims(delayed.info)

    if isinstance(delayed.result, dict):
        raise TypeError('could not evaluate number of dimensions for dict return type')
    else:
        ndim = delayed.result.ndim

    if len(expect_dims) == ndim == 0:
        # allow scalar values
        pass
    elif len(expect_dims) + 1 != ndim:
        raise ValueError(
            f'measurement {delayed.info.name!r} is registered with {len(expect_dims) + 1} '
            f'dimensions, but the data has {ndim}'
        )


@dataclasses.dataclass
class DelayedDataArray(collections.UserDict):
    """the result of one measurement before conversion to `xarray.DataArray`."""

    capture: specs.Capture
    spec: specs.Analysis
    result: Array | dict[str, Array] | xr.Dataset | dict[str, DelayedDataArray]
    info: register.AnalysisInfo
    attrs: dict
    power_units: sw.units.PowerUnits = 'a.u.'
    """the power unit of the acquisition: ``'mW'``, ``'FS'``, or ``'a.u.'``"""
    radio: specs.RadioContext = dataclasses.field(default_factory=specs.RadioContext)
    """the radio context passed to the coordinate factories registered with a
    `radio_context` type"""

    def compute(self) -> DelayedDataArray:
        """return a copy with `result` materialized to numpy.

        A cupy or torch `result` is copied from the device. A numpy `result` is
        shared with the copy.

        Returns:
            a `DelayedDataArray` with the same `capture`, `spec`, `info`, and `attrs`

        Raises:
            TypeError: when `result` is not a numpy, cupy, or torch array
        """
        return DelayedDataArray(
            # datacls=self.datacls,
            capture=self.capture,
            spec=self.spec,
            result=_results_as_arrays(self.result),
            info=self.info,
            attrs=self.attrs,
            power_units=self.power_units,
            radio=self.radio,
        )

    def to_xarray(self, expand_dims=None) -> xr.DataArray:
        """return the `xarray.DataArray` of `result` with the coordinates of `info`.

        Args:
            expand_dims: names of leading dimensions added ahead of the measurement
                dimensions, or None for none

        Returns:
            an `xarray.DataArray` without a name, with the attrs of `info`, the
            fields of `spec`, and `attrs`, and with a power-form `units` attr
            resolved into `power_units`

        Raises:
            ValueError: when the shape of `result` does not match the dimensions, or
                when the values of a coordinate factory differ in shape from the
                data along that dimension
            TypeError: when `result` is a dict
        """
        return build_dataarray(self, expand_dims=expand_dims)


class EvaluationOptions(msgspec.Struct, typing.Generic[TAR]):
    """the result type and copy policy for one evaluation of an analysis group.

    Raises:
        TypeError: when `as_xarray` is not ``True``, ``False``, or ``'delayed'``
    """

    as_xarray: TAR
    """the result type of `analyze_by_spec`: ``True`` for an `xarray.Dataset`,
    ``'delayed'`` for `DelayedDataArray` results, or ``False`` for the bare arrays
    in the array namespace of the input"""
    block_each: bool = True
    """when each result is copied to numpy: True as each measurement returns, False
    after the last measurement; not read when `as_xarray` is ``False``"""
    expand_dims: typing.Sequence[str] = (PORT_DIM,)
    """the names of the leading dimensions of each `xarray.DataArray`, which index
    the leading axes of the input; read only when `as_xarray` is ``True``"""
    radio: typing.Optional[specs.RadioContext] = None
    """the radio settings of the acquisition, passed to each measurement; None
    selects each setting at the default"""

    def __post_init__(self):
        if self.as_xarray not in (True, False, 'delayed'):
            raise TypeError('as_xarray must be True, False, or "delayed"')


def _raw_array(iq: Array | AcquiredIQ) -> Array:
    """return the acquired array of `iq`, or `iq` when the argument is an array."""
    if isinstance(iq, AcquiredIQ):
        return iq.x
    return iq


def evaluate_by_spec(
    iq: Array | AcquiredIQ,
    spec: specs.AnalysisGroup,
    capture: specs.Capture,
    options: EvaluationOptions,
) -> dict[str, DelayedDataArray] | dict[str, Array]:
    """evaluate each enabled measurement of `spec` on the IQ waveform.

    A measurement with a spec type that has no fields is skipped.

    With `options.as_xarray` ``True`` or ``'delayed'``, the value of each
    measurement is a `DelayedDataArray` with `result` copied to numpy. With
    `options.as_xarray` ``False``, the value is the bare array of the measurement
    in the array namespace of `iq`, without attrs.

    Args:
        iq: the waveform with shape (port, sample), or an `AcquiredIQ` from which
            each measurement selects the conditioned waveform
        spec: an `AnalysisGroup` such as `specs.BuiltinAnalyses`, with the ``None``
            fields skipped
        capture: the acquisition parameters of `iq`, validated with the spec of
            each measurement
        options: the result type and the copy policy

    Returns:
        a dict of `DelayedDataArray` objects or of bare arrays, keyed by
        measurement name in the field order of `spec`

    Raises:
        TypeError: when `spec` is not an `AnalysisGroup`
        KeyError: when the spec type of an enabled field is not registered
        specs.helpers.SpecValidationError: when a measurement validator rejects
            the ``(capture, spec)`` combination
    """

    spec_dict: dict[str, dict[str, typing.Any]]
    results: dict[str, DelayedDataArray] | dict[str, Array]

    if isinstance(spec, specs.AnalysisGroup):
        spec = spec.validate()
    else:
        raise TypeError('invalid analysis spec argument')

    spec_dict = spec.to_dict()
    results = {}
    as_xarray = 'delayed' if options.as_xarray else False

    if sw.is_cupy_array(_raw_array(iq)):
        tuning.configure_cupy()

    for name in spec_dict:
        meas = register.registry.measurements[type(getattr(spec, name))]

        with util.stage(name):
            func_kws = spec_dict[name]
            if not func_kws:
                continue
            ret = meas.func(
                iq,
                capture=capture,
                as_xarray=as_xarray,
                radio=options.radio,
                **func_kws,
            )

            if not as_xarray:
                results[name] = ret[0]
            elif options.block_each:
                results[name] = ret.compute()
            else:
                results[name] = ret

    if not as_xarray or options.block_each:
        return results

    for name in list(results.keys()):
        res = results[name]
        assert isinstance(res, DelayedDataArray)
        results[name] = res.compute()

    return results


def package_analysis(
    capture: specs.Capture,
    results: dict[str, DelayedDataArray] | dict[str, Array],
    expand_dims=None,
) -> xr.Dataset:
    # materialize as xarrays
    with util.stage('package dataset'):
        xarrays = {}
        for name, res in results.items():
            assert isinstance(res, DelayedDataArray)
            xarrays[name] = res.compute().to_xarray(expand_dims)

        attrs = capture.to_dict()
        if isinstance(capture, specs.FilteredCapture):
            attrs['analysis_filter'] = capture.analysis_filter.to_dict()
        ret = xr.Dataset(xarrays, attrs=attrs)

    return ret


@typing.overload
def analyze_by_spec(
    iq: Array | AcquiredIQ,
    spec: specs.AnalysisGroup,
    capture: specs.Capture,
    options: EvaluationOptions[typing.Literal[True]] | None = None,
) -> xr.Dataset: ...


@typing.overload
def analyze_by_spec(
    iq: Array | AcquiredIQ,
    spec: specs.AnalysisGroup,
    capture: specs.Capture,
    options: EvaluationOptions[typing.Literal['delayed']],
) -> dict[str, DelayedDataArray]: ...


@typing.overload
def analyze_by_spec(
    iq: Array | AcquiredIQ,
    spec: specs.AnalysisGroup,
    capture: specs.Capture,
    options: EvaluationOptions[typing.Literal[False]],
) -> dict[str, Array]: ...


def analyze_by_spec(
    iq: Array | AcquiredIQ,
    spec: specs.AnalysisGroup,
    capture: specs.Capture,
    options: EvaluationOptions | None = None,
) -> Array | dict[str, Array] | xr.Dataset | dict[str, DelayedDataArray]:
    """evaluate the enabled measurements of `spec` on the IQ waveform.

    A measurement with a spec type that has no fields is skipped.

    `options.as_xarray` selects one of 3 result types:

    - ``True``: an `xarray.Dataset` of the measurements, with the `capture`
      fields as attrs and `options.expand_dims` as the leading dimensions
    - ``'delayed'``: a dict of `DelayedDataArray` keyed by measurement name
    - ``False``: a dict of bare arrays keyed by measurement name, in the array
      namespace of `iq`

    Args:
        iq: an array of IQ samples with shape (port, sample), or an `AcquiredIQ`
            from which each measurement selects the conditioned waveform
        spec: the `AnalysisGroup` of measurement specs, e.g.,
            `specs.BuiltinAnalyses`; a field set to ``None`` is not evaluated
        capture: the acquisition parameters of the waveform in `iq`
        options: the result type and the copy policy, or ``None`` for
            `as_xarray` ``True``

    Returns:
        an `xarray.Dataset` with one data variable per measurement, or a dict
        keyed by measurement name

    Raises:
        TypeError: when `spec` is not an `AnalysisGroup`
        KeyError: when the spec type of an enabled field is not registered
        specs.helpers.SpecValidationError: when a measurement validator rejects
            the ``(capture, spec)`` combination
    """

    if options is None:
        options = EvaluationOptions(as_xarray=True)

    results = evaluate_by_spec(iq, spec, capture, options)

    if not options.as_xarray or options.as_xarray == 'delayed':
        return results
    else:
        return package_analysis(capture, results, expand_dims=options.expand_dims)
