"""Implement a registry to track and wrap measurement functions that transform numpy return values
into xarray DataArray objects with labeled dimensions and coordinates.
"""

from __future__ import annotations as __

import contextlib
import dataclasses
import functools
import typing
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Callable, Literal, cast

import msgspec

from .. import specs
from . import util

if TYPE_CHECKING:
    import inspect
    from collections.abc import Generator

    from striqt.waveform.lib.typing import ArrayBackend, DTypeLike

    from .dataarrays import AcquiredIQ
    from .typing import (
        RM,
        TC,
        TM,
        AnalysisFunc,
        AnalysisFuncWrapper,
        Array,
        CoordFunc,
        CoordFuncWrapper,
        Iterable,
        Measurement,
        P,
        R,
        Self,
        WrappedAnalysis,
    )
else:
    inspect = util.lazy_import('inspect')


class KwArgCache:
    """a memo of the results of one measurement function.

    An entry is keyed on the identity of the input array and the values of the
    `fields` named at construction. The keywords available to `fields` include
    ``'capture'``. Up to `maxsize` entries are held at once, the oldest evicted
    first. The cache is disabled until entered as a context manager. Exit clears the
    entries and the callback. Each entry holds a reference to the input array until
    the entry is cleared or evicted.
    """

    enabled = False
    _callback = None
    _callback_capture = None

    def __init__(self, fields: list[str], maxsize: int = 4):
        self.name = None
        self._fields = fields
        self._maxsize = maxsize
        self._entries: dict[tuple[int, frozenset], tuple[Array, Any]] = {}
        self._callback = None

    def kw_key(self, kws: dict[str, Any]):
        if kws is None:
            return None

        kws = {k: kws[k] for k in self._fields if k in kws}

        return frozenset(kws.items())

    def clear(self):
        self._entries.clear()

    def lookup(self, iq: Array, kws: dict):
        if not self.enabled:
            return None

        entry = self._entries.get((id(iq), self.kw_key(kws)))
        if entry is not None and entry[0] is iq:
            return entry[1]
        else:
            return None

    def update(self, iq: Array, kws: dict, value):
        if not self.enabled:
            return
        while len(self._entries) >= self._maxsize:
            self._entries.pop(next(iter(self._entries)))
        self._entries[(id(iq), self.kw_key(kws))] = (iq, value)

    def apply(self, func: AnalysisFunc[P, RM]) -> AnalysisFunc[P, RM]:
        """wrap `func` to return the cached result on a repeated call.

        While the cache is enabled, a call with the same `x` object and the same
        values of the `fields` named at construction returns the stored result of the
        earlier call. Any other call runs `func` and stores the result. A call that
        runs `func` invokes the callback set by `set_callback` with the cache, the
        capture given to `set_callback`, the result, and the keywords.

        Args:
            func: a measurement function called as ``func(x, capture, **kwargs)``

        Returns:
            a wrapper with the signature of `func`
        """

        @functools.wraps(func)
        def wrapped(
            x: Array,
            capture: specs.Capture,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> RM:
            all_kws = dict(kwargs, capture=capture)  # ty: ignore[no-matching-overload]
            match = self.lookup(x, all_kws)
            if match is not None:
                return match

            ret = func(x, capture, *args, **kwargs)
            self.update(x, all_kws, ret)
            if self._callback is None or self._callback_capture is None:
                pass
            else:
                self._callback(
                    cache=self, capture=self._callback_capture, result=ret, **kwargs
                )

            return ret

        self.name = func.__name__

        return wrapped

    def set_callback(self, func: Callable, capture=None):
        self._callback = func
        self._callback_capture = capture

    def __enter__(self):
        """enable the cache.

        Returns:
            `self`
        """
        self.enabled = True
        return self

    def __exit__(self, *exc_info):
        """disable the cache and clear the entries and the callback."""
        self.enabled = False
        self._callback = None
        self.clear()


@dataclasses.dataclass(frozen=True, eq=False)
class CoordInfo:
    """the registration of one coordinate factory."""

    name: str
    """the coordinate name, the `__name__` of the factory"""
    func: CoordFunc
    """the factory, called as ``func(capture, spec)``"""
    dtype: DTypeLike
    """numpy dtype of the coordinate values"""
    dims: tuple[str, ...] = ()
    """the dimension names of the coordinate"""
    attrs: dict = dataclasses.field(default_factory=dict)
    """the registered attrs: ``'standard_name'``, and ``'units'`` when given"""


def _registered_attrs(standard_name: str, units: str | None) -> dict[str, str]:
    """return the attrs of a registration: `standard_name`, and `units` when given."""
    attrs = {'standard_name': standard_name}
    if units is not None:
        attrs['units'] = units
    return attrs


def coordinates(
    dtype: DTypeLike,
    *,
    standard_name: str,
    units: str | None = None,
    dims: tuple[str, ...] | str | None = None,
) -> CoordFuncWrapper[TC, TM, R]:
    """register the decorated function as a coordinate factory.

    The coordinate is named by the `__name__` of the factory. The factory is
    called as ``func(capture, spec)`` and returns the coordinate values along
    `dims`, or None for a dimension without coordinate values. A `units` in a
    power form (`striqt.waveform.units.DB_POWER`, `POWER`, or `AMPLITUDE`) is
    resolved into the `power_units` of the acquisition when the output is built.
    A literal unit is stored as written.

    Args:
        dtype: numpy dtype of the coordinate values
        standard_name: the short noun phrase that names the coordinate, stored
            as the `standard_name` attr
        units: the units of the values, stored as the `units` attr, or None for a
            dimensionless coordinate
        dims: the dimension names of the coordinate, a single name, or None
            for the coordinate name alone

    Returns:
        a decorator that registers the factory and returns it unchanged

    Raises:
        TypeError: from the returned decorator, when the factory has no
            `__name__`
        KeyError: from the returned decorator, when the name is already registered
    """
    attrs = _registered_attrs(standard_name, units)

    def wrapper(func: CoordFunc[TC, TM, R]) -> CoordFunc[TC, TM, R]:
        try:
            name = func.__name__
        except AttributeError as ex:
            raise TypeError('a coordinate factory must have a __name__') from ex

        if any(info.name == name for info in registry.coordinates.values()):
            raise KeyError(
                f'a coordinate has already been registered for coordinate {name!r}'
            )

        if dims is None:
            coord_dims: tuple[str, ...] = (name,)
        elif isinstance(dims, str):
            coord_dims = (dims,)
        else:
            coord_dims = dims

        registry.coordinates[func] = CoordInfo(
            name=name, func=func, dims=coord_dims, dtype=dtype, attrs=attrs
        )

        return func

    return wrapper


@dataclasses.dataclass(frozen=True, eq=False)
class SyncInfo:
    """the registration of one signal trigger."""

    name: str
    """the trigger name, the `__name__` of the measurement"""
    func: WrappedAnalysis
    """the measurement wrapper that locates the trigger event"""
    lag_coord_func: CoordFunc
    """the coordinate factory of the lag axis of the measurement"""
    meas_spec_type: type[specs.Analysis]
    """the spec type of the measurement"""


def signal_trigger(
    meas_spec_type: type[specs.Analysis],
    *,
    lag_coord_func: CoordFunc,
) -> Callable[[WrappedAnalysis[P, RM]], WrappedAnalysis[P, RM]]:
    """register the decorated measurement as a signal trigger.

    The trigger is named by the `__name__` of the measurement. The decorator is
    applied above `measurement`, to the wrapper that `measurement` returns.

    Args:
        meas_spec_type: the spec type of a measurement already registered with
            ``prefer_aligned=False``
        lag_coord_func: the coordinate factory of the lag axis of the measurement

    Returns:
        a decorator that registers the measurement wrapper and returns it
        unchanged

    Raises:
        KeyError: from the returned decorator, when `meas_spec_type` is not
            registered
        ValueError: from the returned decorator, when the measurement was
            registered with ``prefer_aligned=True``
        TypeError: from the returned decorator, when the name is already
            registered
    """

    def wrapper(
        func: WrappedAnalysis[P, RM],
    ) -> WrappedAnalysis[P, RM]:
        sync_name = func.__name__

        if registry.measurements[meas_spec_type].prefer_aligned:
            raise ValueError(
                f'the signal_trigger measurement {func.__name__!r} must be '
                'registered with prefer_aligned=False'
            )

        if sync_name in registry.signal_trigger:
            raise TypeError(
                f'a signal_trigger named {sync_name} was already registered'
            )

        registry.signal_trigger[func] = registry.signal_trigger[sync_name] = SyncInfo(
            name=sync_name,
            func=func,
            lag_coord_func=lag_coord_func,
            meas_spec_type=meas_spec_type,
        )

        return func

    return wrapper


def hint_keywords(
    func: Callable[P, Any],
) -> Callable[[WrappedAnalysis[..., R]], WrappedAnalysis[P, R]]:
    """type the keywords of the decorated measurement wrapper as the parameters of `func`.

    The decorator is applied above `measurement` and returns the wrapper unchanged.

    Args:
        func: the callable with the keyword signature to expose, the spec type of
            the measurement
    """
    return lambda f: f


def _select_input(
    iq: Array | AcquiredIQ, *, prefer_filtered: bool, prefer_aligned: bool
) -> Array:
    """return the measurement input array selected from `iq`.

    Returns:
        `iq` when `iq` is an array, or the waveform that `iq.preprocess` selects for
        `prefer_filtered` and `prefer_aligned`
    """
    from .dataarrays import AcquiredIQ

    if isinstance(iq, AcquiredIQ):
        return iq.preprocess(
            prefer_filtered=prefer_filtered, prefer_aligned=prefer_aligned
        )
    return iq


AnalysisValidator = Callable[['specs.AnalysisCapture', Any], Any]

# func(capture: AnalysisCapture, spec, *, array_backend: ArrayBackend = 'numpy',
#      input_error: float = 0.0) -> Tolerance
# `input_error` is the relative rms amplitude error already present in the IQ, as a
# ratio
AnalysisTolerance = Callable[..., 'specs.Tolerance']


@dataclasses.dataclass(frozen=True, eq=False)
class AnalysisInfo:
    """the registration of one measurement."""

    name: str
    """the measurement name, the `__name__` of the decorated function"""
    func: AnalysisFunc
    """the measurement wrapper returned by the decorator"""
    coord_factories: tuple[CoordFunc, ...]
    """the registered coordinate factories of the output, in dimension order"""
    cache: KwArgCache | None
    """the ``caches`` argument of the registration, or None for no cache"""
    dtype: str
    """numpy dtype name of the output array"""
    attrs: dict
    """the registered attrs: ``'standard_name'``, ``'long_name'``, and ``'units'``
    when given"""
    depends: Iterable[AnalysisFunc]
    """the measurements with an intermediate that this measurement reuses"""
    store_compressed: bool
    """False to store the output uncompressed in zarr"""
    prefer_filtered: bool
    """False to measure the waveform before the `analysis_bandwidth` low-pass"""
    prefer_aligned: bool
    """False to measure the waveform before the signal-trigger shift"""
    dims: tuple[str, ...] | None = None
    """the dimension names of the output axes after ``port``, or None for the
    dimensions that `coord_factories` declare"""
    validate: AnalysisValidator | None = None
    """the function of ``(capture, spec)`` that raises on a rejected combination,
    or None for no check"""
    tolerance: AnalysisTolerance | None = None
    """the function that returns the `specs.Tolerance` of the output, or None for
    no error budget"""


@dataclasses.dataclass
class Registry:
    """the measurements, coordinate factories, and signal triggers registered in a process.

    The decorators `measurement`, `coordinates`, and `signal_trigger` add entries at
    import of the module that defines each decorated function. The containers are
    modified in place for the life of the process.
    """

    measurements: dict[type[specs.Analysis], AnalysisInfo] = dataclasses.field(
        default_factory=dict
    )
    """the registration of each measurement, keyed by spec type"""
    names: set[str] = dataclasses.field(default_factory=set)
    """the function name of each registered measurement"""
    caches: dict[AnalysisFunc, list[KwArgCache]] = dataclasses.field(
        default_factory=dict
    )
    """the caches listed by each measurement wrapper registered with ``caches=``"""
    coordinates: dict[CoordFunc, CoordInfo] = dataclasses.field(default_factory=dict)
    """the registration of each coordinate factory, keyed by the factory"""
    signal_trigger: dict[str | Callable, SyncInfo] = dataclasses.field(
        default_factory=dict
    )
    """the registration of each signal trigger, keyed by both the measurement wrapper
    and its name"""
    parameter_defaults: dict[str, Any] = dataclasses.field(default_factory=dict)
    """the coordinate default of each spec field name, or None for a field type
    without a coordinate form"""
    parameter_fields: dict[str, msgspec.structs.FieldInfo | None] = dataclasses.field(
        default_factory=dict
    )
    """the struct field of each spec field name, or None for a field type without a
    coordinate form"""


registry = Registry()


def measurement(
    spec_type: type[specs.Analysis],
    *,
    dtype: str,
    standard_name: str,
    long_name: str,
    units: str | None = None,
    dims: tuple[str, ...] | str | None = None,
    coord_factories: Iterable[CoordFunc] | CoordFunc | None = None,
    depends: Iterable[Callable] | Callable = (),
    caches: Iterable[KwArgCache] | KwArgCache | None = None,
    store_compressed: bool = True,
    prefer_filtered: bool = True,
    prefer_aligned: bool = True,
    validate: AnalysisValidator | None = None,
    tolerance: AnalysisTolerance | None = None,
) -> AnalysisFuncWrapper[P]:
    """register the decorated function as the measurement configured by `spec_type`.

    The decorated function is called as ``func(x, capture, **spec.to_dict())``
    with `x` an array of shape (port, sample). The function returns an array
    with a leading port axis followed by `dims`, or an ``(array, attrs)`` tuple.
    The returned wrapper is called as
    ``wrapper(iq, capture, as_xarray=True, **kwargs)`` with the fields of
    `spec_type` as keywords. The `__signature__` of the wrapper is filled from
    `spec_type`. The docstring placeholders are filled at registration:
    ``{args}`` from the fields of `spec_type`, ``{dtype}`` from `dtype`,
    ``{dims}`` with the dimension names of the output (``port`` first),
    ``{coords}`` with one bullet per `coord_factories` entry, and ``{attrs}``
    with one bullet per registered attr other than `standard_name` and
    `long_name`.

    An array `iq` is passed to the function as `x`. From an `AcquiredIQ`, `x` is
    the waveform that `AcquiredIQ.preprocess` selects for `prefer_filtered` and
    `prefer_aligned`. `validate` runs before the IQ is read and raises
    `specs.helpers.SpecValidationError` on a rejected combination. A `units` in
    a power form (`striqt.waveform.units.DB_POWER`, `POWER`, or `AMPLITUDE`) is
    resolved into the `power_units` of the acquisition when the output is built.
    A literal unit such as the ratio ``'dB'`` is stored as written. The fields of
    the spec and the attrs returned by the function are added to the registered
    attrs, and a key set in both takes the value from the function.

    The wrapper returns, by `as_xarray`:

    - ``True``: an `xarray.DataArray` with a leading ``port`` dimension
    - ``'delayed'``: a `DelayedDataArray`
    - ``False``: the ``(array, attrs)`` pair

    Args:
        spec_type: the `specs.Analysis` subclass with the keyword arguments of
            the measurement as fields, registered once
        dtype: numpy dtype name of the output array
        standard_name: the short noun phrase that names the output on an axis,
            stored as the `standard_name` attr
        long_name: the sentence-case title of the measurement for a plot or a
            menu, stored as the `long_name` attr
        units: the units of the output values, stored as the `units` attr, or
            None for a dimensionless output
        dims: the dimension names of the output axes after ``port``, or None for
            the dimensions that `coord_factories` declare, in order
        coord_factories: functions registered with `coordinates` that produce the
            coordinate values along `dims` from ``(capture, spec)``
        depends: measurements with an intermediate that this measurement reuses,
            recorded with the registration and not otherwise read
        caches: the `KwArgCache` instances enabled during the evaluation of one
            capture, shared with the other measurements that list the same cache
        store_compressed: False to store the output uncompressed in zarr
        prefer_filtered: False to measure the waveform before the
            `analysis_bandwidth` low-pass, where one is applied
        prefer_aligned: False to measure the waveform before the signal-trigger
            shift, where one is applied. A `signal_trigger` measurement must set
            False
        validate: a function of ``(capture, spec)`` that raises on a rejected
            combination without reading IQ, called with the
            `specs.AnalysisCapture` projection of the capture
        tolerance: a function of ``(capture, spec, *, array_backend,
            input_error)`` that returns the `specs.Tolerance` of the output
            without reading IQ

    Returns:
        a decorator that registers the decorated function and returns the wrapper

    Raises:
        ValueError: when `spec_type` is already registered
        TypeError: when a `coord_factories` entry is not callable; from the
            returned decorator, when the function name is already registered or
            when `caches` contains something other than `KwArgCache` instances
    """

    if isinstance(dims, str):
        dims = (dims,)

    info_kws: dict[str, Any] = {
        'name': None,
        'cache': caches,
        'dtype': dtype,
        'attrs': {
            **_registered_attrs(standard_name, units),
            'long_name': long_name,
        },
        'store_compressed': store_compressed,
        'prefer_filtered': prefer_filtered,
        'prefer_aligned': prefer_aligned,
        'dims': dims,
        'validate': validate,
        'tolerance': tolerance,
    }

    if coord_factories is None:
        info_kws['coord_factories'] = ()
    elif callable(coord_factories):
        info_kws['coord_factories'] = (coord_factories,)
    else:
        for entry in coord_factories:
            if not callable(entry):
                raise TypeError('coord_factories items must be callable')
        info_kws['coord_factories'] = tuple(coord_factories)

    if callable(depends):
        info_kws['depends'] = (depends,)
    else:
        info_kws['depends'] = depends

    if spec_type in registry.measurements:
        name = spec_type.__qualname__
        raise ValueError(f'another measurement registered the spec {name!r}')

    def wrapper(
        func: AnalysisFunc[P, Measurement],
    ) -> WrappedAnalysis[P, Measurement]:
        @functools.wraps(func)
        def wrapped(
            iq: Array | AcquiredIQ,
            capture: specs.Capture,
            as_xarray: bool | Literal['delayed'] = True,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> Measurement:
            from .dataarrays import DelayedDataArray

            if as_xarray not in ('delayed', True, False):
                raise ValueError(
                    'xarray argument must be one of (True, False, "delayed")'
                )

            spec = spec_type.from_dict(kwargs)

            if validate is not None:
                with specs.helpers.validation_path(f'.{info_kws["name"]}'):
                    validate(specs.helpers.to_analysis_capture(capture), spec)

            x = _select_input(
                iq, prefer_filtered=prefer_filtered, prefer_aligned=prefer_aligned
            )
            ret = func(x, capture, *args, **spec.to_dict())

            data, more_attrs = normalize_factory_return(ret, name=func.__name__)

            if not as_xarray:
                return data, more_attrs

            data = DelayedDataArray(
                result=data,
                capture=capture,
                spec=spec,
                attrs=more_attrs,
                info=registry.measurements[spec_type],
                power_units=getattr(iq, 'power_units', 'a.u.'),
            )

            if as_xarray == 'delayed':
                return data
            else:
                return data.to_xarray(expand_dims=('port',))

        name = info_kws['name'] = func.__name__
        if name in registry.names:
            raise TypeError(f'a measurement named {name!r} was already registered')
        registry.names.add(name)

        for field in msgspec.structs.fields(spec_type):
            if field.name is None:
                continue
            try:
                _, coord_default = specs.helpers.infer_coord_info(
                    field.type, allow_timestamps=False
                )
            except TypeError:
                registry.parameter_fields[field.name] = None
                registry.parameter_defaults[field.name] = None
                continue
            else:
                if coord_default in registry.parameter_defaults:
                    if type(coord_default) != type(registry.parameter_defaults):
                        raise TypeError(
                            f'another measurement already has parameter {field.name} with a different type'
                        )
                else:
                    registry.parameter_fields[field.name] = field
                    registry.parameter_defaults[field.name] = coord_default

        if caches is None:
            pass
        elif isinstance(caches, KwArgCache):
            registry.caches[wrapped] = [caches]
        elif isinstance(caches, (tuple, list)) and isinstance(caches[0], KwArgCache):
            registry.caches[wrapped] = list(caches)
        else:
            raise TypeError(
                'cache argument must be an tuple or list of KeywordArgumentCache'
            )

        registry.measurements[spec_type] = AnalysisInfo(func=wrapped, **info_kws)

        # ty rejects assignment to `__signature__` on the wrapper type
        setattr(wrapped, '__signature__', _make_measurement_signature(spec_type))  # noqa: B010
        wrapped.__doc__ = _fill_measurement_docstring(
            func.__doc__,
            args=_make_measurement_docstring(spec_type),
            dtype=_dtype_name(dtype),
            dims=_dims_docstring(
                ('port',) + _output_dims(registry.measurements[spec_type])
            ),
            coords=_coords_docstring(info_kws['coord_factories']),
            attrs=_attrs_docstring(registry.measurements[spec_type]),
        )

        # one runtime def with `as_xarray: bool | Literal['delayed']` cannot
        # satisfy the 3-overload WrappedAnalysis Protocol, so name the type
        return cast('WrappedAnalysis[P, Measurement]', wrapped)

    return wrapper


def validate_group(capture: specs.Capture, analysis: specs.AnalysisGroup) -> None:
    """check each measurement in `analysis` against `capture` without IQ.

    Measurements left unset in `analysis`, those with a spec type that has no
    fields, and those registered without a `validate=` function are skipped.
    Results are cached on the `specs.AnalysisCapture` projection of `capture`.
    Captures equal in that projection share one entry.

    Raises:
        specs.helpers.SpecValidationError: on the first invalid combination,
            with a field path rooted at ``$.analysis``
    """
    _validate_analysis_group(capture, analysis)


def group_tolerances(
    capture: specs.Capture,
    analysis: specs.AnalysisGroup,
    *,
    array_backend: ArrayBackend = 'numpy',
    input_error: float = 0.0,
) -> dict[str, specs.Tolerance]:
    """return the roundoff error budget of each measurement in `analysis`.

    Results are cached on the `specs.AnalysisCapture` projection of `capture`.

    Args:
        array_backend: the array namespace of the measurement evaluation, which
            selects the roundoff model
        input_error: relative rms amplitude error already present in the IQ
            handed to the measurements, as a ratio

    Returns:
        a dict of `specs.Tolerance` keyed by measurement name, omitting the
        measurements left unset in `analysis`, those with a spec type that has
        no fields, and those registered without a `tolerance=` function
    """
    return _analysis_group_tolerances(capture, analysis, array_backend, input_error)


@specs.helpers.lru_cache_on_converted(specs.AnalysisCapture, maxsize=1024)
def _validate_analysis_group(
    capture: specs.AnalysisCapture,
    analysis: specs.AnalysisGroup,
) -> None:
    for name, kwargs in analysis.to_dict().items():
        if not kwargs:
            # mirror the skip in dataarrays.evaluate_by_spec: a measurement with no
            # parameters set does not run
            continue
        info = registry.measurements[type(getattr(analysis, name))]
        if info.validate is None:
            continue
        with specs.helpers.validation_path('.analysis', f'.{name}'):
            info.validate(capture, getattr(analysis, name))


@specs.helpers.lru_cache_on_converted(specs.AnalysisCapture, maxsize=1024)
def _analysis_group_tolerances(
    capture: specs.AnalysisCapture,
    analysis: specs.AnalysisGroup,
    array_backend: ArrayBackend,
    input_error: float,
) -> dict[str, specs.Tolerance]:
    result: dict[str, specs.Tolerance] = {}
    for name, kwargs in analysis.to_dict().items():
        if not kwargs:
            # mirror the skip in dataarrays.evaluate_by_spec: a measurement with no
            # parameters set does not run
            continue
        info = registry.measurements[type(getattr(analysis, name))]
        if info.tolerance is None:
            continue
        result[info.name] = info.tolerance(
            capture,
            getattr(analysis, name),
            array_backend=array_backend,
            input_error=input_error,
        )
    return result


@contextlib.contextmanager
def cache_context(
    capture: specs.Capture, callback: Callable | None = None
) -> Generator[contextlib.ExitStack, None, None]:
    """enable the `KwArgCache` instances of the registered measurements for `capture`.

    Args:
        capture: the capture under evaluation, passed to `callback`
        callback: called as ``callback(cache, capture, result, **kws)`` when a cache
            stores a result, or None for no call

    Yields:
        the `contextlib.ExitStack` that holds the entered caches; the caches are
        cleared and disabled on exit
    """
    caches: list[KwArgCache] = []
    for deps in registry.caches.values():
        caches.extend(deps)
    caches = list(set(caches))

    cm = contextlib.ExitStack()

    with cm:
        try:
            for cache in caches:
                cm.enter_context(cache)
                if callback is not None:
                    cache.set_callback(callback, capture)
            yield cm
        except:
            cm.close()
            raise


def _optional_spec_fields(group_type: type[specs.AnalysisGroup]) -> dict[str, type]:
    """return the spec type of each ``Optional[spec] = None`` field of `group_type`.

    Returns:
        the spec type of each field, keyed by field name, in field order

    Raises:
        TypeError: when a field is not an optional spec with default None, or when
            `group_type` is defined without ``omit_defaults=True``
    """
    actual: dict[str, type] = {}
    for field in msgspec.structs.fields(group_type):
        args = set(typing.get_args(field.type))
        if type(None) not in args or len(args) != 2 or field.default is not None:
            raise TypeError(
                f'{group_type.__qualname__}.{field.name} must be an Optional spec type '
                f'with default None, not {field.type!r}'
            )
        (actual[field.name],) = args - {type(None)}
    if not group_type.__struct_config__.omit_defaults:
        raise TypeError(
            f'{group_type.__qualname__} must be defined with omit_defaults=True'
        )
    return actual


def check_group_fields(
    group_type: type[specs.AnalysisGroup], expected: dict[str, type[specs.Analysis]]
) -> None:
    """raise unless `group_type` has one ``Optional[spec] = None`` field per `expected` entry.

    Field order is not checked.

    Args:
        group_type: the struct to check
        expected: the spec type of each measurement, keyed by registered name

    Raises:
        TypeError: when a field of `group_type` is not an optional spec with default
            None, when `group_type` is defined without ``omit_defaults=True``, or
            when the fields differ from `expected` in name or spec type
    """
    actual = _optional_spec_fields(group_type)
    if actual != expected:
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        shared = actual.keys() & expected.keys()
        mismatched = sorted(k for k in shared if actual[k] is not expected[k])
        raise TypeError(
            f'{group_type.__qualname__} does not match the registry: missing fields '
            f'{missing!r}, unregistered fields {extra!r}, wrong spec type {mismatched!r}'
        )


def check_group_registered(group_type: type[specs.AnalysisGroup]) -> None:
    """raise unless every field of `group_type` names a registered measurement.

    Each field must be ``Optional[spec] = None`` with `spec` a registered spec type,
    and the field name must equal the registered name of that measurement. Any subset
    of the registered measurements is accepted.

    Args:
        group_type: the struct to check

    Raises:
        TypeError: when a field of `group_type` is not an optional spec with default
            None, when `group_type` is defined without ``omit_defaults=True``, when a
            spec type is not registered, or when a field name differs from the
            registered name
    """
    for name, spec_type in _optional_spec_fields(group_type).items():
        info = registry.measurements.get(spec_type)
        if info is None:
            raise TypeError(
                f'{group_type.__qualname__}.{name}: {spec_type.__qualname__} is not a '
                'registered measurement spec type'
            )
        if info.name != name:
            raise TypeError(
                f'{group_type.__qualname__}.{name} must be named {info.name!r}, the '
                f'registered name of {spec_type.__qualname__}'
            )


class Trigger:
    """a signal trigger bound to the measurement spec that locates the trigger event.

    Construction requires the name or function of a registered trigger and an
    instance of the measurement spec type registered with it; `from_spec` takes the
    spec from the matching field of an `AnalysisGroup`. An instance evaluates the
    measurement and returns the sample index of the trigger event.
    """

    def __init__(
        self,
        name_or_func: str | Callable,
        spec: specs.Analysis,
    ):
        self.info: SyncInfo = registry.signal_trigger[name_or_func]
        self.meas_info = registry.measurements[self.info.meas_spec_type]

        if isinstance(spec, self.info.meas_spec_type):
            self.meas_spec = spec
        else:
            expect_type = self.info.meas_spec_type.__qualname__
            raise TypeError(f'spec must be an instance of {expect_type}')

    @classmethod
    def from_spec(cls, name: str, analysis: specs.AnalysisGroup) -> Self:
        info: SyncInfo = registry.signal_trigger[name]
        meas_info = registry.measurements[info.meas_spec_type]

        meas_attr = getattr(analysis, meas_info.name, None)
        meas_spec = cast(specs.Analysis, meas_attr)
        if meas_spec is None:
            raise ValueError(
                f'signal_trigger {name!r} requires an analysis specification for {meas_info.name!r}'
            )

        return cls(name, meas_spec)

    def __call__(self, iq: Array | AcquiredIQ, capture: specs.Capture) -> Array:
        meas_kws = self.meas_spec.to_dict()
        ret = self.info.func(iq, capture, as_xarray=False, **meas_kws)
        return ret[0]

    def max_lag(self, capture: specs.Capture) -> int:
        lags = self.info.lag_coord_func(capture, self.meas_spec)
        step = lags[1] - lags[0]
        return step * len(lags)


def get_signal_trigger_measurement_name(name: str) -> str:
    info: SyncInfo = registry.signal_trigger[name]
    meas_info = registry.measurements[info.meas_spec_type]
    return meas_info.name


def normalize_factory_return(ret, name: str) -> tuple[Array, dict[str, Any]]:
    """normalize the coordinate and data factory returns into (data, metadata)"""

    if not isinstance(ret, tuple):
        arr = ret
        attrs = {}
    elif len(ret) == 2:
        arr, attrs = ret
    else:
        raise TypeError(
            f'tuple returned by {name!r} coordinate factory must have length 2, not {len(ret)}. return a list or array if this was meant as data.'
        )

    if not isinstance(attrs, dict):
        raise TypeError(
            f'second item of {name!r} coordinate factory return tuple must be dict.return an array or list if this was meant as data.'
        )
    else:
        attrs = {
            k: (str(v) if isinstance(v, Fraction) else v) for k, v in attrs.items()
        }

    return arr, attrs


@util.lru_cache()
def _make_measurement_signature(spec_cls: type[specs.Analysis]) -> inspect.Signature:
    """return the signature of a measurement wrapper from the fields of `spec_cls`.

    The parameters are `iq`, `capture`, one keyword-only parameter per field of
    `spec_cls`, and `as_xarray`.
    """
    kw_parameters = inspect.signature(spec_cls).parameters

    parameters = [
        inspect.Parameter(
            'iq',
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation='Array | AcquiredIQ',
        ),
        inspect.Parameter(
            'capture',
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=specs.Capture,
        ),
    ]
    field_parameters = [
        p.replace(kind=inspect.Parameter.KEYWORD_ONLY) for p in kw_parameters.values()
    ]
    as_xarray = inspect.Parameter(
        'as_xarray',
        inspect.Parameter.KEYWORD_ONLY,
        default=True,
        annotation="bool | Literal['delayed']",
    )

    return inspect.Signature(parameters + field_parameters + [as_xarray])


def coordinate_dims(coord_factories: Iterable[CoordFunc]) -> tuple[str, ...]:
    """return the dimension names that `coord_factories` declare, in order.

    A dimension is placed at the first factory that declares the dimension, in the
    order of the dims of that factory.
    """
    dims: dict[str, None] = {}
    for func in coord_factories:
        dims.update(dict.fromkeys(registry.coordinates[func].dims))
    return tuple(dims)


def _output_dims(info: AnalysisInfo) -> tuple[str, ...]:
    if info.dims is None or info.dims == ():
        return coordinate_dims(info.coord_factories)
    return info.dims


def _fill_measurement_docstring(doc: str | None, **fields: str) -> str:
    """return `doc` with each ``{name}`` placeholder replaced by the text in `fields`.

    Each line of the text after the first is indented to the column of the
    placeholder. Braces other than the placeholders are left as written. With `doc`
    None, the result is the `args` text under an ``Args:`` header.
    """
    if doc is None:
        return 'Args:\n' + fields['args']
    for name, text in fields.items():
        placeholder = '{' + name + '}'
        lines = doc.split('\n')
        for i, line in enumerate(lines):
            if placeholder not in line:
                continue
            indent = line[: len(line) - len(line.lstrip())]
            first, *rest = text.split('\n')
            indented = first + ''.join(
                '\n' + (indent + part if part else '') for part in rest
            )
            filled = line.replace(placeholder, indented)
            lines[i] = '\n'.join(part.rstrip(' ') for part in filled.split('\n'))
        doc = '\n'.join(lines)
    return doc


def _dims_docstring(dims: tuple[str, ...]) -> str:
    """return `dims` as a comma-separated list of backticked names."""
    return ', '.join(f'`{dim}`' for dim in dims)


def _dtype_name(dtype: DTypeLike) -> str:
    if isinstance(dtype, str):
        return dtype
    return getattr(dtype, '__name__', str(dtype))


def _has_power_form(units: str) -> bool:
    from striqt.waveform.lib import units as _units

    return _units.has_power_form(units)


def _units_docstring(units: str | None) -> str | None:
    """return the docstring text of `units`, the calibrated unit for a power form."""
    from striqt.waveform.lib import units as _units

    if units is None:
        return None
    if _units.has_power_form(units):
        return f'{_units.resolve_power_units(units, "mW")} when calibrated'
    return units


def _coord_description(func: CoordFunc, info: CoordInfo) -> str:
    """return the first docstring paragraph of `func`, or the `standard_name` of `info`.

    The paragraph is returned with whitespace collapsed and without a trailing period.
    """
    doc = inspect.getdoc(func)
    if doc is None:
        return info.attrs['standard_name']
    paragraph = doc.split('\n\n', 1)[0]
    return ' '.join(paragraph.split()).rstrip('.')


def _nested_list_docstring(entries: list[str]) -> str:
    """return `entries` as a nested bullet list that continues a ``- name:`` bullet.

    The text starts with a blank line and indents each ``*`` item 2 spaces under the
    placeholder. With no entries, the text is a line break alone.
    """
    if not entries:
        return '\n'
    return '\n\n' + '\n'.join(f'  * {entry}' for entry in entries)


def _coords_docstring(coord_factories: tuple[CoordFunc, ...]) -> str:
    """return a nested list with one item per coordinate factory.

    An item is ``* `name` (dtype, units): description``. The description is the first
    paragraph of the docstring of the factory, with whitespace collapsed, or the
    registered `standard_name` for a factory without a docstring. The dims of a
    coordinate with dims other than the coordinate name are appended. The text is
    ``none`` when `coord_factories` is empty.
    """
    entries = []
    for func in coord_factories:
        info = registry.coordinates[func]
        qualifiers = [_dtype_name(info.dtype)]
        units = _units_docstring(info.attrs.get('units'))
        if units is not None:
            qualifiers.append(units)
        entry = (
            f'`{info.name}` ({", ".join(qualifiers)}): {_coord_description(func, info)}'
        )
        if info.dims != (info.name,):
            entry += f', along {_dims_docstring(info.dims)}'
        entries.append(entry)
    if not entries:
        return 'none'
    return _nested_list_docstring(entries)


def _attrs_docstring(info: AnalysisInfo) -> str:
    """return a nested list of the registered attrs other than the 2 name attrs.

    A `units` in a power form is written as power units based on the acquisition,
    with the calibrated unit in parentheses. A literal `units` is written as given.
    Any other registered attr is written as the value of the attr.
    """
    entries = []
    for key, value in info.attrs.items():
        if key in ('standard_name', 'long_name'):
            continue
        if key == 'units' and _has_power_form(value):
            text = f'power units based on acquisition ({_units_docstring(value)})'
        elif key == 'units':
            text = _units_docstring(value)
        else:
            text = value
        entries.append(f'`{key}`: {text}')
    return _nested_list_docstring(entries)


def _make_measurement_docstring(spec_cls):
    extra_prepend = {
        'iq': 'the IQ waveform with shape (port, sample), or an `AcquiredIQ` from which the conditioned waveform is selected',
        'capture': 'the acquisition parameters of `iq`',
        'as_xarray': "True for an `xarray.DataArray`, False for an ``(array, attrs)`` tuple, or ``'delayed'`` for a `DelayedDataArray`",
    }
    extra_types = {
        'iq': 'Array or AcquiredIQ',
        'capture': 'striqt.analysis.specs.Capture',
        'as_xarray': "(bool or 'delayed')",
    }
    return specs.doc.struct_args_docstring(
        spec_cls, extra_prepend=extra_prepend, extra_types=extra_types
    )
