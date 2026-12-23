"""Implement a registry to track and wrap measurement functions that transform numpy return values
into xarray DataArray objects with labeled dimensions and coordinates.
"""

from __future__ import annotations as __

import contextlib
import dataclasses
import functools
import inspect
import threading
import typing
from collections.abc import Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Callable, Literal, cast, overload

import striqt.waveform as sw

from .. import specs
from . import util

if TYPE_CHECKING:
    from collections.abc import Generator

    from striqt.waveform.lib.typing import ArrayBackend, DTypeLike

    from .dataarrays import AcquiredIQ
    from .typing import (
        RM,
        TC,
        TM,
        TR,
        AnalysisFunc,
        AnalysisFuncWrapper,
        AnyCoordFunc,
        Array,
        CoordFuncWrapper,
        DimFunc,
        Iterable,
        Measurement,
        P,
        R,
        RadioCoordFuncWrapper,
        Self,
        SpecConverter,
        WrappedAnalysis,
    )
else:
    inspect = util.lazy_import('inspect')


class KwArgCache:
    """a memo of the results of one measurement function.

    An entry is keyed on the identity of the input array and the values of the
    keywords named in `fields`, where ``'capture'`` names the capture argument.
    The cache holds up to `maxsize` entries, each with a reference to the input
    array, and evicts the oldest entry first. The cache is enabled only inside a
    `with` block, so the exit from the outermost block clears the entries and the
    callback.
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
        self._depth = 0
        # `dataarrays.evaluate_by_spec` enters the cache from the thread of the
        # caller, so 2 threads may enter and exit at the same time. The lock
        # serializes the changes to `_depth` and `_entries`.
        self._lock = threading.Lock()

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
        key = (id(iq), self.kw_key(kws))
        with self._lock:
            if not self.enabled:
                return
            while len(self._entries) >= self._maxsize:
                self._entries.pop(next(iter(self._entries)))
            self._entries[key] = (iq, value)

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

        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapped(
            x: Array,
            capture: specs.Capture,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> RM:
            all_kws = dict(kwargs, capture=capture)
            if args:
                # a field passed by position is keyed under the parameter name
                bound = signature.bind(x, capture, *args, **kwargs).arguments
                all_kws.update(list(bound.items())[2:])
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

    def __enter__(self) -> Self:
        """enable the cache and count the `with` block.

        Returns:
            `self`
        """
        with self._lock:
            self._depth += 1
            self.enabled = True
        return self

    def __exit__(self, *exc_info: object) -> None:
        """disable the cache and clear the entries and the callback at the exit
        from the outermost `with` block.

        The exit from a nested `with` block leaves the entries and the callback in
        place.
        """
        with self._lock:
            self._depth -= 1
            if self._depth > 0:
                return
            self.enabled = False
            self._callback = None
            self._callback_capture = None
            self._entries.clear()


@dataclasses.dataclass(frozen=True, eq=False)
class CoordInfo:
    name: str
    func: AnyCoordFunc
    dtype: DTypeLike
    dims: tuple[str, ...] = ()
    attrs: dict = dataclasses.field(default_factory=dict)
    """keyed ``'standard_name'``, and ``'units'`` when registered with units"""
    radio_context: type[specs.RadioContext] | None = None
    """the type of the `radio` argument of a factory called as
    ``func(capture, spec, radio)``; None for a factory called as
    ``func(capture, spec)``"""


def _registered_attrs(standard_name: str, units: str | None) -> dict[str, str]:
    """return the attrs of a registration: `standard_name`, and `units` when given."""
    attrs = {'standard_name': standard_name}
    if units is not None:
        attrs['units'] = units
    return attrs


@overload
def coordinates(
    dtype: DTypeLike,
    *,
    standard_name: str,
    units: str | None = None,
    dims: tuple[str, ...] | str | None = None,
    radio_context: None = None,
) -> CoordFuncWrapper[TC, TM, R]: ...


@overload
def coordinates(
    dtype: DTypeLike,
    *,
    standard_name: str,
    units: str | None = None,
    dims: tuple[str, ...] | str | None = None,
    radio_context: type[TR],
) -> RadioCoordFuncWrapper[TC, TM, TR, R]: ...


def coordinates(
    dtype: DTypeLike,
    *,
    standard_name: str,
    units: str | None = None,
    dims: tuple[str, ...] | str | None = None,
    radio_context: type[specs.RadioContext] | None = None,
) -> Any:
    """register the decorated function as a coordinate factory.

    The coordinate is named to match the factory. The factory returns the
    coordinate values along `dims`, or a ``(values, attrs)`` tuple. The attrs in
    the tuple are added to the registered attrs. Where the tuple and the
    registered attrs have the same key, the value from the tuple is kept.

    Args:
        dtype: numpy dtype of the coordinate values
        standard_name: the short noun phrase that names the coordinate, stored
            as the `standard_name` attr
        units: the `units` attr of the coordinate, a literal unit or a
            `striqt.waveform.units` power form; None leaves the `units` attr unset
        dims: the dimension names of the coordinate, or a single name; None
            selects one dimension with the name of the coordinate
        radio_context: the `specs.RadioContext` type of the `radio` argument of a
            factory called as ``func(capture, spec, radio)``; None selects a
            factory called as ``func(capture, spec)``

    Returns:
        a decorator that registers the factory and returns it unchanged

    Raises:
        TypeError: from the returned decorator, when the factory has no `__name__`
        KeyError: from the returned decorator, when the name is already registered
            for a coordinate or a dimension
    """
    attrs = _registered_attrs(standard_name, units)

    # the overloads state which of the 2 factory types `radio_context` selects
    def wrapper(func: Any) -> Any:
        try:
            name = func.__name__
        except AttributeError as ex:
            raise TypeError('a coordinate factory must have a __name__') from ex

        registered = [*registry.dimensions.values(), *registry.coordinates.values()]
        if any(info.name == name for info in registered):
            raise KeyError(f'the name {name!r} is already registered')

        if dims is None:
            coord_dims: tuple[str, ...] = (name,)
        elif isinstance(dims, str):
            coord_dims = (dims,)
        else:
            coord_dims = dims

        registry.coordinates[func] = CoordInfo(
            name=name,
            func=func,
            dims=coord_dims,
            dtype=dtype,
            attrs=attrs,
            radio_context=radio_context,
        )

        return func

    return wrapper


def as_radio_context(radio: specs.RadioContext | None, context_type: type[TR]) -> TR:
    """return `radio` as an instance of `context_type`.

    Args:
        radio: None selects a `context_type` with each field at the default
        context_type: `specs.RadioContext` or a subclass

    Raises:
        TypeError: when `radio` is not None and not an instance of `context_type`
    """
    if radio is None:
        return context_type()
    if isinstance(radio, context_type):
        return radio
    raise TypeError(
        f'the radio context must be a {context_type.__name__}, '
        f'not a {type(radio).__name__}'
    )


def _call_with_context(
    func: Callable[..., R],
    context_type: type[specs.RadioContext] | None,
    radio: specs.RadioContext | None,
    *args: Any,
    **kwargs: Any,
) -> R:
    """call `func` with `radio` after `args` when `context_type` is not None.

    Args:
        context_type: the `radio_context` of the registration of `func`; with None,
            the call is ``func(*args, **kwargs)``
        radio: an instance of `context_type`
    """
    if context_type is None:
        return func(*args, **kwargs)
    return func(*args, radio, **kwargs)


def _call_validator(
    info: AnalysisInfo,
    capture: specs.Capture,
    spec: specs.Analysis,
    radio: specs.RadioContext | None,
) -> None:
    """call the `validate` function of `info`, when one is registered."""
    if info.validate is not None:
        _call_with_context(info.validate, info.radio_context, radio, capture, spec)


def call_coord_factory(
    func: AnyCoordFunc,
    capture: specs.Capture,
    spec: specs.Analysis,
    radio: specs.RadioContext | None = None,
) -> Any:
    """return the value of the coordinate factory `func` for one capture.

    Args:
        func: a function registered with `coordinates`
        radio: the radio context of the capture for a factory registered with a
            `radio_context` type, an instance of that type; None selects that type
            with each field at the default

    Raises:
        TypeError: when `radio` is not None and not an instance of the
            `radio_context` type of the factory
    """
    context_type = registry.coordinates[func].radio_context
    if context_type is not None:
        radio = as_radio_context(radio, context_type)
    return _call_with_context(func, context_type, radio, capture, spec)


@dataclasses.dataclass(frozen=True, eq=False)
class DimInfo:
    name: str
    """the `__name__` of the decorated function"""
    func: DimFunc


def dimension(func: DimFunc[TC, TM]) -> DimFunc[TC, TM]:
    """register the decorated function as a dimension without a coordinate.

    The dimension is named to match the function.

    Args:
        func: called as ``func(capture, spec)``; returns the length (an int) of
            the dimension

    Returns:
        `func`, unchanged

    Raises:
        TypeError: when `func` has no `__name__`
        KeyError: when the name is already registered for a dimension or a
            coordinate
    """
    try:
        name = func.__name__
    except AttributeError as ex:
        raise TypeError('a dimension function must have a __name__') from ex

    registered = [*registry.dimensions.values(), *registry.coordinates.values()]
    if any(info.name == name for info in registered):
        raise KeyError(f'the name {name!r} is already registered')

    registry.dimensions[func] = DimInfo(name=name, func=func)

    return func


@dataclasses.dataclass(frozen=True, eq=False)
class SyncInfo:
    name: str
    func: WrappedAnalysis
    lag_coord_func: AnyCoordFunc
    meas_spec_type: type[specs.Analysis]


def signal_trigger(
    meas_spec_type: type[specs.Analysis],
    *,
    lag_coord_func: AnyCoordFunc,
) -> Callable[[WrappedAnalysis[P, RM]], WrappedAnalysis[P, RM]]:
    """register the decorated measurement as a signal trigger.

    The trigger is named to match the measurement. The decorator is
    applied above `measurement`, to the wrapper returned by the `measurement`
    decorator.

    Args:
        meas_spec_type: the spec type of a measurement already registered with
            hooks that have `prefer_aligned` False
        lag_coord_func: the coordinate factory for the lag axis of the
            measurement; the factory returns 2 or more evenly spaced lags (in s)

    Returns:
        a decorator that registers the measurement wrapper and returns it
        unchanged

    Raises:
        KeyError: from the returned decorator, when `meas_spec_type` is not registered
        ValueError: from the returned decorator, when the hooks of the measurement
            have `prefer_aligned` True
        TypeError: from the returned decorator, when a signal trigger with the name
            of the measurement is already registered
    """

    def wrapper(
        func: WrappedAnalysis[P, RM],
    ) -> WrappedAnalysis[P, RM]:
        sync_name = func.__name__

        if registry.measurements[meas_spec_type].hooks.prefer_aligned:
            raise ValueError(
                f'the signal_trigger measurement {func.__name__!r} must be '
                'registered with hooks that have prefer_aligned=False'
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
    """annotate the keywords of the decorated measurement with the parameters of `func`.

    The decorator is applied above `measurement`.

    Args:
        func: the spec type of the measurement, or another callable with the
            keyword signature to expose

    Returns:
        a decorator that returns the measurement wrapper unchanged, with the
        static type of the keywords replaced
    """
    return lambda f: f


# func(capture: Capture, spec) or, for a measurement registered with a
# `radio_context` type, func(capture: Capture, spec, radio: RadioContext)
AnalysisValidator = Callable[..., Any]

# func(capture: Capture, spec, *, array_backend: ArrayBackend = 'numpy',
#      input_error: float = 0.0) -> Tolerance
AnalysisTolerance = Callable[..., 'specs.Tolerance']

# func(iq: Array | AcquiredIQ, capture: Capture, spec, as_xarray=True, radio=None,
#      *args) -> the return value of the measurement wrapper for `as_xarray`
SpecEvaluator = Callable[..., Any]


def _check_as_xarray(as_xarray: Any) -> None:
    """raise `ValueError` unless `as_xarray` is True, False, or ``'delayed'``."""
    if as_xarray not in ('delayed', True, False):
        raise ValueError('xarray argument must be one of (True, False, "delayed")')


@dataclasses.dataclass(frozen=True)
class MeasurementHooks:
    """the steps of a measurement outside its function: the selection of the input
    from an acquisition, the change applied to the output, and the compression of
    the stored output.

    An instance holds no state of an acquisition, so one instance serves any number
    of measurements.
    """

    prefer_filtered: bool = True
    """False selects the waveform before the `analysis_bandwidth` low-pass, where
    one is applied"""
    prefer_aligned: bool = True
    """False selects the waveform before the signal-trigger shift, where one is
    applied; a `signal_trigger` measurement requires False"""
    compressible: bool = True
    """False selects no compression of the stored output, other than for an output
    with a `mantissa_bits` attr"""

    def input(self, iq: Array | AcquiredIQ) -> Array:
        """select the input array of the measurement function from `iq`.

        Returns:
            `iq` when `iq` is an array, or the waveform that `iq.preprocess` selects
            for `prefer_filtered` and `prefer_aligned`
        """
        from .dataarrays import AcquiredIQ

        if isinstance(iq, AcquiredIQ):
            return iq.preprocess(
                prefer_filtered=self.prefer_filtered,
                prefer_aligned=self.prefer_aligned,
            )
        return iq

    def output(
        self,
        iq: Array | AcquiredIQ,
        spec: specs.Analysis,
        data: Array,
        attrs: dict[str, Any],
    ) -> tuple[Array, dict[str, Any]]:
        """return the output array and attrs of a measurement from the return values
        of the measurement function.

        The base implementation returns `data` and `attrs` unchanged. An override
        must return a new dict where the attrs differ from `attrs`.

        Args:
            iq: the array or the `AcquiredIQ` passed to the measurement wrapper
            spec: the spec built from the keywords of the measurement call
            data: the array returned by the measurement function
            attrs: the attrs returned by the measurement function
        """
        return data, attrs

    def rounds_output(self, spec: specs.Analysis) -> bool:
        """return whether `output` rounds the mantissa of `data` for `spec` and an
        `AcquiredIQ` with a `dynamic_range_dB` that is not None.

        The base implementation returns False.
        """
        return False


DEFAULT_HOOKS = MeasurementHooks()
"""selects the waveform filtered to `capture.analysis_bandwidth` and aligned by the
signal trigger, where each is available"""

UNFILTERED_HOOKS = MeasurementHooks(prefer_filtered=False)
"""selects the waveform aligned by the signal trigger, where available, without the
low-pass to `capture.analysis_bandwidth` that follows resampling"""

UNALIGNED_HOOKS = MeasurementHooks(prefer_aligned=False)
"""selects the waveform filtered to `capture.analysis_bandwidth`, where available,
without the signal-trigger shift"""

MINIMUM_HOOKS = MeasurementHooks(prefer_filtered=False, prefer_aligned=False)
"""selects the waveform without the low-pass to `capture.analysis_bandwidth` that
follows resampling, and without the signal-trigger shift"""


@dataclasses.dataclass(frozen=True, eq=False)
class AnalysisInfo:
    name: str
    """the `__name__` of the decorated function"""
    func: AnalysisFunc
    """the wrapper returned by the `measurement` decorator"""
    evaluate: SpecEvaluator
    """the measurement called as ``evaluate(iq, capture, spec, as_xarray=True,
    radio=None)`` for a validated `spec` of the registered spec type; returns the
    value that `func` returns for the fields of `spec` as keywords"""
    coord_factories: tuple[AnyCoordFunc, ...]
    """the entries of the `coord_factories` argument of `measurement` that are
    registered with `coordinates`"""
    dimension_funcs: tuple[DimFunc, ...]
    """the entries of the `coord_factories` argument of `measurement` that are
    registered with `dimension`"""
    dims: tuple[str, ...]
    """the dimension names of the output after the port axis"""
    cache: KwArgCache | None
    dtype: str
    attrs: dict
    """keyed ``'standard_name'`` and ``'long_name'``, and ``'units'`` when
    registered with units"""
    depends: Iterable[AnalysisFunc]
    hooks: MeasurementHooks
    """the `hooks` argument of `measurement`"""
    validate: AnalysisValidator | None = None
    tolerance: AnalysisTolerance | None = None
    radio_context: type[specs.RadioContext] | None = None
    """the type of the radio context that the measurement function, `validate`, and
    `tolerance` take as the third positional argument; None when none of the 3
    takes a radio context"""
    base: AnalysisInfo | None = None
    """the registration of the measurement evaluated for a spec type registered
    with `remap`; None for a registration made by `measurement`"""
    convert: Callable[[Any, Any], specs.Analysis] | None = None
    """the function decorated by `remap`; None for a registration made by
    `measurement`"""


@dataclasses.dataclass
class Registry:
    """the measurements, coordinate factories, and signal triggers registered in a process.

    Registration modifies the containers of the module-level instance in place, and
    does not replace the instance.
    """

    measurements: sw.util.Registry[type[specs.Analysis], AnalysisInfo] = (
        dataclasses.field(default_factory=sw.util.Registry)
    )
    caches: sw.util.Registry[AnalysisFunc, list[KwArgCache]] = dataclasses.field(
        default_factory=sw.util.Registry
    )
    """the ``caches=`` argument of each measurement, keyed by the measurement wrapper"""
    coordinates: sw.util.Registry[AnyCoordFunc, CoordInfo] = dataclasses.field(
        default_factory=sw.util.Registry
    )
    dimensions: sw.util.Registry[DimFunc, DimInfo] = dataclasses.field(
        default_factory=sw.util.Registry
    )
    signal_trigger: sw.util.Registry[str | Callable, SyncInfo] = dataclasses.field(
        default_factory=sw.util.Registry
    )
    """one `SyncInfo` per trigger under 2 keys: the measurement wrapper and `wrapper.__name__`"""

    @property
    def names(self) -> set[str]:
        """the function name of each measurement registered by `measurement`"""
        return {
            info.name for info in tuple(self.measurements.values()) if info.base is None
        }


registry = Registry(
    measurements=sw.util.Registry('analysis.measurements'),
    caches=sw.util.Registry('analysis.caches'),
    coordinates=sw.util.Registry('analysis.coordinates'),
    dimensions=sw.util.Registry('analysis.dimensions'),
    signal_trigger=sw.util.Registry('analysis.signal_trigger'),
)


def measurement(
    spec_type: type[specs.Analysis],
    *,
    dtype: str,
    standard_name: str,
    long_name: str,
    units: str | None = None,
    coord_factories: Iterable[AnyCoordFunc] | AnyCoordFunc | None = None,
    depends: Iterable[Callable] | Callable = (),
    caches: Iterable[KwArgCache] | KwArgCache | None = None,
    hooks: MeasurementHooks = DEFAULT_HOOKS,
    validate: AnalysisValidator | None = None,
    tolerance: AnalysisTolerance | None = None,
    radio_context: type[specs.RadioContext] | None = None,
) -> AnalysisFuncWrapper[P]:
    """register the decorated function as the measurement configured by `spec_type`.

    The decorated function is called as ``func(x, capture, **spec.to_dict())``
    with `x` an array of shape (port, sample). The function returns an array
    with a leading port axis followed by the dimensions declared by
    `coord_factories`, or an ``(array, attrs)`` tuple.

    The returned wrapper is called as
    ``wrapper(iq, capture, as_xarray=True, radio=None, **kwargs)`` with the fields of
    `spec_type` as keywords. The function receives the return value of
    ``hooks.input(iq)`` as `x`. With a `radio_context` type, the function and
    `validate` receive the return value of `as_radio_context` for `radio` as the
    third positional argument, so the wrapper raises `TypeError` for a `radio` of
    another type. The wrapper raises
    `specs.helpers.SpecValidationError` when `validate` rejects the combination
    of capture and spec. The wrapper returns, by `as_xarray`:

    - ``True``: an `xarray.DataArray` with a leading ``port`` dimension
    - ``'delayed'``: a `DelayedDataArray`
    - ``False``: the ``(array, attrs)`` tuple

    The attrs of the `xarray.DataArray` are merged from the registered attrs, the
    fields of the spec, and then the attrs returned by the function.

    For each value of `as_xarray`, the array and the attrs are the return values of
    ``hooks.output`` called with the array and the attrs returned by the function.

    The docstring of the wrapper is the docstring of the decorated function with
    5 placeholders filled at registration:

    - ``{args}``: one entry for each of `iq`, `capture`, `as_xarray`, and `radio`,
      and one for each field of `spec_type`
    - ``{dtype}``: the name of `dtype`
    - ``{dims}``: the dimension names of the output, ``port`` first
    - ``{coords}``: one bullet per coordinate factory in `coord_factories`, or
      ``none``
    - ``{attrs}``: one bullet for the `units` attr, when registered

    For a decorated function without a docstring, the docstring of the wrapper is
    the ``{args}`` text under an ``Args:`` header.

    Args:
        spec_type: the `specs.Analysis` subclass with the keyword arguments of
            the measurement as fields, registered once
        dtype: numpy dtype name of the output array
        standard_name: the short noun phrase that names the output on an axis,
            stored as the `standard_name` attr
        long_name: the sentence-case title of the measurement for a plot or a
            menu, stored as the `long_name` attr
        units: the `units` attr of the output, a literal unit or a
            `striqt.waveform.units` power form; None leaves the `units` attr unset
        coord_factories: functions registered with `coordinates` or `dimension`,
            or a single function; the output axes after ``port`` are the
            dimensions that the entries declare, in order
        depends: the measurements that compute an intermediate reused by this
            measurement
        caches: one `KwArgCache`, or a list or tuple, enabled during the
            evaluation of each capture; a cache listed by several measurements is
            enabled once
        hooks: the `MeasurementHooks` that select the input of the function from
            `iq`, the change applied to the output, and the compression of the
            stored output
        validate: a function of ``(capture, spec)`` that raises `ValueError` or
            `TypeError` on a rejected combination, called with the
            `specs.Capture` projection of the capture before `iq` is read
        tolerance: a function of ``(capture, spec, *, array_backend,
            input_error)`` that returns the `specs.Tolerance` of the output
            without reading IQ
        radio_context: the `specs.RadioContext` type of `radio` for a function
            called as ``func(x, capture, radio, **kwargs)``, a `validate` called
            as ``validate(capture, spec, radio)``, and a `tolerance` called as
            ``tolerance(capture, spec, radio, *, array_backend, input_error)``;
            None selects the call forms without `radio`

    Returns:
        a decorator that registers the decorated function and returns the wrapper

    Raises:
        ValueError: when `spec_type` is already registered, or when a `dimension`
            entry of `coord_factories` names a dimension declared by another entry
        TypeError: when a `coord_factories` entry is not registered with
            `coordinates` or `dimension`, or is registered with a `radio_context`
            type of which `radio_context` is not a subclass; from the
            returned decorator, when the function name is already registered, or
            when `caches` is not a `KwArgCache` or a list or tuple of `KwArgCache`
    """

    info_kws: dict[str, Any] = {
        'name': None,
        'cache': caches,
        'dtype': dtype,
        'attrs': {
            **_registered_attrs(standard_name, units),
            'long_name': long_name,
        },
        'hooks': hooks,
        'validate': validate,
        'tolerance': tolerance,
        'radio_context': radio_context,
    }

    entries: tuple[Any, ...]
    if coord_factories is None:
        entries = ()
    elif callable(coord_factories):
        entries = (coord_factories,)
    else:
        entries = tuple(coord_factories)
    info_kws.update(_split_factories(entries))
    _check_factory_contexts(info_kws['coord_factories'], radio_context)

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
        context_type = radio_context or specs.RadioContext

        def evaluate(
            iq: Array | AcquiredIQ,
            capture: specs.Capture,
            spec: specs.Analysis,
            as_xarray: bool | Literal['delayed'] = True,
            radio: specs.RadioContext | None = None,
            *args: Any,
        ) -> Any:
            from .dataarrays import DelayedDataArray

            context = as_radio_context(radio, context_type)
            _check_as_xarray(as_xarray)

            info = registry.measurements[spec_type]
            if validate is not None:
                projected = specs.helpers.convert_spec_cached(capture, specs.Capture)
                with specs.helpers.error_prefix(info.name):
                    _call_validator(info, projected, spec, context)

            ret = _call_with_context(
                func,
                radio_context,
                context,
                hooks.input(iq),
                capture,
                *args,
                **spec.to_dict(),
            )

            data, more_attrs = normalize_factory_return(ret, name=func.__name__)
            data, more_attrs = hooks.output(iq, spec, data, more_attrs)

            if not as_xarray:
                return data, more_attrs

            data = DelayedDataArray(
                result=data,
                capture=capture,
                spec=spec,
                attrs=more_attrs,
                info=info,
                power_units=getattr(iq, 'power_units', 'a.u.'),
                radio=context,
            )

            if as_xarray == 'delayed':
                return data
            else:
                return data.to_xarray(expand_dims=('port',))

        @functools.wraps(func)
        def wrapped(
            iq: Array | AcquiredIQ,
            capture: specs.Capture,
            as_xarray: bool | Literal['delayed'] = True,
            radio: specs.RadioContext | None = None,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> Measurement:
            # `evaluate` repeats these 2 checks, because a call with an invalid
            # `radio` or `as_xarray` raises for that argument before `from_dict`
            # validates the keywords
            context = as_radio_context(radio, context_type)
            _check_as_xarray(as_xarray)
            spec = spec_type.from_dict(kwargs)
            return evaluate(iq, capture, spec, as_xarray, context, *args)

        name = info_kws['name'] = func.__name__
        if name in registry.names:
            raise TypeError(f'a measurement named {name!r} was already registered')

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

        registry.measurements[spec_type] = AnalysisInfo(
            func=wrapped, evaluate=evaluate, **info_kws
        )

        # ty rejects assignment to `__signature__` on the wrapper type
        setattr(wrapped, '__signature__', _make_measurement_signature(spec_type))  # noqa: B010
        wrapped.__doc__ = _fill_measurement_docstring(
            func.__doc__,
            args=_make_measurement_docstring(spec_type),
            dtype=_dtype_name(dtype),
            dims=_dims_docstring(('port',) + registry.measurements[spec_type].dims),
            coords=_coords_docstring(info_kws['coord_factories']),
            attrs=_attrs_docstring(registry.measurements[spec_type]),
        )

        # one runtime def with `as_xarray: bool | Literal['delayed']` cannot
        # satisfy the 3-overload WrappedAnalysis Protocol, so name the type
        return cast('WrappedAnalysis[P, Measurement]', wrapped)

    return wrapper


_REMAP_CACHE_SIZE = 1024


def remap(
    spec_type: type[TM],
    *,
    base: Callable[..., Any],
    radio_context: type[TR],
) -> Callable[[SpecConverter[TM, TR]], SpecConverter[TM, TR]]:
    """register `spec_type` as another parameterization of the measurement `base`.

    The decorated function is called as ``convert(spec, radio)`` and returns the spec
    of `base` for one capture. A spec of `spec_type` is evaluated as the measurement
    `base` with that return value, so the output has the name, the dtype, the
    dimensions, the coordinates, and the attrs of `base` for that spec. The field
    for `spec_type` in an analysis group has the function name of `base`.

    The return value of the decorated function is cached for the last 1024 pairs of
    spec and radio context, so the function must return the same spec for equal
    arguments. `striqt.waveform.util.clear_caches` empties the cache.

    Args:
        spec_type: the `specs.Analysis` subclass that the decorated function takes
            as the first argument, registered once
        base: a wrapper returned by the `measurement` decorator
        radio_context: the `specs.RadioContext` type that the decorated function
            takes as the second argument; a subclass of `base`'s `radio_context`,
            when `base` has one

    Returns:
        a decorator that registers the decorated function and returns that function

    Raises:
        ValueError: when `spec_type` is already registered
        TypeError: when `base` is not a registered measurement wrapper, or when
            `radio_context` is not a subclass of the `radio_context` of `base`
    """
    base_type = spec_type_of(base)
    if base_type is None:
        raise TypeError('base must be a wrapper returned by the measurement decorator')
    if spec_type in registry.measurements:
        name = spec_type.__qualname__
        raise ValueError(f'another measurement registered the spec {name!r}')
    base_info = registry.measurements[base_type]
    base_context = base_info.radio_context
    if base_context is not None and not issubclass(radio_context, base_context):
        raise TypeError(
            f'radio_context must be a subclass of {base_context.__name__}, the '
            f'radio context of {base_info.name!r}'
        )

    def wrapper(convert: SpecConverter[TM, TR]) -> SpecConverter[TM, TR]:
        cached = sw.util.lru_cache(_REMAP_CACHE_SIZE)(convert)

        def evaluate(
            iq: Array | AcquiredIQ,
            capture: specs.Capture,
            spec: specs.Analysis,
            as_xarray: bool | Literal['delayed'] = True,
            radio: specs.RadioContext | None = None,
            *args: Any,
        ) -> Any:
            context = as_radio_context(radio, radio_context)
            base_spec = cached(cast('TM', spec), context)
            return base_info.evaluate(iq, capture, base_spec, as_xarray, context, *args)

        def validate(
            capture: specs.Capture, spec: specs.Analysis, radio: specs.RadioContext
        ) -> None:
            context = as_radio_context(radio, radio_context)
            base_spec = cached(cast('TM', spec), context)
            _call_validator(base_info, capture, base_spec, context)

        registry.measurements[spec_type] = dataclasses.replace(
            base_info,
            evaluate=evaluate,
            validate=validate,
            radio_context=radio_context,
            base=base_info,
            convert=cached,
        )
        return convert

    return wrapper


def resolve(
    info: AnalysisInfo,
    spec: specs.Analysis,
    radio: specs.RadioContext | None = None,
) -> tuple[AnalysisInfo, specs.Analysis]:
    """return the registration and the spec of the measurement that `evaluate` runs
    for `spec` and one capture.

    Args:
        info: the registration of the type of `spec`
        radio: the radio context that selects the converted spec of a registration
            made by `remap`; None selects the radio context type of that
            registration with each field at the default

    Returns:
        `info` and `spec` for a registration made by `measurement`; the
        registration of the base measurement and the converted spec for a
        registration made by `remap`
    """
    while info.base is not None and info.convert is not None:
        context = as_radio_context(radio, info.radio_context or specs.RadioContext)
        spec = info.convert(spec, context)
        info = info.base
    return info, spec


def validate_group(
    capture: specs.Capture,
    analysis: specs.AnalysisGroup,
    radio: specs.RadioContext | None = None,
) -> None:
    """check each measurement in `analysis` against `capture` without IQ.

    Measurements left unset in `analysis`, those with a spec type that has no
    fields, and those registered without a `validate=` function are skipped.

    Args:
        radio: the radio context of `capture`, for each measurement registered
            with a `radio_context`; None selects the context type of the
            measurement with each field at the default

    Raises:
        specs.helpers.SpecValidationError: on the first invalid combination,
            with a `loc` that starts with ``'analysis'``
    """
    _validate_analysis_group(capture, analysis, radio)


def group_tolerances(
    capture: specs.Capture,
    analysis: specs.AnalysisGroup,
    *,
    array_backend: ArrayBackend = 'numpy',
    input_error: float = 0.0,
    radio: specs.RadioContext | None = None,
) -> dict[str, specs.Tolerance]:
    """return the roundoff error budget of each measurement in `analysis`.

    The return value is cached in the process, keyed by the `specs.Capture`
    projection of `capture` and the other arguments.

    Args:
        radio: the radio context of the capture, for a measurement registered with a
            `radio_context` or by `remap`; None selects that context type with each
            field at the default
        array_backend: the array namespace in which the measurements are evaluated
        input_error: relative rms amplitude error already present in the IQ
            handed to the measurements, as a ratio

    Returns:
        a dict of `specs.Tolerance` keyed by measurement name, omitting the
        measurements left unset in `analysis`, those with a spec type that has
        no fields, and those registered without a `tolerance=` function
    """
    return dict(
        _analysis_group_tolerances(capture, analysis, array_backend, input_error, radio)
    )


def enabled_measurements(
    group: specs.AnalysisGroup, *, registered_only: bool = False
) -> Generator[tuple[str, specs.Analysis, AnalysisInfo], None, None]:
    """iterate over the measurements enabled in `group`.

    An enabled spec with a type that has no fields is omitted.

    Args:
        group: each field that is not None enables one measurement
        registered_only: True omits a spec with an unregistered type; False raises
            `KeyError` for that spec

    Yields:
        the field name, the spec, and the registration of each enabled measurement,
        in the field order of `group`; iteration ends after the last enabled field

    Raises:
        KeyError: when `registered_only` is False and the type of an enabled spec
            is not registered
    """
    for name, spec in specs.helpers.enabled_specs(group).items():
        if not specs.helpers.field_names(spec):
            # `dataarrays.evaluate_by_spec` does not run a measurement with no
            # parameters set
            continue
        if registered_only and type(spec) not in registry.measurements:
            continue
        yield name, spec, registry.measurements[type(spec)]


def measurements_by_name() -> dict[str, AnalysisInfo]:
    """return the registration of each measurement, keyed by measurement name.

    Returns:
        a dict built from the registry at each call, in registration order
    """
    return {
        info.name: info for info in registry.measurements.values() if info.base is None
    }


def spec_type_of(func: Any) -> type[specs.Analysis] | None:
    """return the spec type registered with the measurement wrapper `func`.

    Args:
        func: the object compared by identity with each registered wrapper

    Returns:
        the spec type, or None when `func` is not a registered measurement wrapper
    """
    for spec_type, info in registry.measurements.items():
        if info.func is func:
            return spec_type
    return None


@specs.helpers.lru_cache_on_converted(specs.Capture, maxsize=1024)
def _validate_analysis_group(
    capture: specs.Capture,
    analysis: specs.AnalysisGroup,
    radio: specs.RadioContext | None,
) -> None:
    for name, spec, info in enabled_measurements(analysis):
        with specs.helpers.error_prefix('analysis', name):
            context = radio
            if info.radio_context is not None:
                context = as_radio_context(radio, info.radio_context)
            _call_validator(info, capture, spec, context)


@specs.helpers.lru_cache_on_converted(specs.Capture, maxsize=1024)
def _analysis_group_tolerances(
    capture: specs.Capture,
    analysis: specs.AnalysisGroup,
    array_backend: ArrayBackend,
    input_error: float,
    radio: specs.RadioContext | None,
) -> dict[str, specs.Tolerance]:
    result: dict[str, specs.Tolerance] = {}
    for _, spec, info in enabled_measurements(analysis):
        info, spec = resolve(info, spec, radio)
        if info.tolerance is None:
            continue
        context = radio
        if info.radio_context is not None:
            context = as_radio_context(radio, info.radio_context)
        result[info.name] = _call_with_context(
            info.tolerance,
            info.radio_context,
            context,
            capture,
            spec,
            array_backend=array_backend,
            input_error=input_error,
        )
    return result


@contextlib.contextmanager
def cache_context(
    capture: specs.Capture, callback: Callable | None = None
) -> Generator[contextlib.ExitStack, None, None]:
    """enable the `KwArgCache` instances of the registered measurements.

    The context nests. The caches are disabled and cleared at the exit of the
    outermost context, including an exit by an exception. A nested context with
    `callback` None keeps the callback of the enclosing context. The exit of a
    nested context restores the callback and the callback capture that each cache
    had at the entry of that context, and leaves the entries in place.

    Args:
        capture: the capture under evaluation, passed to `callback`; not read when
            `callback` is None
        callback: called as ``callback(cache=..., capture=..., result=..., **kwargs)``
            after each call to a cached function that is not answered from the
            cache, with `kwargs` the keywords of that call

    Yields:
        the `contextlib.ExitStack` that exits the caches
    """
    # `registry.caches.values()` is copied to a tuple, because an extension load in
    # another thread adds keys to `registry.caches`
    caches = {cache for deps in tuple(registry.caches.values()) for cache in deps}
    entered: list[tuple[KwArgCache, Callable | None, specs.Capture | None]] = []

    with contextlib.ExitStack() as cm:
        cm.callback(_exit_caches, entered)
        for cache in caches:
            # `cm.enter_context(cache)` for the 5 builtin caches takes 10 µs on
            # Python 3.15, but this loop with the 1 exit callback takes 3 µs
            cache.__enter__()  # noqa: PLC2801
            entered.append((cache, cache._callback, cache._callback_capture))
            if callback is not None:
                cache.set_callback(callback, capture)
        yield cm


def _exit_caches(
    entered: list[tuple[KwArgCache, Callable | None, specs.Capture | None]],
) -> None:
    """exit each cache in `entered` after setting the callback and the callback
    capture listed with the cache."""
    for cache, callback, capture in entered:
        cache._callback = callback
        cache._callback_capture = capture
        cache.__exit__(None, None, None)


def _optional_spec_fields(group_type: type[specs.AnalysisGroup]) -> dict[str, type]:
    """return the spec type of each ``Optional[spec] = None`` field of `group_type`.

    Returns:
        the spec type of each field, keyed by field name, in field order

    Raises:
        TypeError: when a field is not an optional spec with default None
    """
    actual: dict[str, type] = {}
    for field in specs.helpers.spec_fields(group_type):
        args = set(typing.get_args(field.type))
        if type(None) not in args or len(args) != 2 or field.default is not None:
            raise TypeError(
                f'{group_type.__qualname__}.{field.name} must be an Optional spec type '
                f'with default None, not {field.type!r}'
            )
        (actual[field.name],) = args - {type(None)}
    return actual


def check_group_fields(
    group_type: type[specs.AnalysisGroup], expected: dict[str, type[specs.Analysis]]
) -> None:
    """raise unless `group_type` has one ``Optional[spec] = None`` field per `expected` entry.

    Field order is not checked.

    Args:
        group_type: the analysis group class with the fields compared to `expected`
        expected: the spec type of each measurement, keyed by registered name

    Raises:
        TypeError: when a field of `group_type` is not an optional spec with default
            None, or when the fields differ from `expected` in name or spec type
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

    Any subset of the registered measurements is accepted.

    Raises:
        TypeError: when a field of `group_type` is not an optional spec with default
            None, when a spec type is not registered, or when a field name differs from the
            registered name of the measurement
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
    instance of the measurement spec type registered with that trigger. A call
    evaluates the measurement on the IQ of one capture and returns the output array.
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

    def __call__(
        self,
        iq: Array | AcquiredIQ,
        capture: specs.Capture,
        radio: specs.RadioContext | None = None,
    ) -> Array:
        ret = self.meas_info.evaluate(iq, capture, self.meas_spec, False, radio)
        return ret[0]

    def max_lag(
        self, capture: specs.Capture, radio: specs.RadioContext | None = None
    ) -> int:
        lags = call_coord_factory(
            self.info.lag_coord_func, capture, self.meas_spec, radio
        )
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

    if not isinstance(attrs, Mapping):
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
    `spec_cls`, `as_xarray`, and `radio`.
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

    radio = inspect.Parameter(
        'radio',
        inspect.Parameter.KEYWORD_ONLY,
        default=None,
        annotation='specs.RadioContext | None',
    )

    return inspect.Signature(parameters + field_parameters + [as_xarray, radio])


def coordinate_dims(coord_factories: Iterable[AnyCoordFunc]) -> tuple[str, ...]:
    """return the dimension names that `coord_factories` declare, in order.

    A dimension declared by several factories is listed once, at the position of the
    first declaration.
    """
    dims: dict[str, None] = {}
    for func in coord_factories:
        dims.update(dict.fromkeys(registry.coordinates[func].dims))
    return tuple(dims)


def _split_factories(entries: tuple[Any, ...]) -> dict[str, tuple[Any, ...]]:
    """return the `coord_factories`, `dimension_funcs`, and `dims` fields of an
    `AnalysisInfo` for the `coord_factories` argument of `measurement`.
    """
    coord_factories = []
    dimension_funcs = []
    dims: dict[str, None] = {}

    for entry in entries:
        if entry in registry.dimensions:
            name = registry.dimensions[entry].name
            if name in dims:
                raise ValueError(f'dimension {name!r} is declared by 2 entries')
            dimension_funcs.append(entry)
            dims[name] = None
        elif entry in registry.coordinates:
            coord_factories.append(entry)
            dims.update(dict.fromkeys(registry.coordinates[entry].dims))
        else:
            raise TypeError(
                'each coord_factories entry must be registered with '
                'register.coordinates or register.dimension'
            )

    for func in dimension_funcs:
        name = registry.dimensions[func].name
        if name in coordinate_dims(coord_factories):
            raise ValueError(f'dimension {name!r} is declared by 2 entries')

    return {
        'coord_factories': tuple(coord_factories),
        'dimension_funcs': tuple(dimension_funcs),
        'dims': tuple(dims),
    }


def _check_factory_contexts(
    coord_factories: tuple[AnyCoordFunc, ...],
    radio_context: type[specs.RadioContext] | None,
) -> None:
    """raise unless `radio_context` is a subclass of the context type of each factory.

    Raises:
        TypeError: when an entry of `coord_factories` is registered with a
            `radio_context` type and `radio_context` is None or not a subclass
    """
    for func in coord_factories:
        info = registry.coordinates[func]
        if info.radio_context is None:
            continue
        if radio_context is None or not issubclass(radio_context, info.radio_context):
            given = 'None' if radio_context is None else radio_context.__name__
            raise TypeError(
                f'the coordinate factory {info.name!r} requires a measurement '
                f'registered with a radio_context of {info.radio_context.__name__} '
                f'or a subclass, not {given}'
            )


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


def _units_docstring(units: str | None) -> str | None:
    """return the docstring text of `units`, the calibrated unit for a power form."""
    from striqt.waveform.lib import units as _units

    if units is None:
        return None
    if _units.has_power_form(units):
        return f'{_units.resolve_power_units(units, "mW")} when calibrated'
    return units


def _coord_description(func: AnyCoordFunc, info: CoordInfo) -> str:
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


def _coords_docstring(coord_factories: tuple[AnyCoordFunc, ...]) -> str:
    """return a nested list with one item per coordinate factory.

    An item is ``* `name` (dtype, units): description``, followed by the dims of a
    coordinate with dims other than the coordinate name. The text is ``none`` when
    `coord_factories` is empty.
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
    from striqt.waveform.lib import units as _units

    entries = []
    for key, value in info.attrs.items():
        if key in ('standard_name', 'long_name'):
            continue
        if key == 'units' and _units.has_power_form(value):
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
        'radio': 'the radio settings of the acquisition; None selects each setting at the default',
    }
    extra_types = {
        'iq': 'Array or AcquiredIQ',
        'capture': 'striqt.analysis.specs.Capture',
        'as_xarray': "(bool or 'delayed')",
        'radio': 'striqt.analysis.specs.RadioContext or None',
    }
    return specs.doc.struct_args_docstring(
        spec_cls, extra_prepend=extra_prepend, extra_types=extra_types
    )
