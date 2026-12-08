"""Register measurements, coordinate factories, and signal triggers for evaluation by spec.

Each decorator writes to one registry per process, so a registration made by an
imported extension module applies to every sweep that the process runs.
"""

from __future__ import annotations as __

from typing import TYPE_CHECKING, Any, Callable

from .lib import register as _register
from .lib.register import KwArgCache

if TYPE_CHECKING:
    from striqt.waveform.lib.typing import DTypeLike

    from . import specs
    from .lib.register import AnalysisTolerance, AnalysisValidator
    from .lib.typing import (
        RM,
        TC,
        TM,
        AnalysisFuncWrapper,
        CoordFunc,
        CoordFuncWrapper,
        Iterable,
        P,
        R,
        WrappedAnalysis,
    )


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

    The decorated function is called as ``func(x, capture, **spec.to_dict())`` with
    `x` an array of shape (port, sample). The function returns an array with a
    leading port axis followed by `dims`, or an ``(array, attrs)`` tuple. The
    returned wrapper is called as ``wrapper(iq, capture, as_xarray=True, **kwargs)``
    with the fields of `spec_type` as keywords. The `__signature__` of the wrapper is
    filled from `spec_type`. The docstring placeholders are filled at registration:
    ``{args}`` from the fields of `spec_type`, ``{dtype}`` from `dtype`, ``{dims}``
    with the dimension names of the output (``port`` first), ``{coords}`` with one
    bullet per `coord_factories` entry, and ``{attrs}`` with one bullet per
    registered attr other than `standard_name` and `long_name`.

    An array `iq` is passed to the function as `x`. From an `AcquiredIQ`, `x` is the
    waveform that `AcquiredIQ.preprocess` selects for `prefer_filtered` and
    `prefer_aligned`. `validate` runs before the IQ is read and raises
    `specs.helpers.SpecValidationError` on a rejected combination. A `units` in a
    power form (`striqt.waveform.units.DB_POWER`, `POWER`, or `AMPLITUDE`) is
    resolved into the `power_units` of the acquisition when the output is built. A
    literal unit such as the ratio ``'dB'`` is stored as written. The fields of the
    spec and the attrs returned by the function are added to the registered attrs,
    and a key set in both takes the value from the function.

    The wrapper returns, by `as_xarray`:

    - ``True``: an `xarray.DataArray` with a leading ``port`` dimension
    - ``'delayed'``: a `DelayedDataArray`
    - ``False``: the ``(array, attrs)`` pair

    Args:
        spec_type: the `specs.Analysis` subclass with the keyword arguments of the
            measurement as fields, registered once
        dtype: numpy dtype name of the output array
        standard_name: the short noun phrase that names the output on an axis,
            stored as the `standard_name` attr
        long_name: the sentence-case title of the measurement for a plot or a menu,
            stored as the `long_name` attr
        units: the units of the output values, stored as the `units` attr, or None
            for a dimensionless output
        dims: the dimension names of the output axes after ``port``, or None for the
            dimensions that `coord_factories` declare, in order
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
            combination without reading IQ, called with the `specs.AnalysisCapture`
            projection of the capture
        tolerance: a function of ``(capture, spec, *, array_backend, input_error)``
            that returns the `specs.Tolerance` of the output without reading IQ

    Returns:
        a decorator that registers the decorated function and returns the wrapper

    Raises:
        ValueError: when `spec_type` is already registered
        TypeError: when a `coord_factories` entry is not callable; from the returned
            decorator, when the function name is already registered or when `caches`
            contains something other than `KwArgCache` instances
    """
    return _register.registry.measurement(
        spec_type,
        dtype=dtype,
        standard_name=standard_name,
        long_name=long_name,
        units=units,
        dims=dims,
        coord_factories=coord_factories,
        depends=depends,
        caches=caches,
        store_compressed=store_compressed,
        prefer_filtered=prefer_filtered,
        prefer_aligned=prefer_aligned,
        validate=validate,
        tolerance=tolerance,
    )


def coordinates(
    dtype: DTypeLike,
    *,
    standard_name: str,
    units: str | None = None,
    dims: tuple[str, ...] | str | None = None,
) -> CoordFuncWrapper[TC, TM, R]:
    """register the decorated function as a coordinate factory.

    The coordinate is named by the `__name__` of the factory. The factory is called
    as ``func(capture, spec)`` and returns the coordinate values along `dims`, or
    None for a dimension without coordinate values. A `units` in a power form
    (`striqt.waveform.units.DB_POWER`, `POWER`, or `AMPLITUDE`) is resolved into the
    `power_units` of the acquisition when the output is built. A literal unit is
    stored as written.

    Args:
        dtype: numpy dtype of the coordinate values
        standard_name: the short noun phrase that names the coordinate, stored as
            the `standard_name` attr
        units: the units of the values, stored as the `units` attr, or None for a
            dimensionless coordinate
        dims: the dimension names of the coordinate, a single name, or None for the
            coordinate name alone

    Returns:
        a decorator that registers the factory and returns it unchanged

    Raises:
        TypeError: from the returned decorator, when the factory has no `__name__`
        KeyError: from the returned decorator, when the name is already registered
    """
    return _register.registry.coordinates(
        dtype, standard_name=standard_name, units=units, dims=dims
    )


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
        a decorator that registers the measurement wrapper and returns it unchanged

    Raises:
        KeyError: from the returned decorator, when `meas_spec_type` is not
            registered
        ValueError: from the returned decorator, when the measurement was registered
            with ``prefer_aligned=True``
        TypeError: from the returned decorator, when the name is already registered
    """
    return _register.registry.signal_trigger(
        meas_spec_type, lag_coord_func=lag_coord_func
    )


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
