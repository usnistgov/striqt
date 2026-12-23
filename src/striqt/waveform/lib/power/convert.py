"""Elementwise conversions between linear and dB scales for numbers, arrays, and the
pandas and xarray objects that wrap an array, with the roundoff models that bound the
error of the converted values.

Each conversion is one expression. numexpr evaluates the expression on numpy, a fused
kernel evaluates the expression on a cupy array of 1 or more dimensions, and the
functions of the array namespace evaluate the expression otherwise.
"""

from __future__ import annotations as __

import math
import typing
import warnings
from collections.abc import Sequence
from numbers import Number
from types import ModuleType
from typing import Any, Literal, Optional

from .. import units, util
from ..arrays import (
    ROUNDOFF_SAFETY,
    array_namespace,
    float_dtype_like,
    is_cupy_array,
    tiny_like,
    unit_roundoff,
)
from ..util import np, pd, xr

if typing.TYPE_CHECKING:
    from typing import TypeVar, Union

    import numexpr as ne

    from ..typing import _ALN, Array, ArrayLike, Dims, DTypeLike

    _ALD = TypeVar('_ALD', bound=Union[ArrayLike, xr.Dataset])

else:
    ne = util.lazy_import('numexpr')

warnings.filterwarnings('ignore', message='.*divide by zero.*')
warnings.filterwarnings('ignore', message='.*invalid value encountered.*')


# %% roundoff model
#
# Roundoff budgets for the dB conversions, in ulps per library call (1 ulp <= 2u
# relative, u = unit roundoff). The budgets cover CUDA's single-precision bounds (logf
# 1, powf 8, hypotf 3 ulp) as well as libm (~1 ulp), so the tolerances below hold on
# both backends and take no array namespace. The dB conversions evaluate
# `scale_ln*log(x)` rather than `scale*log10(x)`. On the Jetson TX2i (glibc 2.27) that
# is 0.55-0.65x the numexpr time in float32 and 0.82x in float64, neutral on the GPU,
# and more accurate in float64 (tests/profiling/log_scaling.py, 2026-10-19).
# Measured with chores/tests/measure_db_accuracy.py and that script, in spacing ulps
# (up to twice the `2u*k` factor): libm log 1.8 (float32, Apple and glibc) and 1.0
# (float64, glibc); CUDA libdevice on the TX2i logf 2.0, log 1.0, powf 5
# (|x| <= 30 dB), complex |z| 1.6 input ulps.
HYPOT_ULP = 3
LOG_ULP = 1
# the rounding of DB_PER_NEPER to the computation dtype, 0.41 ulp in float32
SCALE_CONST_ULP = 0.5
# 10/ln(10) correctly rounded in float64; `10 / math.log(10)` evaluates 0.87 ulp off
DB_PER_NEPER = 4.342944819032518


def log_conversion_tol(
    dtype: DTypeLike, scale: float, complex_input: bool = False, n_impl: int = 1
) -> dict[str, float]:
    """return the ``rtol`` and ``atol`` (in dB) on ``scale*log10(|x|)`` as a dict.

    Roundoff on the input side of the log is an absolute dB error.

    Args:
        dtype: the computation dtype
        scale: 10 for a power conversion or 20 for an amplitude conversion;
            ``atol`` scales with it
        complex_input: True adds the roundoff of ``|x|`` to ``atol``
        n_impl: 1 against exact math, 2 against a second implementation

    Returns:
        ``{'rtol': ..., 'atol': ...}``, both fixed multiples of the unit roundoff of
        `dtype`; ``rtol`` is relative to the dB value and ``atol`` is in dB
    """
    u = unit_roundoff(dtype)
    # the log call, the rounded scale constant, and the product rounding
    rtol = 2 * u * (LOG_ULP + SCALE_CONST_ULP + 0.5)
    input_ulp = (HYPOT_ULP if complex_input else 0) + 0.5
    atol = (DB_PER_NEPER * scale / 10) * 2 * u * input_ulp
    return {
        'rtol': ROUNDOFF_SAFETY * n_impl * rtol,
        'atol': ROUNDOFF_SAFETY * n_impl * atol,
    }


def pow_conversion_rtol(dtype: DTypeLike, max_abs_dB: float, n_impl: int = 1) -> float:
    """return the rtol on ``10**(x/10)`` for ``|x| <= max_abs_dB``.

    The bound grows linearly with `max_abs_dB` from a floor of a fixed number of unit
    roundoffs of `dtype`.

    Args:
        dtype: the computation dtype
        max_abs_dB: the bound (in dB) on ``|x|``
        n_impl: 1 against exact math, 2 against a second implementation
    """
    pow_ulp = 8
    u = unit_roundoff(dtype)
    rtol = u * (math.log(10) * max_abs_dB / 10 + 2 * pow_ulp)
    return ROUNDOFF_SAFETY * n_impl * rtol


def envelope_power_rtol(
    dtype: DTypeLike, complex_input: bool = False, n_impl: int = 1
) -> float:
    """return the rtol on ``|x|**2``.

    The bound is a fixed multiple of the unit roundoff of `dtype`.

    Args:
        dtype: the computation dtype
        complex_input: True adds the roundoff of ``|x|``
        n_impl: 1 against exact math, 2 against a second implementation
    """
    u = unit_roundoff(dtype)
    rtol = 2 * u * (0.5 + (2 * HYPOT_ULP if complex_input else 0))
    return ROUNDOFF_SAFETY * n_impl * rtol


def linear_stat_tol(
    dtype: DTypeLike, max_abs_dB: float, n: int, n_impl: int = 1
) -> dict[str, float]:
    """return the ``rtol`` and ``atol`` in dB on `dBlinmean`/`dBlinsum` over `n` terms.

    Args:
        dtype: the computation dtype
        max_abs_dB: the bound (in dB) on ``|x|`` of the dB-valued input
        n: the number of linear terms accumulated
        n_impl: 1 against exact math, 2 against a second implementation

    Returns:
        ``{'rtol': ..., 'atol': ...}``; ``rtol`` is that of the final dB conversion,
        and ``atol`` grows with `max_abs_dB` and linearly with `n` for the
        accumulation of the linear terms
    """
    u = unit_roundoff(dtype)
    rel_linear = pow_conversion_rtol(dtype, max_abs_dB) + ROUNDOFF_SAFETY * n * u
    tol = log_conversion_tol(dtype, 10)
    return {
        'rtol': n_impl * tol['rtol'],
        'atol': n_impl * (tol['atol'] + DB_PER_NEPER * rel_linear),
    }


def roundtrip_power_rtol(dtype: DTypeLike, max_abs_dB: float) -> float:
    """return the rtol on ``dBtopow(powtodB(x))`` for ``|powtodB(x)| <= max_abs_dB``"""
    tol = log_conversion_tol(dtype, 10)
    dB_err = tol['rtol'] * max_abs_dB + tol['atol']
    return math.log(10) / 10 * dB_err + pow_conversion_rtol(dtype, max_abs_dB)


def roundtrip_dB_tol(dtype: DTypeLike, max_abs_dB: float) -> dict[str, float]:
    """return the ``rtol`` and ``atol`` in dB on ``powtodB(dBtopow(x))``.

    Args:
        dtype: the computation dtype
        max_abs_dB: the bound (in dB) on ``|x|``

    Returns:
        ``{'rtol': ..., 'atol': ...}``; ``atol`` grows with `max_abs_dB`
    """
    tol = log_conversion_tol(dtype, 10)
    return {
        'rtol': tol['rtol'],
        'atol': tol['atol'] + DB_PER_NEPER * pow_conversion_rtol(dtype, max_abs_dB),
    }


def level_tolerance_dB(sigma: float, power: bool = False) -> float:
    """convert a relative tolerance `sigma` on an output to a level uncertainty in dB.

    Args:
        sigma: the relative tolerance on an amplitude ratio, or on a power ratio
            when `power` is True
        power: True for a power ratio (10 dB per decade); False for an amplitude
            ratio (20 dB per decade)

    Returns:
        the level uncertainty (in dB), non-negative for non-negative `sigma`
    """
    return (10 if power else 20) * np.log10(1 + sigma)


def linear_tolerance_dB(rtol: float) -> float:
    """convert a relative tolerance `rtol` on a linear power to a tolerance in dB"""
    return 10 * np.log10(1 + rtol)


def dB_tolerance(rtol: float, atol: float, max_abs_dB: float) -> float:
    """return the worst-case tolerance in dB of ``(rtol, atol)`` on a dB-valued output.

    Args:
        rtol: the tolerance relative to the dB value
        atol: the absolute tolerance (in dB)
        max_abs_dB: the bound (in dB) on the magnitude of the output

    Returns:
        the tolerance (in dB), which grows with `max_abs_dB`
    """
    return atol + rtol * max_abs_dB


@typing.overload
def off_peak_dB_tolerance(depth_dBc: float, err: float) -> float: ...
@typing.overload
def off_peak_dB_tolerance(depth_dBc: Array, err: float) -> Array: ...
def off_peak_dB_tolerance(depth_dBc: float | Array, err: float) -> float | Array:
    """bound the dB error of an output element `depth_dBc` (>= 0) below the output peak.

    The peak is the matched-filter bin of the matched input: the FFT bin of a tone or
    the detector bin of an impulse.

    Args:
        depth_dBc: the depth (in dB, >= 0) of the element below the peak, a scalar
            or an array
        err: the relative amplitude error at the peak

    Returns:
        the two-sided bound ``-20*log10(1 - r)`` (in dB) for the relative amplitude
        error ``r = err * 10**(depth_dBc/20)`` of the element, infinite where
        ``r >= 1``; a float for a scalar `depth_dBc` and a float64 numpy array
        otherwise
    """
    r = err * 10 ** (np.asarray(depth_dBc, dtype='float64') / 20)
    with np.errstate(divide='ignore'):
        return -20 * np.log10(np.clip(1 - r, 0, None))


_EVAL_FUNCTIONS = ('abs', 'real', 'imag', 'log', 'sqrt', 'power')


def _evaluate(
    expr: str,
    operands: dict[str, Any],
    out: Optional[Array],
    xp: ModuleType,
    *,
    numexpr_expr: Optional[str] = None,
) -> Array:
    """evaluate the elementwise expression `expr` of the operands.

    numpy operands are evaluated by numexpr, and cupy operands by a fused kernel
    when `out` has 1 or more dimensions. Otherwise, the functions of `xp` evaluate
    the expression into a new array, so `out` is not written.

    Args:
        expr: an expression of the operand names, arithmetic operators, and the
            functions ``abs``, ``real``, ``imag``, ``log``, ``sqrt``, and ``power``; a
            constant of the calling module
        operands: the arrays and the numpy scalars of the computation dtype, keyed
            by the names in `expr`
        out: the real buffer for the values, or the complex buffer with the real
            view that receives the values; required on numpy, and None selects
            the functions of `xp` on any other namespace
        xp: the array namespace of the operands
        numexpr_expr: the expression evaluated in place of `expr` on numpy, in
            the numexpr dialect, with ``re`` and ``im`` for the real and imaginary
            parts of a complex operand ``x``; None selects `expr`

    Returns:
        the real values, in `out` or its real view on numpy and for a fused kernel
    """
    if xp is np:
        assert out is not None
        x = operands.get('x')
        if numexpr_expr is not None and x is not None and x.dtype.kind == 'c':
            # numexpr evaluates `abs` of a complex operand in complex128
            operands = {**operands, 're': x.real, 'im': x.imag}
        return ne.evaluate(
            numexpr_expr or expr,
            local_dict=operands,
            global_dict={},
            out=_real_buffer(out),
            casting='unsafe',
        )

    if out is not None and _use_cuda_kernels(out):
        from . import cuda_jit

        buffer = _real_buffer(out)
        cuda_jit.fused_kernel(expr, tuple(operands))(*operands.values(), buffer)
        return buffer

    functions = {name: getattr(xp, name) for name in _EVAL_FUNCTIONS}
    # on the first call of a ufunc, cupy 12 calls the `__import__` of the builtins
    # of the calling frame, so `__import__` is the one builtin kept
    builtins = {'__import__': __import__}
    return eval(expr, {'__builtins__': builtins, **functions}, operands)


def _lin_to_dB(
    x: _ALN,
    *,
    scale: Literal[10, 20],
    abs: bool,
    bounded: bool,
    overwrite_x: bool,
    min_dtype: DTypeLike,
) -> _ALN:
    """compute ``scale*log10(abs(x) + eps)`` or ``scale*log10(x + eps)``.

    ``eps`` is 0 unless `bounded`. With `bounded`, ``eps`` is the smallest normal
    value of the computation dtype for `scale` 10, and the square root of that value
    for `scale` 20. With `overwrite_x`, the result is written into `x` unless
    `min_dtype` widens `x` first. A complex `x` overwritten in place is returned as
    the real view of the buffer of `x`.
    """

    values, out, xp = _arraylike_with_buffer(x, overwrite_x, min_dtype=min_dtype)

    # numpy scalars of the computation dtype keep a float32 evaluation in float32 on
    # every backend, where a Python float would promote it to double
    real_dtype = np.dtype(float_dtype_like(values))
    scale_ln = real_dtype.type(DB_PER_NEPER * (scale // 10))
    if bounded:
        eps = tiny_like(values)
        if scale == 20:
            eps = np.sqrt(eps)
    else:
        eps = None

    is_complex = values.dtype.kind == 'c'

    # each expression is a literal, because numexpr and `cuda_jit.fused_kernel` cache
    # a compiled kernel by the expression string. The dB value of complex input is
    # computed from the magnitude for either value of `abs`.
    if eps is None:
        operands = {'x': values, 'scale_ln': scale_ln}
        if abs or is_complex:
            expr = 'scale_ln*log(abs(x))'
        else:
            expr = 'scale_ln*log(x)'
    else:
        operands = {'x': values, 'scale_ln': scale_ln, 'eps': eps}
        if abs or is_complex:
            expr = 'scale_ln*log(abs(x)+eps)'
        else:
            expr = 'scale_ln*log(x+eps)'

    # the `1.0` factors promote the squares to float64 in numexpr, so the square of
    # a float32 part below 1e-19 or above 1e19 does not underflow or overflow
    if not is_complex:
        numexpr_expr = None
    elif eps is None:
        numexpr_expr = '0.5*scale_ln*log(1.0*re*re+1.0*im*im)'
    else:
        numexpr_expr = 'scale_ln*log(sqrt(1.0*re*re+1.0*im*im)+eps)'

    values = _evaluate(expr, operands, out, xp, numexpr_expr=numexpr_expr)

    return _repackage_arraylike(
        values,
        x,
        unit_transform=units.to_dB,
    )


def powtodB(
    x: _ALN,
    *,
    abs: bool = True,
    bounded: bool = False,
    overwrite_x: bool = False,
    min_dtype: DTypeLike = 'float32',
) -> _ALN:
    """compute ``10*log10(abs(x))``, or ``10*log10(x)`` when `abs` is False.

    The computation is elementwise. The return value is a Python number when `x`
    is a number, and otherwise has the array, pandas, or xarray type of `x`. A
    ``units`` attr of an `xarray.DataArray` is replaced by the dB form of
    the attr value.

    The returned values are real for a numpy array and for a cupy array of 1 or
    more dimensions. With `bounded`, a zero in `x` converts to ``10*log10(tiny)``,
    about -379 dB in float32 and -3077 dB in float64.

    Args:
        x: values in linear power units, as a Python int or float, an array, a
            pandas object, or an `xarray.DataArray`
        abs: True selects the conversion of ``abs(x)``; a complex numpy array, or a
            complex cupy array of 1 or more dimensions, is converted by magnitude
            for either value
        bounded: True selects the addition of ``tiny`` to the argument of the
            logarithm, where ``tiny`` is the smallest normal value of the
            computation dtype
        overwrite_x: True selects the array of `x` as the output buffer when the
            dtype of `x` is at least `min_dtype`, except for a 0-d array or a dask
            array; a complex numpy or cupy `x` is then returned as the real view
            of that buffer
        min_dtype: the narrowest floating-point dtype of the computation; a narrower
            `x` is widened to `min_dtype`

    Returns:
        the values in dB, in the container type of `x`

    Raises:
        TypeError: if `min_dtype` is None or float16, or if `x` is not a Python int
            or float, an array, a pandas object, or an `xarray.DataArray`
    """
    return _lin_to_dB(
        x,
        scale=10,
        abs=abs,
        bounded=bounded,
        overwrite_x=overwrite_x,
        min_dtype=min_dtype,
    )


def dBtopow(
    x: _ALN, *, overwrite_x: bool = False, min_dtype: DTypeLike = 'float32'
) -> _ALN:
    """compute ``10**(x/10)``.

    The computation is elementwise. The return value is a Python number when `x`
    is a number, and otherwise has the array, pandas, or xarray type of `x`. A
    ``units`` attr of an `xarray.DataArray` is replaced by the linear power form of
    the attr value.

    Args:
        x: values in dB, as a Python int or float, an array, a pandas object,
            or an `xarray.DataArray`
        overwrite_x: True selects the array of `x` as the output buffer when the
            dtype of `x` is at least `min_dtype`, except for a 0-d array or a dask
            array
        min_dtype: the narrowest floating-point dtype of the computation; a narrower
            `x` is widened to `min_dtype`

    Returns:
        the values in linear power units, in the container type of `x`

    Raises:
        TypeError: if `min_dtype` is None or float16, or if `x` is not a Python int
            or float, an array, a pandas object, or an `xarray.DataArray`
    """

    values, out, xp = _arraylike_with_buffer(x, overwrite_x, min_dtype=min_dtype)

    # `cupy.fuse` does not trace the `**` operator with an array exponent, so `expr`
    # calls `power`. numexpr has no `power` function, so `numexpr_expr` uses `**`.
    values = _evaluate(
        'power(10.0, x/10)', {'x': values}, out, xp, numexpr_expr='10**(x/10)'
    )

    return _repackage_arraylike(values, x, unit_transform=units.to_linear)


def envtopow(
    x: _ALN, *, overwrite_x: bool = False, min_dtype: DTypeLike = 'float32'
) -> _ALN:
    """compute ``abs(x)**2``.

    The computation is elementwise. The return value is a Python number when `x`
    is a number, and otherwise has the array, pandas, or xarray type of `x`. A
    ``units`` attr of an `xarray.DataArray` is replaced by the linear power form of
    the attr value.

    The returned values are real for a numpy array and for a cupy array of 1 or
    more dimensions.

    Args:
        x: values in linear amplitude (envelope) units, as a Python int or float,
            or as a real or complex array, pandas object, or `xarray.DataArray`
        overwrite_x: True selects the array of `x` as the output buffer when the
            dtype of `x` is at least `min_dtype`, except for a 0-d array or a dask
            array; a complex numpy or cupy `x` is then returned as the real view
            of that buffer
        min_dtype: the narrowest floating-point dtype of the computation; a narrower
            `x` is widened to `min_dtype`

    Returns:
        the values in linear power units, in the container type of `x`

    Raises:
        TypeError: if `min_dtype` is None or float16, or if `x` is not a Python int
            or float, an array, a pandas object, or an `xarray.DataArray`
    """

    values, out, xp = _arraylike_with_buffer(x, overwrite_x, min_dtype=min_dtype)

    is_complex = values.dtype.kind == 'c'
    # `abs` of a complex sample takes a square root. On a Jetson TX2 with cupy 12.3,
    # the kernel for the sum of the squared parts takes 0.7x the time of the kernel
    # for `abs(x)**2`
    values = _evaluate(
        'real(x)*real(x)+imag(x)*imag(x)' if is_complex else 'abs(x)**2',
        {'x': values},
        out,
        xp,
        numexpr_expr='re*re+im*im' if is_complex else 'real(abs(x)**2)',
    )

    return _repackage_arraylike(values, x, unit_transform=units.to_linear)


def envtodB(
    x: _ALN,
    *,
    abs: bool = True,
    bounded: bool = False,
    overwrite_x: bool = False,
    min_dtype: DTypeLike = 'float32',
) -> _ALN:
    """compute ``20*log10(abs(x))``, or ``20*log10(x)`` when `abs` is False.

    The computation is elementwise. The return value is a Python number when `x`
    is a number, and otherwise has the array, pandas, or xarray type of `x`. A
    ``units`` attr of an `xarray.DataArray` is replaced by the dB form of
    the attr value.

    The returned values are real for a numpy array and for a cupy array of 1 or
    more dimensions. With `bounded`, a zero in `x` converts to ``10*log10(tiny)``.

    Args:
        x: values in linear amplitude (envelope) units, as a Python int or float,
            an array, a pandas object, or an `xarray.DataArray`
        abs: True selects the conversion of ``abs(x)``; a complex numpy array, or a
            complex cupy array of 1 or more dimensions, is converted by magnitude
            for either value
        bounded: True selects the addition of ``sqrt(tiny)`` to the argument of the
            logarithm, where ``tiny`` is the smallest normal value of the
            computation dtype
        overwrite_x: True selects the array of `x` as the output buffer when the
            dtype of `x` is at least `min_dtype`, except for a 0-d array or a dask
            array; a complex numpy or cupy `x` is then returned as the real view
            of that buffer
        min_dtype: the narrowest floating-point dtype of the computation; a narrower
            `x` is widened to `min_dtype`

    Returns:
        the values in dB, in the container type of `x`

    Raises:
        TypeError: if `min_dtype` is None or float16, or if `x` is not a Python int
            or float, an array, a pandas object, or an `xarray.DataArray`
    """
    return _lin_to_dB(
        x,
        scale=20,
        abs=abs,
        bounded=bounded,
        overwrite_x=overwrite_x,
        min_dtype=min_dtype,
    )


def dBlinmean(
    x_dB: _ALD,
    axis: Dims | int | Sequence[int] | None = None,
    overwrite_x: bool = False,
    min_dtype: DTypeLike = 'float32',
) -> _ALD:
    """evaluate the mean in linear power space given power in dB.

    This is equivalent to:
        powtodB(dBtopow(x).mean(axis))

    Returns:
        array-like object with same shape as x_dB, reduced by the
        dimension at the specified axes
    """

    x = dBtopow(x_dB, overwrite_x=overwrite_x, min_dtype=min_dtype)
    linmean = x.mean(axis)  # type: ignore
    return powtodB(linmean, overwrite_x=True, min_dtype=min_dtype)


def dBlinsum(
    x_dB: _ALD,
    axis: Dims | int | Sequence[int] | None = None,
    overwrite_x: bool = False,
    min_dtype: DTypeLike = 'float32',
) -> _ALD:
    """evaluate the sum in linear power space given power in dB.

    This is equivalent to:
        powtodB(dBtopow(x).sum(axis))

    Returns:
        array-like object with same shape as x_dB, reduced by the
        dimension at the specified axes
    """

    x_lin = dBtopow(x_dB, overwrite_x=overwrite_x, min_dtype=min_dtype)
    x_sum = x_lin.sum(axis)  # ty: ignore[invalid-argument-type, no-matching-overload]
    return typing.cast('_ALD', powtodB(x_sum, overwrite_x=True, min_dtype=min_dtype))


# %% module-local helper functions
def _infer_contained_array(x: Any) -> Array:
    if hasattr(type(x), 'values'):
        # the `hasattr` checks run before the `isinstance` checks force the lazy xarray
        # and pandas imports
        if hasattr(type(x), 'data') and isinstance(x, (xr.DataArray, xr.Dataset)):
            return x.data
        elif isinstance(x, (pd.DataFrame, pd.Series)):
            return x.values
        else:
            raise TypeError('unable to associate an array type with input')


def _arraylike_with_buffer(
    x: ArrayLike | Number, overwrite_x: bool = False, min_dtype: DTypeLike = 'float32'
) -> tuple[Array, Array, ModuleType]:
    """resolve an array-like input to an array, an output buffer, and the namespace.

    Args:
        x: a number, an array, or a pandas/xarray object wrapping one
        overwrite_x: True to hand back the array of `x` as the output buffer;
            ignored for a 0-d array
        min_dtype: the narrowest floating-point dtype of the computation; an array
            narrower than `min_dtype` is widened, and the widened copy becomes the
            buffer

    Returns:
        ``(values, out, xp)``: the array to compute on, with dtype at least
        `min_dtype`; the buffer to evaluate into, which is `values` itself when
        overwriting or widened, a new real-valued array shaped like `values` on
        numpy and cupy, and None on any other namespace; and the array namespace of
        `values`

    Raises:
        TypeError: if `min_dtype` is None or narrower than float32, or if no array
            can be associated with the type of `x`
    """
    if min_dtype is None:
        raise TypeError('must pass a dtype as min_dtype')
    if np.dtype(min_dtype) == np.dtype('float16'):
        raise TypeError('min_dtype must be at least float32 or larger')

    type_ = type(x)
    if isinstance(x, (int, float, np.generic)):
        # a numpy scalar has no `__array_namespace__` in numpy 2.0. The widening to
        # `min_dtype` raises for a numpy scalar in numpy 2.5.
        values: Array = np.array(x)
        xp = np
    elif hasattr(type_, '__array_function__') or hasattr(type_, '__array_namespace__'):
        values: Array = x
        xp = array_namespace(values)
        if xp.ndim(values) == 0:
            overwrite_x = False
    elif hasattr(type_, 'values'):
        values = _infer_contained_array(x)
        xp = array_namespace(values)
    else:
        raise TypeError(f'unable to associate an array with type {type_!r} with input')
    values = typing.cast('Array', values)

    dtype = values.dtype
    if np.dtype(min_dtype) <= dtype:
        promote_dtype = None
    else:
        promote_dtype = np.dtype(min_dtype)

    if promote_dtype is not None:
        # cupy.fuse evaluates in the input dtype and casts only when assigning
        # into `out`, so the input has to be widened before the kernel runs
        values = values.astype(promote_dtype)

    if xp.__name__.startswith('dask'):
        return values, None, xp
    elif promote_dtype is not None or overwrite_x:
        return values, values, xp
    elif xp is np or _use_cuda_kernels(values):
        # `out` is allocated because numexpr promotes to float64 if out=None, and
        # because the cupy fused kernels assign into `out` in place. `out` has the
        # real dtype of `values` because the kernels compute real values from complex
        # input.
        out = xp.empty_like(values, dtype=float_dtype_like(values))
        return values, out, xp
    else:
        return values, None, xp


def _real_buffer(out: Array) -> Array:
    """return `out`, or the real view of `out` when `out` is complex."""
    if out.dtype.kind == 'c':
        return out.real
    return out


def _use_cuda_kernels(values: Array) -> bool:
    """return whether `values` is a cupy array of 1 or more dimensions."""
    # the fused kernels assign through out[:], which a 0-d array does not support
    return is_cupy_array(values) and values.ndim > 0


def _repackage_arraylike(
    values: Array,
    obj: _ALN,
    *,
    unit_transform: Optional[typing.Callable] = None,
) -> _ALN:
    """package `values` into a data type matching `obj`"""

    # each isinstance check forces the import of its module, so the checks run from
    # the cheapest import to the most expensive
    if isinstance(obj, Number):
        return values.item()
    elif not hasattr(type(obj), 'values'):
        return typing.cast('_ALN', values)
    elif isinstance(obj, pd.Series):
        return pd.Series(values, index=obj.index)  # type: ignore
    elif isinstance(obj, pd.DataFrame):
        return pd.DataFrame(values, index=obj.index, columns=obj.columns)  # type: ignore
    elif isinstance(obj, xr.DataArray):
        ret = typing.cast('xr.DataArray', obj.copy(deep=False, data=values))
        units = ret.attrs.get('units', None)
        if units is not None and unit_transform is not None:
            ret.attrs['units'] = unit_transform(units)
        return typing.cast('_ALN', ret)
    else:
        raise TypeError(f'unrecognized input type {type(obj)}')
