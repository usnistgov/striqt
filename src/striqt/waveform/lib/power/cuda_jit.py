"""cupy kernels for the dB and power conversions and for the binned power statistics.

The fused conversion kernels assign through ``out[:]`` and require ``out.ndim > 0``.
"""

from __future__ import annotations as __

import functools
import hashlib
import typing

import cupy  # ty: ignore[import-not-found]
import numpy as np

if typing.TYPE_CHECKING:
    from typing import Callable, Literal


@functools.cache
def fused_kernel(expr: str, names: tuple[str, ...]) -> Callable[..., None]:
    """return the fused kernel that assigns the elementwise expression `expr` to ``out``.

    The kernel is built once per argument set and held for the life of the process.

    Args:
        expr: an expression of `names`, arithmetic operators, and the functions
            ``abs``, ``real``, ``imag``, ``log``, ``sqrt``, and ``power``
        names: the operand names in `expr`, in the order of the kernel arguments

    Returns:
        a kernel called as ``(*operands, out)`` that writes the values into ``out``,
        an array of 1 or more dimensions, and returns None
    """
    # cupy keys the kernel cache on disk on the CUDA source. The CUDA source contains
    # the function name `name`, so `name` depends only on `expr`.
    digest = hashlib.sha1(expr.encode()).hexdigest()[:8]
    name = f'_striqt_fused_{digest}'
    # a fused function that returns `out` allocates and returns a copy on cupy 12
    source = f'def {name}({", ".join(names)}, out):\n    out[:] = {expr}'
    namespace = {
        # on the first call of a ufunc, cupy 12 calls the `__import__` of the
        # builtins of the calling frame
        '__builtins__': {'__import__': __import__},
        'abs': cupy.abs,
        'real': cupy.real,
        'imag': cupy.imag,
        'log': cupy.log,
        'sqrt': cupy.sqrt,
        'power': cupy.power,
    }
    exec(source, namespace)
    return cupy.fuse()(namespace[name])


_BIN_POWER_KERNELS: dict[tuple[str, bool, str], cupy.ReductionKernel] = {}


def bin_power_kernel(
    stat: Literal['mean', 'max'], complex_input: bool, out_dtype: np.dtype
) -> cupy.ReductionKernel:
    """return the reduction kernel of the `stat` of ``|x|**2`` over one axis.

    The kernel squares each sample and reduces in one pass, with no buffer of the
    size of the input. The kernel is compiled once per argument set and held in a
    module-level table.

    Args:
        stat: ``'mean'`` or ``'max'``
        complex_input: True for complex samples (``re**2 + im**2``); False for real
            samples (``x**2``)
        out_dtype: the floating-point dtype of the result and the accumulation

    Returns:
        a kernel called as ``kernel(x, axis=...)`` that returns the statistic of each
        row along ``axis``
    """
    dtype = np.dtype(out_dtype).name
    key = (stat, complex_input, dtype)
    kernel = _BIN_POWER_KERNELS.get(key)
    if kernel is not None:
        return kernel

    power = 'x.real() * x.real() + x.imag() * x.imag()' if complex_input else 'x * x'
    if stat == 'mean':
        # _in_ind.size() / _out_ind.size() is the length of the reduced axis
        reduce_expr, post = 'a + b', 'y = a / (_in_ind.size() / _out_ind.size())'
    elif stat == 'max':
        # 0 is the identity of max because every mapped value is a power, hence >= 0
        reduce_expr, post = 'max(a, b)', 'y = a'
    else:
        raise ValueError(f"stat must be 'mean' or 'max', not {stat!r}")

    kind = 'c' if complex_input else 'r'
    kernel = cupy.ReductionKernel(
        'T x',
        f'{dtype} y',
        power,
        reduce_expr,
        post,
        '0',
        f'striqt_bin_power_{stat}_{kind}_{dtype}',
    )
    _BIN_POWER_KERNELS[key] = kernel
    return kernel
