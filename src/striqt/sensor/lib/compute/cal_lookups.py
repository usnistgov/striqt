"""lookups into saved Y-factor corrections for a measurement sweep.

The netCDF written by `actions.yfactor.save_yfactor_corrections` is indexed by the
radio settings of the calibration grid. Each lookup matches port, gain, LO shift,
backend sample rate, and analysis bandwidth exactly and interpolates along center
frequency.
"""

from __future__ import annotations as __

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import striqt.analysis as sa
from striqt.analysis.lib.dataarrays import CAPTURE_DIM, PORT_DIM
from striqt.analysis.lib.util import np, pd, xr

from ... import specs
from .. import io
from . import corrections

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from types import ModuleType

    from striqt.waveform.lib.typing import LRUWrapped

    from ..typing import Array, P, R

# the entry limit of each lookup cache equals the `maxsize` of the cache on
# `corrections.get_correction_overlaps`
CACHE_SIZE = 30000


@dataclasses.dataclass(frozen=True)
class _CalibrationRow:
    """the radio settings that select the calibration row of one receiver port"""

    port: Any
    gain: Any
    lo_shift: Any
    backend_sample_rate: float
    """sample rate (S/s) of the SDR stream, before a host resampler"""
    analysis_bandwidth: Any
    """analysis bandwidth (Hz); `inf` for a capture without a bandwidth"""
    center_frequency: Any


def _iter_calibration_rows(
    capture: specs.SoapyCapture, master_clock_rate: float
) -> Iterator[_CalibrationRow]:
    """yield the calibration row for each receiver port in `capture`, in `port` order."""
    for c in specs.captures.split_capture_ports(capture):
        assert not isinstance(c.center_frequency, tuple)

        yield _CalibrationRow(
            port=c.port,
            gain=c.gain,
            lo_shift=c.lo_shift,
            backend_sample_rate=corrections.design_resampler(c, master_clock_rate)[
                'fs_sdr'
            ],
            analysis_bandwidth=c.analysis_bandwidth or np.inf,
            center_frequency=c.center_frequency,
        )


@sa.util.lru_cache(CACHE_SIZE)
def _calibration_rows(
    capture: specs.SoapyCapture, master_clock_rate: float
) -> tuple[_CalibrationRow, ...]:
    """return the calibration row for each receiver port in `capture`, in `port` order."""
    return tuple(_iter_calibration_rows(capture, master_clock_rate))


def _lookup_rows(
    capture: specs.SoapyCapture, master_clock_rate: float
) -> Iterable[_CalibrationRow]:
    """return the calibration rows for `capture` as a tuple, or as an iterator when the computation of a row raises."""
    try:
        return _calibration_rows(capture, master_clock_rate)
    except Exception:
        # the iterator raises the exception at a port after the calibration is read
        # and after the earlier ports are looked up, so the order of exceptions is
        # the order of a lookup without a cache
        return _iter_calibration_rows(capture, master_clock_rate)


def _share_cache(
    cached: LRUWrapped[..., Any],
) -> Callable[[Callable[P, R]], LRUWrapped[P, R]]:
    """return a decorator that sets the `cache_clear` and `cache_info` of `cached` on a function."""

    def decorate(func: Callable[P, R]) -> LRUWrapped[P, R]:
        cast('Any', func).cache_clear = cached.cache_clear
        cast('Any', func).cache_info = cached.cache_info
        return cast('LRUWrapped[P, R]', func)

    return decorate


def _read_only(array: Array) -> Array:
    """return `array` after its write flag is cleared when `array` is a numpy array."""
    if isinstance(array, np.ndarray):
        array.setflags(write=False)
    return array


def summarize_calibration(corrections: xr.Dataset, **sel: Any) -> pd.DataFrame:
    """tabulate the noise figure and power correction of `corrections` at the maximum gain.

    Args:
        corrections: the calibration dataset read by `read_calibration`, with the
            `noise_figure` (dB) and `power_correction` (mW/FS) variables on the
            calibration grid
        **sel: coordinate values that each select one entry on a dimension of the
            grid (``port=0``), passed to ``Dataset.sel``

    Returns:
        a `DataFrame` with the columns ``'NF (dB)'`` and ``'Power Corr (mW/FS)'``, which
        hold the `noise_figure` and `power_correction` values as stored, indexed by
        the remaining grid coordinates as a ``condition`` MultiIndex; a row that is
        ``nan`` in the noise figure is dropped

    Raises:
        KeyError: if a value in `sel` is not on the grid
    """
    summaries = {
        'NF (dB)': _summarize_calibration_field(corrections, 'noise_figure', **sel),
        'Power Corr (mW/FS)': _summarize_calibration_field(
            corrections, 'power_correction', **sel
        ),
    }

    return pd.DataFrame(summaries, index=summaries['NF (dB)'].index)


@sa.util.lru_cache(CACHE_SIZE)
def _power_correction_at(
    cal_data: str | Path | None,
    rows: Iterable[_CalibrationRow],
    format_path: specs.paths.PathFormatter | None,
    xp: ModuleType,
) -> Array | None:
    """return the power correction (mW per full-scale power unit) at each of `rows`."""
    cal = _read_corrections(cal_data, format_path)
    if cal is None:
        return None

    return _lookup_calibration_var(cal.power_correction, rows, xp=xp)


@_share_cache(_power_correction_at)
def lookup_power_correction(
    cal_data: str | Path | None,
    capture: specs.SoapyCapture,
    master_clock_rate: float,
    format_path: specs.paths.PathFormatter | None = None,
    *,
    xp: ModuleType | None = None,
) -> Array | None:
    """return the power correction (mW per full-scale power unit) at each receiver port.

    The correction scales the squared magnitude of full-scale IQ to mW. The
    correction is interpolated in center frequency from the calibration rows at the
    receiver port, gain, LO shift, backend sample rate, and analysis bandwidth of
    `capture`.

    Calls with equal `cal_data`, `format_path`, and `xp`, and with equal values of
    those capture fields and of the center frequency, return the same cached array,
    so a numpy return value is read-only.

    Args:
        cal_data: the path of the calibration corrections file, or None for no
            calibration
        capture: the capture that selects the calibration row, one row per receiver
            port
        master_clock_rate: the SDR master clock rate (S/s) that sets the backend
            sample rate of the row
        format_path: the formatter of the ``{field}`` templates in `cal_data`; None
            selects `cal_data` as written
        xp: the array namespace of the return value, or None for numpy

    Returns:
        a 1-D ``float32`` array in the namespace `xp` with one value (mW per
        full-scale power unit) per receiver port, or None when `cal_data` is None

    Raises:
        TypeError: if `cal_data` is neither a path nor None
        KeyError: if the calibration grid lacks the receiver port, or lacks the
            gain, LO shift, backend sample rate, or analysis bandwidth of `capture`
            at that receiver port
        ValueError: if the center frequency at a receiver port is outside the
            calibrated range, or no calibrated row remains for the receiver port
    """
    rows = _lookup_rows(capture, master_clock_rate)
    if isinstance(rows, tuple):
        lookup = _power_correction_at
    else:
        lookup = _power_correction_at.__wrapped__
    return lookup(cal_data, rows, format_path, xp or np)


@sa.util.lru_cache(CACHE_SIZE)
def _system_noise_power_at(
    cal_data: Path | str | None,
    rows: Iterable[_CalibrationRow],
    format_path: specs.paths.PathFormatter | None,
    T: float,
    B: float,
    xp: ModuleType,
) -> xr.DataArray | None:
    """return the system noise power (dBm in `B`) at each of `rows` for a source at `T`."""
    from scipy.constants import Boltzmann

    cal = _read_corrections(cal_data, format_path)
    if cal is None:
        return None

    noise_figure = _lookup_calibration_var(cal.noise_figure, rows, xp=xp)

    k = Boltzmann * 1000  # W/K -> mW/K
    noise_psd = _read_only(noise_figure + 10 * xp.log10(k * T * B))

    attrs: dict[str, Any] = {
        'standard_name': 'System noise',
        'long_name': f'Sensor noise power referred to a {T:g} K source',
        'reference_temperature': float(T),
    }
    if B == 1:
        attrs['units'] = 'dBm/Hz'
    else:
        attrs['units'] = 'dBm'
        attrs['noise_bandwidth'] = float(B)
    return xr.DataArray(data=noise_psd, dims=CAPTURE_DIM, attrs=attrs)


@_share_cache(_system_noise_power_at)
def lookup_system_noise_power(
    cal_data: Path | str | None,
    capture: specs.SoapyCapture,
    master_clock_rate: float,
    format_path: specs.paths.PathFormatter | None = None,
    *,
    T: float = 290.0,
    B: float = 1.0,
    xp: ModuleType | None = None,
) -> xr.DataArray | None:
    """return the input-referred system noise power (dBm in `B`) at each receiver port.

    The power is ``10 * log10(k * T * B)`` plus the noise figure (dB), with the
    Boltzmann constant `k` in mW/K. The noise figure is interpolated in center
    frequency from the calibration rows at the receiver port, gain, LO shift, backend
    sample rate, and analysis bandwidth of `capture`.

    The `reference_temperature` attr of the return value is `T`. The `units` attr is
    ``'dBm/Hz'`` when `B` is 1. For another `B`, the `units` attr is ``'dBm'`` and
    the `noise_bandwidth` attr is `B`. The return value is None when `cal_data` is
    None.

    Calls with equal `cal_data`, `format_path`, `T`, `B`, and `xp`, and with equal
    values of those capture fields and of the center frequency, return the same
    cached `DataArray`, so its numpy data is read-only.

    Args:
        cal_data: the path of the calibration corrections file, or None for no
            calibration
        capture: the capture that selects the calibration row, one row per receiver
            port
        master_clock_rate: the SDR master clock rate (S/s) that sets the backend
            sample rate of the row
        format_path: the formatter of the ``{field}`` templates in `cal_data`; None
            selects `cal_data` as written
        T: the temperature (K) of the input termination
        B: the noise bandwidth (Hz), or 1 for a power spectral density
        xp: the array namespace of the result, or None for numpy

    Returns:
        a `DataArray` on the ``capture`` dimension with one value (dBm in `B`) per
        receiver port, or None

    Raises:
        TypeError: if `cal_data` is neither a path nor None
        KeyError: if the calibration grid lacks the receiver port, or lacks the
            gain, LO shift, backend sample rate, or analysis bandwidth of `capture`
            at that receiver port
        ValueError: if the center frequency at a receiver port is outside the
            calibrated range, or no calibrated row remains for the receiver port
    """
    rows = _lookup_rows(capture, master_clock_rate)
    if isinstance(rows, tuple):
        lookup = _system_noise_power_at
    else:
        lookup = _system_noise_power_at.__wrapped__
    return lookup(cal_data, rows, format_path, T, B, xp or np)


def _read_corrections(
    cal_data: str | Path | None, format_path: specs.paths.PathFormatter | None
) -> xr.Dataset | None:
    """return the calibration dataset read from the path `cal_data`, or None when `cal_data` is None."""
    if cal_data is None:
        return None
    if not isinstance(cal_data, (str, Path)):
        raise TypeError('invalid cal_data input type')
    return io.read_calibration(cal_data, format_path)


def _summarize_calibration_field(
    corrections: xr.Dataset, field_name, **sel
) -> pd.Series:
    max_gain = float(corrections.gain.max())
    corr = corrections[field_name].sel(gain=max_gain, **sel, drop=True).squeeze()
    stacked = corr.stack(condition=corr.dims).dropna('condition')
    return stacked.to_dataframe()[field_name]


def _select_exact_matches(
    cal_data: xr.DataArray, exact_matches: dict[str, Any]
) -> xr.DataArray:
    """return `cal_data` at the coordinate values in `exact_matches`.

    A field that is a dimension of `cal_data` is selected at its value, and a field
    that is a scalar coordinate is compared with its value.

    Raises:
        KeyError: if a value in `exact_matches` is not a value of the coordinate in
            `cal_data` with the same name, or if a field is neither a dimension nor
            a scalar coordinate of `cal_data`
    """
    indexed = {k: v for k, v in exact_matches.items() if k in cal_data.dims}
    sel = cal_data.sel(indexed, drop=True)

    for field, value in exact_matches.items():
        if field in indexed:
            continue
        if field not in sel.coords or sel[field].ndim != 0:
            raise KeyError(field)
        if sel[field].item() != value:
            raise KeyError(value)

    return sel


def _describe_missing_data(
    cal_data: xr.DataArray, exact_matches: dict[str, Any]
) -> str:
    cal = cal_data
    invalid_matches = {}
    for field, value in exact_matches.items():
        try:
            cal = _select_exact_matches(cal, {field: value})
        except KeyError:
            invalid_matches[field] = value

    misses = []
    for field, value in invalid_matches.items():
        if field in cal.coords:
            values = np.atleast_1d(cal[field].values).ravel()
            available = ', '.join([str(v) for v in values])
        else:
            available = 'no values'
        misses += [f'{value!r} in {field!r} (available: {available})']
    return '; '.join(misses)


def _squeeze_except(data: xr.DataArray, keep: str) -> xr.DataArray:
    """return `data` without its length-1 dimensions other than `keep`."""
    dims = [d for d, size in data.sizes.items() if size == 1 and d != keep]
    return data.squeeze(dims, drop=True)


def _lookup_calibration_var(
    cal_var: xr.DataArray, rows: Iterable[_CalibrationRow], *, xp: ModuleType
) -> Array:
    """return the value of `cal_var` at each of `rows` as a ``float32`` array, read-only in numpy."""
    results = []
    port_key = _get_port_variable(cal_var)

    for row in rows:
        # these capture fields must match the calibration conditions exactly
        exact_matches: dict[str, Any] = {
            port_key: row.port,
            'gain': row.gain,
            'lo_shift': row.lo_shift,
            'backend_sample_rate': row.backend_sample_rate,
            'analysis_bandwidth': row.analysis_bandwidth,
        }

        try:
            # there is still one more dim to drop
            sel = _select_exact_matches(cal_var, exact_matches)
        except KeyError:
            misses = _describe_missing_data(cal_var, exact_matches)
            exc = KeyError(f'calibration is not available for this capture: {misses}')
            raise exc
        else:
            exc = None

        if PORT_DIM in sel.coords:
            sel = _squeeze_except(sel.dropna(PORT_DIM), 'center_frequency')

        if exc is not None:
            raise exc

        for name in ('duration', 'source_id', 'delay'):
            if name in sel.coords:
                sel = sel.drop_vars(name)

        sel = _squeeze_except(sel, 'center_frequency').dropna('center_frequency')

        if sel.size == 0:
            raise ValueError(
                'no calibration data is available for this combination of sampling parameters'
            )
        fc_min = float(sel.center_frequency.min())
        fc_max = float(sel.center_frequency.max())
        if row.center_frequency > fc_max:
            raise ValueError(
                f'center_frequency {row.center_frequency / 1e6} MHz exceeds '
                f'calibration max {fc_max / 1e6} MHz'
            )
        elif row.center_frequency < fc_min:
            raise ValueError(
                f'center_frequency {row.center_frequency / 1e6} MHz is below '
                f'calibration min {fc_min / 1e6} MHz'
            )

        # allow interpolation between sample points in these fields
        try:
            sel = sel.sel(center_frequency=row.center_frequency)
        except BaseException:
            fc = [row.center_frequency]
            sel = sel.interp(center_frequency=fc).squeeze('center_frequency')

        results.append(float(sel))

    return _read_only(xp.asarray(results, dtype='float32'))


def _get_port_variable(ds: xr.DataArray | xr.Dataset) -> str:
    """return the port coordinate name of `ds`.

    The name is ``'port'`` when `ds` has that coordinate or is None, otherwise
    ``'channel'``.
    """
    if ds is None:
        return PORT_DIM
    if PORT_DIM in ds.coords:
        return PORT_DIM
    else:
        # compatibility
        return 'channel'
