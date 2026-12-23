from __future__ import annotations as __

import math
import typing

import numpy as np
from matplotlib import axis as _axis, scale as _scale, ticker as _ticker

import striqt.waveform as sw

from ..waveform.lib.util import lru_cache


def round_places(x, digits):
    scale = 10 ** (np.ceil(np.log10(x)))
    return np.round(x / scale, digits) * scale


def is_decade(x, **kwargs):
    y = np.log10(x)
    return np.isclose(y, np.round(y), **kwargs)


@lru_cache()
def _log_tick_range(vlo, vhi, count, subs=(1.0,)):
    """return up to `count` tick values in ``[vlo, vhi)`` on decades scaled by `subs`.

    The ticks are those of `matplotlib.ticker.LogLocator`, and are not evenly spaced.
    """
    locator = _ticker.LogLocator(base=10.0, subs=subs, numticks=count)
    ticks = locator.tick_values(vlo, vhi)
    return ticks[(ticks >= vlo) & (ticks < vhi)]


@lru_cache()
def _linear_tick_range(vlo, vhi, count, steps=(1.0,)):
    """return up to `count` tick values in ``[vlo, vhi)`` on round multiples of `steps`.

    The ticks are those of `matplotlib.ticker.MaxNLocator`.
    """
    locator = _ticker.MaxNLocator(nbins=count, steps=steps)
    ticks = locator.tick_values(vlo, vhi)
    return ticks[(ticks >= vlo) & (ticks < vhi)]


@lru_cache()
def _prune_ticks(ticks: tuple, count: int, prefer: tuple = ()) -> np.ndarray:
    """remove the most closely spaced ticks from `ticks` until `count` remain.

    Args:
        ticks: the candidate tick values
        count: the number of ticks to keep
        prefer: tick values exempt from removal, in order of preference; only the
            first `count` entries are exempt

    Returns:
        the remaining ticks in the order of `ticks`, as a 1-D array of `count`
        values, or more when every remaining tick is exempt
    """

    x = np.array(ticks).copy()
    prefer = tuple(prefer)
    while count < len(x):
        diffs = np.nanmin(
            np.vstack([np.diff(x, prepend=np.nan), np.diff(x, append=np.nan)]),
            axis=0,
        )

        for i in np.argsort(diffs):
            if x[i] not in prefer[: min(len(prefer), count)]:
                x = np.delete(x, i)
                break
        else:
            break

    return x


class EngFormatter(_ticker.Formatter):
    """a tick formatter in engineering notation with one SI prefix for every tick.

    The prefix is that of `exponent` when given, else `striqt.waveform.units.si_prefix`
    over the tick locations. With `unit_in_tick` True each tick ends with the prefixed
    units and `axis_units_label` returns ``''``. With `unit_in_tick` False each tick
    is a bare mantissa and `axis_units_label` returns the prefixed units for the axis
    label.
    """

    def __init__(
        self,
        units: str | None = '',
        *,
        unit_in_tick: bool = True,
        exponent: int | None = None,
        places: int | None = None,
        sep: str = ' ',
    ) -> None:
        """store the formatting options.

        Args:
            units: the units string of the tick values, ``''`` for a bare prefix, or
                None for a bare number
            unit_in_tick: True places the prefixed units in every tick label, False in
                `axis_units_label` alone
            exponent: a decimal exponent in `striqt.waveform.units.PREFIXES` that
                fixes the prefix, or None to select it from the tick locations
            places: the decimal places of each mantissa, or None for the shortest
                representation
            sep: the text between a mantissa and the units
        """
        self.units = units
        self.unit_in_tick = unit_in_tick
        self.places = places
        self.sep = sep
        self._frozen = exponent is not None
        self._prefix = sw.units.SIPrefix(
            exponent or 0, sw.units.PREFIXES[exponent or 0]
        )

    def set_locs(self, locs: typing.Sequence[float]) -> None:
        """store `locs` and select the prefix from `locs` unless `exponent` is set."""
        self._locs = list(locs)
        if not self._frozen:
            self._prefix = sw.units.si_prefix(
                self._locs, self.units, places=self.places
            )

    def __call__(self, x: float, pos: int | None = None) -> str:
        units = self.units if self.unit_in_tick else None
        text = sw.units.format_quantity(
            x, units, prefix=self._prefix, places=self.places, sep=self.sep
        )
        return self.fix_minus(text)

    def axis_units_label(self) -> str:
        """return the prefixed units for the axis label, or ``''`` with `unit_in_tick` or no units."""
        if self.unit_in_tick or self.units is None:
            return ''
        return f'{self._prefix.symbol}{self.units}'


class GammaMaxNLocator(_ticker.MaxNLocator):
    """The ticker locator for linearized gamma-distributed survival functions"""

    _nbins: int

    # avoid removing these quantiles when selecting ticks
    PREFER_TICKS: typing.ClassVar[list[float]] = [
        0.5,
        0.9,
        0.1,
        0.99,
        1 - 1e-3,
        1 - 1e-4,
        0.95,
        1e-4,
        0.8,
        1 - 1e-5,
        0.98,
        1e-2,
        1 - 1e-6,
        1e-5,
        1e-3,
        1 - 1e-7,
        1 - 1e-8,
        1 - 1e-9,
        1e-7,
        1e-9,
        1e-8,
    ]

    def __init__(self, transform: _scale.FuncTransform, nbins=None, minor=False):
        self._transform = transform
        self._minor = minor
        super().__init__(nbins)

    def __call__(self) -> typing.Sequence[float]:
        axis = self._bound_axis()
        dmin, dmax = axis.get_data_interval()
        vmin, vmax = axis.get_view_interval()
        return self.tick_values(max(vmin, dmin), min(vmax, dmax))

    def _bound_axis(self) -> _axis.Axis:
        """return the `Axis` that holds the locator.

        Raises:
            RuntimeError: if no axis has been set on the locator
        """
        if self.axis is None:
            raise RuntimeError('the locator is not attached to an axis')
        # the locator is set on an `Axis` through `set_major_locator`, never on the
        # dummy axis that matplotlib uses for stand-alone locator calls
        return typing.cast('_axis.Axis', self.axis)

    def tick_values(self, vmin, vmax) -> typing.Sequence[float]:
        vmin, vmax = min((vmin, vmax)), max((vmin, vmax))
        vmin, vmax = self.limit_range_for_scale(vmin, vmax, 1e-9)

        # thresholds for scaling regimes used to select tick count and placement
        vth_lo = 0.15
        vth_hi = 0.85

        # generate candidate values for ticks
        maybe_ticks = []
        maybe_ticks.extend(_log_tick_range(vmin, vth_lo, self._nbins, subs=(1.0,)))
        maybe_ticks.extend(
            _linear_tick_range(vth_lo, vth_hi, self._nbins, steps=(1, 5, 10))
        )
        maybe_ticks.extend(
            1 - _log_tick_range(1 - vmax, 1 - vth_hi, self._nbins, subs=(1.0, 2, 3, 5))
        )
        maybe_ticks.extend([0.9, 0.95])
        maybe_ticks = np.sort(np.unique(maybe_ticks))

        # transform the scale by quantile
        tr_ticks = self._transform.transform(maybe_ticks)
        tr_prefer = self._transform.transform(
            np.array(self.PREFER_TICKS + [vmin] + [vmax])
        )
        tr_ticks = _prune_ticks(tuple(tr_ticks), self._nbins, tuple(tr_prefer))
        ticks = self._transform.inverted().transform(tr_ticks)
        return np.sort(ticks)  # type: ignore

    def get_transform(self):
        return self._transform

    def limit_range_for_scale(self, vmin, vmax, minpos):
        """Limit the domain to positive values."""
        vmin, vmax = min((vmin, vmax)), max((vmin, vmax))

        if not np.isfinite(minpos):
            minpos = 1e-12  # a floor below any plotted probability

        ret = (
            max(minpos, vmin),
            1.0 - minpos if vmax >= 1 - minpos else vmax,
        )

        self._bound_axis().set_view_interval(ret[1], ret[0], True)
        return ret

    def view_limits(self, dmin: float, dmax: float) -> tuple[float, float]:
        vmin, vmax = self.nonsingular(dmin, dmax)
        return vmin, vmax


class GammaLogitFormatter(_ticker.LogitFormatter):
    """A text formatter for probability labels on the GammaCCDF scale"""

    _minor: bool
    _one_half: str
    _labelled: set

    def __call__(self, x, pos=None):
        if self._minor and x not in self._labelled:
            return ''
        if x <= 0 or x >= 1:
            return ''
        if math.isclose(2 * x, round(2 * x)) and round(2 * x) == 1:
            s = self._one_half
        elif np.any(np.isclose(x, np.array([0.9, 0.99]), rtol=1e-5)):
            if x < 0.15:
                s = f'{round_places(x, 1):f}'
            else:
                s = str(x)
        elif x < 0.1 and is_decade(x, rtol=1e-5):
            exponent = round(np.log10(x))
            s = '10^{%d}' % exponent  # noqa: UP031
        elif x > 0.9 and is_decade(1 - x, rtol=1e-5):
            exponent = round(np.log10(1 - x))
            s = self._one_minus('10^{%d}' % exponent)  # type: ignore  # noqa: UP031
        elif x < 0.05:
            s = self._format_value(x, self.locs)  # type: ignore
        elif x > 0.98:
            s = self._one_minus(self._format_value(1 - x, 1 - self.locs))  # type: ignore
        else:
            s = self._format_value(x, self.locs, sci_notation=False)  # type: ignore
        return r'$\mathdefault{%s}$' % s  # noqa: UP031


class GammaQQScale(_scale.FuncScale):
    """an axis scale that linearizes the Gamma survival function of power in dB.

    `k` is the Gamma shape parameter, which is the number of averaged power samples
    in a power measurement.

    Examples:
        >>> ax.plot(10 * np.log10(bins), sf)
        >>> ax.set_yscale('gamma-qq', k=10)
    """

    name = 'gamma-qq'

    def __init__(
        self,
        axis,
        *,
        k,
        major_ticks=10,
        minor_ticks=None,
        vmin=None,
        vmax=None,
        db_ordinal=True,
    ):
        from scipy import stats

        def forward(q):
            x = stats.gamma.isf(q, a=k, scale=1)
            if db_ordinal:
                x = sw.powtodB(x)
            return x

        def inverse(x):
            if db_ordinal:
                x = sw.dBtopow(x)
            q = stats.gamma.sf(x, a=k, scale=1)
            return q

        transform = _scale.FuncTransform(forward=forward, inverse=inverse)
        self._major_locator = GammaMaxNLocator(transform=transform, nbins=major_ticks)

        if minor_ticks is not None:
            self._minor_locator = GammaMaxNLocator(
                transform=transform, nbins=minor_ticks, minor=True
            )
            self._minor_locator = None

        super().__init__(axis, (forward, inverse))

    def set_default_locators_and_formatters(self, axis):
        axis.set_major_locator(self._major_locator)

        # if self._minor_locator is not None:
        # axis.set_minor_locator(self._minor_locator)

        axis.set_major_formatter(GammaLogitFormatter(one_half='0.5'))


_scale.register_scale(GammaQQScale)
