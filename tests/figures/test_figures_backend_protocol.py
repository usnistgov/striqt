"""striqt.figures.backend.protocol: the facet dimension that unfaceted options add"""

from __future__ import annotations

import functools
import types

import pytest
from figures_datasets import capture_backend, cyclic_statistics, make_dataset

import striqt.sensor as ss
from striqt.figures.backend import MatplotlibBackend, PlotlyBackend, coerce_column

# %% coerce_column


@pytest.mark.parametrize(
    ('col', 'row', 'adds_view'),
    [(None, None, True), ('capture', None, False), (None, 'capture', False)],
    ids=['unfaceted', 'col', 'row'],
)
def test_coerce_column_adds_a_view_dim_only_without_col_and_row(
    col: str | None, row: str | None, adds_view: bool
) -> None:
    """a size-1 ``_view`` dimension is prepended when neither `col` nor `row` is set,
    and the values are unchanged"""
    # `striqt.figures.specs.SharedPlotOptions` rejects ``col=None``, but
    # `ss.specs.SharedPlotOptions` accepts None
    plotter = types.SimpleNamespace(opts=ss.specs.SharedPlotOptions(col=col, row=row))
    data = make_dataset()['channel_power_time_series']

    out = coerce_column(data, plotter)

    if adds_view:
        assert out.dims == ('_view', *data.dims)
        assert out.sizes['_view'] == 1
        assert out.isel(_view=0, drop=True).equals(data)
    else:
        assert out.dims == data.dims
        assert out.equals(data)


# %% line and fill_between on a target


@pytest.mark.parametrize('method', ['line', 'fill_between'])
@pytest.mark.parametrize(
    'backend_type', [MatplotlibBackend, PlotlyBackend], ids=['matplotlib', 'plotly']
)
def test_target_with_a_facet_the_data_lacks_raises(
    backend_type: type[MatplotlibBackend | PlotlyBackend], method: str
) -> None:
    """`line` and `fill_between` raise `ValueError` when the data has 2 of the 3
    captures of the `target`."""
    low, mean, high = cyclic_statistics()
    plotter = capture_backend(backend_type)
    target = plotter.line(mean, x='cyclic_lag', hue='power_detector')
    two = {'capture': [0, 1]}
    kws = {'x': 'cyclic_lag', 'hue': 'power_detector', 'target': target}

    if method == 'line':
        call = functools.partial(plotter.line, mean.isel(two), **kws)
    else:
        call = functools.partial(
            plotter.fill_between, low.isel(two), high.isel(two), **kws
        )

    try:
        with pytest.raises(ValueError):
            call()
    finally:
        if backend_type is MatplotlibBackend:
            import matplotlib.pyplot as plt

            plt.close(target.fig)
