"""striqt.figures.data_vars: the registered figure of each data variable"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest
from figures_datasets import (
    CYCLIC_LAG_COUNT,
    POWER_DETECTORS,
    capture_backend,
    capture_bandwidth,
    cyclic_mean_dBm,
    data_axes,
    facet_traces,
    make_dataset,
    predicted_levels_dBm,
)

import striqt.figures as sf
from striqt.figures import data_vars
from striqt.figures.backend import MatplotlibBackend, PlotlyBackend

N_DETECTORS = len(POWER_DETECTORS)


def data_lines(ax) -> list:
    """return the lines of `ax` with one point per cyclic lag sample."""
    return [
        line for line in ax.get_lines() if len(line.get_xdata()) == CYCLIC_LAG_COUNT
    ]


def noise_lines(ax, level: float) -> list:
    """return the 2-point horizontal lines of `ax` at `level` (dBm)."""
    return [
        line
        for line in ax.get_lines()
        if len(line.get_xdata()) == 2
        and np.allclose(line.get_ydata(), level, atol=1e-3)
    ]


def plot_functions() -> dict[str, Any]:
    """return the public callables of `data_vars` with leading ``(data, plotter)``
    parameters."""
    found = {}
    for name, obj in vars(data_vars).items():
        if name.startswith('_') or inspect.ismodule(obj) or not callable(obj):
            continue
        params = list(inspect.signature(obj).parameters)
        if params[:2] == ['data', 'plotter']:
            found[name] = obj
    return found


# %% _drop_nan_bins


@pytest.mark.parametrize(
    'nan_bins', [(), (0, 3), (0, 1, 2, 3)], ids=['none', '2', 'all']
)
@pytest.mark.parametrize('dtype', ['float16', 'float64', 'complex64', 'int32'])
def test_drop_nan_bins_selects_what_dropna_selects(nan_bins, dtype) -> None:
    import xarray as xr

    values = np.arange(24).reshape(2, 3, 4).astype(dtype)
    if dtype != 'int32':
        # `dropna` drops an entry along `bin` for 1 NaN value
        values[1, 2, list(nan_bins)] = np.nan
    da = xr.DataArray(
        values,
        dims=('port', 'time', 'bin'),
        coords={'bin': 10.0 * np.arange(4), 'port': [0, 1]},
        attrs={'units': 'dBm'},
        name='power',
    )

    dropped = data_vars._drop_nan_bins(da, 'bin')

    xr.testing.assert_identical(dropped, da.dropna('bin'))
    if not nan_bins or dtype == 'int32':
        assert dropped is da


# %% data_var_plotters


def test_data_var_plotters_maps_each_plot_function_name_to_the_module_attribute() -> (
    None
):
    """the keys are the names of every `(data, plotter, ...)` function of the
    module, and each value is the module attribute of that name"""
    expected = plot_functions()

    plotters = sf.data_var_plotters()

    assert set(plotters) == set(expected)
    assert len(expected) > 0
    for name, func in expected.items():
        assert plotters[name] is func


# %% cyclic_channel_power


def test_cyclic_channel_power_on_matplotlib() -> None:
    """with no output directory the entry returns None. Each facet has one stepped
    line and one band per detector, with the line at the mean statistic of that
    capture, and one noise line at the system noise in the capture bandwidth."""
    import matplotlib.pyplot as plt

    ds = make_dataset()
    plotter = capture_backend(MatplotlibBackend)

    out = data_vars.cyclic_channel_power(ds, plotter)

    assert out is None
    grid = plotter.last_grid
    assert grid is not None
    axs = data_axes(grid)
    assert len(axs) == 3
    means = cyclic_mean_dBm()
    noise = predicted_levels_dBm(capture_bandwidth())
    for i_capture, ax in enumerate(axs):
        lines = data_lines(ax)
        assert len(lines) == N_DETECTORS
        for i, line in enumerate(lines):
            assert line.get_drawstyle() == 'steps-post'
            np.testing.assert_allclose(line.get_ydata(), means[i_capture, i], atol=1e-3)
        assert len(ax.collections) == N_DETECTORS
        assert len(noise_lines(ax, noise[i_capture])) == 1

    plt.close(grid.fig)


def test_cyclic_channel_power_on_plotly() -> None:
    """one pending figure with, per facet, one line trace per detector and 2 band
    traces per detector, and one noise shape per facet"""
    ds = make_dataset()
    plotter = capture_backend(PlotlyBackend)

    data_vars.cyclic_channel_power(ds, plotter)

    (fig,) = plotter.get_plot_data()
    for i in range(3):
        traces = facet_traces(fig, i)
        lines = [t for t in traces if t.line.width != 0]
        bands = [t for t in traces if t.line.width == 0]
        assert len(lines) == N_DETECTORS
        assert len(bands) == 2 * N_DETECTORS
    assert len(fig.layout.shapes) == 3


@pytest.mark.parametrize(
    'kwargs',
    [{'center_statistic': 'median'}, {'bound_statistics': ('min', 'p99')}],
    ids=['center', 'bound'],
)
def test_cyclic_channel_power_rejects_a_statistic_the_data_lacks(
    kwargs: dict[str, Any],
) -> None:
    ds = make_dataset()

    with pytest.raises(ValueError):
        data_vars.cyclic_channel_power(ds, capture_backend(MatplotlibBackend), **kwargs)


def test_cyclic_channel_power_without_steps_in_linear_units() -> None:
    """with ``steps=False`` the line of each detector connects the samples, and with
    ``dB=False`` it is drawn at ``10**(dBm/10)`` of the mean statistic"""
    import matplotlib.pyplot as plt

    plotter = capture_backend(MatplotlibBackend)

    data_vars.cyclic_channel_power(make_dataset(), plotter, steps=False, dB=False)

    grid = plotter.last_grid
    assert grid is not None
    expected = 10 ** (cyclic_mean_dBm() / 10)
    axs = data_axes(grid)
    for i_capture, ax in enumerate(axs):
        lines = data_lines(ax)
        assert len(lines) == N_DETECTORS
        for i, line in enumerate(lines):
            assert line.get_drawstyle() == 'default'
            np.testing.assert_allclose(
                line.get_ydata(), expected[i_capture, i], rtol=1e-5
            )

    plt.close(grid.fig)
