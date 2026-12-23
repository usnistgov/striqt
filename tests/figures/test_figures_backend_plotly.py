"""striqt.figures.backend.plotly: trace pairs, facet ranges, and noise shapes"""

from __future__ import annotations

import functools
import json

import numpy as np
import pytest
import xarray as xr
from figures_datasets import (
    CYCLIC_BOUND_DB,
    POWER_DETECTORS,
    axis_refs,
    capture_backend,
    capture_bandwidth,
    cyclic_mean_dBm,
    cyclic_statistics,
    facet_traces,
    make_dataset,
    positional_array,
    predicted_levels_dBm,
)

from striqt.figures import specs
from striqt.figures.backend import PlotlyBackend, plotly as plotly_backend

X = 'cyclic_lag'
HUE = 'power_detector'


def rgb_of(color: str) -> tuple[int, int, int]:
    """return the RGB components of an ``'#rrggbb'`` or ``'rgba(r,g,b,a)'`` color."""
    if color.startswith('#'):
        return tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))
    r, g, b, _ = color[len('rgba(') : -1].split(',')
    return int(r), int(g), int(b)


# %% fill_between


def test_fill_between_appends_a_lower_then_upper_trace_per_hue_per_facet() -> None:
    """each facet has 2 traces per detector: the lower edge, then the upper edge
    with ``fill == 'tonexty'``. Both reference the axes of the facet, have no line,
    and have no legend entry. The y values are the min and max statistics of the
    capture."""
    low, _, high = cyclic_statistics()
    plotter = capture_backend(PlotlyBackend)

    fig = plotter.fill_between(low, high, x=X, hue=HUE)

    assert list(fig.layout.meta['facets']) == [0, 1, 2]
    expected = cyclic_mean_dBm()
    for i_capture in range(3):
        traces = facet_traces(fig, i_capture)
        assert len(traces) == 2 * len(POWER_DETECTORS)
        xaxis, yaxis = axis_refs(i_capture)
        for i, (lower, upper) in enumerate(zip(traces[::2], traces[1::2])):
            assert lower.fill is None
            assert upper.fill == 'tonexty'
            for t in (lower, upper):
                assert (t.xaxis, t.yaxis) == (xaxis, yaxis)
                assert t.line.width == 0
                assert t.showlegend is False
            level = expected[i_capture, i]
            np.testing.assert_allclose(lower.y, level - CYCLIC_BOUND_DB, atol=1e-3)
            np.testing.assert_allclose(upper.y, level + CYCLIC_BOUND_DB, atol=1e-3)


def test_fill_between_on_target_appends_traces_in_the_line_colors() -> None:
    """`fill_between` with the figure of `line` as `target` extends the traces of
    that figure and leaves one pending figure, and the band of hue index `i` has the
    RGB of the `i`th line."""
    low, mean, high = cyclic_statistics()
    plotter = capture_backend(PlotlyBackend)

    fig = plotter.line(mean, x=X, hue=HUE)
    n_lines = len(fig.data)
    out = plotter.fill_between(low, high, x=X, hue=HUE, target=fig)

    assert out is fig
    assert len(fig.data) == n_lines + 2 * len(POWER_DETECTORS) * 3
    assert len(plotter.get_plot_data()) == 1
    for i_capture in range(3):
        traces = facet_traces(fig, i_capture)
        lines = traces[: len(POWER_DETECTORS)]
        uppers = traces[len(POWER_DETECTORS) + 1 :: 2]
        for line, upper in zip(lines, uppers):
            assert rgb_of(upper.fillcolor) == rgb_of(line.line.color)


# %% limit_facets


def test_limit_facets_sets_a_range_per_facet_from_the_capture_values() -> None:
    """each facet x range starts at the value of that capture and ends at None
    (autorange) when `high` is None"""
    _, mean, _ = cyclic_statistics()
    plotter = capture_backend(PlotlyBackend)
    fig = plotter.line(mean, x=X, hue=HUE)
    lows = xr.DataArray([1e-3, 2e-3, 0.0], dims='capture')

    plotter.limit_facets(fig, lows, None)

    for i, key in enumerate(['xaxis', 'xaxis2', 'xaxis3']):
        lo, hi = fig.layout[key].range
        assert lo == pytest.approx(float(lows[i]))
        assert hi is None


# %% mark_noise_level


def test_mark_noise_level_edits_only_the_given_figure_by_facet_value() -> None:
    """the shapes of the given figure are at the system noise of the capture of
    each facet, in the facet order of that figure. Another figure of the same
    backend is unchanged."""
    plotter = capture_backend(PlotlyBackend)
    _, mean_all, _ = cyclic_statistics()
    other = plotter.line(mean_all, x=X, hue=HUE)
    ds = make_dataset().isel(capture=[2, 0])
    _, mean, _ = cyclic_statistics(ds)
    fig = plotter.line(mean, x=X, hue=HUE)

    plotter.mark_noise_level(ds, 'cyclic_channel_power', fig, where='x')

    assert other.layout.shapes == ()
    shapes = fig.layout.shapes
    assert len(shapes) == 2
    expected = predicted_levels_dBm(capture_bandwidth())
    for shape, i_capture, (xaxis, yaxis) in zip(shapes, [2, 0], map(axis_refs, [0, 1])):
        assert shape.type == 'line'
        assert shape.y0 == shape.y1 == pytest.approx(expected[i_capture], abs=1e-3)
        assert shape.yref == yaxis
        assert shape.xref == f'{xaxis} domain'


# %% heatmap


def test_heatmap_vstep_bands_fall_on_multiples_of_vstep() -> None:
    """with `vstep`, the color range runs from `vmin` rounded down to `vmax` rounded
    up to multiples of `vstep`, each colorscale band spans one `vstep`, and the
    band edges equal the `BoundaryNorm` boundaries of the matplotlib backend"""
    from striqt.figures.backend import MatplotlibBackend

    _, mean, _ = cyclic_statistics(make_dataset())
    # matplotlib `imshow` requires numeric axes
    mean = mean.assign_coords({HUE: np.arange(mean.sizes[HUE])})
    kws = {'x': X, 'y': HUE, 'vmin': -73.4, 'vmax': -61.2, 'vstep': 2.0}
    expected_edges = -74.0 + 2.0 * np.arange(8)

    fig = capture_backend(PlotlyBackend).heatmap(mean, **kws)
    assert len(fig.data) == 3
    assert {trace.coloraxis for trace in fig.data} == {'coloraxis'}
    axis = fig.layout.coloraxis
    assert (axis.cmin, axis.cmax) == (expected_edges[0], expected_edges[-1])
    positions = np.array([pos for pos, _ in axis.colorscale])
    starts = positions[::2]
    assert len(starts) == 7
    edges = axis.cmin + starts * (axis.cmax - axis.cmin)
    np.testing.assert_allclose(edges, expected_edges[:-1])

    grid = capture_backend(MatplotlibBackend).heatmap(mean, **kws)
    norm = grid.axs.flat[0].images[0].norm
    np.testing.assert_allclose(norm.boundaries, expected_edges)


def test_heatmap_colorscale_samples_the_matplotlib_colormap_at_256_positions() -> None:
    _, mean, _ = cyclic_statistics(make_dataset())
    kws = {'x': X, 'y': HUE}

    forward = capture_backend(PlotlyBackend).heatmap(mean, cmap='cubehelix', **kws)
    reverse = capture_backend(PlotlyBackend).heatmap(mean, cmap='cubehelix_r', **kws)
    undefined = capture_backend(PlotlyBackend).heatmap(mean, cmap='undefined', **kws)
    viridis = capture_backend(PlotlyBackend).heatmap(mean, cmap='viridis', **kws)

    positions, colors = zip(*forward.layout.coloraxis.colorscale)
    # cubehelix runs from black to white (Green 2011)
    assert (colors[0], colors[-1]) == ('#000000', '#ffffff')
    assert positions == tuple(i / 255 for i in range(256))
    reversed_colors = tuple(c for _, c in reverse.layout.coloraxis.colorscale)
    assert reversed_colors == colors[::-1]
    assert undefined.layout.coloraxis.colorscale == viridis.layout.coloraxis.colorscale


# %% figures built without validation


def draw_heatmap(plotter):
    _, mean, _ = cyclic_statistics(make_dataset())
    return plotter.heatmap(mean, x=X, y=HUE)


def draw_banded_heatmap(plotter):
    _, mean, _ = cyclic_statistics(make_dataset())
    return plotter.heatmap(mean, x=X, y=HUE, vmin=-73.4, vmax=-61.2, vstep=2.0)


def draw_lines(plotter):
    _, mean, _ = cyclic_statistics()
    return plotter.line(mean, x=X, hue=HUE)


def draw_log_steps(plotter):
    _, mean, _ = cyclic_statistics()
    return plotter.line(10 ** (mean / 10), x=X, hue=HUE, yscale='log', step='mid')


def draw_bands_on_lines(plotter):
    low, mean, high = cyclic_statistics()
    fig = plotter.line(mean, x=X, hue=HUE)
    return plotter.fill_between(low, high, x=X, hue=HUE, target=fig)


def draw_bands(plotter):
    low, _, high = cyclic_statistics()
    return plotter.fill_between(low, high, x=X, hue=HUE, step='post')


DRAWINGS = [
    draw_heatmap,
    draw_banded_heatmap,
    draw_lines,
    draw_log_steps,
    draw_bands_on_lines,
    draw_bands,
]


def figure_json(fig) -> dict:
    """return ``fig.to_json()`` as builtins, without the ``uid`` of each trace and
    without an empty layout template."""
    figure = json.loads(fig.to_json())
    for trace in figure['data']:
        trace.pop('uid', None)
    if figure['layout'].get('template') == {}:
        del figure['layout']['template']
    return figure


@pytest.mark.parametrize('draw', DRAWINGS, ids=lambda draw: draw.__name__)
def test_a_figure_built_without_validation_equals_the_validated_figure(
    draw, monkeypatch
) -> None:
    import plotly.graph_objects as go

    fast = figure_json(draw(capture_backend(PlotlyBackend)))

    validated = functools.partial(plotly_backend._figure_from_template, validate=True)
    monkeypatch.setattr(plotly_backend, '_figure_from_template', validated)
    assert fast == figure_json(draw(capture_backend(PlotlyBackend)))
    # plotly accepts every property of the traces and the layout
    go.Figure(fast)


@pytest.mark.parametrize('draw', DRAWINGS, ids=lambda draw: draw.__name__)
def test_a_figure_is_validated_when_plotly_rejects_the_validate_keyword(
    draw, monkeypatch
) -> None:
    import plotly.graph_objects as go

    expected = figure_json(draw(capture_backend(PlotlyBackend)))
    construct = go.Figure

    def without_keyword(*args, **kwargs):
        if '_validate' in kwargs:
            raise TypeError('_validate')
        return construct(*args, **kwargs)

    monkeypatch.setattr(go, 'Figure', without_keyword)
    assert figure_json(draw(capture_backend(PlotlyBackend))) == expected


# %% reset


@pytest.mark.parametrize('limits', [False, True], ids=['keep', 'forget'])
def test_reset_keeps_the_widened_limits_unless_limits_is_true(limits: bool) -> None:
    """after a draw of all 3 captures, a draw of the middle capture alone keeps the
    color and y range of the 3-capture data under ``reset()``, and takes the range
    of its own data under ``reset(limits=True)``"""
    wide = make_dataset()
    narrow = wide.isel(capture=[1])
    plotter = capture_backend(PlotlyBackend)
    _, mean_wide, _ = cyclic_statistics(wide)
    _, mean_narrow, _ = cyclic_statistics(narrow)
    heat_kws = {'x': X, 'y': HUE}
    plotter.heatmap(mean_wide, **heat_kws)
    plotter.line(mean_wide, x=X, hue=HUE)
    wide_range = (float(np.nanmin(mean_wide)), float(np.nanmax(mean_wide)))
    narrow_range = (float(np.nanmin(mean_narrow)), float(np.nanmax(mean_narrow)))
    assert wide_range[0] < narrow_range[0] < narrow_range[1] < wide_range[1]

    plotter.reset(limits=limits)
    heat = plotter.heatmap(mean_narrow, **heat_kws)
    line = plotter.line(mean_narrow, x=X, hue=HUE)

    expected = narrow_range if limits else wide_range
    axis = heat.layout.coloraxis
    assert (axis.cmin, axis.cmax) == pytest.approx(expected)
    assert tuple(line.layout.yaxis.range) == pytest.approx(expected)


def test_reset_clears_the_pending_figures() -> None:
    _, mean, _ = cyclic_statistics()
    plotter = capture_backend(PlotlyBackend)
    plotter.line(mean, x=X, hue=HUE)

    plotter.reset()

    assert plotter.get_plot_data() == []


# %% line


def test_line_along_a_dimension_without_a_coordinate_is_drawn_against_position() -> (
    None
):
    opts = specs.SharedPlotOptions(
        col='port', col_label_format='{port}', suptitle_fmt='title'
    )
    data = positional_array()

    fig = PlotlyBackend(opts).line(data, x='sample_index')

    assert fig.layout.xaxis.title.text == 'sample index'
    assert fig.layout.xaxis2.title.text == 'sample index'
    for port in range(2):
        (trace,) = facet_traces(fig, port)
        assert np.array_equal(trace.x, [0, 1, 2])
        assert np.array_equal(trace.y, data.values[port])


def test_line_places_a_vertical_legend_to_the_right_of_the_subplots() -> None:
    # a legend box that starts at the right edge (paper x = 1) and at the top of
    # the plot area does not overlap a facet
    _, mean, _ = cyclic_statistics()

    fig = capture_backend(PlotlyBackend).line(mean, x=X, hue=HUE)

    legend = fig.layout.legend
    assert fig.layout.showlegend is True
    assert legend.orientation == 'v'
    assert (legend.xanchor, legend.yanchor) == ('left', 'top')
    assert legend.x >= 1
    assert legend.y == 1


# %% validation


def test_line_rejects_a_yscale_other_than_linear_or_log() -> None:
    _, mean, _ = cyclic_statistics()

    with pytest.raises(ValueError):
        capture_backend(PlotlyBackend).line(mean, x=X, hue=HUE, yscale='symlog')
