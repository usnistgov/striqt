// the plotly wrapper shared by the Preview and Run tabs: the layout in the colors of the scheme, the WebGL
// fallback, and one draw function per container

import { el, isObject } from './util.js';

// the theme colors are the custom properties of `:root` in theme.css, read at each
// draw so that a plot follows the color scheme
const color = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// Plotly layout defaults in the colors of the current scheme. Axis styling is in
// axisDefaults() and is applied to every axis key (xaxis, yaxis, xaxis2, ...) by
// buildLayout().
function themeLayout() {
    return {
        paper_bgcolor: color('--bg-panel'),
        plot_bgcolor: color('--plot-bg'),
        font: { color: color('--fg'), family: color('--sans') },
        // the top margin holds the mode bar row with the variable dropdown
        margin: { t: 64, r: 50, b: 60, l: 70 }
    };
}

function axisDefaults() {
    return { gridcolor: color('--plot-grid'), zerolinecolor: color('--plot-zeroline') };
}

// Line traces arrive as 'scattergl' (WebGL), which fails on a client without a WebGL
// context; those are downgraded to SVG 'scatter' in draw(). Heatmaps are SVG.
export const webglSupported = (() => {
    try {
        const canvas = document.createElement('canvas');
        return !!(window.WebGLRenderingContext &&
            (canvas.getContext('webgl') || canvas.getContext('experimental-webgl')));
    } catch (e) {
        return false;
    }
})();

// Recursive merge: recurse into plain objects; an array or primitive in the source
// replaces the target value. Arrays (annotations, shapes) are replaced wholesale
// because the backend regenerates them every frame.
export function deepMerge(target, source) {
    const out = { ...target };
    for (const key of Object.keys(source)) {
        const sv = source[key];
        const tv = out[key];
        out[key] = (isObject(sv) && isObject(tv)) ? deepMerge(tv, sv) : sv;
    }
    return out;
}

// Merge the scheme colors with the incoming layout, then apply the grid styling to every
// axis key present. A backend-provided title/domain/range/type replaces the
// axisDefaults entry because it spreads last.
export function buildLayout(incoming) {
    const merged = deepMerge(themeLayout(), incoming);
    const axis = axisDefaults();
    for (const key of Object.keys(merged)) {
        if (/^[xy]axis\d*$/.test(key) && isObject(merged[key])) {
            merged[key] = { ...axis, ...merged[key] };
        }
    }
    return merged;
}

// A plot bound to one container element. `draw(plotData)` takes the `data` list of a
// `plot_data` message (figures in the form of `Figure.to_json`, with an ArrayBuffer as
// the `bdata` of each array) and draws the first figure;
// `reset()` makes the next draw a fresh plot; `resize()` follows the window.
// `onResetAxes` is called after the "Reset axes" button restores the zoom, e.g., to
// ask the server for a frame without the accumulated y and color limits.
export class Plot {
    constructor(container, onResetAxes = null) {
        this.container = container;
        this.onResetAxes = onResetAxes;
        this.initialized = false;
        this.lastPlotData = null;
        // a drawn plot is redrawn in the colors of the scheme selected by the toggle
        window.addEventListener('themechange', () => {
            if (this.initialized && this.lastPlotData) {
                this.draw(this.lastPlotData);
            }
        });
    }

    // the mode bar button that replaces the built-in `resetScale2d`
    resetAxesButton() {
        return {
            name: 'resetAxesAndLimits',
            title: 'Reset axes',
            icon: Plotly.Icons.home,
            click: (gd) => {
                const update = {};
                for (const key of Object.keys(gd.layout || {})) {
                    if (/^[xy]axis\d*$/.test(key)) {
                        update[`${key}.autorange`] = true;
                    }
                }
                Plotly.relayout(gd, update);
                if (this.onResetAxes) {
                    this.onResetAxes();
                }
            },
        };
    }

    reset() {
        this.initialized = false;
    }

    draw(plotData) {
        if (!plotData || plotData.length === 0) {
            return;
        }
        this.lastPlotData = plotData;
        const figure = plotData[0];
        // fig.to_json() nests traces under 'data', not 'traces'.
        const traces = figure.data;
        // Bridge NaN gaps when falling back to SVG: the backend converts Inf -> NaN
        // (empty dB bins) and an SVG line breaks at every gap.
        if (!webglSupported && Array.isArray(traces)) {
            traces.forEach(t => {
                if (t.type === 'scattergl') {
                    t.type = 'scatter';
                    t.connectgaps = true;
                }
            });
        }
        const layout = buildLayout(figure.layout);

        if (!this.initialized) {
            Plotly.newPlot(this.container, traces, layout, {
                responsive: true,
                displayModeBar: true,
                modeBarButtonsToRemove: ['lasso2d', 'select2d', 'resetScale2d'],
                modeBarButtonsToAdd: [this.resetAxesButton()]
            });
            this.initialized = true;
        } else {
            Plotly.react(this.container, traces, layout);
        }
    }

    showError(message, hint) {
        this.container.innerHTML = '';
        const box = el('div', 'loading');
        box.append(el('div', 'loading-error', `\u26A0\uFE0F ${message}`), el('div', 'loading-hint', hint || ''));
        this.container.append(box);
        this.initialized = false;
    }

    resize() {
        if (this.initialized) {
            Plotly.Plots.resize(this.container);
        }
    }
}
