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
        modebar: {
            bgcolor: 'rgba(0, 0, 0, 0)',
            color: color('--fg-muted'),
            activecolor: color('--accent'),
            orientation: 'h'
        }
    };
}

// the container width (px) from which a legend is drawn to the right of the facets
const WIDE_LEGEND_MIN_WIDTH = 900;
// the height (px) of the tick labels and the title of an x axis
const X_AXIS_HEIGHT = 50;
const LEGEND_ROW_HEIGHT = 19;

// 'right' or 'below' for a container that is `width` px wide. A hidden container
// has a width of 0 and takes 'right'; the resize that follows a tab show corrects it.
export function legendSide(width) {
    return (!width || width >= WIDE_LEGEND_MIN_WIDTH) ? 'right' : 'below';
}

// The number of rows of a horizontal legend with the entries `names` in `width` px.
// The entry width is estimated from the character count, since plotly measures the
// text only when it draws.
function legendRows(names, width) {
    const total = names.reduce((sum, name) => sum + 48 + 6.5 * String(name).length, 0);
    return Math.max(1, Math.ceil(total / Math.max(width, 1)));
}

// The margins and the legend placement that replace those of the backend. A plot
// with its mode bar docked in a header row above the container needs a top margin
// for the facet titles only; otherwise the top margin also holds the mode bar. A
// legend to the right is fitted by the automatic margin of plotly. A legend below
// is anchored to the bottom edge of the container, which plotly does not fit, so
// the bottom margin is the x axis height plus the estimated legend height.
function placement(incoming, traces, { width = 0, dockedModeBar = false } = {}) {
    const out = { margin: { t: dockedModeBar ? 28 : 56, r: 16, b: X_AXIS_HEIGHT, l: 64 } };
    if (!incoming.showlegend && !isObject(incoming.legend)) {
        return out;
    }
    const font = { size: 11 };
    if (legendSide(width) === 'right') {
        out.legend = {
            orientation: 'v', font,
            xref: 'paper', x: 1.01, xanchor: 'left',
            yref: 'paper', y: 1, yanchor: 'top'
        };
        return out;
    }
    const names = (traces || []).filter(t => t.showlegend !== false && t.name).map(t => t.name);
    const height = legendRows(names, width - out.margin.l - out.margin.r) * LEGEND_ROW_HEIGHT;
    out.legend = {
        orientation: 'h', font,
        xref: 'paper', x: 0, xanchor: 'left',
        yref: 'container', y: 0, yanchor: 'bottom'
    };
    out.margin.b = X_AXIS_HEIGHT + height + 4;
    return out;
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

// Merge the scheme colors with the incoming layout and the placement for `options`
// ({width, dockedModeBar}; see placement()), then apply the grid styling to every
// axis key present. A backend-provided title/domain/range/type replaces the
// axisDefaults entry because it spreads last.
export function buildLayout(incoming, traces = [], options = {}) {
    const merged = deepMerge(
        deepMerge(themeLayout(), incoming), placement(incoming, traces, options));
    const axis = axisDefaults();
    for (const key of Object.keys(merged)) {
        if (/^[xy]axis\d*$/.test(key) && isObject(merged[key])) {
            merged[key] = { ...axis, ...merged[key] };
        }
    }
    return merged;
}

// a raised flag stays on the page for this long after the last frame that raised it,
// so that a flag raised by one frame in several is readable
export const FLAG_HOLD_MS = 5000;

// the flags held for each container: chip key -> {kind, text, title, until}, and the
// dropped-segment counts of the frames in the hold window
const heldFlags = new WeakMap();

// Fill `container` with one chip per flag raised by a `plot_data` message within the
// last `FLAG_HOLD_MS`. `flags` is `{overload: [{port, adc, if}], dropped_segments}`;
// `undefined` or a `flags` with nothing raised adds no chip, and `null` removes every
// chip at once. `portLabels` is the `port_labels` list of the capture coordinates,
// indexed by port; a port without a label is written "port <n>".
export function renderFlags(container, flags, portLabels) {
    const now = Date.now();
    if (flags === null) {
        heldFlags.delete(container);
    }
    let held = heldFlags.get(container);
    if (!held) {
        held = { chips: new Map(), dropped: [], timer: null };
        heldFlags.set(container, held);
    }
    if (isObject(flags)) {
        const dropped = Number(flags.dropped_segments) || 0;
        if (dropped > 0) {
            held.dropped.push({ time: now, count: dropped });
        }
        for (const entry of (Array.isArray(flags.overload) ? flags.overload : [])) {
            const label = (Array.isArray(portLabels) && portLabels[entry.port])
                || `port ${entry.port}`;
            const kinds = [entry.adc ? 'ADC' : null, entry.if ? 'IF' : null].filter(Boolean);
            if (kinds.length) {
                // the chip text is short so that several chips fit the header row at
                // 1280 px; the tooltip has the port label
                held.chips.set(`overload-${entry.port}-${kinds.join('+')}`, {
                    kind: 'error',
                    text: `${kinds.join('+')} overload \u00B7 port ${entry.port}`,
                    title: `${kinds.join(' and ')} overload on ${label}`,
                    until: now + FLAG_HOLD_MS,
                });
            }
        }
    }
    held.dropped = held.dropped.filter((d) => now - d.time < FLAG_HOLD_MS);
    for (const [key, chip] of held.chips) {
        if (chip.until <= now) {
            held.chips.delete(key);
        }
    }

    const chips = [];
    const total = held.dropped.reduce((sum, d) => sum + d.count, 0);
    if (total > 0) {
        const node = el('span', 'flag-chip warn', `dropped ${total}`);
        node.title = `${total} burst segment${total === 1 ? '' : 's'} dropped in the last `
            + `${FLAG_HOLD_MS / 1000} s: the acquisition queue was full`;
        chips.push(node);
    }
    for (const chip of held.chips.values()) {
        const node = el('span', `flag-chip ${chip.kind}`, chip.text);
        node.title = chip.title;
        chips.push(node);
    }
    container.replaceChildren(...chips);
    container.title = chips.map(c => c.title).join('\n');

    // without a later frame (a paused preview), the chips are removed when the hold ends
    clearTimeout(held.timer);
    held.timer = chips.length
        ? setTimeout(() => renderFlags(container, undefined, portLabels), FLAG_HOLD_MS + 50)
        : null;
}

// A plot bound to one container element. `draw(plotData)` takes the `data` list of a
// `plot_data` message (figures in the form of `Figure.to_json`, with an ArrayBuffer as
// the `bdata` of each array) and draws the first figure;
// `reset()` makes the next draw a fresh plot; `resize()` follows the window.
// `onResetAxes` is called after the "Reset axes" button restores the zoom, e.g., to
// ask the server for a frame without the accumulated y and color limits.
// `dockedModeBar` is true when the page draws the mode bar in a header row above
// the container (`.plot-stage` in preview.css), so the plot leaves no room for it.
export class Plot {
    constructor(container, onResetAxes = null, { dockedModeBar = false } = {}) {
        this.container = container;
        this.onResetAxes = onResetAxes;
        this.dockedModeBar = dockedModeBar;
        this.drawnLegendSide = null;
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
        const width = this.container.clientWidth;
        const layout = buildLayout(
            figure.layout, traces, { width, dockedModeBar: this.dockedModeBar });
        this.drawnLegendSide = legendSide(width);

        if (!this.initialized) {
            // plotly appends to the container, so a placeholder or an error box
            // would stay below the plot
            this.container.replaceChildren();
            Plotly.newPlot(this.container, traces, layout, {
                responsive: true,
                displayModeBar: true,
                displaylogo: false,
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

    // the width (px) of the drawn mode bar, 0 before the first draw
    modeBarWidth() {
        const bar = this.container.querySelector('.modebar');
        return bar ? Math.ceil(bar.getBoundingClientRect().width) : 0;
    }

    resize() {
        if (!this.initialized) {
            return;
        }
        // the legend placement follows the container width, so a resize across the
        // threshold redraws the layout
        if (this.lastPlotData && legendSide(this.container.clientWidth) !== this.drawnLegendSide) {
            this.draw(this.lastPlotData);
        }
        Plotly.Plots.resize(this.container);
    }
}
