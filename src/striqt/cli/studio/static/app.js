// the page shell: the websocket client, the message router, the tab bar, the status
// indicators of the header, the radio banner, and the error bar.
//
// A text message from the server is JSON, and a binary message is JSON with its
// arrays as bytes (frames.js). Messages are dispatched by `type` to the handlers that
// the tab modules register with `on(type, handler)`. The latest `state`, `schema`, and
// `spec` messages are kept in `latest` so a tab opened later can render them. Every
// `error` message is shown in the error bar; one that names the refused `command`
// marks the tab of that command until the tab is shown. A failed open of the radio is
// shown in the radio banner, whose Retry button sends `reopen`.

import { decodeFrame } from './frames.js';
import { init as initPreview } from './preview.js';
import { init as initSpec } from './spec.js';
import { init as initRun } from './run.js';

const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');
const statusButton = document.getElementById('status-button');
const modeBadge = document.getElementById('mode-badge');
const headerTitle = document.getElementById('header-title');
const headerFilename = document.getElementById('header-filename');
const radioIndicator = document.getElementById('radio-indicator');
const radioText = document.getElementById('radio-text');
const radioBanner = document.getElementById('radio-banner');
const radioBannerText = document.getElementById('radio-banner-text');
const radioRetry = document.getElementById('radio-retry');
const errorBar = document.getElementById('error-bar');
const errorText = errorBar.querySelector('.error-text');

// the tab that sends each command the server may refuse
const COMMAND_TAB = {
    edit: 'spec', apply: 'spec', revert: 'spec',
    run_start: 'run', run_stop: 'run', prompt_answer: 'run', set_log_level: 'run',
    select_variable: 'preview', select_captures: 'preview', set_running: 'preview',
};

let ws = null;
// set by the status button; suppresses the automatic reconnect
let userDisconnected = false;

const handlers = new Map();
const tabListeners = new Map();

export const latest = { state: null, schema: null, spec: null };

export function send(message) {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(message));
    }
}

export function on(type, handler) {
    if (!handlers.has(type)) {
        handlers.set(type, []);
    }
    handlers.get(type).push(handler);
}

export function connected() {
    return !!ws && ws.readyState === WebSocket.OPEN;
}

function dispatch(msg) {
    if (msg.type in latest) {
        latest[msg.type] = msg;
    }
    if (msg.type === 'state') {
        modeBadge.textContent = msg.mode;
        modeBadge.dataset.mode = msg.mode;
        headerFilename.textContent = msg.spec_filename || 'striqt studio';
        headerTitle.title = msg.spec_filename ? `striqt studio: ${msg.spec_filename}` : 'striqt studio';
        renderRadio();
    }
    if (msg.type === 'error') {
        showError(msg);
    }
    for (const handler of handlers.get(msg.type) || []) {
        try {
            handler(msg);
        } catch (e) {
            console.error(`handler for ${msg.type} failed`, e);
        }
    }
}

// %% the radio indicator and banner

const RADIO_STATUSES = ['opening', 'open', 'error', 'closed'];
const RADIO_TITLES = {
    unknown: 'server \u2194 radio: unknown while the browser is not connected to the server',
    opening: 'server \u2194 radio: the server is opening the radio',
    open: 'server \u2194 radio: open',
    error: 'server \u2194 radio: the open failed',
    closed: 'server \u2194 radio: closed',
};

// The radio fields of the latest state message: `status` is one of 'opening', 'open',
// 'error', 'closed', or 'unknown' while the websocket is closed or before the first state
// message. A state message without `radio` gives the status implied by its `mode`.
export function radio() {
    const state = latest.state;
    if (!state || !connected()) {
        return { status: 'unknown', source_id: null, source_name: null, error: null };
    }
    const given = state.radio;
    if (given && RADIO_STATUSES.includes(given.status)) {
        return {
            status: given.status,
            source_id: given.source_id ?? null,
            source_name: given.source_name ?? null,
            error: given.error ?? null,
        };
    }
    let status = 'open';
    if (state.mode === 'closed' || state.mode === 'opening' || state.mode === 'error') {
        status = state.mode;
    }
    const error = status === 'error' ? (state.apply_error || null) : null;
    return { status, source_id: null, source_name: null, error };
}

function renderRadio() {
    const r = radio();
    radioIndicator.dataset.status = r.status;
    const name = r.source_name || r.source_id;
    radioText.textContent = r.status === 'open' && name ? String(name) : r.status;
    const lines = [RADIO_TITLES[r.status]];
    if (r.source_name) {
        lines.push(`source: ${r.source_name}`);
    }
    if (r.source_id && r.source_id !== r.source_name) {
        lines.push(`id: ${r.source_id}`);
    }
    if (r.error) {
        lines.push(r.error);
    }
    radioIndicator.title = lines.join('\n');

    const failed = r.status === 'error';
    radioBanner.hidden = !failed;
    if (failed) {
        radioBannerText.textContent = r.error || 'the radio did not open';
        radioRetry.disabled = false;
        // the same failure is not shown a second time in the error bar
        if (sameFailure(errorText.textContent, r.error)) {
            errorBar.hidden = true;
        }
    }
}

function sameFailure(a, b) {
    if (!a || !b) {
        return false;
    }
    const x = a.trim();
    const y = b.trim();
    return x === y || x.includes(y) || y.includes(x);
}

radioRetry.addEventListener('click', () => {
    // disabled until the next state message, which follows the retry
    radioRetry.disabled = true;
    send({ type: 'reopen' });
});

function showError(msg) {
    console.error('Server error:', msg.message);
    errorText.textContent = msg.message;
    errorBar.hidden = !radioBanner.hidden && sameFailure(msg.message, radioBannerText.textContent);
    const tab = COMMAND_TAB[msg.command];
    if (tab && tab !== currentTab()) {
        document.querySelector(`.tab[data-tab="${tab}"]`).classList.add('has-error');
    }
}

errorBar.querySelector('.error-close').addEventListener('click', () => {
    errorBar.hidden = true;
});

function setConnectionState(state) {
    statusDot.classList.remove('connecting', 'connected');
    const label = 'browser \u2194 server';
    if (state === 'connecting') {
        statusDot.classList.add('connecting');
        statusButton.title = `${label}: connecting (click to cancel)`;
    } else if (state === 'connected') {
        statusDot.classList.add('connected');
        statusButton.title = `${label}: connected (click to disconnect)`;
    } else {
        statusButton.title = `${label}: disconnected (click to connect)`;
    }
    statusText.textContent = state;
    statusButton.dataset.state = state;
    document.body.dataset.connection = state;
    renderRadio();
    for (const handler of handlers.get('connection') || []) {
        handler(state);
    }
}

function connect() {
    userDisconnected = false;
    setConnectionState('connecting');
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${protocol}//${window.location.host}/ws`);
    // the default 'blob' would make the read of a binary message asynchronous
    ws.binaryType = 'arraybuffer';

    ws.onopen = () => {
        setConnectionState('connected');
        send({ type: 'get_state' });
    };
    ws.onclose = () => {
        setConnectionState('disconnected');
        if (!userDisconnected) {
            setTimeout(connect, 2000);
        }
    };
    ws.onerror = (error) => {
        console.error('WebSocket error:', error);
    };
    ws.onmessage = (event) => {
        let msg;
        try {
            msg = typeof event.data === 'string' ? JSON.parse(event.data) : decodeFrame(event.data);
        } catch (e) {
            console.error('undecodable message', e);
            return;
        }
        dispatch(msg);
    };
}

statusButton.addEventListener('click', () => {
    if (ws && ws.readyState !== WebSocket.CLOSED) {
        userDisconnected = true;
        ws.close();
    } else {
        connect();
    }
});

// %% tabs

export function currentTab() {
    return document.querySelector('.tab.active').dataset.tab;
}

export function selectTab(name) {
    for (const button of document.querySelectorAll('.tab')) {
        button.classList.toggle('active', button.dataset.tab === name);
        if (button.dataset.tab === name) {
            button.classList.remove('has-error');
        }
    }
    for (const panel of document.querySelectorAll('.tab-panel')) {
        panel.hidden = panel.id !== `tab-${name}`;
    }
    for (const listener of tabListeners.get(name) || []) {
        listener();
    }
}

// `callback` runs each time the tab named `name` is shown
export function onTab(name, callback) {
    if (!tabListeners.has(name)) {
        tabListeners.set(name, []);
    }
    tabListeners.get(name).push(callback);
}

for (const button of document.querySelectorAll('.tab')) {
    button.addEventListener('click', () => selectTab(button.dataset.tab));
}

// the color scheme toggle: the choice is stored for the next load, and a
// `themechange` event lets a drawn plot take the colors of the scheme
document.getElementById('theme-toggle').addEventListener('click', () => {
    const root = document.documentElement;
    const theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
    root.dataset.theme = theme;
    try {
        localStorage.setItem('striqt-studio.theme', theme);
    } catch (e) {
        // the choice lasts until the page is reloaded
    }
    window.dispatchEvent(new CustomEvent('themechange', { detail: { theme } }));
});

const app = { send, on, onTab, selectTab, currentTab, latest, connected, radio };

// lets a browser check deliver a message as the server would
window.striqtStudio = { dispatch, latest };

initPreview(app);
initSpec(app);
initRun(app);

connect();
