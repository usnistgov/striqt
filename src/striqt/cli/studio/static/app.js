// the page shell: the websocket client, the message router, the tab bar, and the
// error bar.
//
// A text message from the server is JSON, and a binary message is JSON with its
// arrays as bytes (frames.js). Messages are dispatched by `type` to the handlers that
// the tab modules register with `on(type, handler)`. The latest `state`, `schema`, and
// `spec` messages are kept in `latest` so a tab opened later can render them. Every
// `error` message is shown in the error bar; one that names the refused `command`
// marks the tab of that command until the tab is shown.

import { decodeFrame } from './frames.js';
import { init as initPreview } from './preview.js';
import { init as initSpec } from './spec.js';
import { init as initRun } from './run.js';

const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');
const statusButton = document.getElementById('status-button');
const modeBadge = document.getElementById('mode-badge');
const headerTitle = document.getElementById('header-title');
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
        headerTitle.textContent = '\u{1F4E1} ' + msg.spec_filename;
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

function showError(msg) {
    console.error('Server error:', msg.message);
    errorText.textContent = msg.message;
    errorBar.hidden = false;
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
    if (state === 'connecting') {
        statusDot.classList.add('connecting');
        statusText.textContent = 'Connecting...';
        statusButton.title = 'cancel';
    } else if (state === 'connected') {
        statusDot.classList.add('connected');
        statusText.textContent = 'Connected';
        statusButton.title = 'disconnect';
    } else {
        statusText.textContent = 'Disconnected';
        statusButton.title = 'connect';
    }
    document.body.dataset.connection = state;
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

const app = { send, on, onTab, selectTab, currentTab, latest, connected };
initPreview(app);
initSpec(app);
initRun(app);

connect();
