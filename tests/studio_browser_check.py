"""check the striqt-studio page in headless Google Chrome.

The script serves a copy of ``tests/sensor/sweeps/synthetic.yaml`` on 127.0.0.1,
opens the page, and checks the websocket handshake, the plot frames, and the drawn
plots. Run it as ``pixi run -e browser python tests/studio_browser_check.py``.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'tests' / 'sensor'))
sys.path.insert(0, str(REPO / 'tests'))

STATUS = """() => ({
    server: document.getElementById('status-button').dataset.state,
    radio: document.getElementById('radio-indicator').dataset.status,
    theme: document.documentElement.dataset.theme,
})"""
PLOT_DRAWN = """() => {
    const gd = document.getElementById('plot-container');
    return !!(gd && gd.data && gd.data.length && gd._fullLayout);
}"""

TRACE_TYPE_IS = """(kinds) => {
    const gd = document.getElementById('plot-container');
    return !!(gd && gd.data && gd.data.length && kinds.includes(gd.data[0].type));
}"""

DESCRIBE_PLOT = """() => {
    const gd = document.getElementById('plot-container');
    const kind = (v) => (v === undefined || v === null ? null : v.constructor.name);
    return gd.data.map((trace, i) => {
        const full = gd._fullData[i];
        return {
            type: trace.type,
            sentX: kind(trace.x && trace.x.bdata),
            sentY: kind(trace.y && trace.y.bdata),
            sentZ: kind(trace.z && trace.z.bdata),
            x: kind(full.x),
            y: kind(full.y),
            z: kind(full.z),
            zRow: Array.isArray(full.z) ? kind(full.z[0]) : null,
            zShape: Array.isArray(full.z) ? [full.z.length, full.z[0].length] : null,
            zFirstRow: Array.isArray(full.z) ? Array.from(full.z[0]) : null,
        };
    });
}"""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def wait_for_port(port: int, server: subprocess.Popen, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f'striqt-studio exited with code {server.returncode}')
        try:
            socket.create_connection(('127.0.0.1', port), timeout=0.2).close()
        except OSError:
            time.sleep(0.1)
        else:
            return
    raise TimeoutError(f'striqt-studio did not listen on port {port}')


class Checks:
    """a counter of the failed checks."""

    def __init__(self) -> None:
        self.failed = 0

    def check(self, passed: bool, label: str, detail: Any = '') -> bool:
        self.failed += not passed
        print(f'{"PASS" if passed else "FAIL"}  {label}  {detail}'.rstrip())
        return passed


def spec_rows(node: Any) -> list[dict[str, Any]]:
    """return the typed array specs under `node`, in document order."""
    found = []
    for value in node if isinstance(node, list) else node.values():
        if isinstance(value, dict) and 'dtype' in value and 'bdata' in value:
            found.append(value)
        elif isinstance(value, (dict, list)):
            found += spec_rows(value)
    return found


def main() -> int:
    import numpy as np
    from playwright.sync_api import sync_playwright
    from studio_helpers import decode_frame

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--keep', action='store_true', help='keep the work directory')
    args = parser.parse_args()

    tmp = tempfile.mkdtemp(prefix='studio-browser-', dir=os.environ.get('TMPDIR'))
    work = Path(tmp)
    shutil.copytree(
        REPO / 'tests' / 'sensor' / 'sweeps',
        work / 'sweeps',
        ignore=shutil.ignore_patterns('__pycache__', 'outputs'),
    )
    port = free_port()
    url = f'http://127.0.0.1:{port}/'
    env = {
        **os.environ,
        'STRIQT_CACHE_DIR': str(work / 'cache'),
        'MPLCONFIGDIR': str(work / 'mpl'),
        # Chrome creates its singleton socket under `MAC_CHROMIUM_TMPDIR`. The
        # default directory is not writable in the Claude Code sandbox.
        'MAC_CHROMIUM_TMPDIR': str(work),
    }
    studio = Path(sys.executable).parent / 'striqt-studio'
    command = [str(studio), str(work / 'sweeps' / 'synthetic.yaml')]
    command += ['--host', '127.0.0.1', '--port', str(port)]
    log = (work / 'server.log').open('w')
    server = subprocess.Popen(command, env=env, cwd=work, stdout=log, stderr=log)

    checks = Checks()
    handshakes: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    console_errors: list[str] = []
    failed_requests: list[str] = []
    try:
        wait_for_port(port, server)
        with sync_playwright() as playwright:
            context = playwright.chromium.launch_persistent_context(
                str(work / 'profile'), channel='chrome', headless=True, env=env
            )
            page = context.new_page()
            page.on('pageerror', lambda error: console_errors.append(str(error)))
            page.on(
                'response',
                lambda r: (
                    failed_requests.append(f'{r.status} {r.url}')
                    if r.status >= 400 and not r.url.endswith('/favicon.ico')
                    else None
                ),
            )
            page.on(
                'console',
                lambda m: (
                    console_errors.append(m.text)
                    if m.type == 'error' and 'Failed to load resource' not in m.text
                    else None
                ),
            )
            cdp = context.new_cdp_session(page)
            cdp.send('Network.enable')
            cdp.on(
                'Network.webSocketWillSendHandshakeRequest',
                lambda event: handshakes.append({'request': event['request']}),
            )
            cdp.on(
                'Network.webSocketHandshakeResponseReceived',
                lambda event: handshakes.append({'response': event['response']}),
            )
            cdp.on(
                'Network.webSocketFrameReceived',
                lambda event: frames.append(event['response']),
            )

            page.goto(url)
            page.wait_for_function(PLOT_DRAWN, timeout=90_000)

            def header(kind: str, name: str) -> str | None:
                for entry in handshakes:
                    headers = entry.get(kind, {}).get('headers', {})
                    for key, value in headers.items():
                        if key.lower() == name:
                            return value
                return None

            offered = header('request', 'sec-websocket-extensions')
            accepted = header('response', 'sec-websocket-extensions')
            checks.check(
                bool(offered) and 'permessage-deflate' in offered,
                'Chrome offers permessage-deflate',
                offered,
            )
            checks.check(accepted is None, 'the server accepts no extension', accepted)

            # pause the preview, so the last plot frame is the frame on the page
            page.click('#pause-button')
            count = -1
            while count != len(frames):
                count = len(frames)
                page.wait_for_timeout(1500)

            binary = [f for f in frames if f['opcode'] == 2]
            text = [json.loads(f['payloadData']) for f in frames if f['opcode'] == 1]
            text_plots = [m for m in text if m.get('type') == 'plot_data']
            checks.check(len(binary) > 0, 'plot frames are binary', len(binary))
            checks.check(not text_plots, 'no plot frame is text', len(text_plots))

            plot = page.evaluate(DESCRIBE_PLOT)
            heat = plot[0]
            checks.check(heat['type'] == 'heatmap', 'the first trace is a heatmap')
            checks.check(
                heat['sentZ'] == 'ArrayBuffer',
                'the page gives plotly.js an ArrayBuffer for z',
                heat['sentZ'],
            )
            checks.check(
                heat['z'] == 'Array' and heat['zRow'] == 'Float32Array',
                'plotly.js reads z as an Array of Float32Array rows',
                (heat['z'], heat['zRow']),
            )
            checks.check(
                page.locator('#plot-container .main-svg').count() > 0,
                'plotly drew the figure',
            )
            if binary:
                payload = base64.b64decode(binary[-1]['payloadData'])
                wire = spec_rows(
                    decode_frame(payload, widen=False)['data'][0]['data'][0]
                )
                dtypes = [s['dtype'] for s in wire if 'shape' in s]
                checks.check(dtypes == ['f2'], 'z is sent as 16-bit floats', dtypes)
                message = decode_frame(payload)
                specs = spec_rows(message['data'][0]['data'][0])
                sent = next(s for s in specs if 'shape' in s)
                shape = [int(n) for n in sent['shape'].split(',')]
                rows = np.frombuffer(sent['bdata'], dtype='<f4').reshape(shape)
                checks.check(heat['zShape'] == shape, 'z has the shape sent', shape)
                drawn = np.array(heat['zFirstRow'], dtype='float32')
                checks.check(
                    np.array_equal(drawn, rows[0], equal_nan=True),
                    'the first z row equals the bytes sent',
                )
            page.screenshot(path=str(work / 'heatmap.png'))

            # the second click on the pause button resumes the preview
            options = page.eval_on_selector_all(
                '#variable-select option', 'nodes => nodes.map(n => n.value)'
            )
            lines = [v for v in options if 'spectrogram' not in v]
            if checks.check(bool(lines), 'the page lists a line variable', options):
                page.click('#pause-button')
                page.select_option('#variable-select', lines[0])
                kinds = ['scattergl', 'scatter']
                page.wait_for_function(TRACE_TYPE_IS, arg=kinds, timeout=90_000)
                line = page.evaluate(DESCRIBE_PLOT)[0]
                checks.check(
                    line['sentY'] == 'ArrayBuffer'
                    and line['y'] in {'Float32Array', 'Float64Array'},
                    f'plotly.js reads y of {lines[0]} as a typed array',
                    (line['type'], line['sentY'], line['x'], line['y']),
                )
                page.screenshot(path=str(work / 'lines.png'))

            status = page.evaluate(STATUS)
            checks.check(
                status['server'] == 'connected',
                'the server indicator shows the websocket',
                status,
            )
            checks.check(
                status['radio'] == 'open',
                'the radio indicator shows the open source',
                status,
            )
            page.click('#theme-toggle')
            page.wait_for_function(PLOT_DRAWN, timeout=30_000)
            toggled = page.evaluate('() => document.documentElement.dataset.theme')
            checks.check(
                toggled != status['theme'],
                'the toggle switches the color scheme',
                toggled,
            )

            checks.check(not console_errors, 'no page error', console_errors[:3])
            checks.check(not failed_requests, 'every request succeeds', failed_requests)
            context.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()

    print(f'work directory: {work}')
    if checks.failed == 0 and not args.keep:
        shutil.copy(work / 'heatmap.png', Path(tmp).parent / 'studio-heatmap.png')
        shutil.copy(work / 'lines.png', Path(tmp).parent / 'studio-lines.png')
        print(f'screenshots: {Path(tmp).parent}/studio-heatmap.png, studio-lines.png')
        shutil.rmtree(work, ignore_errors=True)
    return 1 if checks.failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
