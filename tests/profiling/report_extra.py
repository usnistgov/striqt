#!/usr/bin/env python3
"""Print the stage totals and the device metrics saved beside the stats of each
benchmark.

``pytest-benchmark compare`` reads the ``stats`` of each run. The ``extra_info`` that
the `profiled_benchmark` fixture writes (``stage_s``, ``device_ms``,
``pool_peak_bytes``, ``rss_bytes``) is listed here, one table per results file, with
the machine, the backend versions, and the commit of the run.

Usage:
    python tests/profiling/report_extra.py
    python tests/profiling/report_extra.py tests/profiling/results/<host> -k measurement
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

RESULTS = Path(__file__).parent / 'results'


def load(root: Path) -> Iterator[tuple[Path, dict[str, Any]]]:
    """yield the path and the content of each saved run under `root`, in name order."""
    for path in sorted(root.rglob('[0-9][0-9][0-9][0-9]_*.json')):
        with path.open() as fd:
            yield path, json.load(fd)


def print_run(path: Path, data: dict[str, Any], match: str | None) -> None:
    info, commit = data['machine_info'], data['commit_info']
    dirty = ' dirty' if commit.get('dirty') else ''
    print(f'\n{path}')
    print(
        f'  {info["node"]} {info["machine"]} python {info["python_version"]} '
        f'numpy {info.get("numpy_version")} cupy {info.get("cupy_version")} '
        f'device {info.get("cuda_device")} commit {commit["id"][:8]}{dirty}'
    )
    print(
        f'  {"benchmark":<52} {"host ms":>9} {"device ms":>9} '
        f'{"pool MB":>8} {"RSS MB":>7}'
    )
    for bench in data['benchmarks']:
        if match and match not in bench['name']:
            continue
        extra = bench.get('extra_info', {})
        print(
            f'  {bench["name"]:<52} {bench["stats"]["median"] * 1e3:9.2f} '
            f'{extra.get("device_ms", math.nan):9.2f} '
            f'{extra.get("pool_peak_bytes", 0) / 2**20:8.0f} '
            f'{extra.get("rss_bytes", 0) / 2**20:7.0f}'
        )
        for name, seconds in extra.get('stage_s', {}).items():
            print(f'    {name:<50} {seconds * 1e3:9.2f}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('root', nargs='?', type=Path, default=RESULTS)
    parser.add_argument(
        '-k', dest='match', help='list only benchmark names containing this'
    )
    args = parser.parse_args()
    for path, data in load(args.root):
        print_run(path.relative_to(args.root), data, args.match)


if __name__ == '__main__':
    main()
