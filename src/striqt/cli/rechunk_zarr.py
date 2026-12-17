#!/usr/bin/env python

from __future__ import annotations

import importlib
from typing import Any

import click


@click.command()
@click.argument('zarr_input', type=click.Path(exists=True, dir_okay=True))
@click.argument('zarr_output', type=click.Path(exists=False), required=False)
@click.option(
    '--chunk-size',
    type=int,
    required=False,
    show_default=True,
    default=100,
    help='size of each chunk (MB)',
)
@click.option(
    '--compression',
    type=click.IntRange(0, 9),
    required=False,
    show_default=True,
    default=1,
    help='compression level (0-9)',
)
def cli(zarr_input: str, zarr_output: str | None, chunk_size, compression):
    """rechunk and recompress the zarr store at ZARR_INPUT into ZARR_OUTPUT.

    ZARR_INPUT is a `.zarr` directory or `.zarr.zip` archive. Without ZARR_OUTPUT,
    the output for a `.zarr` input is written beside ZARR_INPUT with a timestamp
    suffix from the first `start_time` in the data, while the output for a
    `.zarr.zip` input is the `.zarr` directory with the same stem. The command
    fails when the output path exists. A `--compression` level above 1 selects
    blosc zstd at that level.
    """
    import warnings

    warnings.filterwarnings('ignore', message='.*may change without warning.*')
    run(zarr_input, zarr_output, chunk_size, compression)


def run(zarr_input: str, zarr_output: str | None, chunk_size, compression):
    from pathlib import Path

    import striqt.analysis as sa

    path_in = Path(zarr_input)

    # if path_in.name.endswith('.zarr'):
    support_zip = zarr_input.endswith('.zip') or (
        zarr_output is not None and zarr_output.endswith('.zip')
    )

    choose_zarr_pipeline(support_zip)

    data = sa.load(path_in)

    if zarr_output is None:
        if path_in.name.endswith('.zarr'):
            timestamp = generate_timestamp_suffix(data)
            path_out = path_in.with_stem(f'{path_in.stem}_{timestamp}')
        else:
            path_out = path_in.with_suffix('').with_suffix('.zarr')
    else:
        path_out = Path(zarr_output)

    if path_out.exists():
        raise click.ClickException(
            f'file or directory already exists at output {str(path_out)!r}'
        )

    store = sa.open_store(path_out, mode='w')
    print(f'rechunking input into {path_out!s}')

    c: Any
    if compression > 1:
        try:
            # compatibility: zarr v3
            codecs: Any = importlib.import_module('zarr.codecs')
            c = codecs.BloscCodec(cname='zstd', clevel=compression, shuffle='shuffle')
        except (ImportError, AttributeError):
            # compatibility: zarr v2
            import numcodecs

            c = numcodecs.Blosc('zstd', clevel=compression)
    else:
        c = compression

    sa.dump(store, data, chunk_bytes=1_000_000 * chunk_size, compression=c)


def choose_zarr_pipeline(support_zip: bool):
    # `zarr.config` is a zarr 3 attribute, absent from the zarr 2 stubs
    zarr: Any = importlib.import_module('zarr')

    if not support_zip:
        try:
            # compatibility: optional zarrs package
            importlib.import_module('zarrs')
        except ImportError:
            pass
        else:
            zarr.config.set({'codec_pipeline.path': 'zarrs.ZarrsCodecPipeline'})
            return

    try:
        # compatibility: zarr-python >= 3.3 package
        importlib.import_module('zarr.core.codec_pipeline')
    except ImportError:
        pass
    else:
        pipeline = 'zarr.core.codec_pipeline.FusedCodecPipeline'
        zarr.config.set({'codec_pipeline.path': pipeline})
        return


def generate_timestamp_suffix(data) -> str:
    from datetime import datetime

    if 'start_time' not in data.variables or len(data.start_time) == 0:
        raise click.ClickException(
            'the data contained no timestamp to autogenerate an output file'
        )

    ts = float(data['start_time'][0])

    return datetime.fromtimestamp(ts / 1e9).strftime('%Y%m%d-%Hh%Mm%S')


if __name__ == '__main__':
    cli()
