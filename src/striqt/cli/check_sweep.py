import typing

import click

from striqt.sensor.lib.compute import cal_lookups


@click.command()
@click.argument('path', type=click.Path(exists=True, dir_okay=False))
def cli(path: str) -> None:
    """report the resources, paths, tolerances, and memory of the sweep at PATH.

    PATH is a YAML or JSON sweep specification. The command opens the source,
    acquires no capture, and writes no store.
    """
    import striqt.analysis as sa

    sa.util.show_messages(sa.util.logging.WARNING)
    run(path)


def run(path: str) -> None:
    """print the report of the sweep in the yaml or json file at `path`.

    Raises:
        click.ClickException: if `read_spec_or_exit` rejects `path`, or if a
            `SpecValidationError` is raised while the resources are opened
    """
    import contextlib
    from pathlib import Path
    from pprint import pformat

    import pandas as pd

    import striqt.sensor as ss
    from striqt.cli._spec import binding_name, read_spec_or_exit
    from striqt.sensor.lib.actions.core import output_path
    from striqt.sensor.lib.resources import resident_bytes_bound

    spec = read_spec_or_exit(path)
    print(f'Opened a bound specification for {binding_name(spec)!r} bindings')

    print('Opening sensor resources...')

    # `open_resources` changes the working directory to the spec directory, so a
    # relative `path` is resolved before the change
    spec_dir = Path(path).resolve().parent

    # with a None sink path, `open_resources` writes no store; the paths printed
    # below come from `spec`
    run_spec = ss.specs.action.null_sink(spec)

    manager = ss.open_resources(run_spec, path, test_only=True)

    with contextlib.ExitStack() as stack:
        try:
            res = stack.enter_context(manager)
        except ss.specs.ValidationError as ex:
            raise click.ClickException(str(ex)) from ex
        assert isinstance(spec.implementation, ss.lib.bindings.BoundImplementation)
        source_id = res['source'].backend.get_id()
        # the resources are opened with a null sink, but the sink path printed below
        # is the path set in the spec file
        spec = ss.specs.action.restore_sink(res['action_spec'], spec)

        print(f'source_id: {source_id!r}')
        for block_name in ('sensor', 'peripherals'):
            block = getattr(spec, block_name, None)
            if block is None:
                continue
            print(f'{block_name}:')
            for field in type(block).model_fields:
                print(f'  {field}: {getattr(block, field)!r}')

        print('\nCalibration info')
        print(80 * '▀')
        if res['calibration'] is None:
            print('Configured for uncalibrated operation')
        else:
            summary = cal_lookups.summarize_calibration(res['calibration'])
            with pd.option_context('display.max_rows', None):
                print(summary.sort_index(axis=1).sort_index(axis=0))

        print('\nPaths')
        print(80 * '▀')
        format_path = res['format_path']
        expanded_paths = {
            'sink.path': spec.sink.path,
            'extensions.import_path': spec.extensions.import_path,
        }
        if isinstance(spec.source, ss.specs.SoapySource):
            expanded_paths['source.calibration'] = spec.source.calibration
        for name, p in expanded_paths.items():
            print(f'{name}:')
            print('  Input: ', repr(p))
            if p is None:
                continue
            if format_path is not None:
                pf = format_path(p)
                print('  Formatted: ', repr(pf))
            else:
                pf = p
            print('  Exists: ', 'yes' if Path(pf).exists() else 'no')
        print('sink output:')
        print('  ', repr(output_path(spec, format_path, root=spec_dir)))

        print('\n\nFormat fields available for use in paths:')
        print(80 * '▀')
        afields = ss.specs.paths.get_path_fields(
            spec,
            source_id=source_id,
            spec_path=path,
            source_name=res['source'].source_name,
            start_time=None if format_path is None else format_path.start_time,
        )
        afields = {f'{{{k}}}': v for k, v in afields.items()}
        afields_repr = pformat(afields, indent=2, sort_dicts=False)
        print(f' {afields_repr[1:-1]}')

        print('\n\nNumerical tolerance (worst case over captures):')
        print(80 * '▀')
        budget = ss.lib.compute.worst_case_tolerances(
            ss.lib.compute.sweep_tolerances(res['sweep_spec'])
        )
        rows = {}
        for name, tol in budget.items():
            off = tol.off_peak_dBc
            rows[name] = {
                ('rtol', ''): tol.rtol,
                (f'On-peak tolerance ({tol.units})', 'rms'): tol.on_peak.rms,
                (f'On-peak tolerance ({tol.units})', 'peak'): tol.on_peak.peak,
                ('Off-peak (dBc)', 'rms'): None if off is None else off.rms,
                ('Off-peak (dBc)', 'peak'): None if off is None else off.peak,
            }
        table = pd.DataFrame.from_dict(rows, orient='index')
        table.columns = pd.MultiIndex.from_tuples(
            typing.cast('typing.Iterable[tuple[str, str]]', table.columns)
        )
        print(table.to_string(float_format='{:.4g}'.format))

        print('\n\nAcquisitions and resident IQ memory:')
        print(80 * '▀')
        sweep_spec = res['sweep_spec']
        count = ss.specs.sequencing.count_acquisitions(sweep_spec)
        bound = resident_bytes_bound(sweep_spec)
        print(f'acquisitions per pass: {count}')
        print(f'resident IQ bound: {bound} bytes ({bound / 1e6:.1f} MB)')


if __name__ == '__main__':
    cli()
