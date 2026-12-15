import json
import typing

import click

if typing.TYPE_CHECKING:
    from pathlib import Path


@click.command()
@click.argument('path', type=click.Path(exists=True, dir_okay=False))
@click.option(
    '--yaml/',
    '-y',
    is_flag=True,
    show_default=True,
    default=False,
    help='output a flattened yaml file instead of json',
)
def cli(path, yaml: bool):
    """convert the sweep specification at PATH between YAML and JSON.

    PATH is a YAML (`.yaml`, `.yml`) or JSON (`.json`) sweep specification. The
    output is written beside PATH with the suffix `.json`, or `.yaml` with
    `--yaml`; a YAML input written as YAML takes the stem suffix `-flat`.
    """
    out_path = run(path, yaml)
    print(f'wrote "{out_path!s}"')


def run(path: str, yaml: bool) -> 'Path':
    """write the spec at `path` beside the file as json, or as yaml with `yaml`.

    Returns:
        the written path

    Raises:
        click.ClickException: if the suffix of `path` is none of ``.yaml``, ``.yml``,
            or ``.json``
    """
    from pathlib import Path

    import striqt.sensor as ss

    try:
        spec = ss.read_spec(path)
    except ValueError as ex:
        raise click.ClickException(str(ex)) from ex

    if yaml:
        out_path = Path(path).with_suffix('.yaml')
        if out_path == Path(path):
            out_path = out_path.with_stem(out_path.stem + '-flat')
        import yaml as pyyaml

        tree = spec.to_dict(unfreeze=True)
        with open(out_path, 'w') as stream:
            pyyaml.safe_dump(tree, stream, sort_keys=False, allow_unicode=True)
    else:
        out_path = Path(path).with_suffix('.json')
        d = spec.to_dict(unfreeze=True, allow_tuple_keys=False)
        with open(out_path, 'w') as stream:
            stream.write(_custom_indent(d))

    return out_path


def _custom_indent(obj, indent_level=2, current_indent=0):
    space = ' ' * indent_level

    if isinstance(obj, dict):
        if not obj:
            return '{}'
        items = []
        for k, v in obj.items():
            formatted_val = _custom_indent(
                v, indent_level, current_indent + indent_level
            )
            items.append(
                f'{space * (current_indent + indent_level)}{json.dumps(k)}: {formatted_val.lstrip()}'
            )
        return '{\n' + ',\n'.join(items) + f'\n{space * current_indent}}}'

    elif isinstance(obj, list):
        if not obj:
            return '[]'
        items = [_custom_indent(v, indent_level, current_indent) for v in obj]
        return '[' + ', '.join(items) + ']'

    else:
        return json.dumps(obj)


if __name__ == '__main__':
    cli()
