from __future__ import annotations as __

import typing

from pydantic.fields import FieldInfo

import striqt.waveform as sw

from .helpers import (
    PER_PORT,
    field_types,
    is_union_origin,
    meta_constraints,
    meta_extra,
)
from .structs import SpecBase


def format_type_hint(hint) -> str:
    """return the display string of a type hint, without module paths."""
    # 1. Base cases: None, Any, and Ellipsis
    if hint is None or hint is type(None):
        return 'None'
    if hint is typing.Any:
        return 'Any'
    if hint is Ellipsis:
        return '...'

    origin = typing.get_origin(hint)
    args = typing.get_args(hint)

    if origin:
        if is_union_origin(origin):
            return ' | '.join(format_type_hint(a) for a in args)

        # literals
        if origin is typing.Literal:
            return f'Literal[{", ".join(repr(a) for a in args)}]'

        origin_name = getattr(origin, '__name__', str(origin)).replace('typing.', '')

        # Recurse through the arguments
        if args:
            formatted_args = ', '.join(format_type_hint(a) for a in args)
            return f'{origin_name}[{formatted_args}]'

        return origin_name

    # standard classes and built-ins (e.g., int, str, MyStruct)
    if hasattr(hint, '__name__'):
        return hint.__name__

    return str(hint).replace('typing.', '')


def clean_type_string(type_str):
    """rewrite ``Literal[`` as ``one of [`` in a type string."""
    import re

    type_str = re.sub(r'\bLiteral\[', 'one of [', type_str)

    # # 2. Remap nested module paths to top-level paths
    # for old_path, new_path in MODULE_REMAPS.items():
    #     type_str = type_str.replace(old_path, new_path)

    return type_str


def parse_type_and_meta(hint):
    """split a type hint into the un-annotated hint and its `Meta` objects.

    The returned hint is rebuilt from the type arguments of `hint`, each without
    its `Annotated` wrapper, at every depth. A `Literal`
    hint is returned unchanged with an empty list. A type argument is kept unchanged
    when the argument is not a type hint, e.g., the parameter list of a
    `Callable`. A hint that cannot be rebuilt from the type arguments is returned
    unchanged, with the `Meta` objects of the type arguments in the list.

    Returns:
        a ``(hint, metas)`` tuple of the hint without `Annotated` wrappers and the
        list of `Meta` objects from those wrappers
    """

    origin = typing.get_origin(hint)
    args = typing.get_args(hint)

    if origin is typing.Annotated:
        clean_base, metas = parse_type_and_meta(args[0])
        own = [m for m in args[1:] if isinstance(m, FieldInfo) and m is not PER_PORT]
        return clean_base, own + metas

    if origin is typing.Literal:
        return hint, []

    if args:
        cleaned_args = []
        all_metas = []

        for arg in args:
            if arg is Ellipsis:
                cleaned_args.append(Ellipsis)
            else:
                clean_arg, metas = parse_type_and_meta(arg)
                cleaned_args.append(clean_arg)
                all_metas.extend(metas)

        try:
            if is_union_origin(origin):
                clean_type = typing.Union[tuple(cleaned_args)]
            else:
                clean_type = origin[tuple(cleaned_args)]
        except Exception:
            clean_type = hint

        return clean_type, all_metas

    return hint, []


@sw.util.lru_cache(maxsize=None)
def describe_spec_fields(obj: type) -> tuple[dict[str, str], dict[str, str]]:
    """return the ``(descriptions, types)`` dicts of the fields of `obj`, keyed by name.

    A description is the first `Meta.description` of the field, followed by the
    constraints and units in parentheses. A type is the display string of the field
    annotation. Both dicts are empty when `obj` is not a spec class.
    The return value is cached for each `obj`.
    """
    descriptions: dict[str, str] = {}
    types: dict[str, str] = {}

    if not issubclass(obj, SpecBase):
        return {}, {}
    hints = field_types(obj)

    symbols = {
        'gt': '> {}',
        'ge': '>= {}',
        'lt': '< {}',
        'le': '<= {}',
        'multiple_of': 'multiple of {}',
        'min_length': 'min_length={}',
        'max_length': 'max_length={}',
        'pattern': "pattern='{}'",
    }

    for field_name, field_type in hints.items():
        clean_type, metas = parse_type_and_meta(field_type)

        description = ''
        constraints = []

        for meta in metas:
            if meta.description and not description:
                description = meta.description

            found = meta_constraints(meta)
            for key, text in symbols.items():
                if key in found:
                    constraints.append(text.format(found[key]))

            units = meta_extra(meta).get('units')
            if units is not None:
                constraints.append(f'units: {units}')

        # a field alias nested in another `Annotated` repeats its `Meta`
        constraints = list(dict.fromkeys(constraints))

        if constraints:
            constraint_str = f' *(Constraints: {", ".join(constraints)})*'
            if description:
                description += constraint_str
            else:
                description = constraint_str.strip()

        raw_type_str = format_type_hint(clean_type)
        final_type_str = clean_type_string(raw_type_str)

        descriptions[field_name] = description
        types[field_name] = final_type_str

    return descriptions, types


def struct_args_docstring(
    obj,
    indent_spaces: int = 4,
    extra_prepend: dict[str, str] | None = None,
    extra_append: dict[str, str] | None = None,
    extra_types: dict[str, str] | None = None,
) -> str:
    """return the ``Args:`` entries of a Google-style docstring for the fields of `obj`.

    Args:
        obj: a spec class or instance
        indent_spaces: indentation of each entry, in spaces
        extra_prepend: descriptions of entries placed before the fields, keyed by name
        extra_append: descriptions of entries placed after the fields, keyed by name
        extra_types: type strings that replace the formatted field types, keyed by name

    Returns:
        the entries, one per name, separated by blank lines; an empty string when
        there are no entries
    """
    if not isinstance(obj, type):
        obj = type(obj)
        return struct_args_docstring(**locals())
    descriptions, types = describe_spec_fields(obj)
    descriptions = (extra_prepend or {}) | descriptions | (extra_append or {})
    types = types | (extra_types or {})

    if not descriptions and not types:
        return ''

    lines = []
    base_indent = ' ' * indent_spaces

    # both dicts have the field names as keys, so only the `extra_*` names can differ
    for field_name in descriptions:
        type_str = types.get(field_name, 'Any')
        desc = descriptions.get(field_name, '')

        if desc:
            # Google style: param_name (type): description
            lines.append(f'{base_indent}{field_name} ({type_str}): {desc}')
        else:
            # Fallback if there is no description provided
            lines.append(f'{base_indent}{field_name} ({type_str}):')

    return '\n\n'.join(lines)
