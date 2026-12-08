"""the docstring gate: the whole-tree rules of `prose_lint` over `src/` and
`docs/*.py`, and the structure of the generated measurement docstrings.

The scan imports nothing from `striqt`. The registry tests import
`striqt.analysis` inside each test.
"""

import pathlib
import re

import prose_lint

ROOT = pathlib.Path(__file__).parent.parent
SRC = ROOT / 'src' / 'striqt'

# the rules of `prose_lint` with severity `ERROR` that hold for every docstring and
# comment under `src/` and `docs/*.py`
WHOLE_TREE_RULES = frozenset({
    'not-written',
    'abbreviation-comma',
    'american-spelling',
    'lib-path',
    'restates-field',
})
# the kinds scanned for a personal pronoun or "whose"
PRONOUN_KINDS = frozenset({'module', 'class', 'function', 'coordinate', 'property'})


def scan() -> dict[str, str]:
    """return the rule ids broken by each item, keyed by ``'<relpath>:<line> <qualname>'``."""
    hits: dict[str, str] = {}
    for path in [*sorted(SRC.rglob('*.py')), *sorted((ROOT / 'docs').glob('*.py'))]:
        rel = path.relative_to(ROOT).as_posix()
        in_src = SRC in path.parents
        public = 'lib' not in path.parts
        for item in prose_lint.iter_items(path.read_text(), rel):
            rules = {
                f'{finding.rule} ({finding.text})'
                for finding in prose_lint.lint(item, public=public)
                if finding.rule in WHOLE_TREE_RULES
                or (finding.rule == 'pronoun' and in_src and item.kind in PRONOUN_KINDS)
            }
            if rules:
                hits[f'{rel}:{item.start} {item.qualname}'] = '; '.join(sorted(rules))
    return hits


def test_docstrings_are_clean() -> None:
    hits = scan()
    lines = [f'{k}: {v}' for k, v in sorted(hits.items())]
    assert not hits, 'docstrings and comments that break a prose rule:\n' + '\n'.join(
        lines
    )


# %% spec struct class docstrings

TICKED_NAME = re.compile(r'(?<!`)`([A-Za-z_][\w.]*)`(?!`)')
SECTION = re.compile(
    r'^\s*(Args|Returns|Yields|Raises|Examples|References|Output):\s*$', re.MULTILINE
)


def one_field_sentences(cls: type) -> list[str]:
    """return the sentences of the class docstring of `cls` that name exactly one
    backticked identifier, that identifier being a field of `cls`.

    Only the prose above the first Google section is scanned. A sentence that names
    a second identifier states an interaction and is kept.
    """
    import msgspec

    doc = cls.__doc__ or ''
    match = SECTION.search(doc)
    prose = ' '.join((doc[: match.start()] if match else doc).split())
    fields = {f.name for f in msgspec.structs.fields(cls)}
    hits = []
    for sentence in re.split(r'(?<=[.!?])\s+', prose):
        names = set(TICKED_NAME.findall(sentence))
        if len(names) == 1 and names <= fields:
            hits.append(sentence)
    return hits


def test_spec_class_docstrings_name_no_single_field(subtests) -> None:
    """a sentence of a spec-struct class docstring names 2 identifiers or none; a fact
    about one field belongs in that field's `Meta` description"""
    import sys

    import msgspec

    import striqt.analysis  # noqa: F401
    import striqt.figures  # noqa: F401
    import striqt.sensor  # noqa: F401

    classes = {
        obj
        for name, mod in list(sys.modules.items())
        if name.startswith('striqt.')
        for obj in list(vars(mod).values())
        if isinstance(obj, type)
        and issubclass(obj, msgspec.Struct)
        and obj.__module__ == name
        and vars(obj).get('__doc__')
    }
    for cls in sorted(classes, key=lambda c: f'{c.__module__}.{c.__qualname__}'):
        with subtests.test(msg=f'{cls.__module__}.{cls.__qualname__}'):
            assert one_field_sentences(cls) == []


# %% registry docstrings


def test_registered_long_names_are_sentence_case_titles(subtests) -> None:
    """a title starts with a capital letter or a digit, contains no underscore, and
    has no surrounding whitespace"""
    from striqt.analysis.lib.register import registry

    for info in registry.measurements.values():
        with subtests.test(msg=info.name):
            title = info.attrs['long_name']
            assert '_' not in title
            assert title[0].isupper() or title[0].isdigit()
            assert title == title.strip()


def test_registered_measurement_docstrings_render_the_output_section(subtests) -> None:
    """the docstring of every registered measurement has no unfilled placeholder and
    has an `Output:` section that lists the dtype, every dimension, and every
    coordinate factory, and the prose above the section does not contain "attr" or
    "attrs" as a word"""
    from striqt.analysis.lib import dataarrays
    from striqt.analysis.lib.register import registry

    for info in registry.measurements.values():
        with subtests.test(msg=info.name):
            doc = info.func.__doc__

            assert doc is not None
            assert 'Output:' in doc
            for placeholder in ('{args}', '{dtype}', '{dims}', '{coords}', '{attrs}'):
                assert placeholder not in doc
            assert f'- Array dtype: {info.dtype}' in doc
            dims = ('port',) + dataarrays.measurement_dims(info)
            assert '- Dimensions: ' + ', '.join(f'`{dim}`' for dim in dims) in doc
            for factory in info.coord_factories:
                name = registry.coordinates[factory].name
                assert f'* `{name}` (' in doc
            if not info.coord_factories:
                assert '- Coordinates:' not in doc
            if 'units' in info.attrs:
                assert '* `units`: ' in doc
            if '- Attributes:' in doc:
                assert re.search(r'- Attributes:\s+\* ', doc)
            prose = doc[: doc.index('Output:')]
            assert ' attr ' not in prose and ' attrs ' not in prose


def test_registered_coordinate_factories_have_a_docstring(subtests) -> None:
    """every registered coordinate factory has a docstring, and the first paragraph
    does not start with ``return`` or ``returns``"""
    import inspect

    from striqt.analysis.lib.register import registry

    for factory, info in registry.coordinates.items():
        with subtests.test(msg=info.name):
            doc = inspect.getdoc(factory)

            assert doc, f'{factory.__name__} has no docstring'
            first = doc.split('\n\n', 1)[0]
            assert not first.lower().startswith(('return ', 'returns '))
