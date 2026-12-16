"""prose_lint: one accepted and one rejected text per rule, the extraction of items
from Python source, and the selection of the items changed in a git index.
"""

from __future__ import annotations

import subprocess

import prose_lint
import pytest
from prose_lint import ERROR, FLAG, Item


def docstring(text: str, kind: str = 'function', field: str = '') -> Item:
    return Item('x.py', 'f', kind, 1, 1 + text.count('\n'), text, field)


def rules(item: Item, severity: str | None = None, **kws: bool) -> set[str]:
    return {
        f.rule
        for f in prose_lint.lint(item, **kws)
        if severity is None or f.severity == severity
    }


# %% rules that block

REJECTED = {
    'not-written': 'return the gain, which is basically the ratio.',
    'pronoun': 'return the captures whose gain exceeds 3 dB.',
    'abbreviation-comma': 'return the unit, e.g. dBm.',
    'american-spelling': 'return the normalised spectrum.',
    'digits-for-counts': 'return the lags between two ports.',
    'lib-path': 'return the spec that `striqt.analysis.lib.register` stores.',
    'section-header': 'return x.\n\n    Arguments:\n        x: the array\n',
    'entry-semicolons': (
        'return x.\n\n    Args:\n        x: the array; None for zeros; inf for ones\n'
    ),
    'summary-period': 'return the gain\n\n    The gain is in dB.\n',
    'returns-sentences': (
        'return x.\n\n    Returns:\n        the gain in dB. The array namespace follows `x`.\n'
    ),
    'summary-imperative': 'returns the gain (in dB) of `x`.',
    'summary-article': 'the gain of the first port.',
    'opens-on-no': 'return x. No window is cached for an odd `nfft`.',
    'of-run': 'return the unit of the magnitude of the IQ of the source.',
    'ends-on-alone': 'return x. The gate is set by the PSS correlator alone.',
}
ACCEPTED = (
    'return the gain (in dB) between 2 ports, e.g., the first 2.\n\n'
    '    Args:\n        x: the array, shape (port, sample); None for zeros\n\n'
    '    Returns:\n        the normalized gain in the namespace of `x`\n'
)


@pytest.mark.parametrize('rule', list(REJECTED), ids=list(REJECTED))
def test_error_rule_rejects(rule):
    assert rule in rules(docstring(REJECTED[rule]), ERROR)


def test_the_rules_exempt_from_the_tree_scan_are_error_rules():
    blocked = {
        rule
        for text, kind in [(t, 'function') for t in REJECTED.values()]
        + [('the buffer, which `prod` is not', 'comment')]
        for rule in rules(docstring(text, kind), ERROR)
    }
    assert prose_lint.CHANGED_PROSE_ONLY <= blocked


def test_accepted_docstring_has_no_finding():
    assert rules(docstring(ACCEPTED)) == set()


def test_lib_path_is_allowed_under_a_lib_directory():
    assert 'lib-path' not in rules(docstring(REJECTED['lib-path']), public=False)


def test_backticked_quoted_and_doctest_text_is_not_scanned():
    text = 'return `our` value of ``now`` or "whose".\n\n    >>> we = 1  # now\n'
    assert rules(docstring(text)) == set()


@pytest.mark.parametrize(
    ('field', 'text', 'restates'),
    [
        ('bin_count: int', 'the bin count', True),
        ('bin_count: int', 'detector bins across the capture', False),
        ('name: str', 'the `__name__` of the factory', False),
    ],
)
def test_attribute_docstring_that_restates_the_field(field, text, restates):
    found = rules(docstring(text, 'attribute', field), ERROR)
    assert ('restates-field' in found) is restates


def test_a_coordinate_docstring_is_exempt_from_the_summary_rules():
    text = 'baseband frequencies of the bins\n\n    Returns:\n        Hz\n'
    assert rules(docstring(text, 'coordinate'), ERROR) == set()


@pytest.mark.parametrize(
    ('text', 'blocked'),
    [
        ('the FFT requires a C-contiguous buffer, which `prod` is not', True),
        ('the overloads state which of the 2 factory types is selected', False),
    ],
    ids=['relative', 'which-of'],
)
def test_which_in_a_comment(text, blocked):
    found = rules(docstring(text, 'comment'), ERROR)
    assert ('which-in-comment' in found) is blocked


@pytest.mark.parametrize(
    'text',
    [
        'return x. The capture has no `burst` field.',
        'return x. The cache holds no more than 4 entries.',
        'return x. None selects no maximum.',
    ],
    ids=['has', 'bound', 'selects'],
)
def test_no_on_object_skips_absence_and_bounds(text):
    assert 'no-on-object' not in rules(docstring(text))


# %% rules that require a reviewer verdict

FLAGGED = {
    'ends-on-preposition': 'return the grid that the figure is drawn on, by.',
    'semicolon-conjunction': 'return x; and the lag is in s.',
    'semicolons': 'return x; the lag is in s; the gain is in dB.',
    'soft-word': 'return x. The caller should copy the array.',
    'bare-key': 'return x, or None to omit the attr.',
    'summary-capital': 'Return the gain.',
    'trailing-which': 'return x. The lag is rounded, which removes the offset.',
    'no-on-object': 'return x. The sweep opens no sink.',
    'entry-clauses': (
        'return x.\n\n    Args:\n        x: the array; None for zeros, and the '
        'dtype is float32\n'
    ),
    'join-and': 'return x. The key names a field, and the lookup maps each value.',
}


@pytest.mark.parametrize('rule', list(FLAGGED), ids=list(FLAGGED))
def test_flag_rule_flags(rule):
    assert rule in rules(docstring(FLAGGED[rule]), FLAG)


def test_flags_do_not_block():
    for text in FLAGGED.values():
        assert rules(docstring(text), ERROR) == set()


@pytest.mark.parametrize(
    ('text', 'kind'),
    [
        (FLAGGED['entry-clauses'], 'function'),
        ('return x. The gain, the lag, and the phase are returned.', 'function'),
        (
            'return x. The noise is estimated at each port, and is subtracted.',
            'function',
        ),
        (
            'return x.\n\n    - the key names a field, and the lookup is a dict\n',
            'function',
        ),
        ('the key of the field, and the lookup is a dict', 'attribute'),
        (
            'return x. A remap has 2 parts: the key is a str, and the lookup is a dict.',
            'function',
        ),
    ],
    ids=['entry', 'series', 'shared-subject', 'list-item', 'attribute', 'colon'],
)
def test_join_and_skips_slots_series_and_named_members(text, kind):
    assert 'join-and' not in rules(docstring(text, kind))


# the `units` entry of `striqt.analysis.register.coordinates` rejected by the owner
# on 2026-12-08. No rule with severity ERROR matches the entry, so the entry reaches
# the reviewer with one flag.
UNITS_ENTRY = (
    'register x.\n\n    Args:\n'
    '        units: the units of the values, stored as the `units` attr, or None to\n'
    '            omit the attr; a power form (`striqt.waveform.units.DB_POWER`,\n'
    '            `POWER`, or `AMPLITUDE`) is resolved into the `power_units` of the\n'
    '            acquisition when the output is built\n'
)


def test_the_rejected_units_entry_is_flagged_and_not_blocked():
    assert rules(docstring(UNITS_ENTRY), ERROR) == set()
    assert rules(docstring(UNITS_ENTRY), FLAG) == {'bare-key'}


# %% commit messages


@pytest.mark.parametrize(
    ('message', 'rule'),
    [
        ('Add the gate.', 'message-summary'),
        ('fix: add the gate', 'message-summary'),
        ('Cleanup', 'message-summary'),
        ('Add ' + 'x' * 80, 'message-summary'),
        ('Add the gate\n\nThe hook now blocks a commit.', 'message-words'),
        ('Add the gate\n\nThis commit adds a hook.', 'message-words'),
    ],
)
def test_message_rule_rejects(message, rule):
    assert rule in {f.rule for f in prose_lint.lint_message(message)}


def test_message_trailers_are_not_scanned():
    message = (
        'Wait for the source backend before the sink reads its power units\n\n'
        '`lookup.power_units` waits on the id slot.\n\n'
        'Co-Authored-By: Now Also <now@example.com>\n'
    )
    assert prose_lint.lint_message(message) == []


# %% iter_items

SOURCE = '''"""module summary."""
import dataclasses

# a comment of
# 2 lines
x = 1  # trailing


@dataclasses.dataclass
class Record:
    """a record."""

    name: str
    """the name"""
    count: int = 0


if x:

    def nested():
        """return x."""

        def inner():
            """return 1."""
            return 1  # noqa: RET504

        return inner
'''


def test_iter_items_lists_every_docstring_and_comment_block():
    items = {(i.qualname, i.kind): i for i in prose_lint.iter_items(SOURCE, 'm.py')}
    assert set(items) == {
        ('<module>', 'module'),
        ('Record', 'class'),
        ('Record.name', 'attribute'),
        ('nested', 'function'),
        ('nested.inner', 'function'),
        ('comment:4', 'comment'),
        ('comment:6', 'comment'),
    }
    assert items['comment:4', 'comment'].text == 'a comment of\n2 lines'
    assert (items['comment:4', 'comment'].start, items['comment:4', 'comment'].end) == (
        4,
        5,
    )
    assert items['Record.name', 'attribute'].field.strip() == 'name: str'


def test_iter_paragraphs_skips_fences_and_tables():
    text = 'First paragraph\nwraps.\n\n```\ncode now\n```\n\n| a | b |\n\n- item 1\n- item 2\n'
    found = [i.text for i in prose_lint.iter_paragraphs(text, 'x.md')]
    assert found == ['First paragraph\nwraps.', '- item 1', '- item 2']


# %% changed_items


def git(repo, *args):
    subprocess.run(
        ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, 'init', '-q')
    (tmp_path / 'kept.py').write_text('def f():\n    """return 1."""\n    return 1\n')
    (tmp_path / 'gone.py').write_text('def g():\n    """return 2."""\n')
    (tmp_path / 'moved.py').write_text('def h():\n    """return 3."""\n    return 3\n')
    (tmp_path / 'notes.txt').write_text('we now\n')
    git(tmp_path, 'add', '-A')
    git(tmp_path, 'commit', '-q', '-m', 'Add the files')
    return tmp_path


def test_changed_items_are_those_of_the_index_with_a_changed_line(repo):
    (repo / 'kept.py').write_text(
        'def f():\n    """return 1."""\n    return 1\n\n\n'
        'def k():\n    """return 4."""\n    return 4  # a comment\n'
    )
    (repo / 'new.py').write_text('"""a module."""\n')
    (repo / 'notes.txt').write_text('we now also\n')
    (repo / 'unstaged.py').write_text('"""not staged."""\n')
    git(repo, 'rm', '-q', 'gone.py')
    git(repo, 'mv', 'moved.py', 'renamed.py')
    git(repo, 'add', 'kept.py', 'new.py', 'notes.txt')

    found = {(i.path, i.qualname) for i in prose_lint.changed_items(cwd=str(repo))}
    assert found == {('kept.py', 'k'), ('kept.py', 'comment:8'), ('new.py', '<module>')}


def test_changed_items_skip_docs_and_markdown_files(repo):
    for name in ('docs/agents', 'tests'):
        (repo / name).mkdir(parents=True)
    (repo / 'docs' / 'agents' / 'page.md').write_text('A paragraph.\n')
    (repo / 'docs' / 'gen.py').write_text('"""a module."""\n')
    (repo / 'AGENTS.md').write_text('A paragraph.\n')
    (repo / 'tests' / 'AGENTS.md').write_text('A paragraph.\n')
    (repo / 'tests' / 'xfail-audit.md').write_text('A paragraph.\n')
    git(repo, 'add', '-A')

    found = {i.path for i in prose_lint.changed_items(cwd=str(repo))}
    assert found == set()


def test_changed_items_skip_an_item_moved_with_the_same_sentences(repo):
    (repo / 'kept.py').write_text('def f():\n    """return 1."""\n    return 1\n')
    (repo / 'other.py').write_text(
        'class C:\n    def g(self):\n        """return 2."""\n\n'
        '    def n(self):\n        """return 5."""\n'
    )
    git(repo, 'rm', '-q', 'gone.py')
    git(repo, 'add', 'other.py')

    found = {(i.path, i.qualname) for i in prose_lint.changed_items(cwd=str(repo))}
    assert found == {('other.py', 'C.n')}


def test_changed_items_raises_on_a_staged_syntax_error(repo):
    (repo / 'kept.py').write_text('def f(:\n')
    git(repo, 'add', 'kept.py')
    with pytest.raises(SyntaxError):
        prose_lint.changed_items(cwd=str(repo))
