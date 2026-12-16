"""deterministic checks of docstrings and comments against the prose rules of AGENTS.md.

The module imports only the standard library.
"""

from __future__ import annotations

import ast
import dataclasses
import io
import pathlib
import re
import subprocess
import tokenize
from collections.abc import Iterator

ERROR = 'error'
FLAG = 'flag'
# rules with severity `ERROR` that `tests/test_docstrings.py` does not apply to the
# tree: 48 items under `src/` matched these rules when the rules were promoted from
# `FLAG` (2026-12-16), and each rule leaves this set when `src/` has no match for it
CHANGED_PROSE_ONLY = frozenset([
    'summary-article',
    'of-run',
    'ends-on-alone',
    'opens-on-no',
    'which-in-comment',
])

UNGATED_PREFIXES = ('docs/',)


@dataclasses.dataclass(frozen=True)
class Item:
    path: str
    qualname: str
    kind: str
    """``'module'``, ``'class'``, ``'function'``, ``'coordinate'``, ``'property'``,
    ``'attribute'``, ``'comment'``, ``'paragraph'``, or ``'message'``"""
    start: int
    """first line of the text in the file, from 1"""
    end: int
    text: str
    field: str = ''
    """for an attribute docstring, the field name and annotation source"""


@dataclasses.dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    """`ERROR` blocks a commit; `FLAG` requires a verdict from the reviewer"""
    text: str
    """the matched sentence or phrase"""


# %% extraction

_SKIPPED_COMMENT = re.compile(r'#\s*(noqa|ty:|type:|isort:|%%|pragma|!)')


def _docstring_node(node: ast.AST) -> ast.Expr | None:
    body = getattr(node, 'body', None)
    if body and _is_string_expr(body[0]):
        return body[0]
    return None


def _is_string_expr(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _function_kind(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    names = {ast.unparse(d).split('(')[0].split('.')[-1] for d in node.decorator_list}
    if 'coordinates' in names:
        return 'coordinate'
    if names & {'property', 'cached_property', 'setter'}:
        return 'property'
    return 'function'


def iter_items(source: str, path: str) -> Iterator[Item]:
    """yield each docstring, attribute docstring, and comment block of `source`.

    Consecutive comment lines at one column are one block. Directive comments
    (``# noqa``, ``# ty:``, ``# type:``, ``# isort:``, ``# %%``, ``# pragma``) are
    skipped.

    Raises:
        SyntaxError: when `source` does not parse
    """
    tree = ast.parse(source)

    def item(qualname: str, kind: str, node: ast.AST, field: str = '') -> Item:
        text = getattr(getattr(node, 'value', None), 'value', '')
        start = getattr(node, 'lineno', 1)
        end = getattr(node, 'end_lineno', None) or start
        return Item(path, qualname, kind, start, end, text, field)

    doc = _docstring_node(tree)
    if doc is not None:
        yield item('<module>', 'module', doc)

    def visit(node: ast.AST, prefix: str) -> Iterator[Item]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qualname = prefix + child.name
                kind = (
                    'class'
                    if isinstance(child, ast.ClassDef)
                    else _function_kind(child)
                )
                doc = _docstring_node(child)
                if doc is not None:
                    yield item(qualname, kind, doc)
                if isinstance(child, ast.ClassDef):
                    for prev, cur in zip(child.body, child.body[1:]):
                        if isinstance(prev, (ast.AnnAssign, ast.Assign)) and (
                            _is_string_expr(cur)
                        ):
                            target = (
                                prev.target
                                if isinstance(prev, ast.AnnAssign)
                                else prev.targets[0]
                            )
                            name = getattr(target, 'id', '')
                            yield item(
                                f'{qualname}.{name}',
                                'attribute',
                                cur,
                                ast.unparse(prev).split('=')[0],
                            )
                yield from visit(child, qualname + '.')
            else:
                yield from visit(child, prefix)

    yield from visit(tree, '')

    block: list[tuple[int, int, str]] = []

    def flush() -> Iterator[Item]:
        if block:
            text = '\n'.join(t for _, _, t in block)
            first, last = block[0][0], block[-1][0]
            yield Item(path, f'comment:{first}', 'comment', first, last, text)
            block.clear()

    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        if _SKIPPED_COMMENT.match(tok.string):
            continue
        line, col = tok.start
        own_line = not tok.line[:col].strip()
        if block and not (
            own_line and block[-1][0] == line - 1 and block[-1][1] == col
        ):
            yield from flush()
        block.append((line, col if own_line else -1, tok.string.lstrip('#').strip()))
    yield from flush()


def iter_paragraphs(source: str, path: str) -> Iterator[Item]:
    """yield each paragraph and list item of the Markdown `source` outside code fences."""
    lines = source.splitlines()
    fenced = False
    start = None
    for i, line in enumerate([*lines, '']):
        if line.lstrip().startswith('```'):
            fenced = not fenced
            line = ''
        blank = fenced or not line.strip() or line.lstrip().startswith('|')
        new_item = re.match(r'\s*([-*]|\d+\.)\s', line) is not None
        if start is not None and (blank or new_item):
            text = '\n'.join(lines[start:i])
            yield Item(path, f'paragraph:{start + 1}', 'paragraph', start + 1, i, text)
            start = None
        if start is None and not blank:
            start = i


def changed_lines(diff: str) -> set[int]:
    """return the line numbers of the new file that the unified `diff` adds or changes."""
    changed: set[int] = set()
    for match in re.finditer(
        r'^@@ -\S+ \+(\d+)(?:,(\d+))? @@', diff, flags=re.MULTILINE
    ):
        first, count = int(match.group(1)), int(match.group(2) or 1)
        changed.update(range(first, first + count))
    return changed


def _git(*args: str, cwd: str | None = None) -> str:
    return subprocess.run(
        ['git', *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def changed_items(
    base: str | None = None,
    cwd: str | None = None,
    *,
    worktree: bool = False,
    head: str = 'HEAD',
) -> list[Item]:
    """return the items with an added or changed line relative to a revision.

    An item with the kind and the sentences of an item in the old version of a file
    in the diff is not returned.

    Args:
        base: a revision, for a comparison of `head` against the merge base of
            `base` and `head`; None selects the comparison of ``HEAD`` against the
            index
        cwd: the root directory of the repository; None selects the current
            directory of the process
        worktree: True selects the comparison of ``HEAD`` against the files on
            disk, and `base` is not read
        head: the revision compared against `base`; not read when `base` is None

    Raises:
        SyntaxError: when the new version of a changed Python file does not parse
        subprocess.CalledProcessError: when a git command fails
    """
    if worktree:
        scope = ['HEAD']
    else:
        scope = ['--cached'] if base is None else [f'{base}...{head}']
    show = ':' if base is None else f'{head}:'
    if base is None or worktree:
        old = 'HEAD'
    else:
        old = _git('merge-base', base, head, cwd=cwd).strip()
    # one diff of the whole tree: a pathspec limited to the new path of a renamed
    # file disables the rename detection of `-M`
    diff = _git('diff', *scope, '-M', '-U0', '--no-color', '--no-ext-diff', cwd=cwd)

    moved = set()
    for path in set(re.findall(r'^--- a/(.+)$', diff, flags=re.MULTILINE)):
        if path.startswith(UNGATED_PREFIXES):
            continue
        if not path.endswith('.py'):
            continue
        try:
            moved |= _signatures(_git('show', f'{old}:{path}', cwd=cwd), path)
        except SyntaxError:
            continue

    items: list[Item] = []
    for section in re.split(r'^diff --git ', diff, flags=re.MULTILINE)[1:]:
        target = re.search(r'^\+\+\+ b/(.+)$', section, flags=re.MULTILINE)
        if target is None:
            continue
        path = target.group(1)
        lines = changed_lines(section)
        if not lines or path.startswith(UNGATED_PREFIXES):
            continue
        if not path.endswith('.py'):
            continue
        if worktree:
            source = pathlib.Path(cwd or '.', path).read_text()
        else:
            source = _git('show', show + path, cwd=cwd)
        items += [
            item
            for item in iter_items(source, path)
            if lines & set(range(item.start, item.end + 1))
            and (item.kind, tuple(sentences(item.text))) not in moved
        ]
    return items


def _signatures(source: str, path: str) -> set[tuple[str, tuple[str, ...]]]:
    found = (
        iter_items(source, path)
        if path.endswith('.py')
        else iter_paragraphs(source, path)
    )
    return {(item.kind, tuple(sentences(item.text))) for item in found}


# %% text preparation

_TICK = '§'


def prose_of(text: str) -> str:
    """return `text` without doctest lines, fenced blocks, and quoted spans.

    Each backticked span, and each double-quoted span of 60 characters or fewer, is
    replaced by ``§``.
    """
    kept = []
    fenced = False
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith('```'):
            fenced = not fenced
            continue
        if fenced or stripped.startswith(('>>>', '...')):
            continue
        kept.append(line)
    text = '\n'.join(kept)
    text = re.sub(r'``[^`]*``', _TICK, text)
    text = re.sub(r'`[^`]*`', _TICK, text)
    return re.sub(r'"[^"\n]{1,60}"', _TICK, text)


_SECTION = re.compile(
    r'^\s*(Args|Returns|Yields|Raises|Examples|References|Output):\s*$', re.MULTILINE
)
_ENTRY = re.compile(r'^\s+(\*{0,2}[\w.]+|§)( \([^)]*\))?:\s', re.MULTILINE)


_HEADER_ONLY = re.compile(r'(Args|Returns|Yields|Raises|Examples|References|Output):')
_ITEM_START = r'\s+(?:[-*]|\*{0,2}[\w.]+:|§:)\s'


def sentences(prose: str) -> list[str]:
    """return the sentences, section entries, and list items of `prose`, in order."""
    out = []
    for block in re.split(r'\n\s*\n', prose):
        for part in re.split(r'\n(?=' + _ITEM_START + ')', block):
            flat = ' '.join(part.split())
            parts = re.split(r'(?<=[.!?])\s+(?=[A-Z§`])', flat)
            out += [s for s in parts if s and not _HEADER_ONLY.fullmatch(s)]
    return out


def returns_entry(text: str) -> str | None:
    """return the body of the ``Returns:`` section of `text`.

    The body ends at the next section header or at the end of `text`. The return
    value is None when `text` has no ``Returns:`` section.
    """
    match = re.search(r'^\s*Returns:\s*$', text, flags=re.MULTILINE)
    if match is None:
        return None
    body = text[match.end() :]
    stop = _SECTION.search(body)
    return body[: stop.start()] if stop is not None else body


def args_entries(text: str) -> list[tuple[str, str]]:
    """return ``(name, entry text)`` for each entry of the ``Args:`` section of `text`."""
    match = re.search(r'^(\s*)Args:\s*$', text, flags=re.MULTILINE)
    if match is None:
        return []
    body = text[match.end() :]
    stop = _SECTION.search(body)
    if stop is not None:
        body = body[: stop.start()]
    entries = []
    lines = [line for line in body.splitlines() if line.strip()]
    if not lines:
        return []
    indent = len(lines[0]) - len(lines[0].lstrip())
    for line in lines:
        depth = len(line) - len(line.lstrip())
        head = re.match(r'\s*(\*{0,2}[\w.]+)(?: \([^)]*\))?:\s*(.*)', line)
        if depth <= indent and head is not None:
            entries.append([head.group(1), head.group(2)])
        elif entries:
            entries[-1][1] += ' ' + line.strip()
    return [(name, entry) for name, entry in entries]


# %% rules

_WORDS = (
    r"let's|the following|this will",
    r'this behavior|edge cases?|the logic|various|etc\.|as expected|the right thing',
    r'under the hood|the machinery|what it does|this (?:pipeline|chain|stack|logic)',
    r'try to|attempt\w*|safely|properly|simply|basically|essentially|effectively',
    r'note that|it is worth noting|make sure|sanity check|for convenience',
    r'additionally|moreover|furthermore|importantly|in other words|in order to',
    r'proper|genuine|clean|one-sided|robust|powerful|elegant|seamless|crucial',
    r'critical|comprehensive|graceful|novel|efficient|convenient|cutting-edge',
    r'state-of-the-art|the key insight|the trade-off is|the catch is|has a cost',
    r'is not free|at its core|in essence|this is important|comes at a price',
    r'simply put|well known|bottleneck|needless to say',
    r'now|previously|legacy|workaround|for now',
    r'utiliz\w*|towards|in practice|trivial|vital|ground truth|very',
    r'going forward|low-hanging fruit|earns its place|at the end of the day',
    r'a leftover|should go|in the other direction',
)
PRONOUN = re.compile(r'\b(we|our|you|your|they|their|them|whose)\b', re.IGNORECASE)
NOT_WRITTEN = re.compile(
    r'(?<![\w-])(' + '|'.join(_WORDS) + r')(?![\w-])', re.IGNORECASE
)
MARKER = re.compile(r'\b(TODO|FIXME|XXX|HACK)\b')
ABBREVIATION = re.compile(r'\b(e\.g\.|i\.e\.)(?!,)')
BRITISH = re.compile(
    r'\b(behaviour|colour|centre|grey|analys(?:e|ed|ing)|modell(?:ed|ing)'
    r'|labell(?:ed|ing)|(?:normal|initial|optim|quant|synchron|character)'
    r'is(?:e|ed|es|ing|ation))\b',
    re.IGNORECASE,
)
LIB_PATH = re.compile(r'\bstriqt\.\w+\.lib\b')
HEADER = re.compile(
    r'^\s*(Arguments|Parameters|Params|Attributes|Notes?|Example|See also|Usage'
    r'|Return|Raise|Yield|Kwargs|Keyword Args):\s*$',
    re.IGNORECASE | re.MULTILINE,
)
UNDERLINE = re.compile(r'^\s*-{3,}\s*$', re.MULTILINE)
COUNT = re.compile(
    r'\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)'
    r'\s+(?:(?!or\b|and\b|is\b|of\b)[a-z§]+\s+)?(?!is\b|was\b|has\b)[a-z§]+s\b',
    re.IGNORECASE,
)
_STOPWORDS = frozenset([
    'the',
    'a',
    'an',
    'of',
    'in',
    'for',
    'to',
    'and',
    'or',
    'by',
    'on',
    'at',
    'with',
    'from',
    'that',
    'which',
    'is',
    'are',
    'as',
    'per',
])
_NOT_VERBS = frozenset([
    'alias',
    'bias',
    'focus',
    'pass',
    'access',
    'process',
    'address',
    'status',
    'this',
    'is',
    'its',
    'analysis',
])

OPENS_ON_NO = re.compile(
    r'^(No|Nothing)\b(?! more than)(?:\s+\S+){0,6}?\s+'
    r'(is|are|was|were|has|have|can|may|must|will|does|do)\b'
)
OF_RUN = re.compile(r'\bof\b(?:\s+\S+){1,3}?\s+of\b(?:\s+\S+){1,3}?\s+of\b')
_OF_QUANTIFIER = re.compile(r'\b(number|multiple|each|one|all|any|some) of\b')
ENDS_ON_PREPOSITION = re.compile(r'\b(to|for|with|from|into|of|at|by)\s*[.,;)]')
ENDS_ON_ALONE = re.compile(r'\balone\s*(?:[.,;:)]|$|\s+(?:but|so|because|which)\b)')
SEMICOLON_CONJUNCTION = re.compile(r';\s+(and|or|but|so|however)\b')
BARE_KEY = re.compile(
    r'\bthe (attr|key)\b(?!\s+(?:name|path|type|value|of|in|named)\b)'
)
SOFT_WORDS = re.compile(r'\b(should|just|cheap\w*|no longer|(?:the|a|this) fix)\b')
WHICH = re.compile(r'\bwhich\b(?! of\b)')
TRAILING_WHICH = re.compile(r', which\b')
NO_ON_OBJECT = re.compile(
    r'\b(?!(?:has|have|is|are|with|be|there|was|were|had|having|and|or|but|that|when'
    r'|if|of|in|for|to|on|at|by|from|than|as|selects?|§)\b)[a-z]+(?:s|es|ed)? no '
    r'(?!more than|later than|longer|fewer than|less than|other|effect\b)[a-z§]',
    re.IGNORECASE,
)
CLAUSE_JOIN = re.compile(
    r', (?:and|so|but) (?:(?:the|a|an|each|every|that|this) )?§?\w*(?: \w+)? '
    r'(?:is|are|has|have|must|can|will|may)\b'
)

_NOT_SUBJECT = (
    r'(?!(?:of|in|for|to|by|on|at|with|from|into|over|per|as|than|or|and|not|then'
    r'|also|the|a|an|that|which|when|where|while|if|because|is|are|was|were|be|has'
    r'|have|otherwise|so|thus|still|hence)\b)'
)
_DETERMINER = (
    r'(?:the|a|an|each|every|this|that|these|those|no|its|one|all|both|another|any'
    r'|some|such|either|neither) '
)
AND_JOIN = re.compile(
    r', and (?:only |exactly )?(?:'
    + _DETERMINER
    + r'|(?![a-z]+(?:[^s]s §|ed\b|ing\b(?<!thing))))'
    + _NOT_SUBJECT
    + r'[\w§-]+(?: and §)?(?: '
    + _NOT_SUBJECT
    + r'[\w§-]+){0,3}?'
    r'(?: (?:of|per|in|at|on|from|for|with|without|outside|above|below|under) (?:'
    + _DETERMINER
    + r')?[\w§-]+(?: '
    + _NOT_SUBJECT
    + r'[\w§-]+)?)? '
    r'(?:is|are|was|were|has|have|does|do|must|can|will|may'
    r'|(?!(?:this|thus|axis|basis|bias|alias|status|analysis)\b)[a-z]{2,}[^s]s\b(?! of\b))\b'
)
_SERIES = re.compile(r'[\w§)-]+(?: [\w§()-]+){0,4}, [\w§(-]+(?: [\w§()-]+){0,4}$')
_PARENTHESIS = re.compile(r' ?\([^()]*\)')
_LIST_ITEM = re.compile(
    r'^[ \t]*(?:[-*]|\d+[.)])[ \t].*(?:\n(?![ \t]*$|[ \t]*(?:[-*]|\d+[.)])[ \t]).*)*',
    re.MULTILINE,
)


def _and_joins(item: Item, prose: str) -> list[str]:
    if item.kind in ('module', 'class', 'function', 'property'):
        section = _SECTION.search(prose)
        if section is not None:
            prose = prose[: section.start()]
    elif item.kind not in ('comment', 'paragraph'):
        return []
    found = []
    for sentence in sentences(_LIST_ITEM.sub('', prose)):
        bare = _PARENTHESIS.sub('', sentence)
        for match in AND_JOIN.finditer(bare):
            before = bare[: match.start()]
            if ':' not in before and not _SERIES.search(before):
                found.append(sentence)
                break
    return found


def lint(item: Item, *, public: bool = True) -> list[Finding]:
    """return the findings of every rule that applies to the kind of `item`.

    Args:
        public: False for a file under a ``lib`` directory, where a
            ``striqt.<pkg>.lib`` path is allowed
    """
    if item.kind == 'message':
        return lint_message(item.text)

    found: list[Finding] = []
    prose = prose_of(item.text)

    def add(rule: str, severity: str, text: str) -> None:
        found.append(Finding(rule, severity, ' '.join(text.split())[:200]))

    for match in PRONOUN.finditer(prose):
        add('pronoun', ERROR, match.group(0))
    for match in NOT_WRITTEN.finditer(prose):
        add('not-written', ERROR, match.group(0))
    if item.kind == 'comment':
        for match in MARKER.finditer(prose):
            add('not-written', ERROR, match.group(0))
    for match in ABBREVIATION.finditer(prose):
        add('abbreviation-comma', ERROR, match.group(0))
    for match in BRITISH.finditer(prose):
        add('american-spelling', ERROR, match.group(0))
    for match in COUNT.finditer(prose):
        add('digits-for-counts', ERROR, match.group(0))
    if public and item.kind not in ('comment', 'paragraph'):
        for match in LIB_PATH.finditer(item.text):
            add('lib-path', ERROR, match.group(0))

    if item.kind in ('module', 'class', 'function', 'coordinate', 'property'):
        for match in HEADER.finditer(prose):
            add('section-header', ERROR, match.group(0))
        for match in UNDERLINE.finditer(prose):
            add('section-header', ERROR, match.group(0))
        entries = args_entries(prose)
        for name, entry in entries:
            if entry.count(';') > 1:
                add('entry-semicolons', ERROR, f'{name}: {entry}')
            clauses = 1 + entry.count(';') + len(CLAUSE_JOIN.findall(entry))
            clauses += len(re.findall(r'\.\s+[A-Z§]', entry))
            if clauses > 2:
                add('entry-clauses', FLAG, f'{name}: {entry}')
            elif len(entry) > 200:
                add('entry-length', FLAG, f'{name}: {entry}')
            if _restates_name(name, entry):
                add('restates-parameter', ERROR, f'{name}: {entry}')
        returned = returns_entry(prose)
        if returned is not None and (
            len(sentences(returned)) > 1
            or re.search(r'^\s+[-*]\s', returned, re.MULTILINE)
        ):
            add('returns-sentences', ERROR, 'Returns: ' + returned)
        found += _summary_findings(item)

    if item.kind == 'attribute':
        if prose.count(';') > 1:
            add('entry-semicolons', ERROR, prose)
        if _restates_name(item.field, prose):
            add('restates-field', ERROR, prose)

    for sentence in sentences(prose):
        if OPENS_ON_NO.match(sentence):
            add('opens-on-no', ERROR, sentence)
        if OF_RUN.search(_OF_QUANTIFIER.sub('', sentence)):
            add('of-run', ERROR, sentence)
        if ENDS_ON_PREPOSITION.search(sentence):
            add('ends-on-preposition', FLAG, sentence)
        if ENDS_ON_ALONE.search(sentence):
            add('ends-on-alone', ERROR, sentence)
        if SEMICOLON_CONJUNCTION.search(sentence):
            add('semicolon-conjunction', FLAG, sentence)
        elif sentence.count(';') > 1:
            add('semicolons', FLAG, sentence)
        if SOFT_WORDS.search(sentence):
            add('soft-word', FLAG, sentence)
        if item.kind == 'comment' and WHICH.search(sentence):
            add('which-in-comment', ERROR, sentence)
        elif TRAILING_WHICH.search(sentence):
            add('trailing-which', FLAG, sentence)
        if NO_ON_OBJECT.search(sentence):
            add('no-on-object', FLAG, sentence)

    for sentence in _and_joins(item, prose):
        add('join-and', FLAG, sentence)

    for sentence in sentences(prose):
        clauses = re.split(r'[,;:()]', sentence)
        if any(BARE_KEY.search(c) and _TICK not in c for c in clauses):
            add('bare-key', FLAG, sentence)
    return found


def _summary_findings(item: Item) -> list[Finding]:
    found = []
    text = item.text.strip()
    if not text:
        return found
    paragraph = text.split('\n\n')[0]
    multiline = '\n' in item.text.strip()
    first = re.match(r"[\w'-]+", paragraph)
    word = first.group(0) if first else ''
    if (
        multiline
        and item.kind != 'coordinate'
        and not paragraph.rstrip().endswith(('.', ':'))
        and not _SECTION.match(paragraph.splitlines()[0] + '\n')
    ):
        found.append(Finding('summary-period', ERROR, paragraph.splitlines()[0]))
    if item.kind == 'function' and word:
        lower = word.lower()
        inflected = (
            (lower.endswith('s') and not lower.endswith('ss'))
            or lower.endswith(('ing', 'ed'))
        ) and lower not in _NOT_VERBS
        if inflected:
            found.append(Finding('summary-imperative', ERROR, word))
        elif lower in ('the', 'a', 'an'):
            found.append(Finding('summary-article', ERROR, paragraph.splitlines()[0]))
    if item.kind in ('function', 'class') and word[:1].isupper() and not word.isupper():
        found.append(Finding('summary-capital', FLAG, paragraph.splitlines()[0]))
    return found


def _restates_name(name: str, prose: str) -> bool:
    """return whether `prose` has a word other than a stopword, and each such word is a word of `name`."""
    tokens = {t for t in re.split(r'[^a-z0-9]+', name.lower()) if t}
    tokens |= {t.rstrip('s') for t in tokens}
    words = [
        w for w in re.split(r'[^a-z0-9]+', prose.lower()) if w and w not in _STOPWORDS
    ]
    return bool(words) and all(w in tokens or w.rstrip('s') in tokens for w in words)


def lint_message(message: str) -> list[Finding]:
    """return the findings for the commit `message`, with trailers excluded."""
    found = []
    lines = message.strip().splitlines()
    if not lines:
        return [Finding('message-summary', ERROR, '(empty message)')]
    summary = lines[0]
    if len(summary) > 72:
        found.append(Finding('message-summary', ERROR, f'{len(summary)} characters'))
    if summary.endswith('.'):
        found.append(Finding('message-summary', ERROR, 'trailing period'))
    if re.match(r'^[\w-]+(\([^)]*\))?:\s', summary):
        found.append(Finding('message-summary', ERROR, 'tag prefix'))
    if re.match(
        r'^(cleanup|tweaks?|misc\w*|updates?|fix(es)?|wip)\b', summary, re.IGNORECASE
    ):
        found.append(Finding('message-summary', ERROR, 'names no effect'))
    body = '\n'.join(
        line for line in lines[1:] if not re.match(r'^[\w-]+: \S', line.strip())
    )
    prose = prose_of(summary + '\n' + body)
    for match in re.finditer(r'\b(this commit|now|also)\b', prose, re.IGNORECASE):
        found.append(Finding('message-words', ERROR, match.group(0)))
    for pattern in (PRONOUN, NOT_WRITTEN):
        for match in pattern.finditer(prose):
            found.append(Finding('not-written', ERROR, match.group(0)))
    return found
