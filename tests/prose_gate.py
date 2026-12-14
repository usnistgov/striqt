"""deny a `git commit` from Claude Code when staged prose breaks a rule of AGENTS.md.

``--defer`` opens a deferral on the current branch, then ``--finish`` closes the
deferral when the reviewer accepts the prose of the deferred commits. The hook runs
only the lint on a commit to a branch with an open deferral. The hook denies a
``git push``, ``git merge``, ``git rebase``, or ``gh pr create`` of that branch.

The script accepts 8 options in place of the hook input:

- ``--check [<path> ...]``: review the prose changed on disk since ``HEAD``
- ``--defer [<revision>]``: open a deferral on the current branch
- ``--finish``: review the prose and the commit messages of the deferred commits,
  then fold the fixup commits and close the deferral
- ``--fixup <path> ...``: commit each path as a fixup of a deferred commit
- ``--reword <commit> <message>``: commit a replacement for the message of a
  deferred commit
- ``--status``: list the open deferrals
- ``--pre-push``: reject a push of a branch with an open deferral, as a git
  ``pre-push`` hook
- ``--install-hooks``: add the ``--pre-push`` call to the git ``pre-push`` hook,
  which ``--defer`` also adds

The hook reads 5 environment variables:

- `STRIQT_PROSE_GATE`: the hook allows every command when the value is ``off``
- `STRIQT_PROSE_GATE_MODEL`: the model of the reviewer, ``opus`` by default
- `STRIQT_PROSE_GATE_EFFORT`: the value of the ``--effort`` option of the reviewer,
  ``medium`` by default
- `STRIQT_PROSE_GATE_CONFIRM`: the hook rejects a sentence after one reviewer run
  when the value is ``off``, and otherwise only when a second reviewer run
  rejects the sentence again
- `STRIQT_PROSE_GATE_REVIEWER`: a command run in place of the reviewer, with the
  prompt on stdin and the verdict object as JSON on stdout
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterable, Iterator

    from prose_lint import Item

GATE_VERSION = '1'
MAX_REVIEWERS = 8
DEFAULT_MODEL = 'opus'
DEFAULT_EFFORT = 'medium'
REVIEWER_TOOLS = 'Read,Grep,Glob'
EXCERPT_LINES = 220
REVIEW_TIMEOUT_S = 780

INDEX_COMMANDS = frozenset([
    'add',
    'rm',
    'mv',
    'reset',
    'restore',
    'stash',
    'apply',
    'checkout',
    'switch',
    'merge',
    'rebase',
    'cherry-pick',
])
VALUE_OPTIONS = frozenset([
    '-m',
    '-F',
    '-C',
    '-c',
    '-t',
    '--message',
    '--file',
    '--reuse-message',
    '--reedit-message',
    '--template',
    '--author',
    '--date',
    '--cleanup',
    '--fixup',
    '--squash',
    '--trailer',
    '--pathspec-from-file',
    '--gpg-sign',
])
INDEX_OPTIONS = frozenset([
    '--all',
    '--patch',
    '--include',
    '--only',
    '--amend',
    '--interactive',
])

HOOK_COMMANDS = r'git\b.*\b(commit|push|merge|rebase)\b|\bgh\s+pr\s+create\b'
SQUASH_PREFIXES = ('fixup! ', 'amend! ', 'squash! ')
HOOK_MARK = 'python3 "$gate" --pre-push'
# a branch can have a `prose_gate.py` without the `--pre-push` option, so the git
# `pre-push` hook runs `prose_gate.py` only when `grep` finds the option there
HOOK_LINE = (
    'gate="$(git rev-parse --show-toplevel)/tests/prose_gate.py"; '
    'if grep -q -e --pre-push "$gate" 2>/dev/null; then '
    'python3 "$gate" --pre-push "$@" || exit 1; fi'
)

VERDICT_SCHEMA = {
    'type': 'object',
    'properties': {
        'verdicts': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'item': {'type': 'integer'},
                    'sentence': {'type': 'integer'},
                    'verdict': {'type': 'string', 'enum': ['pass', 'fail']},
                    'rule': {'type': 'string'},
                    'evidence': {'type': 'string'},
                },
                'required': ['item', 'sentence', 'verdict', 'rule', 'evidence'],
            },
        }
    },
    'required': ['verdicts'],
}

INSTRUCTIONS = """\
You are the independent reviewer of code prose for this repository. An author has
staged a commit. You decide, sentence by sentence, whether the docstrings, comments,
guidance paragraphs, and commit message listed below comply with AGENTS.md. You did
not write the text and you have no context from the author.

Procedure:
1. The prose rules of `AGENTS.md` are reproduced under "Rules" RULES_PLACE:
   "Prose in code" (Rules, Recipes, Mechanics, Not written, Paragraph rules,
   Reader memory, Check, Commit messages), "Comments", and "Docstrings". Apply the
   rules as written.
2. The source of the object that each item describes is given with the item, with
   the line numbers of the file. Check each claim against that source. Use Read or
   Grep only for a claim about code outside the excerpt. A sentence that states
   something the code does not do fails with rule `fact`.
3. Give one verdict for every numbered sentence of every item. Run the Docstrings
   rules for the kind of object, then the test of each sentence rule in the order
   AGENTS.md lists them (`noun`, `agent`, `verb-first`, `attach`, `join`, `verdict`,
   `compare`), then the Not-written table, then `scope`, `fit`, and `list` for a
   paragraph, then the Reader-memory rules.
   For `join`, count the facts of the sentence: each independent clause, appositive,
   trailing participle, trailing relative clause, and parenthetical with a finite
   verb. Judge a sentence that states 2 or more facts against the sentences before
   it in the item, not alone. The sentence passes when a word in it names the
   relation of each added fact to the fact before it, when an earlier sentence of
   the item names the things or cases that the facts describe, or when the sentence
   is one slot of a docstring template. The sentence fails with rule `join` when the
   facts are joined by "and", a comma, or a carrier clause, and no word in the
   sentence and no earlier sentence states the relation. Sentence 0 has no earlier
   sentence.
4. `evidence` is the output of the test, never a restatement of the verdict:
   - for a pass, name what each noun denotes in the code, and for each factual claim
     give the `file:line` that implements the claim; for a sentence with 2 or more
     facts, also name the relation and the words that state it ("consequence, by
     'so'"; "the 2 parts named in sentence 1");
   - for a fail, quote the failing words, name the rule id, and state the test result
     (for example "`agent`: a number cannot 'assume'").
5. A sentence that restates the name or annotation of the object, duplicates an
   `Args:` entry of another object, narrates mechanism or the change that produced
   the code, or states no fact a caller can use fails with rule `contract`. A first
   sentence that names the count and kind of the things described is not a
   `contract` failure when a later sentence of the item depends on it.
6. Each item lists the flags raised by a deterministic lint. A flag is a question:
   decide the flagged sentence on the rule named by the flag, and say so in the
   evidence of that sentence.
7. Do not propose replacement text. A sentence proposed by a reviewer is new prose
   that needs its own review.
8. Default to `fail` when a test cannot be completed.

Return only the structured object: `verdicts`, one entry per (item, sentence), with
`rule` set to `none` for a pass.
"""


def main() -> int:
    payload = json.load(sys.stdin)
    if payload.get('tool_name') != 'Bash':
        return 0
    command = payload.get('tool_input', {}).get('command', '')
    import os
    import re

    if not re.search(HOOK_COMMANDS, command, re.DOTALL):
        return 0

    if os.environ.get('STRIQT_PROSE_GATE', '').lower() == 'off':
        return 0
    try:
        reason = decide(command, payload.get('cwd') or os.getcwd())
    except Exception as ex:  # `main` denies the command when `decide` raises
        import traceback

        tail = traceback.format_exc().strip().splitlines()[-3:]
        reason = f'the prose gate failed and denies the command: {ex!r}\n' + '\n'.join(
            tail
        )
    if reason:
        deny(reason)
    return 0


def deny(reason: str) -> None:
    out = {
        'hookSpecificOutput': {
            'hookEventName': 'PreToolUse',
            'permissionDecision': 'deny',
            'permissionDecisionReason': reason[:8000],
        }
    }
    print(json.dumps(out))


# %% the commit command


def strip_heredocs(command: str) -> tuple[str, list[str]]:
    """return `command` without heredoc bodies, and the bodies in order."""
    import re

    bodies: list[str] = []
    pattern = re.compile(
        r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?)\n[ \t]*\2[ \t]*(?=\n|$)", re.DOTALL
    )

    def take(match: re.Match) -> str:
        bodies.append(match.group(3))
        return ''

    return pattern.sub(take, command), bodies


def simple_commands(command: str) -> list[list[str]]:
    """return the words of each simple command of the shell `command`."""
    import shlex

    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    commands: list[list[str]] = [[]]
    skip_target = False
    for token in lexer:
        if token and set(token) <= set('&|;()<>'):
            if set(token) <= set('&|;()'):
                commands.append([])
            else:
                # `parse_commit` reads a word left by a redirection (`2` and `1` of
                # `2>&1`) as a pathspec, so the descriptor and the target are not kept
                if commands[-1] and commands[-1][-1].isdigit():
                    commands[-1].pop()
                skip_target = True
            continue
        if skip_target:
            skip_target = False
            continue
        commands[-1].append(token)
    return [words for words in commands if words]


def program_commands(command: str, cwd: str) -> Iterator[tuple[str, list[str], str]]:
    """yield each ``git`` and ``gh`` command of the shell `command`.

    Yields:
        the program name, the words from the subcommand on, and the working
        directory of the command; iteration ends after the last simple command
    """
    import os

    for words in simple_commands(command.replace('\n', ' ; ')):
        while words and '=' in words[0] and not words[0].startswith('-'):
            words = words[1:]
        if words[:1] == ['cd'] and len(words) > 1:
            cwd = os.path.join(cwd, os.path.expanduser(words[1]))
            continue
        if words[:1] not in (['git'], ['gh']):
            continue
        rest = words[1:]
        while words[0] == 'git' and rest and rest[0].startswith('-'):
            if rest[0] == '-C' and len(rest) > 1:
                cwd = os.path.join(cwd, rest[1])
            rest = rest[2:] if rest[0] in ('-C', '-c') else rest[1:]
        if rest:
            yield words[0], rest, cwd


def parse_exit(command: str, cwd: str) -> list[dict]:
    """return one entry for each command of `command` that the hook checks for a deferral.

    Returns:
        one dict per ``git push``, ``git merge``, ``git rebase``, and
        ``gh pr create``, with ``'cwd'``, ``'kind'`` (the subcommand, or ``'pr'``),
        ``'names'`` (the words that can name a branch), and ``'current'`` (True
        when the command pushes, rebases, or opens a pull request for the current
        branch)
    """
    found = []
    for program, rest, where in program_commands(strip_heredocs(command)[0], cwd):
        words = [word for word in rest[1:] if not word.startswith('-')]
        if program == 'gh':
            if rest[:2] != ['pr', 'create']:
                continue
            head = {'--head', '-H'} & set(rest)
            kind, names, current = 'pr', rest[2:], not head
        elif rest[0] == 'push':
            names = [
                part.lstrip('+').replace('refs/heads/', '')
                for word in words
                for part in word.split(':')[:1]
            ]
            kind, current = 'push', len(words) < 2 or 'HEAD' in names
            if {'--all', '--mirror', '--branches'} & set(rest):
                names.append('*')
        elif rest[0] in ('merge', 'rebase'):
            kind, names, current = rest[0], words, rest[0] == 'rebase'
        else:
            continue
        found.append({'cwd': where, 'kind': kind, 'names': names, 'current': current})
    return found


def parse_commit(command: str, cwd: str) -> dict | None:
    """return the commit that `command` runs, or None when the command runs none.

    Returns:
        a dict with ``'cwd'``, ``'message'`` (None when the command gives none), and
        ``'problem'`` (a reason to deny the command unreviewed, or None)
    """
    stripped, bodies = strip_heredocs(command)
    commit = None
    staged_before = False
    for program, rest, where in program_commands(stripped, cwd):
        if program != 'git':
            continue
        if rest[0] in INDEX_COMMANDS:
            staged_before = True
        if rest[0] == 'commit' and commit is None:
            commit = {'args': rest[1:], 'cwd': where}
    if commit is None:
        return None

    messages: list[str] = []
    problem = None
    message_from_stdin = False
    args = commit['args']
    i = 0
    while i < len(args):
        arg = args[i]
        i += 1
        if arg == '--':
            problem = 'a pathspec stages files in the commit command'
            break
        if arg.startswith('--'):
            name, _, value = arg.partition('=')
            if name in INDEX_OPTIONS:
                problem = f'`{name}` changes what the commit contains'
            if name in VALUE_OPTIONS and not value and i < len(args):
                value = args[i]
                i += 1
            if name == '--message':
                messages.append(value)
            if name == '--file':
                message_from_stdin = value == '-'
        elif arg.startswith('-') and len(arg) > 1:
            flags = arg[1:]
            for k, flag in enumerate(flags):
                if flag in 'apio':
                    problem = f'`-{flag}` changes what the commit contains'
                if '-' + flag in VALUE_OPTIONS:
                    value = flags[k + 1 :]
                    if not value and i < len(args):
                        value = args[i]
                        i += 1
                    if flag == 'm':
                        messages.append(value)
                    if flag == 'F':
                        message_from_stdin = value == '-'
                    break
        else:
            problem = 'a pathspec stages files in the commit command'
    if staged_before:
        problem = 'the command changes the index before the commit'

    message = '\n\n'.join(messages) if messages else None
    if message is None and message_from_stdin and bodies:
        message = bodies[0]
    return {'cwd': commit['cwd'], 'message': message, 'problem': problem}


# %% the decision


def decide(command: str, cwd: str) -> str | None:
    """return the reason to deny `command`, or None to allow the command."""
    import pathlib

    here = pathlib.Path(__file__).resolve().parent.parent
    own = pathlib.Path(here, run_git(here, 'rev-parse', '--git-common-dir')).resolve()

    def common_of(where: str) -> pathlib.Path | None:
        found = pathlib.Path(where, run_git(where, 'rev-parse', '--git-common-dir'))
        return own if found.resolve() == own else None

    commit = parse_commit(command, cwd)
    if commit is None:
        for leave in parse_exit(command, cwd):
            common = common_of(leave['cwd'])
            if common is None:
                continue
            names = list(leave['names'])
            if leave['current']:
                names.append(current_branch(leave['cwd']))
            if '*' in names:
                names += [marker['branch'] for marker in deferrals(common)]
            held = sorted({name for name in names if read_deferral(common, name)})
            if held:
                return (
                    f'prose gate: a deferral of the prose review is open on '
                    f'{", ".join(held)}, so `{leave["kind"]}` is denied. Run '
                    '`python3 tests/prose_gate.py --finish` on the branch first.'
                )
        return None

    common = common_of(commit['cwd'])
    if common is None:
        return None

    def git(*args: str) -> str:
        return run_git(commit['cwd'], *args)

    root = pathlib.Path(git('rev-parse', '--show-toplevel'))

    if commit['problem']:
        return (
            f'prose gate: {commit["problem"]}. The gate reviews the index before the '
            'command runs. Stage in one command (`git add <paths>`), then run '
            '`git commit` with no pathspec, `-a`, or `--amend` in a separate command.'
        )

    sys.path.insert(0, str(here / 'tests'))
    import prose_lint

    items = prose_lint.changed_items(cwd=str(root))
    if commit['message'] is not None:
        items.append(
            prose_lint.Item(
                '<commit message>', 'message', 'message', 1, 1, commit['message']
            )
        )
    if not items:
        return None
    staged = [
        f'{item.kind} `{item.qualname}` in {item.path}'
        for item in items
        if item.kind != 'message'
    ]
    context = 'the commit stages:\n' + git('diff', '--cached', '--stat')
    if staged:
        context += '\nwith changed lines in:\n' + '\n'.join(staged)
    deferred = read_deferral(common, current_branch(commit['cwd']))
    return evaluate(
        items,
        root,
        common,
        context,
        lambda path: git('show', ':' + path),
        with_reviewer=deferred is None,
    )


def evaluate(
    items: list,
    root: pathlib.Path,
    common: pathlib.Path,
    context: str = '',
    source_of: Callable[[str], str] | None = None,
    *,
    with_reviewer: bool = True,
) -> str | None:
    """return the reason to reject `items`, or None.

    `evaluate` caches the verdicts for an item when `judge` does not report a
    failed sentence for the item. The cache key is computed from `GATE_VERSION`, the content of
    AGENTS.md, the model and the effort level of the reviewer, and the path, name,
    kind, and text of the item. An item with cached verdicts is not reviewed.

    A second reviewer run reviews each item with a rejected sentence, unless
    `STRIQT_PROSE_GATE_CONFIRM` is ``off``. `evaluate` accepts a sentence accepted
    by the second run.

    Args:
        with_reviewer: False selects the lint without the reviewer
    """
    import os
    import time

    import prose_lint

    findings = lint_findings(items)
    errors = [
        f'- {items[n].path}:{items[n].start} {items[n].qualname}: {f.rule}: {f.text}'
        for n, found in findings.items()
        for f in found
        if f.severity == prose_lint.ERROR
    ]
    if errors:
        return (
            'prose gate: the prose breaks rules of AGENTS.md that need no judgement. '
            'Correct each:\n' + '\n'.join(errors)
        )
    # a commit message is reviewed with the prose of the commit; a commit without
    # staged prose has its message checked by the lint only
    if not with_reviewer or all(item.kind == 'message' for item in items):
        return None

    agents_md = (
        (root / 'AGENTS.md').read_bytes() if (root / 'AGENTS.md').exists() else b''
    )
    model, effort = reviewer_settings()

    def cache_of(item: Item) -> pathlib.Path:
        key = cache_key(item, agents_md, model, effort)
        return common / 'prose-gate' / f'{key}.json'

    pending = [item for item in items if not cache_of(item).exists()]
    if not pending:
        return None
    numbered, pending_findings, excerpts = prepare(pending, source_of)
    started = time.monotonic()
    rules = prose_rules(agents_md.decode())
    verdicts = review(
        pending,
        numbered,
        pending_findings,
        str(root),
        context,
        rules,
        excerpts,
        model=model,
        effort=effort,
    )
    failures = judge(pending, numbered, verdicts)
    if failures and os.environ.get('STRIQT_PROSE_GATE_CONFIRM', '').lower() != 'off':
        rejected = sorted({
            n
            for n, sentences in numbered.items()
            for k in range(len(sentences))
            if not accepted(verdicts, n, k)
        })
        second = review(
            [pending[n] for n in rejected],
            {m: numbered[n] for m, n in enumerate(rejected)},
            {m: pending_findings[n] for m, n in enumerate(rejected)},
            str(root),
            context,
            rules,
            {m: excerpts[n] for m, n in enumerate(rejected)},
            model=model,
            effort=effort,
        )
        verdicts = confirmed(verdicts, second, rejected, numbered)
        failures = judge(pending, numbered, verdicts)
    elapsed = time.monotonic() - started
    record(root, pending, numbered, verdicts, failures, elapsed)

    failed = {line.split(' [')[0] for line in failures}
    for n, item in enumerate(pending):
        if f'- {item.path}:{item.start} {item.qualname}' not in failed:
            cache = cache_of(item)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps([v for v in verdicts if v.get('item') == n]))
    if failures:
        return (
            'prose gate: the independent reviewer rejected prose against AGENTS.md. '
            'Delete or rewrite each sentence below, then run Check on the rewrite. '
            'The record is in claude-outputs/prose-gate/.\n' + '\n'.join(failures)
        )
    return None


def accepted(verdicts: list[dict], item: int, sentence: int) -> bool:
    """return whether `verdicts` has a ``pass`` verdict with evidence for a sentence."""
    for verdict in verdicts:
        if (verdict.get('item'), verdict.get('sentence')) == (item, sentence):
            evidence = str(verdict.get('evidence', '')).strip()
            return verdict.get('verdict') == 'pass' and len(evidence) >= 12
    return False


def confirmed(
    first: list[dict], second: list[dict], rejected: list[int], numbered: dict
) -> list[dict]:
    """merge the verdicts from 2 reviewer runs, with a sentence accepted by either run accepted.

    Args:
        first: the verdicts from the first reviewer run for every item
        second: the verdicts from the second reviewer run, with the item index of
            each verdict as the position of the item in `rejected`
        rejected: the item indexes in `first` of the items in the second run
        numbered: the sentences of each item, keyed by the item index in `first`

    Returns:
        the verdicts of `first`, with the verdict from `second` for each sentence
        accepted only by `second`
    """
    merged = {(v.get('item'), v.get('sentence')): v for v in first}
    for position, n in enumerate(rejected):
        for k in range(len(numbered[n])):
            if not accepted(first, n, k) and accepted(second, position, k):
                again = next(
                    v
                    for v in second
                    if (v.get('item'), v.get('sentence')) == (position, k)
                )
                merged[n, k] = {**again, 'item': n}
    return list(merged.values())


def lint_findings(items: list) -> dict[int, list]:
    """return the lint findings for each of `items`, keyed by the index of the item."""
    import prose_lint

    return {
        n: prose_lint.lint(item, public='lib' not in item.path.split('/'))
        for n, item in enumerate(items)
    }


def prepare(
    items: list, source_of: Callable[[str], str] | None = None
) -> tuple[dict[int, list[str]], dict[int, list], dict[int, str]]:
    """return the numbered sentences, lint findings, and source excerpts of `items`.

    Args:
        source_of: returns the source of the file at a path relative to the root of
            the repository; None selects an empty excerpt for every item

    Returns:
        3 dicts keyed by the index of the item in `items`
    """
    import prose_lint

    numbered = {
        n: prose_lint.sentences(item.text) or [item.text.strip()]
        for n, item in enumerate(items)
    }
    excerpts = {
        n: excerpt(source_of(item.path), item)
        if source_of and item.path[:1] != '<'
        else ''
        for n, item in enumerate(items)
    }
    return numbered, lint_findings(items), excerpts


def cache_key(item: Item, agents_md: bytes, model: str, effort: str | None) -> str:
    import hashlib

    fields = [
        GATE_VERSION,
        hashlib.sha256(agents_md).hexdigest(),
        model,
        effort or '',
        item.path,
        item.qualname,
        item.kind,
        item.text,
    ]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()[:20]


def run_git(cwd: str | pathlib.Path | None, *args: str) -> str:
    import subprocess

    return subprocess.run(
        ['git', *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def check(paths: list[str]) -> int:
    """run the lint and the reviewer on the prose changed on disk since ``HEAD``.

    `check` prints the reason for a rejection, or the count of changed items when
    every item is accepted. When a reviewer run fails, `check` prints the
    exception of that run on one line.

    Args:
        paths: the files to check, relative to the root of the repository; an empty
            list selects every changed file

    Returns:
        1 when the lint or the reviewer rejects a changed item, 2 when a reviewer
        run fails, otherwise 0
    """
    import pathlib
    import subprocess

    here = pathlib.Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(here / 'tests'))
    import prose_lint

    def git(*args: str) -> str:
        return subprocess.run(
            ['git', *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    root = pathlib.Path(git('rev-parse', '--show-toplevel'))
    common = pathlib.Path(git('rev-parse', '--git-common-dir')).resolve()
    items = prose_lint.changed_items(cwd=str(root), worktree=True)
    if paths:
        items = [item for item in items if item.path in paths]

    def on_disk(path: str) -> str:
        return (root / path).read_text()

    try:
        reason = evaluate(items, root, common, '', on_disk) if items else None
    except (RuntimeError, subprocess.TimeoutExpired) as ex:
        failure = ' '.join(str(ex).split())
        print(f'prose gate: no verdict, because a reviewer run failed: {failure}')
        return 2
    print(reason or f'prose gate: {len(items)} changed items pass')
    return 1 if reason else 0


# %% deferred review


def locate() -> tuple[pathlib.Path, pathlib.Path]:
    """return the root and the common git directory of the repository in the working directory."""
    import pathlib

    root = pathlib.Path(run_git(None, 'rev-parse', '--show-toplevel'))
    return root, pathlib.Path(run_git(None, 'rev-parse', '--git-common-dir')).resolve()


def current_branch(cwd: str | pathlib.Path | None) -> str:
    """return the branch checked out in `cwd`, or ``''`` for a detached ``HEAD``."""
    import subprocess

    done = subprocess.run(
        ['git', 'symbolic-ref', '-q', '--short', 'HEAD'],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def deferral_path(common: pathlib.Path, branch: str) -> pathlib.Path:
    """return the path of the file that records the deferral open on `branch`."""
    import urllib.parse

    name = urllib.parse.quote(branch, safe='') + '.json'
    return common / 'prose-gate' / 'deferred' / name


def read_deferral(common: pathlib.Path, branch: str) -> dict | None:
    """return the deferral open on `branch`, or None.

    Returns:
        a dict with ``'branch'`` and ``'base'``, the hash of the commit before the
        first deferred commit
    """
    path = deferral_path(common, branch)
    if not branch or not path.exists():
        return None
    return json.loads(path.read_text())


def deferrals(common: pathlib.Path) -> list[dict]:
    """return the deferral open on each branch of the repository."""
    paths = sorted((common / 'prose-gate' / 'deferred').glob('*.json'))
    return [json.loads(path.read_text()) for path in paths]


def is_pushed(root: pathlib.Path, base: str) -> bool:
    """return whether a commit of ``base..HEAD`` is reachable from a remote branch."""
    commits = run_git(root, 'rev-list', f'{base}..HEAD')
    return commits != run_git(root, 'rev-list', f'{base}..HEAD', '--not', '--remotes')


def defer(args: list[str]) -> int:
    """open a deferral on the current branch.

    `defer` adds the ``--pre-push`` call to the git ``pre-push`` hook, and prints
    the ``--install-hooks`` command when the hook file cannot be written.

    Args:
        args: at most 1 revision, an ancestor of ``HEAD`` that becomes the base of
            the deferral; an empty list selects ``HEAD``

    Returns:
        1 when ``HEAD`` is detached, when a deferral is open on the branch, or when
        the revision is not an ancestor of ``HEAD``, otherwise 0
    """
    import subprocess

    root, common = locate()
    branch = current_branch(root)
    if not branch:
        print('prose gate: HEAD is detached')
        return 1
    if read_deferral(common, branch):
        print(f'prose gate: a deferral is open on {branch}')
        return 1
    try:
        base = run_git(
            root, 'rev-parse', '--verify', (args or ['HEAD'])[0] + '^{commit}'
        )
        run_git(root, 'merge-base', '--is-ancestor', base, 'HEAD')
    except subprocess.CalledProcessError:
        print(f'prose gate: {args[0]} is not an ancestor of HEAD')
        return 1
    path = deferral_path(common, branch)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'branch': branch, 'base': base}))
    print(f'prose gate: the review of {branch} is deferred from {base[:9]}')
    try:
        install_pre_push(root)
    except OSError as ex:
        print(
            f'prose gate: the git `pre-push` hook is not installed ({ex}). Run '
            '`python3 tests/prose_gate.py --install-hooks` in a terminal.'
        )
    return 0


def deferred_messages(root: pathlib.Path, base: str) -> tuple[list[Item], list[Item]]:
    """return one item for the message of each commit in ``base..HEAD``.

    A merge commit, a ``fixup!`` commit, a ``squash!`` commit, and an ``amend!``
    commit have no item. The item of a commit that is the target of an ``amend!``
    commit has the message from the ``amend!`` commit.

    Returns:
        the items of the commits that change a docstring or a comment, then the
        items of the other commits
    """
    import prose_lint

    messages: dict[str, str] = {}
    subjects: dict[str, str] = {}
    hashes = run_git(root, 'rev-list', '--reverse', '--no-merges', f'{base}..HEAD')
    for commit in hashes.split():
        message = run_git(root, 'log', '-1', '--format=%B', commit)
        subject, _, body = message.partition('\n')
        if subject.startswith('amend! ') and subject[7:] in subjects:
            messages[subjects[subject[7:]]] = body.strip()
        elif not subject.startswith(SQUASH_PREFIXES):
            messages[commit] = message
            subjects[subject] = commit
    with_prose: list[Item] = []
    without: list[Item] = []
    for commit, message in messages.items():
        item = prose_lint.Item(
            '<commit message>', f'of {commit[:9]}', 'message', 1, 1, message
        )
        changed = prose_lint.changed_items(commit + '^', str(root), head=commit)
        (with_prose if changed else without).append(item)
    return with_prose, without


def fixup_target(root: pathlib.Path, base: str, path: str) -> str:
    """return the hash of the target commit for a fixup of `path`.

    Returns:
        the hash of the last commit in ``base..HEAD`` that changes `path`, other
        than a ``fixup!``, ``squash!``, or ``amend!`` commit; ``''`` when the range
        has no such commit
    """
    log = run_git(root, 'log', '--format=%H %s', f'{base}..HEAD', '--', path)
    for line in log.splitlines():
        commit, _, subject = line.partition(' ')
        if not subject.startswith(SQUASH_PREFIXES):
            return commit
    return ''


def finish(args: list[str]) -> int:
    """review the deferred commits of the current branch, then close the deferral.

    `finish` runs the lint and the reviewer on the prose changed in ``base..HEAD``
    and on the message of each commit that changes a docstring or a comment.
    `finish` runs only the lint on the message of another commit. When every item is accepted, `finish`
    folds the ``fixup!``, ``squash!``, and ``amend!`` commits of the range with
    ``git rebase --autosquash``, then removes the deferral. The range is not
    rebased when a commit of the range is on a remote branch.

    Returns:
        0 when the call removes the deferral, otherwise 1
    """
    import os
    import subprocess

    import prose_lint

    root, common = locate()
    branch = current_branch(root)
    marker = read_deferral(common, branch)
    if marker is None:
        print(f'prose gate: no deferral is open on {branch or "a detached HEAD"}')
        return 1
    base = marker['base']
    try:
        run_git(root, 'merge-base', '--is-ancestor', base, 'HEAD')
    except subprocess.CalledProcessError:
        print(
            f'prose gate: the base {base[:9]} of the deferral is not an ancestor of '
            f'HEAD. Remove {deferral_path(common, branch)} and run `--defer <base>`.'
        )
        return 1

    items = prose_lint.changed_items(base=base, cwd=str(root))
    paths = sorted({item.path for item in items})
    dirty = run_git(root, 'diff', '--name-only', 'HEAD', '--', *paths) if paths else ''
    if dirty:
        print(
            'prose gate: commit the changes in these files with `--fixup` first:\n'
            + dirty
        )
        return 1
    reviewed, linted = deferred_messages(root, base)
    items += reviewed
    context = 'the commits under review:\n' + run_git(
        root, 'log', '--reverse', '--stat', '--format=commit %h %s', f'{base}..HEAD'
    )
    reason = evaluate(linted, root, common, with_reviewer=False) or evaluate(
        items,
        root,
        common,
        context[:6000],
        lambda path: run_git(root, 'show', 'HEAD:' + path),
    )
    if reason:
        targets = [
            f'- {path}: {fixup_target(root, base, path)[:9]}'
            for path in paths
            if f'- {path}:' in reason
        ]
        print(reason)
        if targets:
            print('`--fixup <path>` commits a correction as a fixup of:')
            print('\n'.join(targets))
        return 1

    subjects = run_git(root, 'log', '--format=%s', f'{base}..HEAD').splitlines()
    if any(subject.startswith(SQUASH_PREFIXES) for subject in subjects):
        if is_pushed(root, base):
            print('prose gate: a commit of the range is on a remote; nothing is folded')
        else:
            before = run_git(root, 'rev-parse', 'HEAD')
            done = subprocess.run(
                ['git', 'rebase', '-i', '--autosquash', '--rebase-merges', base],
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
                env={**os.environ, 'GIT_SEQUENCE_EDITOR': ':', 'GIT_EDITOR': ':'},
            )
            if done.returncode:
                subprocess.run(['git', 'rebase', '--abort'], cwd=root, check=False)
                print('prose gate: the rebase failed:\n' + done.stderr.strip())
                return 1
            if run_git(root, 'diff', '--name-only', before, 'HEAD'):
                run_git(root, 'reset', '--hard', before)
                print(f'prose gate: the rebase changed the tree; HEAD is {before[:9]}')
                return 1
            print(f'prose gate: the fixup commits are folded; HEAD was {before[:9]}')
    deferral_path(common, branch).unlink()
    count = len(items) + len(linted)
    print(f'prose gate: {count} items pass; the deferral on {branch} is closed')
    return 0


def fixup(paths: list[str]) -> int:
    """commit the changes on disk in `paths` as fixup commits of the deferred commits.

    `fixup` makes one ``fixup!`` commit for each target commit. The target of a
    path is the last commit of the deferral that changes the path, other than a
    ``fixup!``, ``squash!``, or ``amend!`` commit.

    Args:
        paths: the files to commit, relative to the root of the repository

    Returns:
        0 when every path is committed, otherwise 1
    """
    import prose_lint

    root, common = locate()
    marker = read_deferral(common, current_branch(root))
    problem = None
    if marker is None:
        problem = 'no deferral is open on the branch'
    elif not paths:
        problem = '`--fixup` requires at least 1 path'
    elif is_pushed(root, marker['base']):
        problem = (
            'a commit of the deferral is on a remote branch, so the range is not '
            'rewritten. Commit the corrections with `git commit`'
        )
    elif run_git(root, 'diff', '--cached', '--name-only'):
        problem = 'the index has a staged change'
    if problem or marker is None:
        print(f'prose gate: {problem}')
        return 1

    targets: dict[str, list[str]] = {}
    for path in paths:
        target = fixup_target(root, marker['base'], path)
        if not target:
            print(f'prose gate: no commit of the deferral changes {path}')
            return 1
        targets.setdefault(target, []).append(path)
    items = [
        item
        for item in prose_lint.changed_items(cwd=str(root), worktree=True)
        if item.path in paths
    ]
    reason = evaluate(items, root, common, with_reviewer=False) if items else None
    if reason:
        print(reason)
        return 1
    for target, group in targets.items():
        run_git(root, 'add', '--', *group)
        run_git(root, 'commit', '-q', '--no-verify', f'--fixup={target}')
        print(f'prose gate: fixup of {target[:9]}: {", ".join(group)}')
    return 0


def reword(args: list[str]) -> int:
    """commit a replacement for the message of a deferred commit.

    `reword` makes an empty ``amend!`` commit with the replacement as the body.

    Args:
        args: the revision of the target commit, then the replacement message

    Returns:
        0 when the ``amend!`` commit is made, otherwise 1
    """
    import subprocess

    import prose_lint

    root, common = locate()
    marker = read_deferral(common, current_branch(root))
    if marker is None or len(args) != 2:
        print('prose gate: `--reword <commit> <message>` requires an open deferral')
        return 1
    if is_pushed(root, marker['base']):
        print('prose gate: a commit of the deferral is on a remote branch')
        return 1
    if run_git(root, 'diff', '--cached', '--name-only'):
        print('prose gate: the index has a staged change')
        return 1
    try:
        target = run_git(root, 'rev-parse', '--verify', args[0] + '^{commit}')
    except subprocess.CalledProcessError:
        target = ''
    if target not in run_git(root, 'rev-list', f'{marker["base"]}..HEAD').split():
        print(f'prose gate: {args[0]} is not a commit of the deferral')
        return 1
    item = prose_lint.Item('<commit message>', 'message', 'message', 1, 1, args[1])
    reason = evaluate([item], root, common, with_reviewer=False)
    if reason:
        print(reason)
        return 1
    subject = run_git(root, 'log', '-1', '--format=%s', target)
    message = f'amend! {subject}\n\n{args[1]}'
    run_git(root, 'commit', '-q', '--no-verify', '--allow-empty', '-m', message)
    print(f'prose gate: reword of {target[:9]}')
    return 0


def status(args: list[str]) -> int:
    """print the branch, the base, and the commit count of each open deferral."""
    import subprocess

    root, common = locate()
    for marker in deferrals(common):
        branch, base = marker['branch'], marker['base']
        try:
            count = run_git(root, 'rev-list', '--count', f'{base}..refs/heads/{branch}')
            print(f'{branch}: {count} commits deferred from {base[:9]}')
        except subprocess.CalledProcessError:
            print(f'{branch}: the branch or the base {base[:9]} is missing')
    return 0


def pre_push(args: list[str]) -> int:
    """reject a push that includes a branch with an open deferral.

    `pre_push` reads the lines that git writes to the stdin of a ``pre-push`` hook.

    Returns:
        1 when a pushed branch has an open deferral and `STRIQT_PROSE_GATE` is not
        ``off``, otherwise 0
    """
    import os

    if os.environ.get('STRIQT_PROSE_GATE', '').lower() == 'off':
        return 0
    _, common = locate()
    refs = [line.split()[0] for line in sys.stdin if line.split()]
    held = [
        ref[len('refs/heads/') :]
        for ref in refs
        if ref.startswith('refs/heads/')
        and read_deferral(common, ref[len('refs/heads/') :])
    ]
    for branch in held:
        print(
            f'prose gate: a deferral of the prose review is open on {branch}. Run '
            '`python3 tests/prose_gate.py --finish` on the branch first.',
            file=sys.stderr,
        )
    return 1 if held else 0


def install_pre_push(root: pathlib.Path) -> pathlib.Path:
    """add the ``--pre-push`` call to the ``pre-push`` hook of the repository.

    `install_pre_push` creates the hook file when the repository has none, and
    does not change a hook file that has the call.

    Returns:
        the path of the hook file

    Raises:
        OSError: when the hook file cannot be written
    """
    hook = root / run_git(root, 'rev-parse', '--git-path', 'hooks/pre-push')
    text = hook.read_text() if hook.exists() else '#!/bin/sh\n'
    if HOOK_MARK not in text:
        hook.parent.mkdir(parents=True, exist_ok=True)
        hook.write_text(text.rstrip('\n') + '\n' + HOOK_LINE + '\n')
        hook.chmod(0o755)
    return hook


def install_hooks(args: list[str]) -> int:
    """add the ``--pre-push`` call to the ``pre-push`` hook of the repository."""
    root, _ = locate()
    print(f'prose gate: {install_pre_push(root)} runs the gate before a push')
    return 0


DOCSTRING_KINDS = frozenset([
    'module', 'class', 'function', 'coordinate', 'property', 'attribute',
])  # fmt: skip

# the heading that opens each part of the rules, with the item kinds that are
# reviewed against the part; None selects every kind
RULE_PARTS: tuple[tuple[str, frozenset[str] | None], ...] = (
    ('  - **Rules.**', None),
    ('  - **Recipes.**', None),
    ('  - **Mechanics.**', None),
    ('  - **Not written.**', None),
    (
        '  - **Paragraph rules.**',
        DOCSTRING_KINDS - {'attribute'} | {'paragraph', 'message'},
    ),
    ('  - **Reader memory.**', None),
    ('  - **Commit messages.**', frozenset(['message'])),
    ('  - **Check.**', None),
    ('- **Comments:**', frozenset(['comment'])),
    ('- **Docstrings**', DOCSTRING_KINDS),
)

RULES_PLACES = {
    'end': 'at the end of this prompt',
    'start': 'before the items',
    'system': 'in the system prompt',
}


def prose_rules(agents_md: str, kinds: Iterable[str] | None = None) -> str:
    """return the lines of `agents_md` from the "Prose in code" bullet to "## Testing".

    Args:
        kinds: the kinds of the items under review; a part that `RULE_PARTS`
            assigns only to kinds outside `kinds` is omitted, and None selects
            every part
    """
    start = agents_md.find('- **Prose in code')
    stop = agents_md.find('\n## Testing')
    if start < 0:
        return agents_md
    rules = agents_md[start : stop if stop > start else None]
    if kinds is None:
        return rules

    wanted = set(kinds)
    starts = [rules.find(heading) for heading, _ in RULE_PARTS]
    if any(a < 0 or a >= b for a, b in zip(starts, [*starts[1:], len(rules)])):
        return rules
    kept = [rules[: starts[0]]]
    for (_, readers), a, b in zip(RULE_PARTS, starts, [*starts[1:], len(rules)]):
        if readers is None or wanted & readers:
            kept.append(rules[a:b])
    return ''.join(kept)


def excerpt(source: str, item) -> str:
    """return the numbered source lines of the object described by `item`.

    The excerpt is the innermost function or class that contains the first line of
    `item`. The excerpt is the lines of `item` and the 30 lines on each side when
    the file is not Python or a function or class does not contain that line. At
    most `EXCERPT_LINES` lines are returned.
    """
    import ast

    lines = source.splitlines()
    first, last = max(1, item.start - 30), min(len(lines), item.end + 30)
    if item.path.endswith('.py'):
        best = None
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                top = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                end = node.end_lineno or node.lineno
                inside = top <= item.start <= end
                if inside and (best is None or top >= best[0]):
                    best = (top, end)
        if best is not None:
            first, last = best
    last = min(last, first + EXCERPT_LINES - 1)
    return '\n'.join(f'{n:5d}  {lines[n - 1]}' for n in range(first, last + 1))


def prompt_for(
    batch: list[int],
    items: list,
    numbered: dict,
    findings: dict,
    context: str | dict[int, str],
    rules: str = '',
    excerpts: dict | None = None,
    rules_position: str = 'end',
) -> str:
    """return the reviewer prompt for the items of `items` at the indexes in `batch`.

    Args:
        context: the commit context shown with each item of kind ``'message'``, or
            a dict of contexts keyed by the index of the item
        rules_position: ``'end'``, ``'start'``, or ``'system'``, for `rules` after
            the items, before the items, or absent from the prompt
    """
    blocks = []
    listing = []
    for n in batch:
        item = items[n]
        flags = sorted({f'{f.rule}: {f.text}' for f in findings[n]})
        lines = [
            (
                f'### item {n}: {item.kind} `{item.qualname}` in {item.path}, '
                f'lines {item.start}-{item.end}'
            ),
            'text:',
            item.text.strip('\n'),
            'sentences:',
            *[f'  {k}. {s}' for k, s in enumerate(numbered[n])],
            'flags: ' + ('; '.join(flags) if flags else 'none'),
        ]
        shown = context.get(n, '') if isinstance(context, dict) else context
        if item.kind == 'message' and shown:
            lines.append('context (not under review): ' + shown)
        if excerpts and excerpts.get(n):
            lines += ['source (not under review):', excerpts[n]]
        blocks.append('\n'.join(lines))
        listing.append({'item': n, 'sentences': len(numbered[n])})
    head = INSTRUCTIONS.replace('RULES_PLACE', RULES_PLACES[rules_position])
    body = '\n\n'.join(blocks) + '\n\nITEMS_JSON: ' + json.dumps(listing)
    section = '## Rules\n\n' + rules + '\n'
    if rules_position == 'start':
        return head + '\n' + section + '\n## Items\n\n' + body + '\n'
    if rules_position == 'system':
        return head + '\n## Items\n\n' + body + '\n'
    return head + '\n## Items\n\n' + body + '\n\n' + section


def reviewer_settings(
    model: str | None = None, effort: str | None = None
) -> tuple[str, str]:
    """return the model and the effort level of the reviewer.

    Args:
        model: None selects `STRIQT_PROSE_GATE_MODEL`, then `DEFAULT_MODEL`
        effort: None selects `STRIQT_PROSE_GATE_EFFORT`, then `DEFAULT_EFFORT`
    """
    import os

    model = model or os.environ.get('STRIQT_PROSE_GATE_MODEL') or DEFAULT_MODEL
    effort = effort or os.environ.get('STRIQT_PROSE_GATE_EFFORT') or DEFAULT_EFFORT
    return model, effort


def reviewer_argv(
    model: str, effort: str | None, tools: str, system: str = ''
) -> list[str]:
    """return the `claude` command for one reviewer run.

    Args:
        effort: the value of the ``--effort`` option; None selects a command
            without ``--effort``
        tools: the comma-separated tool names; ``''`` selects a run without tools
        system: text appended to the system prompt; ``''`` selects the system
            prompt without added text
    """
    argv = [
        'claude', '-p', '--bare', '--tools', tools,
        '--model', model, '--output-format', 'json',
        '--json-schema', json.dumps(VERDICT_SCHEMA), '--no-session-persistence',
    ]  # fmt: skip
    if effort:
        argv += ['--effort', effort]
    if system:
        argv += ['--append-system-prompt', system]
    return argv


def review_one(
    prompt: str,
    root: str,
    *,
    model: str,
    effort: str | None,
    tools: str,
    timeout: float = REVIEW_TIMEOUT_S,
    system: str = '',
    running: set | None = None,
) -> tuple[list[dict], dict]:
    """return the verdicts and the envelope from one reviewer run on `prompt`.

    The envelope is the JSON object printed by ``claude --output-format json``. With
    `STRIQT_PROSE_GATE_REVIEWER` set, the envelope is the object printed by the
    command in `STRIQT_PROSE_GATE_REVIEWER`, without the ``verdicts`` key.

    Args:
        root: the working directory of the reviewer
        timeout: the limit on the duration of the run, in s
        system: text appended to the system prompt of the `claude` run, and not
            read when `STRIQT_PROSE_GATE_REVIEWER` is set
        running: a set that contains the `subprocess.Popen` object of the reviewer
            for the duration of the run; None selects no record

    Raises:
        RuntimeError: when the reviewer run exits with a nonzero code, or when the
            `claude` run reports an error or returns no structured output
        subprocess.TimeoutExpired: when the duration of the run exceeds `timeout`
    """
    import os
    import shlex
    import subprocess

    custom = os.environ.get('STRIQT_PROSE_GATE_REVIEWER')
    argv = (
        shlex.split(custom) if custom else reviewer_argv(model, effort, tools, system)
    )
    pipe = subprocess.PIPE
    proc = subprocess.Popen(
        argv, cwd=root, stdin=pipe, stdout=pipe, stderr=pipe, text=True
    )
    if running is not None:
        running.add(proc)
    try:
        stdout, stderr = proc.communicate(prompt, timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise
    finally:
        if running is not None:
            running.discard(proc)
    if proc.returncode != 0:
        raise RuntimeError(f'reviewer exited {proc.returncode}: {stderr[-400:]}')
    out = json.loads(stdout)
    if custom:
        return list(out['verdicts']), {k: v for k, v in out.items() if k != 'verdicts'}
    if out.get('is_error') or 'structured_output' not in out:
        raise RuntimeError(f'reviewer error: {str(out.get("result"))[:400]}')
    return list(out['structured_output']['verdicts']), out


def review(
    items: list,
    numbered: dict,
    findings: dict,
    root: str,
    context: str = '',
    rules: str = '',
    excerpts: dict | None = None,
    *,
    model: str | None = None,
    effort: str | None = None,
    max_workers: int = MAX_REVIEWERS,
    tools: str = REVIEWER_TOOLS,
) -> list[dict]:
    """return the verdict list for every item, from one reviewer run per item.

    When a reviewer run raises, `review` kills the reviewer runs in progress, does
    not start the queued runs, and raises the exception of that run.

    Args:
        max_workers: the upper bound on the count of reviewer runs in progress at
            one time

    Raises:
        RuntimeError: when a reviewer run exits with a nonzero code, or when the
            `claude` run reports an error or does not return structured output
        subprocess.TimeoutExpired: when the duration of a reviewer run exceeds
            `REVIEW_TIMEOUT_S`
    """
    import threading
    from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait

    model, effort = reviewer_settings(model, effort)
    system = '## Rules\n\n' + rules + '\n'
    running: set = set()
    stopped = threading.Event()

    def run(batch: list[int]) -> list[dict]:
        if stopped.is_set():
            raise RuntimeError('reviewer run not started')
        prompt = prompt_for(
            batch, items, numbered, findings, context, rules, excerpts, 'system'
        )
        return review_one(
            prompt,
            root,
            model=model,
            effort=effort,
            tools=tools,
            system=system,
            running=running,
        )[0]

    batches = [[n] for n in range(len(items))]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(run, batch) for batch in batches]
        done, _ = wait(futures, return_when=FIRST_EXCEPTION)
        failed = [f for f in futures if f in done and f.exception() is not None]
        if failed:
            # a `claude` run that cannot reach the model exits only after a series
            # of retries, so `review` does not wait for the other runs to exit
            stopped.set()
            for future in futures:
                future.cancel()
            for proc in list(running):
                proc.kill()
            error = failed[0].exception()
            assert error is not None
            raise error
        return [v for future in futures for v in future.result()]


def judge(items: list, numbered: dict, verdicts: list[dict]) -> list[str]:
    """return one line per sentence that fails, has no verdict, or has no evidence."""
    by_key = {(v.get('item'), v.get('sentence')): v for v in verdicts}
    failures = []
    for n, item in enumerate(items):
        for k, sentence in enumerate(numbered[n]):
            where = (
                f'- {item.path}:{item.start} {item.qualname} [{k}] "{sentence[:160]}"'
            )
            verdict = by_key.get((n, k))
            if verdict is None:
                failures.append(f'{where}: no verdict from the reviewer')
            elif verdict.get('verdict') != 'pass':
                failures.append(
                    f'{where}: {verdict.get("rule")}: {verdict.get("evidence")}'
                )
            elif len(str(verdict.get('evidence', '')).strip()) < 12:
                failures.append(f'{where}: a pass without evidence')
    return failures


def record(
    root,
    items: list,
    numbered: dict,
    verdicts: list[dict],
    failures: list[str],
    elapsed: float,
) -> None:
    """write the sentences and verdicts of one review under `claude-outputs/prose-gate`."""
    import datetime

    by_key = {(v.get('item'), v.get('sentence')): v for v in verdicts}
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    count = sum(len(sentences) for sentences in numbered.values())
    lines = [
        f'# Prose gate review {stamp} ({"denied" if failures else "passed"})',
        '',
        f'{len(items)} items, {count} sentences, reviewed in {elapsed:.0f} s',
        '',
    ]
    for n, item in enumerate(items):
        lines.append(f'## {item.path}:{item.start} `{item.qualname}` ({item.kind})')
        for k, sentence in enumerate(numbered[n]):
            v = by_key.get((n, k), {})
            lines.extend((
                f'- **{v.get("verdict", "missing")}** [{v.get("rule", "")}] {sentence}',
                f'  - {v.get("evidence", "")}',
            ))
        lines.append('')
    out = root / 'claude-outputs' / 'prose-gate'
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{stamp}-{len(items)}-items.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    options = {
        '--check': check,
        '--defer': defer,
        '--finish': finish,
        '--fixup': fixup,
        '--reword': reword,
        '--status': status,
        '--pre-push': pre_push,
        '--install-hooks': install_hooks,
    }
    if sys.argv[1:2] and sys.argv[1] in options:
        sys.exit(options[sys.argv[1]](sys.argv[2:]))
    sys.exit(main())
