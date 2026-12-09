"""deny a `git commit` from Claude Code when staged prose breaks a rule of AGENTS.md.

The hook reads 4 environment variables:

- `STRIQT_PROSE_GATE`: the hook allows every commit when the value is ``off``
- `STRIQT_PROSE_GATE_MODEL`: the model of the reviewer, ``opus`` by default
- `STRIQT_PROSE_GATE_EFFORT`: the value of the ``--effort`` option of the reviewer,
  ``medium`` by default
- `STRIQT_PROSE_GATE_REVIEWER`: a command run in place of the reviewer, with the
  prompt on stdin and the verdict object as JSON on stdout
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterable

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
    if 'git' not in command or 'commit' not in command:
        return 0

    import os

    if os.environ.get('STRIQT_PROSE_GATE', '').lower() == 'off':
        return 0
    try:
        reason = decide(command, payload.get('cwd') or os.getcwd())
    except Exception as ex:  # a failure of the gate denies the commit
        import traceback

        tail = traceback.format_exc().strip().splitlines()[-3:]
        reason = f'the prose gate failed and denies the commit: {ex!r}\n' + '\n'.join(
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


def parse_commit(command: str, cwd: str) -> dict | None:
    """return the commit that `command` runs, or None when the command runs none.

    Returns:
        a dict with ``'cwd'``, ``'message'`` (None when the command gives none), and
        ``'problem'`` (a reason to deny the command unreviewed, or None)
    """
    import os

    stripped, bodies = strip_heredocs(command)
    commit = None
    staged_before = False
    for words in simple_commands(stripped.replace('\n', ' ; ')):
        while words and '=' in words[0] and not words[0].startswith('-'):
            words = words[1:]
        if words[:1] == ['cd'] and len(words) > 1:
            cwd = os.path.join(cwd, os.path.expanduser(words[1]))
            continue
        if words[:1] != ['git']:
            continue
        rest = words[1:]
        while rest and rest[0].startswith('-'):
            if rest[0] == '-C' and len(rest) > 1:
                cwd = os.path.join(cwd, rest[1])
            rest = rest[2:] if rest[0] in ('-C', '-c') else rest[1:]
        if not rest:
            continue
        if rest[0] in INDEX_COMMANDS:
            staged_before = True
        if rest[0] == 'commit' and commit is None:
            commit = {'args': rest[1:], 'cwd': cwd}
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
    import subprocess

    commit = parse_commit(command, cwd)
    if commit is None:
        return None

    def git(*args: str) -> str:
        return subprocess.run(
            ['git', *args],
            cwd=commit['cwd'],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    here = pathlib.Path(__file__).resolve().parent.parent
    common = pathlib.Path(commit['cwd'], git('rev-parse', '--git-common-dir')).resolve()
    own = subprocess.run(
        ['git', 'rev-parse', '--git-common-dir'],
        cwd=here,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if common != pathlib.Path(here, own).resolve():
        return None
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
    return evaluate(items, root, common, context, lambda path: git('show', ':' + path))


def evaluate(
    items: list,
    root: pathlib.Path,
    common: pathlib.Path,
    context: str = '',
    source_of: Callable[[str], str] | None = None,
) -> str | None:
    """return the reason to reject `items`, or None.

    `evaluate` caches the verdicts for an item when `judge` reports no failed
    sentence for the item. The cache key is computed from `GATE_VERSION`, the content of
    AGENTS.md, the model and the effort level of the reviewer, and the path, name,
    kind, and text of the item. An item with cached verdicts is not reviewed.
    """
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
    if all(item.kind == 'message' for item in items):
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
    elapsed = time.monotonic() - started
    failures = judge(pending, numbered, verdicts)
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


def check(paths: list[str]) -> int:
    """run the lint and the reviewer on the prose changed on disk since ``HEAD``.

    `check` prints the reason for a rejection, or the count of changed items when
    every item is accepted.

    Args:
        paths: the files to check, relative to the root of the repository; an empty
            list selects every changed file

    Returns:
        1 when the lint or the reviewer rejects a changed item, otherwise 0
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

    reason = evaluate(items, root, common, '', on_disk) if items else None
    print(reason or f'prose gate: {len(items)} changed items pass')
    return 1 if reason else 0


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
    done = subprocess.run(
        argv, check=False, input=prompt, cwd=root, capture_output=True, text=True,
        timeout=timeout,
    )  # fmt: skip
    if done.returncode != 0:
        raise RuntimeError(f'reviewer exited {done.returncode}: {done.stderr[-400:]}')
    out = json.loads(done.stdout)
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

    Args:
        max_workers: the upper bound on the count of reviewer runs in progress at
            one time

    Raises:
        RuntimeError: when a reviewer run exits with a nonzero code, or when the
            `claude` run reports an error or does not return structured output
        subprocess.TimeoutExpired: when the duration of a reviewer run exceeds
            `REVIEW_TIMEOUT_S`
    """
    from concurrent.futures import ThreadPoolExecutor

    model, effort = reviewer_settings(model, effort)
    system = '## Rules\n\n' + rules + '\n'

    def run(batch: list[int]) -> list[dict]:
        prompt = prompt_for(
            batch, items, numbered, findings, context, rules, excerpts, 'system'
        )
        return review_one(
            prompt, root, model=model, effort=effort, tools=tools, system=system
        )[0]

    batches = [[n] for n in range(len(items))]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return [v for part in pool.map(run, batches) for v in part]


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
    if sys.argv[1:2] == ['--check']:
        sys.exit(check(sys.argv[2:]))
    sys.exit(main())
