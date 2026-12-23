"""Quiz the user on the sentence verdicts recorded by the prose gate.

``python3 tests/prose_quiz.py`` shows one recorded verdict per screen and appends each
answer to a JSON-lines file. ``python3 tests/prose_quiz.py --summary`` tallies the
answers by rule. The module imports only the standard library, `prose_gate`, and
`prose_lint`.
"""

from __future__ import annotations as __

import argparse
import collections
import dataclasses
import datetime
import hashlib
import itertools
import json
import pathlib
import random
import re
import shutil
import sys
import textwrap
from collections.abc import Iterable, Iterator
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from prose_lint import Item

ROOT = pathlib.Path(__file__).resolve().parent.parent
RECORDS = pathlib.PurePath('claude-outputs', 'prose-gate')
ANSWERS = pathlib.PurePath('claude-outputs', 'prose-quiz', 'answers.jsonl')

HEADER = re.compile(
    r'^## (?P<path>.+):(?P<start>\d+) `(?P<qualname>.*)` \((?P<kind>\w+)\)$'
)
SENTENCE = re.compile(
    r'^- \*\*(?P<verdict>\w+)\*\* \[(?P<rule>[^\]]*)\] (?P<sentence>.*)$'
)
EVIDENCE = re.compile(r'^  - (?P<evidence>.*)$')
STAMP = re.compile(r'^(\d{4})(\d{2})(\d{2})-\d{6}')

# the rule ids defined by a numbered step of `prose_gate.INSTRUCTIONS`, with the step
INSTRUCTION_RULES = {'fact': 2, 'contract': 5}

# a `fact` rejection is judged against the staged source, which no record stores
LAST_RULES = frozenset(['fact'])

MIN_RULE_ITEMS = 3

FAIL_REASONS = (
    ('reviewer-error', 'the sentence is fine, and the rule as written allows it'),
    ('rule-too-strict', 'the sentence is fine, but the rule as written rejects it'),
    ('other-rule', 'the sentence is bad, but under a different rule'),
    (
        'wrong-evidence',
        'the sentence is bad under this rule, but the evidence is wrong',
    ),
)
PASS_REASONS = (
    ('should-fail', 'the sentence should fail under an existing rule'),
    ('rule-gap', 'the sentence should fail, and no rule covers it'),
)
RULE_PROMPTS = frozenset(['other-rule', 'should-fail'])

KEYS = (
    '[Enter] agree   [d] disagree   [u] unsure   [n] agree + note\n'
    '[c] code   [r] rule text   [b] back   [s] skip   [q] quit'
)


@dataclasses.dataclass(frozen=True)
class Verdict:
    record: str
    """file name of the review record"""
    path: str
    start: int
    qualname: str
    kind: str
    index: int
    """position of the sentence in the item, from 0"""
    sentence: str
    verdict: str
    """``'pass'``, ``'fail'``, or ``'missing'``"""
    rule: str
    evidence: str
    neighbors: tuple[str, ...] = ()
    """every sentence of the item in the record, in order"""


@dataclasses.dataclass(frozen=True)
class QuizItem:
    verdict: Verdict
    """the verdict shown for an answer"""
    passes: int = 0
    """count of the recorded reviews that passed the sentence"""
    fails: int = 0
    """count of the recorded reviews that rejected the sentence"""
    counter: Verdict | None = None
    """the latest pass of a rejected sentence; None for an uncontested sentence"""


# %% records


def parse_record(text: str, name: str) -> list[Verdict]:
    """return the sentence verdicts in the review record `text`, in order.

    Args:
        text: a record in the layout written by `prose_gate.record`
        name: the file name of the record
    """
    items: list[tuple[dict, list[dict]]] = []
    target = None
    for line in text.splitlines():
        header, sentence = HEADER.match(line), SENTENCE.match(line)
        evidence = EVIDENCE.match(line)
        if header:
            items.append((header.groupdict(), []))
            target = None
        elif not items:
            continue
        elif sentence:
            items[-1][1].append({**sentence.groupdict(), 'evidence': ''})
            target = 'sentence'
        elif evidence and target == 'sentence':
            items[-1][1][-1]['evidence'] = evidence['evidence']
            target = 'evidence'
        elif target and line.strip():
            # a sentence or an evidence string with a line break continues here
            items[-1][1][-1][target] += ' ' + line.strip()

    out = []
    for head, rows in items:
        neighbors = tuple(row['sentence'] for row in rows)
        out.extend(
            Verdict(
                record=name,
                path=head['path'],
                start=int(head['start']),
                qualname=head['qualname'],
                kind=head['kind'],
                index=k,
                sentence=row['sentence'],
                verdict=row['verdict'],
                rule=row['rule'].strip('` ').lower(),
                evidence=row['evidence'],
                neighbors=neighbors,
            )
            for k, row in enumerate(rows)
        )
    return out


def parse_records(directories: Iterable[pathlib.Path]) -> list[Verdict]:
    """return the verdicts in every ``*.md`` record under `directories`, oldest first."""
    paths = {p.name: p for d in directories if d.is_dir() for p in d.glob('*.md')}
    return [
        v for name in sorted(paths) for v in parse_record(paths[name].read_text(), name)
    ]


def item_key(verdict: Verdict) -> str:
    """return the id under which the answer for `verdict` is stored."""
    fields = [
        verdict.path,
        verdict.qualname,
        verdict.sentence,
        verdict.verdict,
        verdict.rule,
    ]
    return hashlib.sha1(json.dumps(fields).encode()).hexdigest()[:16]


def build_pool(verdicts: Iterable[Verdict]) -> list[QuizItem]:
    """return one quiz item per distinct (sentence, rejecting rule), and per passed sentence.

    A sentence with a rejection gives one item for each rule that rejected it, with the
    latest rejection under that rule. A sentence without a rejection gives one item with
    its latest pass.

    Args:
        verdicts: the recorded verdicts, oldest first
    """
    groups: dict[tuple[str, str, str], list[Verdict]] = {}
    for v in verdicts:
        groups.setdefault((v.path, v.qualname, v.sentence), []).append(v)

    pool = []
    for group in groups.values():
        passes = [v for v in group if v.verdict == 'pass']
        fails = [v for v in group if v.verdict == 'fail']
        latest = {v.rule: v for v in fails}
        counter = passes[-1] if passes else None
        pool.extend(
            QuizItem(v, len(passes), len(fails), counter) for v in latest.values()
        )
        if passes and not fails:
            pool.append(QuizItem(passes[-1], len(passes)))
    return pool


def round_robin(items: list[QuizItem], rng: random.Random) -> list[QuizItem]:
    """return `items` in shuffled order, cycling through the rules by descending count.

    The rules with fewer than `MIN_RULE_ITEMS` items in `items` take one turn in the
    cycle between them.
    """
    sizes = collections.Counter(item.verdict.rule for item in items)
    by_rule: dict[str, list[QuizItem]] = {}
    for item in items:
        rule = item.verdict.rule
        by_rule.setdefault(rule if sizes[rule] >= MIN_RULE_ITEMS else '', []).append(
            item
        )
    queues = sorted(by_rule.values(), key=len, reverse=True)
    for queue in queues:
        rng.shuffle(queue)
    rows = itertools.zip_longest(*queues)
    return [item for row in rows for item in row if item is not None]


def order_pool(
    pool: list[QuizItem],
    seed: int = 0,
    only: str | None = None,
    rule: str | None = None,
) -> list[QuizItem]:
    """return the items of `pool` in the order of presentation.

    Contested rejections come first, then the other rejections, each group cycling
    through the rules. A rejection under `fact` follows every other rejection unless
    `rule` is ``'fact'``. One pass follows every 3 rejections.

    Args:
        seed: seed of the shuffle within each rule; one seed gives one order
        only: ``'contested'``, ``'fail'``, or ``'pass'`` keeps that class of item; None
            keeps every item
        rule: keeps the items with this rule id; None keeps every rule
    """
    rng = random.Random(seed)
    if rule is not None:
        pool = [item for item in pool if item.verdict.rule == rule]
    fails = [item for item in pool if item.verdict.verdict == 'fail']
    passes = [item for item in pool if item.verdict.verdict == 'pass']
    rng.shuffle(passes)
    if only == 'pass':
        return passes

    def late(item: QuizItem) -> bool:
        return rule is None and item.verdict.rule in LAST_RULES

    contested = round_robin([i for i in fails if i.counter and not late(i)], rng)
    plain = round_robin([i for i in fails if not i.counter and not late(i)], rng)
    last = round_robin([i for i in fails if late(i)], rng)
    if only == 'contested':
        return contested + [i for i in last if i.counter]
    primary = contested + plain + last
    if only == 'fail':
        return primary

    out, spare = [], iter(passes)
    for n, item in enumerate(primary, 1):
        out.append(item)
        if n % 3 == 0:
            out.extend(itertools.islice(spare, 1))
    return out + list(spare)


# %% answers


def read_answers(path: pathlib.Path) -> dict[str, dict]:
    """return the last answer for each item key in the JSON-lines file `path`.

    A line with a `retracted` key removes the answer for that item key.
    """
    answers: dict[str, dict] = {}
    if not path.exists():
        return answers
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if 'retracted' in entry:
            answers.pop(entry['retracted'], None)
        else:
            answers[entry['key']] = entry
    return answers


def append_line(path: pathlib.Path, entry: dict) -> None:
    """append `entry` to the JSON-lines file `path`, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(entry) + '\n')


def answer_entry(
    item: QuizItem, answer: str, reason: str = '', other_rule: str = '', note: str = ''
) -> dict:
    """return the answers-file line for `item`.

    Args:
        answer: ``'agree'``, ``'disagree'``, ``'unsure'``, or ``'skip'``
        reason: for a disagreement, the first field of an entry of `FAIL_REASONS` or
            `PASS_REASONS`
        other_rule: the rule id that the user names in place of the recorded rule
    """
    v = item.verdict
    return {
        'key': item_key(v),
        'answered': datetime.datetime.now().isoformat(timespec='seconds'),
        'path': v.path,
        'qualname': v.qualname,
        'kind': v.kind,
        'sentence': v.sentence,
        'verdict': v.verdict,
        'rule': v.rule,
        'evidence': v.evidence,
        'record': v.record,
        'contested': item.counter is not None,
        'answer': answer,
        'reason': reason,
        'other_rule': other_rule,
        'note': note,
    }


def tally(answers: Iterable[dict]) -> dict[tuple[str, str], collections.Counter]:
    """return the count of each answer, keyed by (verdict, rule).

    A disagreement is counted under its reason, and another answer under its name.
    """
    counts: dict[tuple[str, str], collections.Counter] = {}
    for a in answers:
        counter = counts.setdefault((a['verdict'], a['rule']), collections.Counter())
        counter[a['reason'] if a['answer'] == 'disagree' else a['answer']] += 1
    return counts


def summarize(answers: Iterable[dict]) -> str:
    """return a table of the answers by rule, then the disagreements and the notes."""
    answers = list(answers)
    columns = ['agree', *(r for r, _ in FAIL_REASONS + PASS_REASONS), 'unsure', 'skip']
    lines = [f'{len(answers)} answers', '']
    lines.append(f'{"verdict":8}{"rule":18}' + ''.join(f'{c:>17}' for c in columns))
    for (verdict, rule), counter in sorted(tally(answers).items()):
        cells = ''.join(f'{counter[c] or "":>17}' for c in columns)
        lines.append(f'{verdict:8}{rule:18}{cells}')

    noted = [a for a in answers if a['answer'] == 'disagree' or a['note']]
    noted.sort(key=lambda a: (a['verdict'], a['rule'], a['reason']))
    for a in noted:
        label = a['reason'] or a['answer']
        if a['other_rule']:
            label += f' -> {a["other_rule"]}'
        lines.extend((
            '',
            f'{a["verdict"]} [{a["rule"]}] {label}   {a["path"]} `{a["qualname"]}`',
            f'  {a["sentence"]}',
        ))
        if a['note']:
            lines.append(f'  note: {a["note"]}')
    return '\n'.join(lines)


# %% context


def locate_item(root: pathlib.Path, verdict: Verdict) -> tuple[Item, str] | None:
    """return the `prose_lint.Item` that `verdict` describes and the source of its file.

    A docstring is matched by qualified name, and a comment or a paragraph by the text
    of the sentence. The return value is None when the file under `root` has no match.
    """
    import prose_lint

    path = root / verdict.path
    if not path.is_file():
        return None
    source = path.read_text()
    try:
        if verdict.path.endswith('.py'):
            items = list(prose_lint.iter_items(source, verdict.path))
        else:
            items = list(prose_lint.iter_paragraphs(source, verdict.path))
    except SyntaxError:
        return None
    by_text = verdict.kind in {'comment', 'paragraph'}
    for item in items:
        if item.kind != verdict.kind:
            continue
        if by_text and verdict.sentence in prose_lint.sentences(item.text):
            return item, source
        if not by_text and item.qualname == verdict.qualname:
            return item, source
    return None


def code_context(root: pathlib.Path, verdict: Verdict) -> str:
    """return the numbered lines of the object that `verdict` describes, from `root`."""
    import prose_gate

    if verdict.kind == 'message':
        return 'a commit message has no source'
    found = locate_item(root, verdict)
    if found is None:
        return f'{verdict.path} `{verdict.qualname}` is not in the current source'
    item, source = found
    head = f'current source, {verdict.path} (the sentence may have been rewritten)'
    return f'{head}\n{prose_gate.excerpt(source, item)}'


def rule_text(rule: str, agents_md: str) -> str:
    """return the text that defines the rule id `rule`, or '' when no text has that id.

    The text is the ``- **`<rule>`:`` bullet of `agents_md` with the lines nested under
    the bullet, or the step of `prose_gate.INSTRUCTIONS` for `fact` and `contract`.
    """
    import prose_gate

    if rule in INSTRUCTION_RULES:
        step = INSTRUCTION_RULES[rule]
        found = re.search(
            rf'^{step}\. .*?(?=^{step + 1}\. )',
            prose_gate.INSTRUCTIONS,
            re.MULTILINE | re.DOTALL,
        )
        return ' '.join(found.group(0).split()) if found else ''

    lines = prose_gate.prose_rules(agents_md).splitlines()
    bullet = re.compile(rf'^(\s*)- \*\*`{re.escape(rule)}`:')
    for n, line in enumerate(lines):
        found = bullet.match(line)
        if not found:
            continue
        indent = len(found.group(1))
        kept = [line]
        for later in lines[n + 1 :]:
            if later.strip() and len(later) - len(later.lstrip()) <= indent:
                break
            kept.append(later)
        return '\n'.join(kept).rstrip()
    return ''


# %% session


def read_key(stdin: IO[str]) -> str:
    """return one key from `stdin`: ``'enter'``, ``'q'`` at the end of input, or a character.

    A terminal is read one keypress at a time, and another stream one line at a time,
    with the first character of the line as the key.
    """
    if stdin.isatty():
        import termios
        import tty

        fd = stdin.fileno()
        saved = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            char = stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        if char in {'\r', '\n'}:
            return 'enter'
        return 'q' if char in {'', '\x04'} else char.lower()

    line = stdin.readline()
    if not line:
        return 'q'
    return line.strip()[:1].lower() or 'enter'


def read_line(prompt: str, stdin: IO[str], stdout: IO[str]) -> str:
    """return one stripped line from `stdin`, after writing `prompt` to `stdout`."""
    stdout.write(prompt)
    stdout.flush()
    return stdin.readline().strip()


def wrap(text: str, width: int, indent: str = '  ') -> str:
    return textwrap.fill(text, width, initial_indent=indent, subsequent_indent=indent)


def reviewed_on(record: str) -> str:
    found = STAMP.match(record)
    return '-'.join(found.groups()) if found else record


def render(item: QuizItem, position: str, width: int, bold: bool = False) -> str:
    """return the screen for `item`: the sentence among its neighbors, then the verdict.

    Args:
        position: the label of the item in the session, e.g., ``'3/20'``
        width: the column at which the text wraps
        bold: whether the sentence and the verdict carry ANSI bold codes
    """
    v = item.verdict
    on, off = ('\x1b[1m', '\x1b[0m') if bold else ('', '')
    lines = [
        (
            f'[{position}]  {v.path}  `{v.qualname}`  ({v.kind})   '
            f'reviewed {reviewed_on(v.record)}'
        ),
        '',
    ]
    first, last = max(0, v.index - 4), min(len(v.neighbors), v.index + 3)
    if first:
        lines.append(f'  ... {first} earlier')
    for k in range(first, last):
        if k == v.index:
            lines.append(on + wrap(v.neighbors[k], width, '> ') + off)
        else:
            lines.append(wrap(v.neighbors[k], width))
    if last < len(v.neighbors):
        lines.append(f'  ... {len(v.neighbors) - last} later')

    if v.verdict == 'fail':
        plural = '' if item.passes == 1 else 's'
        also = (
            f'   (passed in {item.passes} other review{plural})' if item.passes else ''
        )
        lines.extend(('', f'{on}REJECTED [{v.rule}]{off}{also}'))
    else:
        plural = '' if item.passes == 1 else 's'
        lines.extend(('', f'{on}PASSED{off}   ({item.passes} review{plural})'))
    lines.append(wrap(v.evidence, width))
    if item.counter is not None:
        when = reviewed_on(item.counter.record)
        lines.extend((
            '',
            f'the review on {when} passed it:',
            wrap(item.counter.evidence, width),
        ))
    return '\n'.join(lines)


def ask_reason(item: QuizItem, stdin: IO[str], stdout: IO[str]) -> dict | None:
    """return the `reason`, `other_rule`, and `note` of a disagreement with `item`.

    The return value is None when the key is not the number of a listed reason.
    """
    reasons = FAIL_REASONS if item.verdict.verdict == 'fail' else PASS_REASONS
    for n, (_, text) in enumerate(reasons, 1):
        stdout.write(f'  [{n}] {text}\n')
    stdout.write('  [other key] cancel\n')
    stdout.flush()
    key = read_key(stdin)
    if not key.isdigit() or not 1 <= int(key) <= len(reasons):
        return None
    reason = reasons[int(key) - 1][0]
    other = read_line('  rule id: ', stdin, stdout) if reason in RULE_PROMPTS else ''
    note = read_line('  note (Enter for none): ', stdin, stdout)
    return {'reason': reason, 'other_rule': other, 'note': note}


def run_session(
    items: list[QuizItem],
    answers: pathlib.Path,
    stdin: IO[str],
    stdout: IO[str],
    root: pathlib.Path = ROOT,
    agents_md: str = '',
) -> collections.Counter:
    """show each of `items` and append each answer to `answers`; return the answer counts.

    The session ends after the last item, at the ``q`` key, or at the end of `stdin`.
    The ``b`` key appends a retraction of the previous answer and shows that item again.

    Args:
        answers: the JSON-lines file of answers; an answer is written before the next
            item is shown
        root: the checkout in which the ``c`` key looks up the source of an item
        agents_md: the text of ``AGENTS.md`` from which the ``r`` key reads a rule
    """
    width = min(shutil.get_terminal_size().columns, 100)
    bold = stdout.isatty()
    given: list[dict] = []
    n = 0
    while n < len(items):
        item = items[n]
        stdout.write(
            f'\n{"-" * width}\n{render(item, f"{n + 1}/{len(items)}", width, bold)}\n'
        )
        entry = None
        while entry is None:
            stdout.write(f'\n{KEYS}\n')
            stdout.flush()
            key = read_key(stdin)
            if key == 'enter':
                entry = answer_entry(item, 'agree')
            elif key == 'n':
                note = read_line('  note: ', stdin, stdout)
                entry = answer_entry(item, 'agree', note=note)
            elif key == 'u':
                note = read_line('  note (Enter for none): ', stdin, stdout)
                entry = answer_entry(item, 'unsure', note=note)
            elif key == 's':
                entry = answer_entry(item, 'skip')
            elif key == 'd':
                reason = ask_reason(item, stdin, stdout)
                if reason is not None:
                    entry = answer_entry(item, 'disagree', **reason)
            elif key == 'c':
                stdout.write(f'\n{code_context(root, item.verdict)}\n')
            elif key == 'r':
                text = rule_text(item.verdict.rule, agents_md)
                text = text or f'no rule text has the id `{item.verdict.rule}`'
                stdout.write(
                    '\n' + '\n'.join(wrap(t, width) for t in text.splitlines()) + '\n'
                )
            elif key == 'b' and given:
                append_line(answers, {'retracted': given.pop()['key']})
                n -= 1
                break
            elif key == 'q':
                return collections.Counter(e['answer'] for e in given)
        if entry is not None:
            append_line(answers, entry)
            given.append(entry)
            n += 1
    return collections.Counter(e['answer'] for e in given)


# %% command line


def home() -> pathlib.Path:
    """return the main checkout of the repository, or `ROOT` when git does not name one."""
    import subprocess

    import prose_gate

    try:
        common = prose_gate.run_git(ROOT, 'rev-parse', '--git-common-dir')
    except (OSError, subprocess.CalledProcessError):
        return ROOT
    parent = (ROOT / common).resolve().parent
    return parent if (parent / 'tests').is_dir() else ROOT


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--summary', action='store_true', help='tally the answers and exit')
    p.add_argument('-n', '--count', type=int, default=20, help='items in the session')
    p.add_argument('--rule', help='ask only about verdicts with this rule id')
    p.add_argument(
        '--only', choices=('contested', 'fail', 'pass'), help='ask only this class'
    )
    p.add_argument(
        '--records',
        type=pathlib.Path,
        action='append',
        help=f'directory of review records (default: {RECORDS} in this checkout and '
        'in the main checkout)',
    )
    p.add_argument(
        '--answers',
        type=pathlib.Path,
        help=f'JSON-lines file of answers (default: {ANSWERS} in the main checkout)',
    )
    p.add_argument('--seed', type=int, default=0, help='seed of the order of the items')
    return p


def pending(pool: list[QuizItem], answered: Iterable[str]) -> Iterator[QuizItem]:
    """yield the items of `pool` without an answer; iteration ends with `pool`."""
    done = set(answered)
    return (item for item in pool if item_key(item.verdict) not in done)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    answers = args.answers or home() / ANSWERS
    if args.summary:
        print(summarize(read_answers(answers).values()))
        return 0

    records = args.records or list(dict.fromkeys([ROOT / RECORDS, home() / RECORDS]))
    pool = order_pool(
        build_pool(parse_records(records)), args.seed, args.only, args.rule
    )
    todo = list(pending(pool, read_answers(answers)))
    if not todo:
        print(f'no item is left to answer ({len(pool)} match); answers: {answers}')
        return 0
    print(f'{len(todo)} of {len(pool)} items are unanswered; answers go to {answers}')

    agents = ROOT / 'AGENTS.md'
    try:
        counts = run_session(
            todo[: args.count],
            answers,
            sys.stdin,
            sys.stdout,
            agents_md=agents.read_text() if agents.exists() else '',
        )
    except KeyboardInterrupt:
        counts = None
    total = len(read_answers(answers))
    if counts is not None:
        parts = ', '.join(f'{k} {n}' for k, n in sorted(counts.items())) or 'none'
        print(f'\nthis session: {parts}')
    print(f'\n{total} answers in {answers}')
    print('python3 tests/prose_quiz.py --summary   tallies them by rule')
    return 0


if __name__ == '__main__':
    sys.exit(main())
