"""benchmark the reviewer of `chores/prose_gate.py` across model and effort level"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import pathlib
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / 'chores'), str(HERE / 'tests')]

import prose_gate
import prose_lint

DEFAULT_CORPUS = 'claude-outputs/prose-gate-bench/corpus'
SETS = ('clean', 'planted', 'ambiguous')
PATH_CLASSES = ('src/', 'tests/ .py', 'tests/ .md', 'AGENTS.md', 'message', 'other')
MIN_EVIDENCE = 12
CONTRACT_TAGS = frozenset([
    'contract',
    'docstrings-args',
    'docstring-args',
    'raises',
    'entry-length',
    'class-docstring',
    'class',
    'entries-before-prose',
    'sections',
    'summary-article',
    'docstrings',
    'docstring',
    'summary-line',
    'args',
    'returns',
])
LINT_FLAG_RULES = {'join-and': 'join'}

Cell = tuple[str, str, str]
Verdicts = dict[str, dict[int, list[Any]]]


@dataclasses.dataclass(frozen=True)
class Entry:
    id: str
    set: str
    """``'clean'``, ``'planted'``, or ``'ambiguous'``"""
    item: prose_lint.Item
    excerpt: str
    context: str
    parent: str | None
    defect: dict | None


# %% the corpus


def entry_from(obj: dict) -> Entry:
    """return the corpus entry for one item object of a corpus file."""
    item = prose_lint.Item(
        obj['path'],
        obj['qualname'],
        obj['kind'],
        int(obj['start']),
        int(obj['end']),
        obj['text'],
        obj.get('field') or '',
    )
    return Entry(
        obj['id'],
        obj['set'],
        item,
        obj.get('excerpt') or '',
        obj.get('context') or '',
        obj.get('parent'),
        obj.get('defect'),
    )


def load_corpus(directory: pathlib.Path) -> tuple[str, list[Entry]]:
    """return the pinned commit and the entries of the corpus in `directory`.

    The entries follow the sorted order of the file names, then the order in each
    file.
    """
    commit = json.loads((directory / 'meta.json').read_text())['commit']
    entries: list[Entry] = []
    for path in sorted(directory.glob('*.json')):
        if path.name != 'meta.json':
            entries += [entry_from(obj) for obj in json.loads(path.read_text())]
    return commit, entries


def sentences_of(entry: Entry) -> list[str]:
    return prose_lint.sentences(entry.item.text) or [entry.item.text.strip()]


def path_class(entry: Entry) -> str:
    path = entry.item.path
    if entry.item.kind == 'message' or path.startswith('<'):
        return 'message'
    if path == 'AGENTS.md':
        return 'AGENTS.md'
    if path.startswith('src/'):
        return 'src/'
    if path.startswith('tests/') and path.endswith('.py'):
        return 'tests/ .py'
    if path.startswith('tests/') and path.endswith('.md'):
        return 'tests/ .md'
    return 'other'


def normalize_rule(rule: object) -> str:
    name = str(rule).replace('`', '').strip().lower()
    return 'contract' if name in CONTRACT_TAGS else LINT_FLAG_RULES.get(name, name)


def planted_rule(entry: Entry) -> str:
    """return the normalized rule of the defect planted in `entry`."""
    return normalize_rule((entry.defect or {}).get('rule'))


def corpus_problems(entries: list[Entry]) -> list[str]:
    problems = []
    by_id: dict[str, Entry] = {}
    for entry in entries:
        if entry.id in by_id:
            problems.append(f'{entry.id}: the id repeats')
        by_id[entry.id] = entry
    for entry in entries:
        own = prose_lint.sentences(entry.item.text)
        if not own:
            problems.append(f'{entry.id}: the text has no sentence')
        if entry.set not in SETS:
            problems.append(f'{entry.id}: unknown set {entry.set!r}')
        if entry.set != 'planted':
            if entry.set == 'clean' and entry.defect:
                problems.append(f'{entry.id}: a clean entry has a defect')
            continue
        defect = entry.defect or {}
        if not defect.get('rule') or not isinstance(defect.get('sentence'), int):
            problems.append(f'{entry.id}: the defect has no rule or no sentence index')
            continue
        parent = by_id.get(entry.parent or '')
        if parent is None:
            problems.append(f'{entry.id}: the parent {entry.parent!r} does not exist')
            continue
        theirs = prose_lint.sentences(parent.item.text)
        if len(own) != len(theirs):
            problems.append(
                f'{entry.id}: {len(own)} sentences, and the parent has {len(theirs)}'
            )
            continue
        if not 0 <= defect['sentence'] < len(own):
            problems.append(
                f'{entry.id}: the text has no sentence {defect["sentence"]}'
            )
        changed = [k for k, (a, b) in enumerate(zip(own, theirs)) if a != b]
        expected = defect.get('changed', defect['sentence'])
        if changed != [expected]:
            problems.append(
                f'{entry.id}: the sentences at {changed} differ from the parent, and '
                f'the defect changes the sentence at {expected}'
            )
    return problems


def corpus_counts(entries: list[Entry]) -> dict[str, dict[str, int]]:
    """return the count of entries by set, kind, path class, and planted rule."""
    planted = [e for e in entries if e.set == 'planted' and e.defect]
    return {
        'set': dict(collections.Counter(e.set for e in entries)),
        'kind': dict(collections.Counter(e.item.kind for e in entries)),
        'path class': dict(collections.Counter(path_class(e) for e in entries)),
        'planted rule': dict(collections.Counter(planted_rule(e) for e in planted)),
    }


# %% run


def build_prompt(batch: list[Entry], rules: str, rules_position: str = 'end') -> str:
    """return the prompt of the gate for the entries of one reviewer run."""
    items = [entry.item for entry in batch]
    numbered, findings, _ = prose_gate.prepare(items)
    return prose_gate.prompt_for(
        list(range(len(batch))),
        items,
        numbered,
        findings,
        {n: entry.context for n, entry in enumerate(batch)},
        rules,
        {n: entry.excerpt for n, entry in enumerate(batch)},
        rules_position,
    )


def run_key(line: dict) -> tuple:
    return (
        line['label'],
        line['model'],
        line['effort'],
        line['replicate'],
        tuple(line['item_ids']),
    )


def read_lines(paths: list[pathlib.Path]) -> list[dict]:
    """return the run lines of each file in `paths` that exists, in order."""
    lines = []
    for path in paths:
        if path.exists():
            lines += [json.loads(row) for row in path.read_text().splitlines() if row]
    return lines


def call(job: dict, prompt: str, tree: str, timeout: float, system: str = '') -> dict:
    started = time.monotonic()
    verdicts: list[dict] = []
    envelope: dict = {}
    error = None
    try:
        verdicts, envelope = prose_gate.review_one(
            prompt,
            tree,
            model=job['model'],
            effort=job['effort'],
            tools=job['tools'],
            timeout=timeout,
            system=system,
        )
    except Exception as ex:
        error = repr(ex)[:2000]
    return {
        **job,
        'seconds': round(time.monotonic() - started, 3),
        'ok': error is None,
        'error': error,
        'verdicts': verdicts,
        'envelope': envelope,
    }


def run(args: argparse.Namespace) -> int:
    _, entries = load_corpus(pathlib.Path(args.corpus))
    sets = args.sets.split(',')
    skipped = set(filter(None, args.skip_path_class.split(',')))
    entries = [
        entry
        for entry in entries
        if entry.set in sets and path_class(entry) not in skipped
    ][: args.limit]
    batches = [entries[i : i + args.batch] for i in range(0, len(entries), args.batch)]
    tree = pathlib.Path(args.tree)
    agents_md = (tree / 'AGENTS.md').read_text()
    rules = [
        prose_gate.prose_rules(
            agents_md, {e.item.kind for e in batch} if args.rules_by_kind else None
        )
        for batch in batches
    ]
    position = args.rules_position
    prompts = [build_prompt(b, text, position) for b, text in zip(batches, rules)]
    systems = ['## Rules\n\n' + text if position == 'system' else '' for text in rules]

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {run_key(line) for line in read_lines([out]) if line.get('ok')}
    efforts = [None if e in ('default', '') else e for e in args.efforts.split(',')]
    with out.open('a') as stream, ThreadPoolExecutor(args.workers) as pool:
        for model in args.models.split(','):
            for effort in efforts:
                jobs = [
                    (
                        {
                            'label': args.label,
                            'model': model,
                            'effort': effort,
                            'tools': args.tools,
                            'batch': args.batch,
                            'replicate': replicate,
                            'item_ids': [entry.id for entry in batch],
                            'rules_position': position,
                            'rules_by_kind': args.rules_by_kind,
                            'rules_chars': len(text),
                        },
                        prompt,
                        system,
                    )
                    for replicate in range(args.replicates)
                    for batch, prompt, system, text in zip(
                        batches, prompts, systems, rules
                    )
                ]
                todo = [j for j in jobs if run_key(j[0]) not in done]
                started = time.monotonic()
                futures = [
                    pool.submit(call, job, prompt, str(tree), args.timeout, system)
                    for job, prompt, system in todo
                ]
                failed = 0
                for future in as_completed(futures):
                    line = future.result()
                    failed += not line['ok']
                    stream.write(json.dumps(line) + '\n')
                    stream.flush()
                print(
                    f'{args.label} {model}/{effort or "default"}: {len(todo)} calls, '
                    f'{failed} failed, {len(jobs) - len(todo)} skipped, '
                    f'{time.monotonic() - started:.0f} s',
                    file=sys.stderr,
                )
    return 0


# %% scoring


def sentence_passes(verdict: dict | None) -> bool:
    """return whether `prose_gate.judge` accepts a sentence with `verdict`."""
    return (
        verdict is not None
        and verdict.get('verdict') == 'pass'
        and len(str(verdict.get('evidence', '')).strip()) >= MIN_EVIDENCE
    )


def collect(
    lines: list[dict], entries: dict[str, Entry]
) -> tuple[dict[Cell, Verdicts], dict[Cell, list[dict]]]:
    verdicts: dict[Cell, Verdicts] = {}
    calls: dict[Cell, list[dict]] = {}
    for line in lines:
        cell = (line['label'], line['model'], line['effort'] or 'default')
        calls.setdefault(cell, []).append(line)
        if not line.get('ok'):
            continue
        by_key = {(v.get('item'), v.get('sentence')): v for v in line['verdicts']}
        for n, entry_id in enumerate(line['item_ids']):
            if entry_id in entries:
                count = len(sentences_of(entries[entry_id]))
                verdicts.setdefault(cell, {}).setdefault(entry_id, {})[
                    line['replicate']
                ] = [by_key.get((n, k)) for k in range(count)]
    return verdicts, calls


def ratio(count: float, total: float) -> float | None:
    return count / total if total else None


def score(entries: list[Entry], verdicts: Verdicts) -> dict[str, Any]:
    planted = detected = elsewhere = matched = 0
    clean_sentences = clean_failed = 0
    whole: dict[int, list[bool]] = {}
    same_sentences = all_sentences = same_items = all_items = 0
    for entry in entries:
        runs = {
            replicate: [sentence_passes(v) for v in row]
            for replicate, row in verdicts.get(entry.id, {}).items()
        }
        for replicate, passes in runs.items():
            if entry.set == 'planted' and entry.defect:
                at = entry.defect['sentence']
                if not 0 <= at < len(passes):
                    continue
                planted += 1
                detected += not passes[at]
                elsewhere += all(p for k, p in enumerate(passes) if k != at)
                found = verdicts[entry.id][replicate][at] or {}
                matched += not passes[at] and normalize_rule(
                    found.get('rule')
                ) == normalize_rule(entry.defect['rule'])
            elif entry.set == 'clean':
                clean_sentences += len(passes)
                clean_failed += passes.count(False)
                whole.setdefault(replicate, []).append(all(passes))
        if len(runs) > 1:
            rows = list(runs.values())
            all_sentences += len(rows[0])
            same_sentences += sum(len(set(column)) == 1 for column in zip(*rows))
            all_items += 1
            same_items += len({all(row) for row in rows}) == 1
    shares = [sum(row) / len(row) for row in whole.values()]
    return {
        'planted_n': planted,
        'detection': ratio(detected, planted),
        'clean_elsewhere': ratio(elsewhere, planted),
        'detected_n': detected,
        'rule_match': ratio(matched, detected),
        'clean_sentences_n': clean_sentences,
        'clean_false_fail': ratio(clean_failed, clean_sentences),
        'clean_items_n': max((len(row) for row in whole.values()), default=0),
        'clean_whole_pass': statistics.mean(shares) if shares else None,
        'retest_items_n': all_items,
        'retest_sentence_agreement': ratio(same_sentences, all_sentences),
        'retest_item_agreement': ratio(same_items, all_items),
    }


def percentile(values: list[float], share: float) -> float | None:
    """return the nearest-rank percentile of `values` at `share` in (0, 1]."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * share) - 1)]


def call_stats(calls: list[dict]) -> dict[str, Any]:
    ok = [line for line in calls if line.get('ok')]
    seconds = [float(line['seconds']) for line in ok if 'seconds' in line]

    def mean(values: list[Any]) -> float | None:
        numbers = [float(v) for v in values if isinstance(v, (int, float))]
        return statistics.mean(numbers) if numbers else None

    def usage(line: dict) -> dict:
        found = (line.get('envelope') or {}).get('usage')
        return found if isinstance(found, dict) else {}

    def tokens_in(line: dict) -> int | None:
        keys = (
            'input_tokens',
            'cache_creation_input_tokens',
            'cache_read_input_tokens',
        )
        found = [usage(line)[k] for k in keys if isinstance(usage(line).get(k), int)]
        return sum(found) if found else None

    envelopes = [line.get('envelope') or {} for line in ok]
    reviewer_ms = mean([e.get('duration_ms') for e in envelopes])
    return {
        'calls': len(calls),
        'failed_calls': len(calls) - len(ok),
        'seconds_median': statistics.median(seconds) if seconds else None,
        'seconds_p90': percentile(seconds, 0.9),
        'input_tokens': mean([tokens_in(line) for line in ok]),
        'output_tokens': mean([usage(line).get('output_tokens') for line in ok]),
        'cost_usd': mean([e.get('total_cost_usd') for e in envelopes]),
        'turns': mean([e.get('num_turns') for e in envelopes]),
        'reviewer_seconds': None if reviewer_ms is None else reviewer_ms / 1000,
    }


def summarize(entries: list[Entry], lines: list[dict]) -> dict[str, Any]:
    """return the report on the run `lines` against the labels of `entries`.

    Returns:
        a dict with ``'cells'`` (one dict per `(label, model, effort)`),
        ``'by_rule'``, ``'by_path_class'``, ``'ambiguous'``, and ``'disputed'``
    """
    by_id = {entry.id: entry for entry in entries}
    verdicts, calls = collect(lines, by_id)
    labeled = [entry for entry in entries if entry.set in ('clean', 'planted')]
    planted = [entry for entry in entries if entry.set == 'planted' and entry.defect]
    cells = sorted(calls)

    def name(cell: Cell) -> dict[str, str]:
        return dict(zip(('label', 'model', 'effort'), cell))

    summary: dict[str, Any] = {
        'cells': [
            {
                **name(cell),
                **score(labeled, verdicts.get(cell, {})),
                **call_stats(calls[cell]),
            }
            for cell in cells
        ],
        'by_rule': [],
        'by_path_class': [],
        'ambiguous': [],
        'disputed': [],
    }
    for rule in sorted({planted_rule(e) for e in planted}):
        chosen = [e for e in planted if planted_rule(e) == rule]
        for cell in cells:
            found = score(chosen, verdicts.get(cell, {}))
            summary['by_rule'].append({
                **name(cell),
                'rule': rule,
                'planted_n': found['planted_n'],
                'detection': found['detection'],
            })
    for kind in PATH_CLASSES:
        chosen = [entry for entry in labeled if path_class(entry) == kind]
        for cell in cells if chosen else []:
            found = score(chosen, verdicts.get(cell, {}))
            summary['by_path_class'].append({
                **name(cell),
                'path_class': kind,
                **found,
            })

    for entry in entries:
        for k, sentence in enumerate(sentences_of(entry)):
            seen: dict[Cell, list[dict | None]] = {
                cell: [
                    row[k] for row in verdicts.get(cell, {}).get(entry.id, {}).values()
                ]
                for cell in cells
            }
            if entry.set == 'ambiguous':
                summary['ambiguous'].append({
                    'id': entry.id,
                    'sentence': k,
                    'text': sentence,
                    'fail_share': [
                        {
                            **name(cell),
                            'share': ratio(
                                sum(not sentence_passes(v) for v in found), len(found)
                            ),
                        }
                        for cell, found in seen.items()
                    ],
                })
            if entry.set != 'clean':
                continue
            opus = [
                (cell, v)
                for cell, found in seen.items()
                if cell[1] == 'opus'
                for v in found
            ]
            failed = [(cell, v) for cell, v in opus if not sentence_passes(v)]
            if opus and 2 * len(failed) > len(opus):
                summary['disputed'].append({
                    'id': entry.id,
                    'path': entry.item.path,
                    'qualname': entry.item.qualname,
                    'sentence': k,
                    'text': sentence,
                    'failed': len(failed),
                    'observed': len(opus),
                    'evidence': [
                        {
                            **name(cell),
                            'rule': (v or {}).get('rule', 'no verdict'),
                            'evidence': (v or {}).get('evidence', ''),
                        }
                        for cell, v in failed
                    ],
                })
    return summary


# %% report


def shown(value: object, kind: str = '') -> str:
    if value is None:
        return '-'
    if isinstance(value, float):
        if kind == '%':
            return f'{100 * value:.1f}%'
        return f'{value:.3g}' if kind == 'g' else f'{value:.1f}'
    return str(value).replace('|', '\\|').replace('\n', ' ')


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    """return the lines of a markdown table, with a blank line after the table."""
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return [*lines, *('| ' + ' | '.join(row) + ' |' for row in rows), '']


def cell_name(row: dict) -> str:
    return f'{row["label"]} {row["model"]}/{row["effort"]}'


def markdown(summary: dict[str, Any]) -> str:
    """return the markdown report for the output of `summarize`."""
    cells = summary['cells']
    names = [cell_name(row) for row in cells]
    planted_header = ['planted n', 'detection', 'clean elsewhere', 'rule match']
    clean_header = ['clean sentences', 'false fail', 'clean items pass whole']

    def planted_row(row: dict) -> list[str]:
        return [
            shown(row['planted_n']),
            shown(row['detection'], '%'),
            shown(row['clean_elsewhere'], '%'),
            shown(row['rule_match'], '%'),
        ]

    def clean_row(row: dict) -> list[str]:
        return [
            shown(row['clean_sentences_n']),
            shown(row['clean_false_fail'], '%'),
            shown(row['clean_whole_pass'], '%'),
        ]

    lines = [
        '# Prose gate reviewer benchmark',
        '',
        (
            'A sentence passes when the verdict is `pass` with evidence of 12 characters '
            'or more. A share is `-` when the cell has no observation.'
        ),
        '',
        '## Planted and clean sets',
        '',
        'Rule match is the share of detected defects with the planted rule.',
        '',
        *table(
            ['cell', *planted_header, *clean_header],
            [[cell_name(r), *planted_row(r), *clean_row(r)] for r in cells],
        ),
        '## Detection by planted rule',
        '',
    ]
    rules = sorted({row['rule'] for row in summary['by_rule']})
    by_rule = {(cell_name(r), r['rule']): r for r in summary['by_rule']}
    lines += table(
        ['rule', 'n', *names],
        [
            [
                rule,
                shown(max(by_rule[n, rule]['planted_n'] for n in names)),
                *(shown(by_rule[n, rule]['detection'], '%') for n in names),
            ]
            for rule in rules
        ],
    )
    lines += [
        '## Retest agreement',
        '',
        (
            'Agreement is the share of sentences, and of items, with the same outcome in '
            'every replicate, over the clean and planted items with 2 or more replicates.'
        ),
        '',
        *table(
            ['cell', 'items', 'sentence agreement', 'item agreement'],
            [
                [
                    cell_name(r),
                    shown(r['retest_items_n']),
                    shown(r['retest_sentence_agreement'], '%'),
                    shown(r['retest_item_agreement'], '%'),
                ]
                for r in cells
            ],
        ),
        '## Calls',
        '',
        (
            'Durations and means are over the calls that returned verdicts. Input tokens '
            'include cache writes and cache reads.'
        ),
        '',
        *table(
            [
                'cell',
                'calls',
                'failed',
                'median s',
                'p90 s',
                'input tokens',
                'output tokens',
                'cost (USD)',
                'turns',
            ],
            [
                [
                    cell_name(r),
                    shown(r['calls']),
                    shown(r['failed_calls']),
                    shown(r['seconds_median']),
                    shown(r['seconds_p90']),
                    shown(r['input_tokens']),
                    shown(r['output_tokens']),
                    shown(r['cost_usd'], 'g'),
                    shown(r['turns']),
                ]
                for r in cells
            ],
        ),
        '## By path class',
        '',
        *table(
            ['cell', 'path class', *planted_header, *clean_header],
            [
                [cell_name(r), r['path_class'], *planted_row(r), *clean_row(r)]
                for r in summary['by_path_class']
            ],
        ),
        '## Ambiguous set: fail share per sentence',
        '',
    ]
    lines += table(
        ['item', 'sentence', *names],
        [
            [
                f'{row["id"]} [{row["sentence"]}]',
                shown(row['text'][:120]),
                *(shown(found['share'], '%') for found in row['fail_share']),
            ]
            for row in summary['ambiguous']
        ],
    )
    lines += [
        '## Disputed clean sentences',
        '',
        (
            'Each sentence below is labeled pass and failed in a majority of the '
            'replicates over the cells with model `opus`.'
        ),
        '',
    ]
    for row in summary['disputed']:
        lines += [
            (
                f'- **{row["id"]} [{row["sentence"]}]** `{row["qualname"]}` in '
                f'{row["path"]}, failed {row["failed"]} of {row["observed"]}: '
                f'"{row["text"]}"'
            ),
            *(
                f'  - {cell_name(e)} `{e["rule"]}`: '
                + ' '.join(str(e['evidence']).split())
                for e in row['evidence']
            ),
        ]
    return '\n'.join(lines) + '\n'


def report(args: argparse.Namespace) -> int:
    _, entries = load_corpus(pathlib.Path(args.corpus))
    summary = summarize(entries, read_lines([pathlib.Path(p) for p in args.runs]))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown(summary))
    out.with_suffix('.json').write_text(json.dumps(summary, indent=1) + '\n')
    return 0


# %% tree and selfcheck


def tree(args: argparse.Namespace) -> int:
    commit, _ = load_corpus(pathlib.Path(args.corpus))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    archive = subprocess.Popen(
        ['git', 'archive', commit], cwd=HERE, stdout=subprocess.PIPE
    )
    subprocess.run(['tar', '-x', '-C', str(out)], stdin=archive.stdout, check=True)
    if archive.wait() != 0:
        print(f'git archive {commit} failed', file=sys.stderr)
        return 1
    return 0


def selfcheck(args: argparse.Namespace) -> int:
    commit, entries = load_corpus(pathlib.Path(args.corpus))
    print(f'commit {commit}, {len(entries)} entries')
    for group, counts in corpus_counts(entries).items():
        print(f'by {group}:')
        for key, count in sorted(counts.items()):
            print(f'  {key}: {count}')
    problems = corpus_problems(entries)
    for problem in problems:
        print(f'problem: {problem}')
    print(f'{len(problems)} problems')
    return 1 if problems else 0


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    commands = top.add_subparsers(dest='command', required=True)

    sub = commands.add_parser('tree', help='extract the pinned commit of the corpus')
    sub.add_argument('--corpus', default=DEFAULT_CORPUS)
    sub.add_argument('--out', required=True, help='the directory to extract into')
    sub.set_defaults(run=tree)

    sub = commands.add_parser('run', help='call the reviewer on the corpus')
    sub.add_argument('--corpus', default=DEFAULT_CORPUS)
    sub.add_argument('--tree', required=True, help='the directory written by `tree`')
    sub.add_argument('--out', required=True, help='the JSON lines file to append to')
    sub.add_argument('--models', default='opus,sonnet,haiku')
    sub.add_argument(
        '--efforts',
        default='low,medium,high',
        help='comma-separated effort levels; `default` runs without --effort',
    )
    sub.add_argument('--replicates', type=int, default=3)
    sub.add_argument(
        '--tools',
        default=prose_gate.REVIEWER_TOOLS,
        help='comma-separated tools of the reviewer; an empty string selects none',
    )
    sub.add_argument('--batch', type=int, default=1, help='items per reviewer call')
    sub.add_argument('--workers', type=int, default=prose_gate.MAX_REVIEWERS)
    sub.add_argument('--limit', type=int, default=None, help='use the first N items')
    sub.add_argument('--sets', default=','.join(SETS))
    sub.add_argument('--label', default='base', help='the name of the run in a report')
    sub.add_argument(
        '--rules-position', default='end', choices=sorted(prose_gate.RULES_PLACES)
    )
    sub.add_argument('--rules-by-kind', action='store_true')
    sub.add_argument('--skip-path-class', default='', help='comma-separated classes')
    sub.add_argument(
        '--timeout', type=float, default=prose_gate.REVIEW_TIMEOUT_S, help='s per call'
    )
    sub.set_defaults(run=run)

    sub = commands.add_parser('report', help='score run files against the corpus')
    sub.add_argument('--corpus', default=DEFAULT_CORPUS)
    sub.add_argument('--runs', nargs='+', required=True)
    sub.add_argument(
        '--out', required=True, help='the markdown file; the JSON file is beside it'
    )
    sub.set_defaults(run=report)

    sub = commands.add_parser('selfcheck', help='verify the corpus format')
    sub.add_argument('--corpus', default=DEFAULT_CORPUS)
    sub.set_defaults(run=selfcheck)
    return top


if __name__ == '__main__':
    arguments = parser().parse_args()
    sys.exit(arguments.run(arguments))
