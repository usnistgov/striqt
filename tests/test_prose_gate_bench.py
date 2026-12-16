"""test the scoring and the run records of `tests/prose_gate_bench.py`."""

from __future__ import annotations

import json
import pathlib
import sys

import prose_gate
import prose_gate_bench as bench
import pytest
from prose_lint import Item

# `STUB` reads the prompt of the gate on stdin and returns a `pass` verdict for every
# sentence. `STUB` exits with status 3 when `STUB_MODE` is ``crash``.
STUB = """
import json, os, sys
prompt = sys.stdin.read()
if os.environ['STUB_MODE'] == 'crash':
    sys.exit(3)
listing = json.loads(prompt.split('ITEMS_JSON: ', 1)[1].split('\\n', 1)[0])
verdicts = [
    {
        'item': entry['item'], 'sentence': k, 'verdict': 'pass', 'rule': 'none',
        'evidence': 'the gain is `x.gain`, m.py:3',
    }
    for entry in listing
    for k in range(entry['sentences'])
]
print(json.dumps({'verdicts': verdicts}))
"""


@pytest.fixture
def stub_reviewer(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """select a stub in place of the reviewer through the environment."""
    (tmp_path / 'stub.py').write_text(STUB)
    monkeypatch.setenv(
        'STRIQT_PROSE_GATE_REVIEWER', f'{sys.executable} {tmp_path}/stub.py'
    )
    monkeypatch.setenv('STUB_MODE', 'pass')


CLEAN = 'return the gain.\n\nThe gain is in dB.'
CORPUS = [
    {
        'id': 'c1', 'set': 'clean', 'path': 'src/striqt/m.py', 'qualname': 'f',
        'kind': 'function', 'start': 2, 'end': 4, 'text': CLEAN, 'field': '',
        'excerpt': '    1  def f():', 'parent': None, 'defect': None,
    },
    {
        'id': 'p1', 'set': 'planted', 'path': 'tests/test_m.py', 'qualname': 'f',
        'kind': 'function', 'start': 2, 'end': 4, 'field': '', 'excerpt': '',
        'text': 'return the gain.\n\nThe gain sits in dB.', 'parent': 'c1',
        'defect': {'sentence': 1, 'rule': 'agent', 'note': 'a gain cannot sit'},
    },
    {
        'id': 'a1', 'set': 'ambiguous', 'path': '<commit message>',
        'qualname': 'message', 'kind': 'message', 'start': 1, 'end': 1,
        'text': 'Return the gain in dB', 'context': 'the commit stages: m.py',
        'excerpt': '', 'parent': None, 'defect': None,
    },
]  # fmt: skip


def run_line(effort: str, replicate: int, entry_id: str, *outcomes: str) -> dict:
    return {
        'label': 'base', 'model': 'opus', 'effort': effort, 'tools': '', 'batch': 1,
        'replicate': replicate, 'item_ids': [entry_id], 'seconds': 2.0 + replicate,
        'ok': True, 'error': None,
        'envelope': {
            'usage': {'input_tokens': 10, 'cache_read_input_tokens': 90,
                      'output_tokens': 7},
            'total_cost_usd': 0.5, 'num_turns': 2,
        },
        'verdicts': [
            {'item': 0, 'sentence': k, 'rule': rule,
             'verdict': 'pass' if rule == 'none' else 'fail',
             'evidence': 'the gain is `x.gain`, m.py:3'}
            for k, rule in enumerate(outcomes)
        ],
    }  # fmt: skip


RUNS = [
    run_line('low', 0, 'c1', 'none', 'none'),
    run_line('low', 1, 'c1', 'none', 'noun'),
    run_line('low', 0, 'p1', 'none', '`Agent`'),
    run_line('low', 1, 'p1', 'verdict', 'noun'),
    run_line('low', 0, 'a1', 'none'),
    run_line('low', 1, 'a1', 'join'),
]


@pytest.fixture
def corpus(tmp_path) -> pathlib.Path:
    path = tmp_path / 'corpus'
    path.mkdir()
    (path / 'meta.json').write_text(json.dumps({'commit': 'abc'}))
    (path / 'items.json').write_text(json.dumps(CORPUS))
    return path


@pytest.mark.parametrize(
    ('rule', 'normalized'),
    [
        ('`Agent`', 'agent'),
        (' verb-first ', 'verb-first'),
        ('docstrings-args', 'contract'),
        ('Raises', 'contract'),
        ('`class-docstring`', 'contract'),
        ('fact', 'fact'),
        ('`join-and`', 'join'),
    ],
)
def test_normalize_rule_folds_the_docstring_tags_into_contract(rule, normalized):
    assert bench.normalize_rule(rule) == normalized


@pytest.mark.parametrize(
    'verdict',
    [
        None,
        {'item': 0, 'sentence': 0, 'verdict': 'fail', 'rule': 'noun', 'evidence': 'x'},
        {'item': 0, 'sentence': 0, 'verdict': 'pass', 'rule': 'none', 'evidence': 'x'},
        {
            'item': 0,
            'sentence': 0,
            'verdict': 'pass',
            'rule': 'none',
            'evidence': 'the gain is `x.gain`',
        },
    ],
)
def test_sentence_passes_where_judge_reports_no_failure(verdict):
    items = [Item('m.py', 'f', 'function', 2, 2, 'return 1.')]
    failures = prose_gate.judge(items, {0: ['return 1.']}, [verdict] if verdict else [])
    assert bench.sentence_passes(verdict) == (not failures)


def test_load_corpus_returns_the_commit_and_the_entries(corpus):
    commit, entries = bench.load_corpus(corpus)
    assert commit == 'abc'
    assert [(e.id, bench.path_class(e)) for e in entries] == [
        ('c1', 'src/'),
        ('p1', 'tests/ .py'),
        ('a1', 'message'),
    ]
    assert entries[0].item.text == CLEAN
    assert bench.corpus_problems(entries) == []
    assert bench.corpus_counts(entries)['planted rule'] == {'agent': 1}


def test_corpus_problems_name_a_planted_entry_that_differs_at_another_sentence():
    moved = {**CORPUS[1], 'defect': {'sentence': 0, 'rule': 'agent'}}
    orphan = {**CORPUS[1], 'id': 'p2', 'parent': 'c9'}
    entries = [bench.entry_from(obj) for obj in (CORPUS[0], moved, orphan, CORPUS[0])]
    problems = bench.corpus_problems(entries)
    assert [p.split(':')[0] for p in problems] == ['c1', 'p1', 'p2']
    assert '[1] differ' in problems[1]


SETUP = 'return the gain.\n\nThe gain has 2 parts. The gain is A, and the loss is B.'


@pytest.mark.parametrize(
    ('defect', 'count'),
    [
        ({'sentence': 2, 'changed': 1, 'rule': 'join'}, 0),
        ({'sentence': 2, 'rule': 'join'}, 1),
        ({'sentence': 1, 'changed': 2, 'rule': 'join'}, 1),
        ({'sentence': 3, 'changed': 1, 'rule': 'join'}, 1),
    ],
)
def test_corpus_problems_compare_the_parent_at_the_changed_index(
    defect: dict, count: int
) -> None:
    parent = {**CORPUS[0], 'text': SETUP}
    text = SETUP.replace('has 2 parts', 'is in dB')
    planted = {**CORPUS[1], 'text': text, 'defect': defect}
    entries = [bench.entry_from(obj) for obj in (parent, planted)]
    assert len(bench.corpus_problems(entries)) == count


def test_score_judges_detection_at_the_sentence_index_of_the_defect() -> None:
    parent = {**CORPUS[0], 'text': SETUP}
    text = SETUP.replace('has 2 parts', 'is in dB')
    defect = {'sentence': 2, 'changed': 1, 'rule': 'join'}
    planted = {**CORPUS[1], 'text': text, 'defect': defect}
    entries = [bench.entry_from(obj) for obj in (parent, planted)]
    runs = [
        run_line('low', 0, 'p1', 'none', 'none', 'join-and'),
        run_line('low', 1, 'p1', 'none', 'scope', 'none'),
    ]
    verdicts, _ = bench.collect(runs, {e.id: e for e in entries})
    found = bench.score(entries, verdicts['base', 'opus', 'low'])
    assert (found['planted_n'], found['detected_n']) == (2, 1)
    assert (found['clean_elsewhere'], found['rule_match']) == (0.5, 1.0)


def test_score_counts_the_planted_and_the_clean_sentences():
    entries = [bench.entry_from(obj) for obj in CORPUS]
    verdicts, calls = bench.collect(RUNS, {e.id: e for e in entries})
    found = bench.score(entries, verdicts['base', 'opus', 'low'])
    assert (found['planted_n'], found['detection']) == (2, 1.0)
    assert (found['clean_elsewhere'], found['rule_match']) == (0.5, 0.5)
    assert (found['clean_sentences_n'], found['clean_false_fail']) == (4, 0.25)
    assert found['clean_whole_pass'] == 0.5
    assert found['retest_sentence_agreement'] == 2 / 5
    assert found['retest_item_agreement'] == 1 / 3
    assert len(calls['base', 'opus', 'low']) == 6


def test_summarize_lists_a_clean_sentence_that_opus_fails_in_most_replicates():
    entries = [bench.entry_from(obj) for obj in CORPUS]
    failed_call = {**run_line('high', 0, 'p1'), 'ok': False, 'error': 'timeout'}
    runs = [*RUNS, run_line('high', 0, 'c1', 'none', 'noun'), failed_call]
    summary = bench.summarize(entries, runs)

    assert [(c['effort'], c['calls'], c['failed_calls']) for c in summary['cells']] == [
        ('high', 2, 1),
        ('low', 6, 0),
    ]
    low = summary['cells'][1]
    assert (low['seconds_median'], low['seconds_p90']) == (2.5, 3.0)
    assert (low['input_tokens'], low['output_tokens']) == (100, 7)
    assert (low['cost_usd'], low['turns']) == (0.5, 2)
    # the ambiguous entry is excluded from the retest agreement of the cell
    assert low['retest_sentence_agreement'] == 0.5

    # sentence 1 of c1 fails in 2 of the 3 replicates over both opus cells
    assert [(d['id'], d['sentence'], d['failed']) for d in summary['disputed']] == [
        ('c1', 1, 2)
    ]
    assert [a['fail_share'][1]['share'] for a in summary['ambiguous']] == [0.5]
    assert {(r['rule'], r['effort'], r['detection']) for r in summary['by_rule']} == {
        ('agent', 'low', 1.0),
        ('agent', 'high', None),
    }
    assert {r['path_class'] for r in summary['by_path_class']} == {
        'src/',
        'tests/ .py',
    }


def test_run_records_each_call_and_skips_the_calls_already_recorded(
    stub_reviewer, corpus, tmp_path, monkeypatch
):
    tree = tmp_path / 'tree'
    tree.mkdir()
    (tree / 'AGENTS.md').write_text('- **Prose in code** y\n\n## Testing\n')
    out = tmp_path / 'runs' / 'smoke.jsonl'
    args = bench.parser().parse_args([
        'run', '--corpus', str(corpus), '--tree', str(tree), '--out', str(out),
        '--models', 'opus', '--efforts', 'low', '--replicates', '1',
        '--tools', '', '--workers', '4', '--label', 'smoke',
    ])  # fmt: skip

    monkeypatch.setenv('STUB_MODE', 'crash')
    assert bench.run(args) == 0
    lines = bench.read_lines([out])
    assert len(lines) == 3
    assert not any(line['ok'] for line in lines)

    monkeypatch.setenv('STUB_MODE', 'pass')
    assert bench.run(args) == 0
    assert bench.run(args) == 0
    lines = bench.read_lines([out])[3:]
    assert len(lines) == 3
    assert {bench.run_key(line) for line in lines} == {
        ('smoke', 'opus', 'low', 0, (entry_id,)) for entry_id in ('c1', 'p1', 'a1')
    }
    line = next(line for line in lines if line['item_ids'] == ['c1'])
    assert set(line) == {
        'label', 'model', 'effort', 'tools', 'batch', 'replicate', 'item_ids',
        'seconds', 'ok', 'error', 'verdicts', 'envelope',
        'rules_position', 'rules_by_kind', 'rules_chars',
    }  # fmt: skip
    assert [v['sentence'] for v in line['verdicts']] == [0, 1]
    assert (line['ok'], line['batch'], line['tools']) == (True, 1, '')
