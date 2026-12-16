"""test the record parser, the item order, and the answers file of `tests/prose_quiz.py`."""

from __future__ import annotations

import io
import json
import pathlib

import prose_gate
import prose_quiz as quiz
import pytest

RECORD_1 = """\
# Prose gate review 20261209-080000 (passed)

1 items, 2 sentences, reviewed in 9 s

## src/m.py:3 `gain` (function)
- **pass** [none] return the gain (dB) of `x`.
  - the gain is `x.gain`, m.py:5
- **pass** [none] x: the capture, and the port is read.
  - `x` is the argument, m.py:2
"""

RECORD_2 = """\
# Prose gate review 20261210-090000 (denied)

2 items, 4 sentences, reviewed in 20 s

## src/m.py:3 `gain` (function)
- **pass** [none] return the gain (dB) of `x`.
  - the gain is `x.gain`, m.py:5
- **fail** [`Join`] x: the capture, and the port is read.
  - "and" names no relation
between the 2 facts
- **missing** [] Returns: the gain

## <commit message>:1 `message` (message)
- **fail** [noun] Fix the logic
  - "the logic" is a placeholder
"""


def verdict(sentence: str, outcome: str = 'fail', rule: str = 'noun') -> quiz.Verdict:
    return quiz.Verdict(
        'r.md', 'src/m.py', 1, 'f', 'function', 0, sentence, outcome, rule, ''
    )


@pytest.fixture
def records(tmp_path: pathlib.Path) -> pathlib.Path:
    out = tmp_path / 'records'
    out.mkdir()
    (out / '20261209-080000-1-items.md').write_text(RECORD_1)
    (out / '20261210-090000-2-items.md').write_text(RECORD_2)
    return out


def session(
    items: list[quiz.QuizItem], answers: pathlib.Path, keys: str, **kwargs
) -> tuple[dict, str]:
    """run a session with `keys` as the lines of stdin; return the counts and the output."""
    out = io.StringIO()
    counts = quiz.run_session(items, answers, io.StringIO(keys), out, **kwargs)
    return dict(counts), out.getvalue()


# %% parse_record


def test_parse_record_reads_the_header_and_each_verdict_of_an_item():
    first, second = quiz.parse_record(RECORD_1, 'a.md')

    assert first == quiz.Verdict(
        record='a.md',
        path='src/m.py',
        start=3,
        qualname='gain',
        kind='function',
        index=0,
        sentence='return the gain (dB) of `x`.',
        verdict='pass',
        rule='none',
        evidence='the gain is `x.gain`, m.py:5',
        neighbors=(first.sentence, second.sentence),
    )
    assert (second.index, second.evidence) == (1, '`x` is the argument, m.py:2')


def test_parse_record_joins_evidence_that_spans_lines_and_normalizes_the_rule():
    rejected = quiz.parse_record(RECORD_2, 'b.md')[1]

    assert rejected.rule == 'join'
    assert rejected.evidence == '"and" names no relation between the 2 facts'


def test_parse_record_keeps_a_missing_verdict_and_a_commit_message_item():
    verdicts = quiz.parse_record(RECORD_2, 'b.md')

    assert [(v.verdict, v.evidence) for v in verdicts[2:3]] == [('missing', '')]
    assert (verdicts[3].path, verdicts[3].kind) == ('<commit message>', 'message')
    assert verdicts[3].neighbors == ('Fix the logic',)


def test_parse_records_orders_the_verdicts_by_record_name(records: pathlib.Path):
    verdicts = quiz.parse_records([records, records / 'absent'])

    assert [v.record[:8] for v in verdicts] == ['20261209'] * 2 + ['20261210'] * 4


# %% build_pool


def test_build_pool_marks_a_sentence_with_a_pass_and_a_rejection_as_contested(
    records: pathlib.Path,
):
    pool = quiz.build_pool(quiz.parse_records([records]))
    by_sentence = {item.verdict.sentence: item for item in pool}

    contested = by_sentence['x: the capture, and the port is read.']
    assert (contested.verdict.verdict, contested.passes, contested.fails) == (
        'fail',
        1,
        1,
    )
    assert contested.counter is not None
    assert contested.counter.record == '20261209-080000-1-items.md'
    assert by_sentence['Fix the logic'].counter is None


def test_build_pool_gives_one_item_for_a_sentence_that_passed_twice(
    records: pathlib.Path,
):
    pool = quiz.build_pool(quiz.parse_records([records]))
    passed = [i for i in pool if i.verdict.sentence == 'return the gain (dB) of `x`.']

    assert [(i.verdict.record[:8], i.passes) for i in passed] == [('20261210', 2)]
    assert 'Returns: the gain' not in {i.verdict.sentence for i in pool}


def test_build_pool_gives_one_item_per_rule_that_rejected_a_sentence():
    pool = quiz.build_pool([
        verdict('a', rule='noun'),
        verdict('a', rule='agent'),
        verdict('a', rule='noun'),
    ])

    assert sorted((i.verdict.rule, i.fails) for i in pool) == [
        ('agent', 3),
        ('noun', 3),
    ]


# %% order_pool


def test_order_pool_asks_contested_rejections_first_and_fact_rejections_last():
    passed = verdict('c', 'pass', 'none')
    pool = [
        quiz.QuizItem(verdict('fact', rule='fact'), counter=passed),
        quiz.QuizItem(verdict('plain', rule='noun')),
        quiz.QuizItem(verdict('contested', rule='join'), counter=passed),
    ]

    ordered = quiz.order_pool(pool)

    assert [i.verdict.sentence for i in ordered] == ['contested', 'plain', 'fact']
    assert [i.verdict.sentence for i in quiz.order_pool(pool, rule='fact')] == ['fact']


def test_order_pool_cycles_through_the_rules_and_adds_one_pass_per_3_rejections():
    pool = [quiz.QuizItem(verdict(f'n{k}', rule='noun')) for k in range(6)]
    pool += [quiz.QuizItem(verdict(f'j{k}', rule='join')) for k in range(3)]
    pool += [quiz.QuizItem(verdict(f'p{k}', 'pass', 'none')) for k in range(5)]

    ordered = quiz.order_pool(pool)
    kinds = [i.verdict.rule for i in ordered]

    assert kinds[:8] == ['noun', 'join', 'noun', 'none', 'join', 'noun', 'join', 'none']
    assert sorted(i.verdict.sentence for i in ordered) == sorted(
        i.verdict.sentence for i in pool
    )
    assert quiz.order_pool(pool) == ordered


@pytest.mark.parametrize(
    ('only', 'expected'),
    [('pass', {'pass'}), ('fail', {'fail'}), ('contested', set())],
)
def test_order_pool_keeps_the_class_named_by_only(only: str, expected: set):
    pool = [quiz.QuizItem(verdict('a')), quiz.QuizItem(verdict('b', 'pass', 'none'))]

    assert {i.verdict.verdict for i in quiz.order_pool(pool, only=only)} == expected


# %% run_session, read_answers


def test_enter_records_an_agreement_with_the_fields_of_the_verdict(
    tmp_path: pathlib.Path, records: pathlib.Path
):
    answers = tmp_path / 'out' / 'answers.jsonl'
    pool = quiz.build_pool(quiz.parse_records([records]))
    item = next(i for i in pool if i.verdict.rule == 'join')

    counts, _ = session([item], answers, '\n')

    (line,) = answers.read_text().splitlines()
    entry = json.loads(line)
    assert counts == {'agree': 1}
    assert entry.pop('answered')
    assert entry == {
        'key': quiz.item_key(item.verdict),
        'path': 'src/m.py',
        'qualname': 'gain',
        'kind': 'function',
        'sentence': 'x: the capture, and the port is read.',
        'verdict': 'fail',
        'rule': 'join',
        'evidence': '"and" names no relation between the 2 facts',
        'record': '20261210-090000-2-items.md',
        'contested': True,
        'answer': 'agree',
        'reason': '',
        'other_rule': '',
        'note': '',
    }


@pytest.mark.parametrize(
    ('outcome', 'keys', 'expected'),
    [
        (
            'fail',
            'd\n2\nthe rule is too wide\n',
            ('rule-too-strict', '', 'the rule is too wide'),
        ),
        ('fail', 'd\n3\nattach\n\n', ('other-rule', 'attach', '')),
        ('pass', 'd\n1\nnoun\nplaceholder\n', ('should-fail', 'noun', 'placeholder')),
        ('pass', 'd\n2\n\n', ('rule-gap', '', '')),
    ],
)
def test_a_disagreement_records_the_reason_the_rule_and_the_note(
    tmp_path: pathlib.Path, outcome: str, keys: str, expected: tuple
):
    answers = tmp_path / 'answers.jsonl'

    session([quiz.QuizItem(verdict('a', outcome))], answers, keys)

    (entry,) = quiz.read_answers(answers).values()
    assert entry['answer'] == 'disagree'
    assert (entry['reason'], entry['other_rule'], entry['note']) == expected


def test_a_key_outside_the_reason_list_cancels_the_disagreement(tmp_path: pathlib.Path):
    answers = tmp_path / 'answers.jsonl'

    counts, _ = session([quiz.QuizItem(verdict('a'))], answers, 'd\n9\nu\nnot sure\n')

    (entry,) = quiz.read_answers(answers).values()
    assert counts == {'unsure': 1}
    assert (entry['answer'], entry['note']) == ('unsure', 'not sure')


def test_back_retracts_the_previous_answer_and_asks_the_item_again(
    tmp_path: pathlib.Path,
):
    answers = tmp_path / 'answers.jsonl'
    items = [quiz.QuizItem(verdict('a')), quiz.QuizItem(verdict('b'))]

    counts, _ = session(items, answers, '\nb\ns\n\n')

    stored = quiz.read_answers(answers)
    assert counts == {'skip': 1, 'agree': 1}
    assert [stored[quiz.item_key(i.verdict)]['answer'] for i in items] == [
        'skip',
        'agree',
    ]
    assert len(answers.read_text().splitlines()) == 4


def test_the_session_ends_at_q_and_at_the_end_of_input(tmp_path: pathlib.Path):
    answers = tmp_path / 'answers.jsonl'
    items = [quiz.QuizItem(verdict(s)) for s in 'abc']

    assert session(items, answers, '\nq\n\n')[0] == {'agree': 1}
    assert session(items[1:], answers, '\n')[0] == {'agree': 1}
    assert len(quiz.read_answers(answers)) == 2


def test_pending_omits_the_items_with_an_answer(tmp_path: pathlib.Path):
    answers = tmp_path / 'answers.jsonl'
    items = [quiz.QuizItem(verdict(s)) for s in 'abc']
    session(items, answers, '\ns\n')

    left = list(quiz.pending(items, quiz.read_answers(answers)))

    assert [i.verdict.sentence for i in left] == ['c']


# %% code_context, rule_text


def test_the_code_key_prints_the_current_source_of_the_object(tmp_path: pathlib.Path):
    source = 'def f(x):\n    """return the gain of `x`."""\n    return x.gain\n'
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'm.py').write_text(source)
    gone = dataclass_replace(verdict('a'), qualname='g')

    _, shown = session(
        [quiz.QuizItem(verdict('a'))], tmp_path / 'a.jsonl', 'c\n\n', root=tmp_path
    )

    assert '    3      return x.gain' in shown
    assert 'return x.gain' not in quiz.code_context(tmp_path, gone)


def test_a_comment_is_located_by_the_text_of_the_sentence(tmp_path: pathlib.Path):
    source = 'x = 1\n\n# the gain is in dB\ny = 2\n'
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'm.py').write_text(source)
    comment = dataclass_replace(
        verdict('the gain is in dB'), kind='comment', qualname='comment:40'
    )

    found = quiz.locate_item(tmp_path, comment)

    assert found is not None
    assert found[0].start == 3


def test_rule_text_returns_the_bullet_of_the_rule_with_its_nested_lines():
    agents = (
        '- **Prose in code.** intro\n'
        '  - **Rules.**\n'
        '    - **`noun`: every noun denotes a thing.** Test: name it.\n'
        '\n'
        '      | Subject | May take |\n'
        '    - **`agent`: the subject fixes the verb.**\n'
        '\n## Testing\n'
    )

    text = quiz.rule_text('noun', agents)

    assert text.startswith('    - **`noun`: every noun')
    assert text.endswith('| Subject | May take |')
    assert quiz.rule_text('compare', agents) == ''


@pytest.mark.parametrize('rule', ['fact', 'contract'])
def test_rule_text_reads_fact_and_contract_from_the_reviewer_instructions(rule: str):
    text = quiz.rule_text(rule, '')

    assert f'`{rule}`' in text
    assert ' '.join(prose_gate.INSTRUCTIONS.split()).count(text) == 1


# %% summarize


def test_tally_counts_a_disagreement_under_its_reason(tmp_path: pathlib.Path):
    answers = tmp_path / 'answers.jsonl'
    items = [quiz.QuizItem(verdict(s)) for s in 'abc']
    session(items, answers, '\nd\n1\n\nd\n1\nnote\n')

    stored = quiz.read_answers(answers).values()

    assert quiz.tally(stored) == {('fail', 'noun'): {'agree': 1, 'reviewer-error': 2}}
    assert quiz.summarize(stored).count('reviewer-error   src/m.py') == 2


def dataclass_replace(v: quiz.Verdict, **changes) -> quiz.Verdict:
    import dataclasses

    return dataclasses.replace(v, **changes)
