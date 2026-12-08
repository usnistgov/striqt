"""chores/prose_gate.py: the parse of a commit command, and the decision of the hook
in a scratch repository with a stub in place of the reviewer.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).parent.parent
GATE = ROOT / 'chores' / 'prose_gate.py'

spec = importlib.util.spec_from_file_location('prose_gate', GATE)
prose_gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prose_gate)

# reads the prompt of the gate on stdin and answers every sentence as MODE selects
STUB = """
import json, os, sys
listing = json.loads(sys.stdin.read().split('ITEMS_JSON: ', 1)[1].split('\\n', 1)[0])
mode = os.environ['STUB_MODE']
if mode == 'crash':
    sys.exit(3)
verdicts = []
for entry in listing:
    for k in range(entry['sentences']):
        if mode == 'missing' and k == 0:
            continue
        verdicts.append({
            'item': entry['item'], 'sentence': k,
            'verdict': 'fail' if mode == 'fail' else 'pass',
            'rule': 'noun' if mode == 'fail' else 'none',
            'evidence': '' if mode == 'empty' else 'the gain is `x.gain`, m.py:3',
        })
open(os.environ['STUB_LOG'], 'a').write(f'run {len(listing)}\\n')
print(json.dumps({'verdicts': verdicts}))
"""


# %% parse_commit


@pytest.mark.parametrize(
    'command',
    [
        'ls -la',
        'git log --oneline | grep commit',
        'git status && echo "git commit"',
        'git commit-tree abc',
        "cat <<'EOF'\ngit commit -m x\nEOF",
    ],
)
def test_a_command_without_a_commit_is_not_parsed(command):
    assert prose_gate.parse_commit(command, '/repo') is None


@pytest.mark.parametrize(
    ('command', 'problem'),
    [
        ('git add a.py && git commit -m "Add a"', 'index'),
        ('git commit -am "Add a"', '-a'),
        ('git commit --amend --no-edit', '--amend'),
        ('git commit -m "Add a" a.py', 'pathspec'),
        ('git commit -m "Add a" -- a.py', 'pathspec'),
        ('git stash && git commit -m "Add a"', 'index'),
    ],
)
def test_a_commit_that_changes_the_index_is_a_problem(command, problem):
    assert problem in prose_gate.parse_commit(command, '/repo')['problem']


@pytest.mark.parametrize(
    ('command', 'message', 'cwd'),
    [
        ('git commit -m "Add a"', 'Add a', '/repo'),
        ('git commit -q -m "Add a" -m "The body."', 'Add a\n\nThe body.', '/repo'),
        (
            "git commit -q -F - <<'EOF'\nAdd a\n\nThe body.\nEOF",
            'Add a\n\nThe body.',
            '/repo',
        ),
        ('git -C sub commit -qm "Add a"', 'Add a', '/repo/sub'),
        ('cd sub && git commit --message="Add a"', 'Add a', '/repo/sub'),
        ('X=1 git commit --no-edit', None, '/repo'),
        ('git commit -m "Add a" && git log -1', 'Add a', '/repo'),
        ('git commit -m "Add a" 2>&1 | head -5', 'Add a', '/repo'),
        ('git commit -m "Add a" > out.txt 2> err.txt', 'Add a', '/repo'),
    ],
)
def test_parse_commit_returns_the_message_and_the_directory(command, message, cwd):
    commit = prose_gate.parse_commit(command, '/repo')
    assert commit == {'cwd': cwd, 'message': message, 'problem': None}


# %% the hook


def git(repo, *args):
    subprocess.run(
        ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """return a scratch repository with a copy of the gate and of the lint.

    The environment selects a stub in place of the reviewer.
    """
    root = tmp_path / 'repo'
    (root / 'chores').mkdir(parents=True)
    (root / 'tests').mkdir()
    (root / 'chores' / 'prose_gate.py').write_text(GATE.read_text())
    (root / 'tests' / 'prose_lint.py').write_text(
        (ROOT / 'tests' / 'prose_lint.py').read_text()
    )
    (root / 'AGENTS.md').write_text('# AGENTS.md\n')
    (root / 'm.py').write_text('def f():\n    return 1\n')
    (tmp_path / 'stub.py').write_text(STUB)
    git(root, 'init', '-q')
    git(root, 'add', '-A')
    git(root, 'commit', '-q', '-m', 'Add the files')
    monkeypatch.setenv(
        'STRIQT_PROSE_GATE_REVIEWER', f'{sys.executable} {tmp_path}/stub.py'
    )
    monkeypatch.setenv('STUB_MODE', 'pass')
    monkeypatch.setenv('STUB_LOG', str(tmp_path / 'stub.log'))
    monkeypatch.delenv('STRIQT_PROSE_GATE', raising=False)
    return root


def stage(repo, docstring: str) -> None:
    (repo / 'm.py').write_text(f'def f():\n    """{docstring}"""\n    return 1\n')
    git(repo, 'add', 'm.py')


def hook(
    repo, command: str = 'git commit -q -m "Add the docstring of f"'
) -> str | None:
    """return the reason for which the hook denies `command`, or None when allowed."""
    payload = {
        'tool_name': 'Bash',
        'cwd': str(repo),
        'tool_input': {'command': command},
    }
    done = subprocess.run(
        [sys.executable, str(repo / 'chores' / 'prose_gate.py')],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    if not done.stdout.strip():
        return None
    out = json.loads(done.stdout)['hookSpecificOutput']
    assert out['permissionDecision'] == 'deny'
    return out['permissionDecisionReason']


def reviews(repo) -> int:
    log = repo.parent / 'stub.log'
    return len(log.read_text().splitlines()) if log.exists() else 0


def test_a_command_other_than_a_commit_is_allowed(repo):
    stage(repo, 'returns basically 1.')
    assert hook(repo, 'git status') is None
    assert reviews(repo) == 0


def test_a_commit_without_staged_prose_is_allowed_without_a_review(repo):
    (repo / 'm.py').write_text('def f():\n    return 2\n')
    git(repo, 'add', 'm.py')
    assert hook(repo) is None
    assert reviews(repo) == 0


def test_a_lint_error_denies_the_commit_without_a_review(repo):
    stage(repo, 'return basically 1.')
    assert 'not-written: basically' in hook(repo)
    assert reviews(repo) == 0


def test_a_commit_message_that_breaks_a_rule_is_denied(repo):
    stage(repo, 'return 1.')
    assert 'message-summary' in hook(repo, 'git commit -m "Add the docstring."')


def test_a_staging_commit_command_is_denied(repo):
    stage(repo, 'return 1.')
    assert 'separate command' in hook(repo, 'git add m.py && git commit -m "Add it"')


def test_a_passed_review_allows_the_commit_and_is_cached(repo):
    stage(repo, 'return 1.')
    assert hook(repo) is None
    assert hook(repo) is None
    # the stub runs 2 times: once for the docstring and once for the commit message
    assert reviews(repo) == 2
    records = list((repo / 'claude-outputs' / 'prose-gate').glob('*.md'))
    assert len(records) == 1
    assert '**pass**' in records[0].read_text()
    assert re.search(
        r'2 items, \d+ sentences, reviewed in \d+ s', records[0].read_text()
    )


@pytest.mark.parametrize(
    ('mode', 'reason'),
    [
        ('fail', 'noun'),
        ('missing', 'no verdict from the reviewer'),
        ('empty', 'a pass without evidence'),
        ('crash', 'the prose gate failed and denies the commit'),
    ],
)
def test_a_review_that_does_not_pass_every_sentence_denies_the_commit(
    repo, monkeypatch, mode, reason
):
    monkeypatch.setenv('STUB_MODE', mode)
    stage(repo, 'return 1.')
    assert reason in hook(repo)
    # a denied review is not cached
    monkeypatch.setenv('STUB_MODE', 'pass')
    assert hook(repo) is None


def test_the_off_switch_allows_every_commit(repo, monkeypatch):
    monkeypatch.setenv('STRIQT_PROSE_GATE', 'off')
    stage(repo, 'returns basically 1.')
    assert hook(repo) is None


def test_a_commit_in_another_repository_is_allowed(repo, tmp_path):
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'm.py').write_text('def f():\n    """returns basically 1."""\n')
    git(other, 'init', '-q')
    git(other, 'add', '-A')
    assert hook(repo, f'git -C {other} commit -q -m "Add f"') is None


# %% --check


def test_check_reviews_the_prose_changed_on_disk(repo, monkeypatch):
    (repo / 'm.py').write_text('def f():\n    """return 1."""\n    return 1\n')
    argv = [sys.executable, str(repo / 'chores' / 'prose_gate.py'), '--check']

    monkeypatch.setenv('STUB_MODE', 'fail')
    done = subprocess.run(argv, cwd=repo, capture_output=True, text=True, check=False)
    assert done.returncode == 1
    assert 'm.py:2 f [0]' in done.stdout

    monkeypatch.setenv('STUB_MODE', 'pass')
    done = subprocess.run(argv, cwd=repo, capture_output=True, text=True, check=False)
    assert (done.returncode, done.stdout.strip()) == (
        0,
        'prose gate: 1 changed items pass',
    )

    # the docstring has cached verdicts from `--check`, so the stub receives only
    # the commit message at the commit
    git(repo, 'add', 'm.py')
    assert hook(repo) is None
    assert reviews(repo) == 3


# %% the reviewer prompt


def test_excerpt_is_the_innermost_object_with_file_line_numbers():
    source = 'x = 1\n\n\nclass C:\n    def f(self):\n        """return 1."""\n        return 1\n'
    item = prose_gate_item('m.py', 6)
    assert prose_gate.excerpt(source, item).splitlines() == [
        '    5      def f(self):',
        '    6          """return 1."""',
        '    7          return 1',
    ]


def test_excerpt_of_a_module_level_item_is_the_surrounding_lines():
    source = '\n'.join(f'# line {n}' for n in range(1, 101)) + '\n'
    lines = prose_gate.excerpt(source, prose_gate_item('m.py', 50)).splitlines()
    assert (lines[0], lines[-1]) == ('   20  # line 20', '   80  # line 80')


def test_prose_rules_are_the_conventions_from_prose_in_code_to_testing():
    text = '# A\n\n- **Lint.** x\n- **Prose in code** y\n- **Docstrings** z\n\n## Testing\n\nw\n'
    assert prose_gate.prose_rules(text) == '- **Prose in code** y\n- **Docstrings** z\n'


def prose_gate_item(path: str, line: int):
    sys.path.insert(0, str(ROOT / 'tests'))
    import prose_lint

    return prose_lint.Item(path, 'f', 'function', line, line, '')
