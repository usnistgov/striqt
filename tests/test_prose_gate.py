"""test the commit-command parser and the hook decision of `tests/prose_gate.py`.

The hook runs in a scratch repository with a stub in place of the reviewer.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).parent.parent
GATE = ROOT / 'tests' / 'prose_gate.py'

spec = importlib.util.spec_from_file_location('prose_gate', GATE)
prose_gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prose_gate)

spec = importlib.util.spec_from_file_location(
    'prose_gate_bench', ROOT / 'tests' / 'prose_gate_bench.py'
)
bench = importlib.util.module_from_spec(spec)
sys.modules['prose_gate_bench'] = bench
spec.loader.exec_module(bench)

# `STUB` reads the prompt of the gate on stdin and answers every sentence as
# `STUB_MODE` selects. For the mode `once`, `STUB` returns `fail` verdicts in the first
# run for the text of an item, and `pass` verdicts in each later run. For the mode
# `marked`, `STUB` returns a `fail` verdict for each sentence that contains "rejected".
STUB = """
import hashlib, json, os, sys
prompt = sys.stdin.read()
listing = json.loads(prompt.split('ITEMS_JSON: ', 1)[1].split('\\n', 1)[0])
mode = os.environ['STUB_MODE']
if mode == 'once':
    text = prompt.split('text:', 1)[1].split('sentences:', 1)[0]
    seen = os.environ['STUB_LOG'] + '.' + hashlib.sha256(text.encode()).hexdigest()
    mode = 'pass' if os.path.exists(seen) else 'fail'
    open(seen, 'w').close()
if mode == 'crash':
    sys.exit(3)
if mode == 'crash-or-stall':
    if 'stall' in prompt.split('text:', 1)[1].split('sentences:', 1)[0]:
        import time
        time.sleep(60)
    sys.exit(3)
verdicts = []
lines = prompt.split('sentences:', 1)[1].split('flags:', 1)[0].strip().splitlines()
for entry in listing:
    for k in range(entry['sentences']):
        if mode == 'missing' and k == 0:
            continue
        failed = mode == 'fail' or (mode == 'marked' and 'rejected' in lines[k])
        verdicts.append({
            'item': entry['item'], 'sentence': k,
            'verdict': 'fail' if failed else 'pass',
            'rule': 'noun' if failed else 'none',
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
def stub_reviewer(tmp_path, monkeypatch) -> None:
    """select a stub in place of the reviewer through the environment."""
    (tmp_path / 'stub.py').write_text(STUB)
    monkeypatch.setenv(
        'STRIQT_PROSE_GATE_REVIEWER', f'{sys.executable} {tmp_path}/stub.py'
    )
    monkeypatch.setenv('STUB_MODE', 'pass')
    monkeypatch.setenv('STUB_LOG', str(tmp_path / 'stub.log'))
    monkeypatch.delenv('STRIQT_PROSE_GATE_MODEL', raising=False)
    monkeypatch.delenv('STRIQT_PROSE_GATE_EFFORT', raising=False)


@pytest.fixture
def repo(tmp_path, monkeypatch, stub_reviewer):
    """return a scratch repository with a copy of the gate and of the lint."""
    root = tmp_path / 'repo'
    (root / 'tests').mkdir(parents=True)
    (root / 'tests' / 'prose_gate.py').write_text(GATE.read_text())
    (root / 'tests' / 'prose_lint.py').write_text(
        (ROOT / 'tests' / 'prose_lint.py').read_text()
    )
    (root / 'AGENTS.md').write_text('# AGENTS.md\n')
    (root / 'm.py').write_text('def f():\n    return 1\n')
    git(root, 'init', '-q')
    git(root, 'add', '-A')
    git(root, 'commit', '-q', '-m', 'Add the files')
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
        [sys.executable, str(repo / 'tests' / 'prose_gate.py')],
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


def test_a_commit_message_is_not_checked(repo):
    stage(repo, 'return 1.')
    assert hook(repo, 'git commit -m "Add the docstring."') is None
    assert reviews(repo) == 1


def test_a_staging_commit_command_is_denied(repo):
    stage(repo, 'return 1.')
    assert 'separate command' in hook(repo, 'git add m.py && git commit -m "Add it"')


def test_a_passed_review_allows_the_commit_and_is_cached(repo):
    stage(repo, 'return 1.')
    assert hook(repo) is None
    assert hook(repo) is None
    assert reviews(repo) == 1
    records = list((repo / 'claude-outputs' / 'prose-gate').glob('*.md'))
    assert len(records) == 1
    assert '**pass**' in records[0].read_text()
    assert re.search(
        r'1 items, \d+ sentences, reviewed in \d+ s', records[0].read_text()
    )


@pytest.mark.parametrize(
    'variable', ['STRIQT_PROSE_GATE_MODEL', 'STRIQT_PROSE_GATE_EFFORT']
)
def test_a_pass_cached_under_one_reviewer_setting_is_not_reused(
    repo, monkeypatch, variable
):
    stage(repo, 'return 1.')
    assert hook(repo) is None
    monkeypatch.setenv(variable, 'high')
    assert hook(repo) is None
    assert reviews(repo) == 2


@pytest.mark.parametrize(
    ('mode', 'reason'),
    [
        ('fail', 'noun'),
        ('missing', 'no verdict from the reviewer'),
        ('empty', 'a pass without evidence'),
        ('crash', 'the prose gate failed and denies the command'),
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


def test_a_rejection_that_a_second_run_does_not_repeat_allows_the_commit(
    repo, monkeypatch
):
    monkeypatch.setenv('STUB_MODE', 'once')
    stage(repo, 'return 1.')
    assert hook(repo) is None
    assert reviews(repo) == 2
    record = next((repo / 'claude-outputs' / 'prose-gate').glob('*.md'))
    assert '**fail**' not in record.read_text()


def test_one_rejection_denies_the_commit_without_the_confirm_run(repo, monkeypatch):
    monkeypatch.setenv('STUB_MODE', 'once')
    monkeypatch.setenv('STRIQT_PROSE_GATE_CONFIRM', 'off')
    stage(repo, 'return 1.')
    assert 'noun' in hook(repo)
    assert reviews(repo) == 1


def test_an_accepted_sentence_is_not_judged_in_a_later_review(repo, monkeypatch):
    monkeypatch.setenv('STUB_MODE', 'marked')
    stage(repo, 'return 1.\n\n    The value is rejected.\n')
    assert '[1] "The value is rejected."' in hook(repo)
    assert reviews(repo) == 2

    monkeypatch.setenv('STUB_MODE', 'fail')
    stage(repo, 'return 1.\n\n    The value is an int.\n')
    reason = hook(repo)
    assert '[1] "The value is an int."' in reason
    assert '[0]' not in reason
    records = (repo / 'claude-outputs' / 'prose-gate').glob('*.md')
    assert any('- **pass** [cached] return 1.' in r.read_text() for r in records)


def test_an_item_of_accepted_sentences_has_no_reviewer_run(repo, monkeypatch):
    stage(repo, 'return 1.\n\n    The value is an int.\n')
    assert hook(repo) is None
    monkeypatch.setenv('STUB_MODE', 'fail')
    stage(repo, 'return 1.')
    assert hook(repo) is None
    assert reviews(repo) == 1


def test_a_sentence_after_a_changed_sentence_is_judged_again(repo, monkeypatch):
    stage(repo, 'return 1.\n\n    The value is an int.\n')
    assert hook(repo) is None
    monkeypatch.setenv('STUB_MODE', 'marked')
    stage(repo, 'return 2.\n\n    The value is an int.\n')
    assert hook(repo) is None
    assert reviews(repo) == 2
    prompt_marks = prose_gate.prompt_for(
        [0],
        [prose_gate_item('m.py', 2, 'return 1.\n\nThe value is an int.')],
        {0: ['return 1.', 'The value is an int.']},
        {0: []},
        '',
        pinned={0: {0}},
    )
    assert '  0. [accepted] return 1.' in prompt_marks
    assert '  1. The value is an int.' in prompt_marks
    assert '"accepted": [0]' in prompt_marks


def test_the_sentence_cache_is_not_read_when_switched_off(repo, monkeypatch):
    stage(repo, 'return 1.\n\n    The value is an int.\n')
    assert hook(repo) is None
    monkeypatch.setenv('STRIQT_PROSE_GATE_SENTENCE_CACHE', 'off')
    monkeypatch.setenv('STUB_MODE', 'fail')
    stage(repo, 'return 1.\n\n    The value is a float.\n')
    assert '[0] "return 1."' in hook(repo)


def test_confirmed_keeps_a_rejection_that_the_second_run_repeats():
    def verdict(item: int, sentence: int, name: str) -> dict:
        evidence = 'the gain is `x.gain`, m.py:3'
        return {
            'item': item,
            'sentence': sentence,
            'verdict': name,
            'evidence': evidence,
        }

    first = [verdict(0, 0, 'pass'), verdict(1, 0, 'fail'), verdict(1, 1, 'fail')]
    second = [verdict(0, 0, 'pass'), verdict(0, 1, 'fail')]
    merged = prose_gate.confirmed(first, second, [1], {0: ['a'], 1: ['b', 'c']})
    names = {(v['item'], v['sentence']): v['verdict'] for v in merged}
    assert names == {(0, 0): 'pass', (1, 0): 'pass', (1, 1): 'fail'}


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
    argv = [sys.executable, str(repo / 'tests' / 'prose_gate.py'), '--check']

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

    # the docstring has cached verdicts from `--check`, so the stub does not run at
    # the commit
    git(repo, 'add', 'm.py')
    assert hook(repo) is None
    assert reviews(repo) == 3


def test_check_reports_a_failed_reviewer_run_in_one_line(repo, monkeypatch):
    (repo / 'm.py').write_text('def f():\n    """return 1."""\n    return 1\n')
    argv = [sys.executable, str(repo / 'tests' / 'prose_gate.py'), '--check']

    monkeypatch.setenv('STUB_MODE', 'crash')
    done = subprocess.run(argv, cwd=repo, capture_output=True, text=True, check=False)

    assert done.returncode == 2
    assert done.stdout.splitlines() == [
        'prose gate: no verdict, because a reviewer run failed: reviewer exited 3:'
    ]
    assert 'Traceback' not in done.stderr


# %% deferred review


def gate(repo, *args: str, stdin: str = '') -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo / 'tests' / 'prose_gate.py'), *args],
        cwd=repo,
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )


def add_module(repo, name: str, docstring: str) -> None:
    (repo / name).write_text(f'def f():\n    """{docstring}"""\n    return 1\n')
    git(repo, 'add', name)
    git(repo, 'commit', '-q', '-m', f'Add {name[0]}')


def subjects(repo) -> list[str]:
    return prose_gate.run_git(repo, 'log', '--format=%s').splitlines()


def open_deferral(repo) -> dict | None:
    common = (repo / '.git').resolve()
    return prose_gate.read_deferral(common, prose_gate.current_branch(repo))


@pytest.fixture
def deferred(repo, monkeypatch):
    """return the scratch repository with a deferral open at the first commit."""
    for role in ('AUTHOR', 'COMMITTER'):
        monkeypatch.setenv(f'GIT_{role}_NAME', 't')
        monkeypatch.setenv(f'GIT_{role}_EMAIL', 't@example.com')
    assert gate(repo, '--defer').returncode == 0
    return repo


def test_a_commit_under_a_deferral_is_linted_without_a_review(deferred):
    stage(deferred, 'return 1.')
    assert hook(deferred) is None
    stage(deferred, 'return basically 1.')
    assert 'not-written: basically' in hook(deferred)
    assert reviews(deferred) == 0


def test_a_second_deferral_on_a_branch_is_refused(deferred):
    assert gate(deferred, '--defer').returncode == 1


@pytest.mark.parametrize(
    'command',
    [
        'git push',
        'git push -u origin HEAD',
        'git push origin {branch}',
        'git push origin {branch}:refs/heads/review',
        'git push --all origin',
        'git rebase other',
        'gh pr create --fill',
        'git checkout -q other && git merge {branch}',
    ],
)
def test_a_command_that_moves_deferred_commits_is_denied(deferred, command):
    branch = prose_gate.current_branch(deferred)
    git(deferred, 'branch', 'other')
    assert '--finish' in hook(deferred, command.format(branch=branch))


@pytest.mark.parametrize(
    'command',
    [
        'git log --grep push',
        'git merge other',
        'git push origin other',
        'echo gh pr create',
        'gh pr view',
    ],
)
def test_a_command_that_moves_no_deferred_commit_is_allowed(deferred, command):
    git(deferred, 'branch', 'other')
    assert hook(deferred, command) is None


def test_finish_folds_each_fixup_into_the_last_commit_that_changes_the_file(
    deferred, monkeypatch
):
    add_module(deferred, 'a.py', 'return 1.')
    add_module(deferred, 'b.py', 'return 1.')

    monkeypatch.setenv('STUB_MODE', 'fail')
    done = gate(deferred, '--finish')
    assert done.returncode == 1
    assert 'a.py:2 f [0]' in done.stdout
    assert 'b.py:2 f [0]' in done.stdout
    assert open_deferral(deferred) is not None

    (deferred / 'a.py').write_text('def f():\n    """return the int 1."""\n')
    (deferred / 'b.py').write_text('def f():\n    """return the int 2."""\n')
    # `finish` reviews the files at `HEAD`, so it rejects a change on disk
    assert gate(deferred, '--finish').returncode == 1
    assert gate(deferred, '--fixup', 'a.py', 'b.py').returncode == 0
    assert set(subjects(deferred)[:2]) == {'fixup! Add a', 'fixup! Add b'}
    tree = prose_gate.run_git(deferred, 'rev-parse', 'HEAD^{tree}')

    monkeypatch.setenv('STUB_MODE', 'pass')
    done = gate(deferred, '--finish')
    assert done.returncode == 0, done.stdout + done.stderr
    assert subjects(deferred) == ['Add b', 'Add a', 'Add the files']
    assert 'the int 1' in prose_gate.run_git(deferred, 'show', 'HEAD~1:a.py')
    assert 'the int 2' in prose_gate.run_git(deferred, 'show', 'HEAD:b.py')
    assert prose_gate.run_git(deferred, 'rev-parse', 'HEAD^{tree}') == tree
    assert open_deferral(deferred) is None
    assert hook(deferred, 'git push') is None


def test_a_range_on_a_remote_branch_is_not_rewritten(deferred):
    add_module(deferred, 'a.py', 'return 1.')
    git(deferred, 'update-ref', 'refs/remotes/origin/review', 'HEAD')
    (deferred / 'a.py').write_text('def f():\n    """return the int 1."""\n')
    done = gate(deferred, '--fixup', 'a.py')
    assert (done.returncode, 'remote' in done.stdout) == (1, True)

    git(deferred, 'add', 'a.py')
    git(deferred, 'commit', '-q', '--fixup=HEAD')
    assert gate(deferred, '--finish').returncode == 0
    assert subjects(deferred)[0] == 'fixup! Add a'
    assert open_deferral(deferred) is None


def test_fixup_refuses_a_path_that_no_deferred_commit_changes(deferred):
    add_module(deferred, 'a.py', 'return 1.')
    (deferred / 'm.py').write_text('def f():\n    return 3\n')
    assert gate(deferred, '--fixup', 'm.py').returncode == 1
    assert subjects(deferred)[0] == 'Add a'


def test_pre_push_rejects_a_branch_with_an_open_deferral(deferred, monkeypatch):
    branch = prose_gate.current_branch(deferred)
    line = 'refs/heads/{0} 1234 refs/heads/{0} 5678\n'
    assert gate(deferred, '--pre-push', stdin=line.format(branch)).returncode == 1
    assert gate(deferred, '--pre-push', stdin=line.format('other')).returncode == 0
    monkeypatch.setenv('STRIQT_PROSE_GATE', 'off')
    assert gate(deferred, '--pre-push', stdin=line.format(branch)).returncode == 0


def test_the_installed_hook_rejects_a_push_and_is_installed_once(deferred):
    assert gate(deferred, '--install-hooks').returncode == 0
    assert gate(deferred, '--install-hooks').returncode == 0
    hook_file = deferred / '.git' / 'hooks' / 'pre-push'
    assert hook_file.read_text().count(prose_gate.HOOK_MARK) == 1

    branch = prose_gate.current_branch(deferred)
    done = subprocess.run(
        [str(hook_file), 'origin', 'url'],
        cwd=deferred,
        input=f'refs/heads/{branch} 1234 refs/heads/{branch} 5678\n',
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1
    assert '--finish' in done.stderr


def test_defer_installs_the_pre_push_hook(deferred):
    hook_file = deferred / '.git' / 'hooks' / 'pre-push'
    assert hook_file.read_text().count(prose_gate.HOOK_MARK) == 1


def test_defer_names_the_install_command_when_the_hook_is_not_writable(
    repo, monkeypatch
):
    hooks = repo / '.git' / 'hooks'
    hooks.mkdir(exist_ok=True)
    hooks.chmod(0o555)
    try:
        done = gate(repo, '--defer')
    finally:
        hooks.chmod(0o755)
    assert done.returncode == 0
    assert '--install-hooks' in done.stdout
    assert open_deferral(repo) is not None
    assert not (hooks / 'pre-push').exists()


def test_status_lists_the_open_deferral(deferred):
    add_module(deferred, 'a.py', 'return 1.')
    branch = prose_gate.current_branch(deferred)
    assert f'{branch}: 1 commits deferred' in gate(deferred, '--status').stdout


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


# %% the reviewer command


def test_reviewer_argv_names_the_model_and_the_tools():
    argv = prose_gate.reviewer_argv('sonnet', None, '')
    assert argv[argv.index('--model') + 1] == 'sonnet'
    assert argv[argv.index('--tools') + 1] == ''
    assert json.loads(argv[argv.index('--json-schema') + 1]) == (
        prose_gate.VERDICT_SCHEMA
    )


def test_reviewer_argv_has_an_effort_option_only_when_an_effort_is_set():
    assert '--effort' not in prose_gate.reviewer_argv('opus', None, 'Read')
    argv = prose_gate.reviewer_argv('opus', 'xhigh', 'Read')
    assert argv[argv.index('--effort') + 1] == 'xhigh'


def test_reviewer_settings_read_the_environment_for_an_argument_of_none(monkeypatch):
    monkeypatch.delenv('STRIQT_PROSE_GATE_MODEL', raising=False)
    monkeypatch.delenv('STRIQT_PROSE_GATE_EFFORT', raising=False)
    assert prose_gate.reviewer_settings() == ('opus', 'medium')
    monkeypatch.setenv('STRIQT_PROSE_GATE_MODEL', 'haiku')
    monkeypatch.setenv('STRIQT_PROSE_GATE_EFFORT', 'low')
    assert prose_gate.reviewer_settings() == ('haiku', 'low')
    assert prose_gate.reviewer_settings('sonnet', 'max') == ('sonnet', 'max')


def test_review_one_returns_the_verdicts_of_the_stub(stub_reviewer, tmp_path):
    items = [prose_gate_item('m.py', 2, 'return 1.\n\nThe value is an int.')]
    numbered, findings, excerpts = prose_gate.prepare(items, lambda path: 'x = 1\n')
    assert numbered == {0: ['return 1.', 'The value is an int.']}
    assert excerpts == {0: '    1  x = 1'}
    prompt = prose_gate.prompt_for([0], items, numbered, findings, '', '', excerpts)
    verdicts, envelope = prose_gate.review_one(
        prompt, str(tmp_path), model='opus', effort=None, tools=''
    )
    assert [(v['item'], v['sentence'], v['verdict']) for v in verdicts] == [
        (0, 0, 'pass'),
        (0, 1, 'pass'),
    ]
    assert envelope == {}


def test_review_stops_the_other_reviewer_runs_when_one_run_fails(
    stub_reviewer, tmp_path, monkeypatch
):
    monkeypatch.setenv('STUB_MODE', 'crash-or-stall')
    items = [
        prose_gate_item('m.py', 2, 'return the stall.'),
        prose_gate_item('m.py', 9, 'return 1.'),
    ]
    numbered, findings, excerpts = prose_gate.prepare(items, lambda path: 'x = 1\n')

    started = time.monotonic()
    with pytest.raises(RuntimeError, match='reviewer exited 3'):
        prose_gate.review(items, numbered, findings, str(tmp_path), excerpts=excerpts)

    assert time.monotonic() - started < 30


def test_cache_key_differs_by_model_and_by_effort():
    item = prose_gate_item('m.py', 2, 'return 1.')
    keys = {
        prose_gate.cache_key(item, 'rules', model, effort)
        for model in ('opus', 'sonnet')
        for effort in (None, 'low', 'high')
    }
    assert len(keys) == 6
    assert prose_gate.cache_key(item, 'rules', 'opus', None) in keys


def prose_gate_item(path: str, line: int, text: str = ''):
    sys.path.insert(0, str(ROOT / 'tests'))
    import prose_lint

    return prose_lint.Item(path, 'f', 'function', line, line, text)


# %% the benchmark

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
    ],
)
def test_normalize_rule_folds_the_docstring_tags_into_contract(rule, normalized):
    assert bench.normalize_rule(rule) == normalized


def test_normalize_rule_maps_the_join_and_lint_flag_to_join() -> None:
    assert bench.normalize_rule('`join-and`') == 'join'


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
    items = [prose_gate_item('m.py', 2, 'return 1.')]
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
    text = bench.markdown(summary)
    assert '| base opus/low | 2 | 100.0% | 50.0% | 50.0% | 4 | 25.0% | 50.0% |' in text


def test_run_records_each_call_and_skips_the_calls_already_recorded(
    stub_reviewer, corpus, tmp_path, monkeypatch
):
    tree = tmp_path / 'tree'
    tree.mkdir()
    (tree / 'AGENTS.md').write_text('- **Prose in code** y\n\n## Testing\n')
    out = tmp_path / 'runs' / 'smoke.jsonl'
    args = bench.parser().parse_args([
        'run', '--corpus', str(corpus), '--tree', str(tree), '--out', str(out),
        '--models', 'opus', '--efforts', 'low,default', '--replicates', '2',
        '--tools', '', '--workers', '4', '--label', 'smoke',
    ])  # fmt: skip

    monkeypatch.setenv('STUB_MODE', 'crash')
    assert bench.run(args) == 0
    lines = bench.read_lines([out])
    assert len(lines) == 12
    assert not any(line['ok'] for line in lines)
    assert 'reviewer exited 3' in lines[0]['error']

    monkeypatch.setenv('STUB_MODE', 'pass')
    assert bench.run(args) == 0
    assert bench.run(args) == 0
    lines = bench.read_lines([out])[12:]
    assert len(lines) == 12
    assert {bench.run_key(line) for line in lines} == {
        ('smoke', 'opus', effort, replicate, (entry_id,))
        for effort in ('low', None)
        for replicate in (0, 1)
        for entry_id in ('c1', 'p1', 'a1')
    }
    line = next(line for line in lines if line['item_ids'] == ['c1'])
    assert set(line) == {
        'label', 'model', 'effort', 'tools', 'batch', 'replicate', 'item_ids',
        'seconds', 'ok', 'error', 'verdicts', 'envelope',
        'rules_position', 'rules_by_kind', 'rules_chars',
    }  # fmt: skip
    assert [v['sentence'] for v in line['verdicts']] == [0, 1]
    assert (line['ok'], line['batch'], line['tools']) == (True, 1, '')
