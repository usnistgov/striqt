"""test the commit-command parser and the hook decision of `tests/prose_gate.py`.

The hook runs in a scratch repository with a stub in place of the reviewer.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import time
from collections.abc import Callable

import prose_gate
import pytest
from prose_lint import Item

ROOT = pathlib.Path(__file__).parent.parent
GATE = ROOT / 'tests' / 'prose_gate.py'

# `STUB` reads the reviewer prompt on stdin and prints one verdict per sentence.
# `STUB_MODE` selects the verdicts:
#
# - `pass` or `fail`: the same verdict for every sentence
# - `marked`: `fail` for each sentence that contains "rejected"
# - `once`: `fail` in the first run for the text of an item, and `pass` in each
#   later run
# - `crash`: exit status 3 without a verdict
# - `crash-or-stall`: exit status 3, after 60 s for an item that contains "stall"
#
# `STUB` appends one line per run to the `STUB_LOG` file, with the sentence indexes
# that the prompt does not list as accepted.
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
        failed = mode == 'fail' or (mode == 'marked' and 'rejected' in lines[k])
        verdicts.append({
            'item': entry['item'], 'sentence': k,
            'verdict': 'fail' if failed else 'pass',
            'rule': 'noun' if failed else 'none',
            'evidence': 'the gain is `x.gain`, m.py:3',
        })
judged = [
    [k for k in range(entry['sentences']) if k not in entry.get('accepted', [])]
    for entry in listing
]
open(os.environ['STUB_LOG'], 'a').write(json.dumps(judged) + '\\n')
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


@pytest.fixture(scope='session')
def committed_tree(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """return a repository with one commit that holds a copy of the gate and the lint."""
    root = tmp_path_factory.mktemp('committed') / 'repo'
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
    return root


@pytest.fixture
def repo(tmp_path, monkeypatch, stub_reviewer, committed_tree):
    """return a scratch copy of `committed_tree`."""
    root = tmp_path / 'repo'
    shutil.copytree(committed_tree, root)
    monkeypatch.delenv('STRIQT_PROSE_GATE', raising=False)
    return root


def stage(repo, docstring: str) -> None:
    (repo / 'm.py').write_text(f'def f():\n    """{docstring}"""\n    return 1\n')
    git(repo, 'add', 'm.py')


COMMIT = 'git commit -q -m "Add the docstring of f"'


def hook(repo: pathlib.Path, command: str = COMMIT) -> str | None:
    """return the reason for which `decide` denies `command`, or None when allowed.

    `decide` runs in this process as the copy of the gate in `repo`.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prose_gate, '__file__', str(repo / 'tests' / 'prose_gate.py'))
        # `decide` prepends the `tests` directory of `repo` to `sys.path`
        patch.setattr(sys, 'path', list(sys.path))
        return prose_gate.decide(command, str(repo))


def main_hook(repo: pathlib.Path, command: str = COMMIT) -> str | None:
    """return the reason for which the hook process denies `command`, or None when
    allowed."""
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


def judged(repo) -> list[list[int]]:
    """return the sentence indexes of each item that the last stub run did not
    list as accepted."""
    return json.loads((repo.parent / 'stub.log').read_text().splitlines()[-1])


def test_a_command_other_than_a_commit_is_allowed(repo):
    stage(repo, 'returns basically 1.')
    assert main_hook(repo, 'git status') is None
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
    assert hook(repo, 'git add m.py && git commit -m "Add it"') is not None


def test_a_passed_review_allows_the_commit_and_is_cached(repo):
    stage(repo, 'return 1.')
    assert hook(repo) is None
    assert hook(repo) is None
    assert reviews(repo) == 1
    records = list((repo / 'claude-outputs' / 'prose-gate').glob('*.md'))
    assert len(records) == 1
    assert '**pass**' in records[0].read_text()


def test_a_pass_cached_under_one_reviewer_setting_is_not_reused(repo, monkeypatch):
    stage(repo, 'return 1.')
    assert hook(repo) is None
    monkeypatch.setenv('STRIQT_PROSE_GATE_MODEL', 'high')
    assert hook(repo) is None
    assert reviews(repo) == 2


def test_a_review_that_does_not_pass_every_sentence_denies_the_commit(
    repo, monkeypatch
):
    monkeypatch.setenv('STUB_MODE', 'fail')
    stage(repo, 'return 1.')
    assert hook(repo) is not None
    # a denied review is not cached
    monkeypatch.setenv('STUB_MODE', 'pass')
    assert hook(repo) is None


def test_a_failed_reviewer_run_denies_the_commit(repo, monkeypatch):
    monkeypatch.setenv('STUB_MODE', 'crash')
    stage(repo, 'return 1.')
    assert main_hook(repo) is not None
    monkeypatch.setenv('STUB_MODE', 'pass')
    assert main_hook(repo) is None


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
    assert hook(repo) is not None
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
    assert judged(repo) == [[0, 1]]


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
    assert main_hook(repo) is None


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
    assert done.returncode == 0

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
    assert len(done.stdout.splitlines()) == 1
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


@pytest.fixture(scope='session')
def deferred_tree(
    committed_tree: pathlib.Path, tmp_path_factory: pytest.TempPathFactory
) -> pathlib.Path:
    """return a copy of `committed_tree` with a deferral open at the first commit."""
    root = tmp_path_factory.mktemp('deferred') / 'repo'
    shutil.copytree(committed_tree, root)
    assert gate(root, '--defer').returncode == 0
    return root


@pytest.fixture
def gate_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('STRIQT_PROSE_GATE', raising=False)


@pytest.fixture
def deferred(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_reviewer: None,
    gate_on: None,
    deferred_tree: pathlib.Path,
) -> pathlib.Path:
    """return a scratch copy of `deferred_tree`."""
    root = tmp_path / 'repo'
    shutil.copytree(deferred_tree, root)
    for role in ('AUTHOR', 'COMMITTER'):
        monkeypatch.setenv(f'GIT_{role}_NAME', 't')
        monkeypatch.setenv(f'GIT_{role}_EMAIL', 't@example.com')
    return root


def test_a_commit_under_a_deferral_is_linted_without_a_review(deferred):
    stage(deferred, 'return 1.')
    assert hook(deferred) is None
    stage(deferred, 'return basically 1.')
    assert 'not-written: basically' in hook(deferred)
    assert reviews(deferred) == 0


def test_a_second_deferral_on_a_branch_is_refused(deferred):
    assert gate(deferred, '--defer').returncode == 1


@pytest.fixture(scope='module')
def deferred_branches(
    deferred_tree: pathlib.Path, tmp_path_factory: pytest.TempPathFactory
) -> pathlib.Path:
    """return a copy of `deferred_tree` with a second branch ``other``."""
    root = tmp_path_factory.mktemp('branches') / 'repo'
    shutil.copytree(deferred_tree, root)
    git(root, 'branch', 'other')
    return root


@pytest.mark.parametrize(
    ('command', 'run'),
    [
        ('git push', main_hook),
        ('git push -u origin HEAD', hook),
        ('git push origin {branch}', hook),
        ('git push origin {branch}:refs/heads/review', hook),
        ('git push --all origin', hook),
        ('git rebase other', hook),
        ('gh pr create --fill', hook),
        ('git checkout -q other && git merge {branch}', hook),
    ],
    ids=[
        'push-main',
        'push-head',
        'push-branch',
        'push-refspec',
        'push-all',
        'rebase',
        'pr-create',
        'merge-from-other',
    ],
)
def test_a_command_that_moves_deferred_commits_is_denied(
    deferred_branches: pathlib.Path,
    gate_on: None,
    command: str,
    run: Callable[[pathlib.Path, str], str | None],
) -> None:
    branch = prose_gate.current_branch(deferred_branches)
    assert run(deferred_branches, command.format(branch=branch)) is not None


@pytest.mark.parametrize(
    ('command', 'run'),
    [
        ('git log --grep push', hook),
        ('git merge other', main_hook),
        ('git push origin other', hook),
        ('echo gh pr create', hook),
        ('gh pr view', hook),
    ],
    ids=['log', 'merge-other-main', 'push-other', 'echo', 'pr-view'],
)
def test_a_command_that_moves_no_deferred_commit_is_allowed(
    deferred_branches: pathlib.Path,
    gate_on: None,
    command: str,
    run: Callable[[pathlib.Path, str], str | None],
) -> None:
    assert run(deferred_branches, command) is None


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
    hook_file = deferred / '.git' / 'hooks' / 'pre-push'
    assert hook_file.read_text().count(prose_gate.HOOK_MARK) == 1
    assert gate(deferred, '--install-hooks').returncode == 0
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


def test_prompt_marks_each_accepted_sentence():
    prompt = prose_gate.prompt_for(
        [0],
        [prose_gate_item('m.py', 2, 'return 1.\n\nThe value is an int.')],
        {0: ['return 1.', 'The value is an int.']},
        {0: []},
        '',
        pinned={0: {0}},
    )
    assert '  0. [accepted] return 1.' in prompt
    assert '  1. The value is an int.' in prompt
    assert '"accepted": [0]' in prompt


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
    with pytest.raises(RuntimeError):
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


def prose_gate_item(path: str, line: int, text: str = '') -> Item:
    return Item(path, 'f', 'function', line, line, text)
