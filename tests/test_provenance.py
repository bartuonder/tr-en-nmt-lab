import subprocess
from pathlib import Path

import pytest

from nmt.provenance import git_commit


def git(root: Path, *args: str) -> str:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    command = ["git", "-C", str(root), *identity, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    git(tmp_path, "init", "--quiet")
    (tmp_path / "code.py").write_text("x = 1\n")
    git(tmp_path, "add", "code.py")
    git(tmp_path, "commit", "--quiet", "--no-gpg-sign", "-m", "initial")
    return tmp_path


def test_clean_tree_reports_head(repository: Path) -> None:
    assert git_commit(repository) == git(repository, "rev-parse", "HEAD")


@pytest.mark.parametrize("path", ["code.py", "untracked.py"])
def test_changed_or_new_source_marks_the_commit_dirty(repository: Path, path: str) -> None:
    (repository / path).write_text("x = 2\n")

    assert git_commit(repository) == git(repository, "rev-parse", "HEAD") + "-dirty"


def test_new_results_do_not_mark_the_commit_dirty(repository: Path) -> None:
    (repository / "results").mkdir()
    (repository / "results" / "run.json").write_text("{}\n")

    assert not git_commit(repository).endswith("-dirty")


def test_outside_a_repository_the_commit_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))

    assert git_commit(tmp_path) == "unknown"
