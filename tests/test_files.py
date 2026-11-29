import hashlib
from pathlib import Path

import pytest

from nmt.files import atomic_path, read_lines, sha256_file, write_lines


@pytest.mark.parametrize(
    "lines",
    [[], [""], ["a", "", "b"], ["  padded  ", "tab\there", "İstanbul'da ığdır … 🙂"]],
)
def test_lines_round_trip(tmp_path: Path, lines: list[str]) -> None:
    path = tmp_path / "nested" / "file.txt"

    write_lines(path, lines)

    assert read_lines(path) == lines


@pytest.mark.parametrize("separator", ["\n", "\r", "\r\n", "\x0c", "\x85", "\u2028"])
@pytest.mark.parametrize("position", ["a{}b", "ab{}"])
def test_write_rejects_embedded_line_breaks(tmp_path: Path, separator: str, position: str) -> None:
    path = tmp_path / "file.txt"

    with pytest.raises(ValueError, match="line 2"):
        write_lines(path, ["fine", position.format(separator)])

    assert not path.exists()


def test_read_splits_on_newline_only(tmp_path: Path) -> None:
    path = tmp_path / "file.txt"
    path.write_bytes("a\rb\u2028c\nlast without newline".encode())

    assert read_lines(path) == ["a\rb\u2028c", "last without newline"]


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    content = bytes(range(256)) * 10_000
    path = tmp_path / "blob"
    path.write_bytes(content)

    assert sha256_file(path) == hashlib.sha256(content).hexdigest()


def test_atomic_path_keeps_the_old_file_on_failure(tmp_path: Path) -> None:
    path = tmp_path / "file.txt"
    path.write_text("old")

    with pytest.raises(RuntimeError), atomic_path(path) as temporary:
        temporary.write_text("partial")
        raise RuntimeError

    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_path_publishes_on_success(tmp_path: Path) -> None:
    path = tmp_path / "new" / "file.txt"

    with atomic_path(path) as temporary:
        temporary.write_text("done")
        assert not path.exists()

    assert path.read_text() == "done"
    assert list(path.parent.iterdir()) == [path]
