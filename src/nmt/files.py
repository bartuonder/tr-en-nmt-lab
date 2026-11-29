"""Small file helpers shared by the data pipeline."""

import contextlib
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextlib.contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Yield a temporary path that replaces ``path`` only if the block succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # A unique name lets several processes write the same target without clashing.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as directory:
        temporary = Path(directory) / path.name
        yield temporary
        os.replace(temporary, path)


def read_lines(path: Path) -> list[str]:
    # Only "\n" ends a line, so stray "\r" or U+2028 cannot shift the alignment.
    with path.open(encoding="utf-8", newline="\n") as handle:
        return [line.removesuffix("\n") for line in handle]


def write_lines(path: Path, lines: Sequence[str]) -> None:
    for number, line in enumerate(lines, start=1):
        # The sentinel makes splitlines() also report a break at the end of the line.
        if len(f"{line}.".splitlines()) != 1:
            raise ValueError(f"{path}: line {number} contains a line break: {line!r}")
    with atomic_path(path) as temporary:
        temporary.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n")


def write_json(path: Path, content: Any) -> None:
    text = json.dumps(content, indent=2, ensure_ascii=False)
    with atomic_path(path) as temporary:
        temporary.write_text(f"{text}\n", encoding="utf-8")
