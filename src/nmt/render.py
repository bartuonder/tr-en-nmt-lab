"""Write documents from templates whose numbers are references into results files.

A template holds ``{{ source#path | format }}`` for a value and ``{{ table:name }}`` for a
table. ``source`` is a JSON file or an alias of one; ``path`` walks keys, list positions
(``[0]``) and list entries (``[key=value]`` or ``[a=x&b=y]``). Paths are relative to the
repository root.
"""

import json
import re
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import Any

PLACEHOLDER = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
STEP = re.compile(r"\.?([^.\[\]]+)|\[([^\]]+)\]")


class TemplateError(ValueError):
    pass


@cache
def _load(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def look_up(data: Any, path: str) -> Any:
    position = 0
    while position < len(path):
        match = STEP.match(path, position)
        if match is None:
            raise TemplateError(f"cannot read the path {path!r}")
        key, selector = match.groups()
        try:
            if key is not None:
                data = data[key]
            elif "=" in selector:
                wanted = [part.split("=", 1) for part in selector.split("&")]
                (data,) = [entry for entry in data if all(str(entry[k]) == v for k, v in wanted)]
            else:
                data = data[int(selector)]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise TemplateError(f"nothing at {path!r} ({match.group(0)!r})") from error
        position = match.end()
    return data


def formatted(value: Any, spec: str) -> str:
    """Apply a Python format specification or one of ``M``, ``pct``, ``len`` and ``abs…``."""
    if value is None:
        raise TemplateError("the referenced value is empty")
    if spec == "len":
        return str(len(value))
    if spec == "M":
        return f"{value / 1e6:.1f}"
    if spec == "pct":
        return f"{value * 100:.0f}"
    if spec.startswith("abs"):
        return format(abs(value), spec.removeprefix("abs"))
    return format(value, spec) if spec else str(value)


def render(
    template: str,
    aliases: Mapping[str, str],
    tables: Mapping[str, Callable[[], str]],
    facts: Mapping[str, Callable[[], Any]],
) -> str:
    def replace(match: re.Match) -> str:
        reference, _, spec = (part.strip() for part in match.group(1).partition("|"))
        if reference.startswith("table:"):
            name = reference.removeprefix("table:")
            if name not in tables:
                raise TemplateError(f"unknown table {name!r}")
            return tables[name]()
        if reference.startswith("fact:"):
            name = reference.removeprefix("fact:")
            if name not in facts:
                raise TemplateError(f"unknown fact {name!r}")
            return formatted(facts[name](), spec)
        source, separator, path = reference.partition("#")
        if not separator:
            raise TemplateError(f"{reference!r} is neither a table, a fact nor source#path")
        file = aliases.get(source, source)
        try:
            return formatted(look_up(_load(file), path), spec)
        except (OSError, TemplateError) as error:
            raise TemplateError(f"{reference!r}: {error}") from error

    return PLACEHOLDER.sub(replace, template)


# Names and identifiers that contain digits but state no measured quantity.
ALLOWED = [
    r"[Ww][Mm][Tt]1[67]",
    r"news(dev|test)2016",
    r"IWSLT14",
    r"NLLB-200",
    r"600M",
    r"[Cc][Tt]ranslate2",
    # Author-year citations.
    r"[^\W\d_.]+\.?, (19|20)\d\d(?=[);])",
    r"RQ[1-4]",
    r"Python 3\.1[12]( or 3\.1[12])?",
    r"[36]\+[1236]",
    r"d(256|512)",
    r"(u?int8(_float16)?|float(16|32)|fp(16|32)|bf16)",
    r"chrF\+\+",
    r"13a",
    r"\b(8|16|32)k\b",
    r"\bp(50|95|99)\b",
    r"WSL2",
    r"CUDA 1[23]",
    r"(cc-by-nc-4\.0|apache-2\.0)",
    r"version 3\.0",
    r"(cc-by-sa-4\.0|(CC BY-SA|Attribution-ShareAlike) 4\.0)",
    r"\d{4}-\d{2}-\d{2}",
    r"(Figure|Table|Section) \d+",
    # The share of identical outputs required in research_questions.md.
    r"95 %",
]
_ALLOWED = re.compile("|".join(f"(?:{pattern})" for pattern in ALLOWED))
_IGNORED = [
    re.compile(r"```.*?```", re.DOTALL),
    # Indented command blocks.
    re.compile(r"^(?: {4}.*\n)+", re.MULTILINE),
    PLACEHOLDER,
    # Code spans that hold names or commands; a bare number in backticks is still checked.
    re.compile(r"`[^`\n]*[A-Za-z_][^`\n]*`"),
    # Link targets and bare links.
    re.compile(r"\]\([^)]*\)"),
    re.compile(r"<?https?://[^\s>)]+>?"),
    # Numbers of headings and ordered lists.
    re.compile(r"^(#+ )?\d+\. ", re.MULTILINE),
]


def unreferenced_numbers(template: str) -> list[str]:
    """Lines of hand-written text that state a number instead of referring to one.

    Everything from a ``## References`` heading on is a bibliography and is not checked.
    """
    text = template.split("\n## References", 1)[0]
    for pattern in _IGNORED:
        text = pattern.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    text = _ALLOWED.sub("", text)
    original = template.splitlines()
    return [
        f"line {number}: {original[number - 1].strip()}"
        for number, line in enumerate(text.splitlines(), start=1)
        if re.search(r"\d", line)
    ]
