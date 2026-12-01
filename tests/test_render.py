import json
from pathlib import Path

import pytest

from nmt.render import TemplateError, formatted, look_up, render, unreferenced_numbers

DATA = {
    "a": {"b": [10, 20]},
    "rows": [{"model": "x", "engine": "f", "v": 1}, {"model": "x", "engine": "g", "v": 2}],
}


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("a.b[1]", 20),
        ("rows[engine=g].v", 2),
        ("rows[model=x&engine=f].v", 1),
        ("a.b", [10, 20]),
    ],
)
def test_paths_walk_keys_positions_and_entries(path: str, value: object) -> None:
    assert look_up(DATA, path) == value


@pytest.mark.parametrize("path", ["a.c", "a.b[5]", "rows[model=x].v", "rows[model=y].v"])
def test_a_missing_or_ambiguous_path_is_an_error(path: str) -> None:
    with pytest.raises(TemplateError):
        look_up(DATA, path)


@pytest.mark.parametrize(
    ("value", "spec", "text"),
    [
        (35641344, "M", "35.6"),
        (0.194, "pct", "19"),
        (-1.234, "abs.2f", "1.23"),
        (205109, ",", "205,109"),
        (0.5, "+.2f", "+0.50"),
        ([1, 2], "len", "2"),
        ("word", "", "word"),
    ],
)
def test_values_are_formatted(value: object, spec: str, text: str) -> None:
    assert formatted(value, spec) == text


def test_an_empty_value_is_an_error() -> None:
    with pytest.raises(TemplateError, match="empty"):
        formatted(None, ".2f")


def test_a_template_is_filled_from_files_tables_and_facts(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(json.dumps(DATA))
    template = "{{ r#a.b[0] }} {{ r#rows[engine=g].v | .1f }} {{ table:t }} {{ fact:f | d }}"

    text = render(template, {"r": str(path)}, {"t": lambda: "T"}, {"f": lambda: 7})

    assert text == "10 2.0 T 7"


@pytest.mark.parametrize(
    "placeholder", ["{{ table:no }}", "{{ fact:no }}", "{{ nopath }}", "{{ missing.json#a }}"]
)
def test_unknown_references_are_errors(placeholder: str) -> None:
    with pytest.raises(TemplateError):
        render(placeholder, {}, {}, {})


@pytest.mark.parametrize(
    "line",
    [
        "The score rose by 0.5 points.",
        "It has `35.6` million parameters.",
        "About 200 sentences.",
        "| 12 | rows |",
        "In 2016 it was run.",
    ],
)
def test_a_number_written_by_hand_is_found(line: str) -> None:
    assert unreferenced_numbers(f"Title\n{line}\n") == [f"line 2: {line}"]


@pytest.mark.parametrize(
    "line",
    [
        "WMT16 newstest2016 with sacreBLEU 13a and chrF++ for RQ4.",
        "The 6+2 student in int8_float16 at 8k, p50 on WSL2.",
        "As shown before (Vaswani et al., 2017; Press and Wolf, 2017).",
        "Under CC BY-SA 4.0 (cc-by-sa-4.0), Attribution-ShareAlike 4.0 International.",
        "## 3. Model",
        "1. First item",
        "Run `make smoke` or `unigram_8000-d0.3-s1`.",
        "    uv run python scripts/check.py --count 3",
        "See [the list](docs/list2.md) and <https://example.org/2024>.",
        "{{ r#rows[0].v | .2f }}",
        "The 95 % target of the plan.",
    ],
)
def test_names_commands_citations_and_placeholders_are_allowed(line: str) -> None:
    assert unreferenced_numbers(f"Title\n\n{line}\n") == []


def test_code_blocks_and_the_bibliography_are_not_checked() -> None:
    text = "```python\nx = 5\n```\n\n## References\n\n- Someone (2016). Title 2.\n"

    assert unreferenced_numbers(text) == []
