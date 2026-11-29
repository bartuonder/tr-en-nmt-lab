import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pytest

from nmt.config import ConfigError, add_config_args, load_config


@dataclass
class Optim:
    lr: float = 5e-4
    warmup_steps: int = 4000


@dataclass
class Experiment:
    name: str
    algorithm: Literal["bpe", "unigram"] = "bpe"
    amp: bool = True
    seeds: list[int] = field(default_factory=lambda: [1])
    max_steps: int | None = None
    optim: Optim = field(default_factory=Optim)


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_fill_missing_keys(tmp_path: Path) -> None:
    config = load_config(Experiment, write_yaml(tmp_path, "name: base\n"))

    assert config == Experiment(name="base")


def test_yaml_values_populate_nested_dataclasses(tmp_path: Path) -> None:
    text = "name: run\nalgorithm: unigram\nseeds: [2, 3]\noptim:\n  lr: 0.001\n"

    config = load_config(Experiment, write_yaml(tmp_path, text))

    assert config.algorithm == "unigram"
    assert config.seeds == [2, 3]
    assert config.optim == Optim(lr=0.001, warmup_steps=4000)


def test_loads_from_overrides_alone() -> None:
    assert load_config(Experiment, overrides=["name=cli"]).name == "cli"


def test_default_containers_are_not_shared() -> None:
    first = load_config(Experiment, overrides=["name=a"])
    first.seeds.append(99)

    assert load_config(Experiment, overrides=["name=b"]).seeds == [1]


def test_override_beats_yaml_and_later_override_wins(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "name: run\noptim:\n  lr: 0.001\n  warmup_steps: 10\n")

    config = load_config(Experiment, path, ["optim.lr=0.01", "optim.lr=0.02"])

    assert config.optim == Optim(lr=0.02, warmup_steps=10)


@pytest.mark.parametrize(
    ("override", "attribute", "expected"),
    [
        ("amp=false", "amp", False),
        ("seeds=[1, 2, 3]", "seeds", [1, 2, 3]),
        ("max_steps=500", "max_steps", 500),
        ("max_steps=null", "max_steps", None),
        ("algorithm=unigram", "algorithm", "unigram"),
        ("name='2024'", "name", "2024"),
        ("name=a=b", "name", "a=b"),
    ],
)
def test_override_values_are_parsed_as_yaml(
    override: str, attribute: str, expected: object
) -> None:
    config = load_config(Experiment, overrides=["name=run", override])

    assert getattr(config, attribute) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("1e-4", 1e-4), ("5E-4", 5e-4), ("1.5e3", 1500.0), ("-2e+2", -200.0), (".5e1", 5.0)],
)
def test_scientific_notation_is_a_float(tmp_path: Path, text: str, expected: float) -> None:
    from_cli = load_config(Experiment, overrides=["name=run", f"optim.lr={text}"])
    from_file = load_config(Experiment, write_yaml(tmp_path, f"name: run\noptim: {{lr: {text}}}\n"))

    assert from_cli.optim.lr == expected
    assert from_file.optim.lr == expected


def test_int_is_accepted_for_float_field() -> None:
    lr = load_config(Experiment, overrides=["name=run", "optim.lr=1"]).optim.lr

    assert lr == 1.0
    assert type(lr) is float


@pytest.mark.parametrize(
    ("override", "key"),
    [
        ("optim.warmup_steps=1.5", "optim.warmup_steps"),
        ("optim.warmup_steps=true", "optim.warmup_steps"),
        ("optim.warmup_steps=1e3", "optim.warmup_steps"),
        ("optim.lr=true", "optim.lr"),
        ("optim.lr=fast", "optim.lr"),
        ("optim.lr='0.1'", "optim.lr"),
        ("optim.lr=null", "optim.lr"),
        ("amp=1", "amp"),
        ("name=123", "name"),
        ("name=", "name"),
        ("max_steps=soon", "max_steps"),
        ("algorithm=wordpiece", "algorithm"),
        ("seeds=1", "seeds"),
        ("seeds=[1, two]", r"seeds\[1\]"),
        ("optim=3", "optim"),
    ],
)
def test_type_errors_name_the_offending_key(override: str, key: str) -> None:
    with pytest.raises(ConfigError, match=key):
        load_config(Experiment, overrides=["name=run", override])


@pytest.mark.parametrize("override", ["typo=1", "optim.learning_rate=1"])
def test_unknown_key_is_rejected(override: str) -> None:
    with pytest.raises(ConfigError, match=f"unknown key.*{override.split('=')[0]}"):
        load_config(Experiment, overrides=["name=run", override])


def test_missing_required_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match=r"missing.*name"):
        load_config(Experiment)


def test_dataclasses_inside_optional_and_list_are_checked(tmp_path: Path) -> None:
    @dataclass
    class Stages:
        warmup: Optim | None = None
        phases: list[Optim] = field(default_factory=list)

    path = write_yaml(tmp_path, "warmup: {lr: 0.1}\nphases: [{warmup_steps: 5}]\n")

    config = load_config(Stages, path)

    assert config == Stages(warmup=Optim(lr=0.1), phases=[Optim(warmup_steps=5)])
    with pytest.raises(ConfigError, match=r"phases\[0\]\.lr"):
        load_config(Stages, overrides=["phases=[{lr: fast}]"])


@pytest.mark.parametrize("override", ["name", "=1", "optim..lr=1", "optim.=1", ".lr=1"])
def test_malformed_override_is_rejected(override: str) -> None:
    with pytest.raises(ConfigError, match="override"):
        load_config(Experiment, overrides=[override])


def test_override_cannot_descend_into_a_value() -> None:
    with pytest.raises(ConfigError, match="not a section"):
        load_config(Experiment, overrides=["name=run", "name.first=x"])


def test_override_creates_a_section_left_empty_in_yaml(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "name: run\noptim:\n")

    assert load_config(Experiment, path, ["optim.lr=0.1"]).optim.lr == 0.1


def test_override_does_not_leak_through_yaml_aliases(tmp_path: Path) -> None:
    @dataclass
    class Pair:
        train: Optim
        distill: Optim

    path = write_yaml(tmp_path, "train: &shared {lr: 0.1}\ndistill: *shared\n")

    config = load_config(Pair, path, ["train.lr=0.5"])

    assert (config.train.lr, config.distill.lr) == (0.5, 0.1)


def test_empty_file_means_no_values(tmp_path: Path) -> None:
    assert load_config(Optim, write_yaml(tmp_path, "")) == Optim()


@pytest.mark.parametrize("text", ["- a\n- b\n", "just text\n", "name: [unclosed\n"])
def test_invalid_file_is_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        load_config(Experiment, write_yaml(tmp_path, text))


@pytest.mark.parametrize(
    "text",
    [
        "name: a\nname: b\n",
        "name: run\noptim:\n  lr: 0.1\n  lr: 0.2\n",
        "name: run\noptim: {lr: 0.1, 'lr': 0.2}\n",
    ],
)
def test_duplicate_yaml_keys_are_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError, match="duplicate key"):
        load_config(Experiment, write_yaml(tmp_path, text))


def test_duplicate_key_in_override_is_rejected() -> None:
    with pytest.raises(ConfigError, match="duplicate key"):
        load_config(Experiment, overrides=["name=run", "optim={lr: 0.1, lr: 0.2}"])


def test_merged_keys_can_still_be_overridden(tmp_path: Path) -> None:
    @dataclass
    class Pair:
        train: Optim
        distill: Optim

    text = "train: &base {lr: 0.1, warmup_steps: 5}\ndistill:\n  <<: *base\n  lr: 0.3\n"

    config = load_config(Pair, write_yaml(tmp_path, text))

    assert config.distill == Optim(lr=0.3, warmup_steps=5)


def test_invalid_override_yaml_is_rejected() -> None:
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(Experiment, overrides=["name=[unclosed"])


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(Experiment, tmp_path / "absent.yaml")


def test_unsupported_annotation_is_a_programming_error() -> None:
    @dataclass
    class Bad:
        value: int | str = 0

    with pytest.raises(TypeError, match="unsupported"):
        load_config(Bad, overrides=["value=1"])


def test_command_line_arguments_collect_all_overrides(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "name: run\n")
    parser = argparse.ArgumentParser()
    add_config_args(parser)

    args = parser.parse_args(
        ["--config", str(path), "--set", "optim.lr=0.1", "amp=false", "--set", "max_steps=7"]
    )
    config = load_config(Experiment, args.config, args.overrides)

    assert (config.optim.lr, config.amp, config.max_steps) == (0.1, False, 7)
    assert parser.parse_args([]).overrides == []
