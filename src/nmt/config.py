"""Dataclass configs loaded from YAML, with dotted-key command-line overrides."""

import argparse
import dataclasses
import re
import types
import typing
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


class ConfigError(ValueError):
    pass


class _Loader(yaml.SafeLoader):
    # Checked while composing, before merge keys are expanded: overriding a merged key is
    # legitimate, writing the same key twice is not.
    def compose_mapping_node(self, anchor: str | None) -> yaml.MappingNode:
        node = super().compose_mapping_node(anchor)
        seen = set()
        for key_node, _ in node.value:
            if not isinstance(key_node, yaml.ScalarNode):
                continue
            key = (key_node.tag, key_node.value)
            if key in seen:
                raise yaml.MarkedYAMLError(
                    problem=f"duplicate key {key_node.value!r}",
                    problem_mark=key_node.start_mark,
                )
            seen.add(key)
        return node


# PyYAML follows YAML 1.1, which reads "1e-4" as a string.
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)[eE][-+]?\d+$"),
    list("-+.0123456789"),
)


def load_config(cls: type[T], path: Path | None = None, overrides: Sequence[str] = ()) -> T:
    """Build the dataclass ``cls`` from a YAML file and ``a.b=value`` overrides.

    Override values are parsed as YAML, so a value must be quoted to force a string.
    """
    data = {} if path is None else _parse_yaml(path.read_text(encoding="utf-8"), str(path))
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    for override in overrides:
        _apply_override(data, override)
    return _build(cls, data, prefix="")


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, help="YAML config file")
    parser.add_argument(
        "--set",
        dest="overrides",
        metavar="KEY=VALUE",
        nargs="+",
        action="extend",
        default=[],
        help="override config values, e.g. --set optim.lr=1e-4",
    )


def _parse_yaml(text: str, source: str) -> Any:
    try:
        return yaml.load(text, Loader=_Loader)
    except yaml.YAMLError as error:
        raise ConfigError(f"{source}: invalid YAML: {error}") from error


def _apply_override(data: dict[str, Any], override: str) -> None:
    key, separator, text = override.partition("=")
    *sections, leaf = key.split(".")
    if not separator or not all([*sections, leaf]):
        raise ConfigError(f"override {override!r} must look like a.b=value")
    node = data
    for section in sections:
        child = node.get(section)
        if child is None:
            child = {}
        if not isinstance(child, dict):
            raise ConfigError(f"override {override!r}: {section!r} is not a section")
        # Copy so that sections shared through YAML aliases stay independent.
        node[section] = dict(child)
        node = node[section]
    node[leaf] = _parse_yaml(text, f"override {override!r}")


def _build(cls: type[T], data: Any, prefix: str) -> T:
    if not isinstance(data, dict):
        raise _mismatch(prefix.rstrip("."), "mapping", data)
    fields = {f.name: f for f in dataclasses.fields(cls) if f.init}
    unknown = [f"{prefix}{key}" for key in data if key not in fields]
    if unknown:
        raise ConfigError(f"unknown key(s): {', '.join(unknown)}")
    missing = [
        f"{prefix}{name}"
        for name, f in fields.items()
        if name not in data
        and f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    ]
    if missing:
        raise ConfigError(f"missing required key(s): {', '.join(missing)}")
    hints = typing.get_type_hints(cls)
    return cls(
        **{name: _convert(value, hints[name], prefix + name) for name, value in data.items()}
    )


def _convert(value: Any, hint: Any, key: str) -> Any:
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if dataclasses.is_dataclass(hint):
        return _build(hint, value, f"{key}.")
    if origin in (typing.Union, types.UnionType) and len(args) == 2 and type(None) in args:
        inner = next(arg for arg in args if arg is not type(None))
        return None if value is None else _convert(value, inner, key)
    if origin is typing.Literal:
        # Compare types too: True == 1 must not satisfy Literal[1].
        if any(type(value) is type(arg) and value == arg for arg in args):
            return value
        raise _mismatch(key, f"one of {list(args)}", value)
    if origin is list:
        if not isinstance(value, list):
            raise _mismatch(key, "list", value)
        return [_convert(item, args[0], f"{key}[{i}]") for i, item in enumerate(value)]
    if hint in (bool, int, float, str):
        if type(value) is hint:
            return value
        if hint is float and type(value) is int:
            return float(value)
        raise _mismatch(key, hint.__name__, value)
    raise TypeError(f"{key}: unsupported config type {hint!r}")


def _mismatch(key: str, expected: str, value: Any) -> ConfigError:
    return ConfigError(f"{key}: expected {expected}, got {type(value).__name__} {value!r}")
