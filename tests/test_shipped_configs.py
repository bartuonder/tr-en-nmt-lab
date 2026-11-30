from pathlib import Path

import pytest

from nmt.benchmark_config import BenchmarkConfig
from nmt.config import load_config
from nmt.distill import DistillConfig
from nmt.model import ModelConfig
from nmt.serving_bundle import ServingConfig
from nmt.study import StudyConfig
from nmt.tokenizer import TokenizerSweepConfig
from nmt.toy import ToyConfig
from nmt.train import TrainConfig
from nmt.wmt16 import DataConfig

CONFIGS = Path(__file__).parents[1] / "configs"
SCHEMAS = {
    "benchmark.yaml": BenchmarkConfig,
    "data.yaml": DataConfig,
    "distill.yaml": DistillConfig,
    "model.yaml": ModelConfig,
    "serving.yaml": ServingConfig,
    "tokenizer.yaml": TokenizerSweepConfig,
    "toy.yaml": ToyConfig,
}
RECIPES = {
    "iwslt14.yaml": TrainConfig,
    "overfit.yaml": TrainConfig,
    "toy_train.yaml": TrainConfig,
    "train.yaml": TrainConfig,
}


def test_every_config_has_a_schema() -> None:
    assert {path.name for path in CONFIGS.glob("*.yaml")} == set(SCHEMAS) | set(RECIPES)


@pytest.mark.parametrize(("name", "schema"), SCHEMAS.items())
def test_shipped_config_loads_and_matches_defaults(name: str, schema: type) -> None:
    assert load_config(schema, CONFIGS / name) == schema()


@pytest.mark.parametrize(("name", "schema"), RECIPES.items())
def test_shipped_recipe_loads(name: str, schema: type) -> None:
    load_config(schema, CONFIGS / name)


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("studies/*.yaml")), ids=lambda p: p.stem)
def test_shipped_study_loads_and_names_existing_training_configs(path: Path) -> None:
    study = load_config(StudyConfig, path)

    assert study.name == path.stem
    assert (CONFIGS.parent / study.train_config).is_file()
    load_config(TrainConfig, CONFIGS.parent / study.train_config)
