"""Versioned Studio payloads and machine-readable schemas. No workspace or CARLA needed."""
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from carroute.model.registry import DEFAULT_MODEL, MODELS
from carroute.scenarios.registry import SCENARIOS
from carroute.studio.profiles import Profile
from carroute.train.algorithms import Pipeline, PIPELINES, ALGORITHMS


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class SizeRequest(StrictInput):
    profile: Profile
    margin: float = Field(.1, ge=0, le=1)
    step: Literal[.05, .1] = .1
    length_limit: float = Field(4, ge=0, le=10)
    width_limit: float = Field(4, ge=0, le=10)


class Selection(StrictInput):
    fingerprint: str
    train: list[str]
    validation: list[str]
    holdout: list[str] = Field(default_factory=list)
    name: str = Field("", max_length=60)


class Edit(StrictInput):
    keys: list[str]
    note: str | None = Field(None, max_length=120)
    archived: bool | None = None


class Generate(StrictInput):
    first: int = Field(ge=0, le=1000000000)
    count: int = Field(ge=1, le=100)


class Replay(StrictInput):
    key: str


class TestPlan(StrictInput):
    mode: Literal["offline", "carla"]
    seed: int = Field(ge=0, le=1000000000)
    pairs: int = Field(ge=1, le=100)


class ReleasePlan(StrictInput):
    mode: Literal["offline", "carla", "both"] = "offline"
    seed: int = Field(97000, ge=0, le=1000000000)
    pairs: int = Field(30, ge=1, le=100)
    threshold: int = Field(90, ge=1, le=100)


class Training(StrictInput):
    architecture: str = Field(DEFAULT_MODEL, json_schema_extra={"enum": list(MODELS)})
    seed: int = Field(321, ge=0, le=2147483647)
    batch_size: int = Field(32, ge=1, le=128)
    learning_rate: float = Field(.001, gt=0, le=.1)
    optimizer_name: Literal["Adam", "AdamW"] = "Adam"
    objective: Literal["smooth_l1", "mse"] = "smooth_l1"

    @field_validator("architecture")
    @classmethod
    def known_model(cls, value):
        if value not in MODELS:
            raise ValueError("未知模型架构，请先注册模型")
        return value


class Experiment(StrictInput):
    pipeline: Pipeline | None = None
    settings: Training = Field(default_factory=Training)
    initialize_from: str | None = None
    name: str = Field("", max_length=60)
    epochs: int | None = Field(None, ge=1, le=200)
    test: TestPlan | None = None


class Trial(Experiment):
    initialize_from: None = None
    three_way: bool = False
    first: int = Field(2000, ge=0, le=1000000000)
    count: int = Field(6, ge=4, le=100)
    epochs: int = Field(1, ge=1, le=200)
    test: TestPlan = Field(default_factory=lambda: TestPlan(mode="offline", seed=92000, pairs=1))


class Recipe(StrictInput):
    format: Literal["carroute-trial-v1","carroute-trial-v2"]
    profile: Profile
    trial: Trial


class LegacyRecipe(Recipe):
    format: Literal["carroute-trial-v1"]


def describe_contracts():
    inputs = (SizeRequest, Profile, Selection, Edit, Generate, Replay, Training, TestPlan, ReleasePlan, Experiment, Trial)
    return dict(version=1, algorithms=ALGORITHMS, pipelines=PIPELINES, recipe=LegacyRecipe.model_json_schema(),recipe_v2=Recipe.model_json_schema(),
                requests={t.__name__: t.model_json_schema() for t in inputs},
                architectures={k: m.title for k, m in MODELS.items()},
                scenarios={k: sc.title for k, sc in SCENARIOS.items()})


if __name__ == "__main__":
    print(json.dumps(describe_contracts(), indent=2))
