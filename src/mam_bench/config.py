"""Strict YAML configuration for benchmark runs."""

import re
from pathlib import Path
from typing import Annotated, Literal, Self, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mam_bench.simulations.civil_violence.settings import CivilViolenceSettings
from mam_bench.simulations.schelling.settings import SchellingSettings


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class BenchmarkSettings(Settings):
    turn_timeout_seconds: float = Field(default=300.0, gt=0)
    run_output_tokens: int = Field(default=100_000_000, gt=0, strict=True)
    sandbox_timeout_seconds: int = Field(default=43_200, ge=10, le=86_400, strict=True)


class RequestExtra(Settings):
    """Only these OpenRouter options may override the host's request."""

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=0, strict=True)
    tool_choice: Literal["required", "auto"] | None = None


class FreehandSettings(Settings):
    reasoning_effort: str | None = Field(default=None, min_length=1)
    max_output_tokens: int | None = Field(default=None, gt=0, strict=True)
    request_extra: RequestExtra | None = None


class ModelSelection(Settings):
    runtime: Literal["openrouter", "openai", "anthropic"]
    model: str = Field(min_length=1)
    provider: str | None = Field(
        default=None, min_length=1, pattern=r"^\S(?:.*\S)?$", exclude_if=lambda v: v is None
    )
    freehand: FreehandSettings = FreehandSettings()
    benchmark: BenchmarkSettings = BenchmarkSettings()

    @model_validator(mode="after")
    def validate_connection(self) -> Self:
        if self.runtime == "openrouter":
            if self.provider is None:
                raise ValueError("OpenRouter requires provider")
            if re.fullmatch(r"\S+/\S+", self.model) is None:
                raise ValueError("OpenRouter model must use vendor/model format")
        elif "provider" in self.model_fields_set or self.freehand.request_extra is not None:
            raise ValueError("provider and freehand.request_extra require OpenRouter")
        return self


# Both shipped and custom suites use the same discriminated case schema.
CaseSettings = Annotated[
    SchellingSettings | CivilViolenceSettings, Field(discriminator="simulation")
]


class BenchmarkConfig(BaseModel):
    """One explicit model and an ordered, fully specified suite."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    model: ModelSelection
    cases: tuple[CaseSettings, ...] = Field(min_length=1)
    output_directory: Path
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


DEFAULT_SUITE = Path(__file__).with_name("default-suite.yaml")


def load_benchmark_config(
    model_path: Path, suite_path: Path = DEFAULT_SUITE, *, output_directory: Path
) -> BenchmarkConfig:
    """Validate every case before constructing a provider or creating output."""
    with model_path.open("rb") as source:
        model = cast(object, yaml.safe_load(source))
    with suite_path.open("rb") as source:
        suite = cast(object, yaml.safe_load(source))
    if not isinstance(suite, dict):
        raise ValueError("suite YAML must be a mapping containing cases")
    return BenchmarkConfig.model_validate(
        {
            **cast(dict[str, object], suite),
            "model": model,
            "output_directory": output_directory.resolve(),
        }
    )
