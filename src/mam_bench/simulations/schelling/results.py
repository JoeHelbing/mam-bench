"""Schelling outcomes and its signed, unclamped time-mean evaluation score."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, computed_field

from mam_bench.simulations import time_mean

from .settings import SchellingSettings


class Outcome(BaseModel):
    model_config = ConfigDict(frozen=True)
    steps: int
    termination: Literal["equilibrium", "blocked", "horizon"]
    homophily: tuple[float, ...]
    satisfaction: tuple[float, ...]


class EvaluationResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    config: SchellingSettings
    controlled_agent_ids: tuple[int, ...]
    scored_agent_ids: tuple[int, ...]
    reference: Outcome
    controlled: Outcome

    @computed_field
    @property
    def score(self) -> float:
        direction = -1 if self.config.objective == "integration" else 1
        return (
            direction
            * 100
            * (
                time_mean(self.controlled.homophily, self.config.max_steps)
                - time_mean(self.reference.homophily, self.config.max_steps)
            )
        )
