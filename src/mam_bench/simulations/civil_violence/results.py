"""Civil Violence state records and time-mean participation scoring."""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, computed_field

from mam_bench.simulations import time_mean

from .settings import CivilViolenceSettings

type Coordinate = tuple[int, int]


@dataclass
class Citizen:
    agent_id: int
    location: Coordinate | None
    private_preference: float
    active: bool = False
    jail_remaining: int = 0


@dataclass
class Police:
    agent_id: int
    location: Coordinate


class Outcome(BaseModel):
    model_config = ConfigDict(frozen=True)
    steps: int
    participation: tuple[float, ...]

    @computed_field
    @property
    def time_to_revolution(self) -> int | None:
        """First completed step with at least 95% participation; the run continues past it."""
        return next((t for t, p in enumerate(self.participation) if t and p >= 0.95), None)


class EvaluationResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    config: CivilViolenceSettings
    controlled_agent_ids: tuple[int, ...]
    scored_agent_ids: tuple[int, ...]
    reference: Outcome
    controlled: Outcome

    @computed_field
    @property
    def participation_points(self) -> float:
        direction = 1 if self.config.objective == "increase" else -1
        return (
            direction
            * 100
            * (
                time_mean(self.controlled.participation, self.config.max_steps)
                - time_mean(self.reference.participation, self.config.max_steps)
            )
        )

    @computed_field
    @property
    def score(self) -> float:
        return self.participation_points
