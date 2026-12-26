"""Persistent citizen/security identities and their ordinary or model decisions."""

from dataclasses import dataclass
from math import exp
from typing import TYPE_CHECKING

from mam_bench.simulations import reference_prompt, reference_view, render_map

from .results import Citizen, Coordinate, Police

if TYPE_CHECKING:
    from .simulation import CivilViolenceSim


@dataclass(frozen=True)
class CitizenAction:
    active: bool
    destination: Coordinate | None = None


@dataclass(frozen=True)
class PoliceAction:
    target_location: Coordinate | None = None
    destination: Coordinate | None = None


@dataclass(frozen=True)
class Defer:
    """End a jailed citizen's communication-only turn."""


type Action = CitizenAction | PoliceAction | Defer


class SimulationAgent:
    def __init__(self, simulation: CivilViolenceSim, agent_id: int) -> None:
        self.simulation = simulation
        self.agent_id = agent_id

    @property
    def location(self) -> Coordinate | None:
        raise NotImplementedError

    def local_view(self) -> dict[str, object]:
        simulation = self.simulation
        settings = simulation.settings
        location = simulation._moves.get(self.agent_id, self.location)
        active: list[list[int]] = []
        inactive: list[list[int]] = []
        police: list[list[int]] = []
        empty: list[list[int]] = []
        teammates: list[dict[str, object]] = []
        symbols: dict[Coordinate, str] = {}
        if location is not None:
            for point in simulation.neighborhood(location, settings.vision_radius):
                if point == self.location:
                    empty.append(list(point))
                    continue
                if (citizen := simulation.citizen_at(point)) is not None:
                    symbol = "A" if citizen.active else "I"
                    group = active if citizen.active else inactive
                    person: Citizen | Police = citizen
                elif (officer := simulation.police_at(point)) is not None:
                    symbol = "P"
                    group = police
                    person = officer
                else:
                    empty.append(list(point))
                    continue
                if person.agent_id in simulation.controlled_agent_ids:
                    teammate: dict[str, object] = {
                        "id": person.agent_id,
                        "role": settings.controlled_role,
                        "location": list(point),
                    }
                    if isinstance(person, Citizen):
                        teammate["active"] = person.active
                    teammates.append(teammate)
                    symbol = f"{symbol}#{person.agent_id}"
                else:
                    group.append(list(point))
                symbols[point] = symbol
        return {
            "ordinary_active_citizen_locations_in_view": active,
            "ordinary_inactive_citizen_locations_in_view": inactive,
            "ordinary_police_locations_in_view": police,
            "other_model_controlled_agents_in_view": teammates,
            "empty_locations_in_view": empty,
            "rendered_map": render_map(
                location, settings.vision_radius, settings.board_size, symbols
            )
            if location is not None
            else [],
        }

    async def choose_action(self) -> Action | None:
        raise NotImplementedError


class OrdinaryAgent(SimulationAgent):
    def propose_action(self) -> Action:
        raise NotImplementedError

    async def choose_action(self) -> Action:
        return self.propose_action()


class CitizenAgent(SimulationAgent):
    @property
    def location(self) -> Coordinate | None:
        return self.simulation.citizens[self.agent_id].location

    def propose_action(self) -> CitizenAction | Defer:
        simulation = self.simulation
        citizen = simulation.citizens[self.agent_id]
        if citizen.location is None:
            return Defer()
        destinations = simulation.legal_destinations(self.agent_id)
        active = 1
        inactive = 1
        police = 0
        for point in simulation.neighborhood(citizen.location, simulation.settings.vision_radius):
            if (other := simulation.citizen_at(point)) is not None:
                if other.active:
                    active += 1
                else:
                    inactive += 1
            elif simulation.police_at(point) is not None:
                police += 1
        x = -citizen.private_preference + active**2 / inactive - simulation.settings.threshold
        sigmoid = 1 / (1 + exp(-x)) if x >= 0 else exp(x) / (1 + exp(x))
        probability = sigmoid - (1 - exp(-2.3 * police / active))
        active_choice = (
            probability
            > simulation.scheduler.rng(
                simulation.steps, "citizen", self.agent_id, "activation"
            ).random()
        )
        movement = simulation.scheduler.rng(simulation.steps, "citizen", self.agent_id, "movement")
        destination = (
            destinations[int(movement.integers(len(destinations)))] if destinations else None
        )
        return CitizenAction(bool(active_choice), destination)

    def observation(self) -> dict[str, object]:
        simulation = self.simulation
        citizen = simulation.citizens[self.agent_id]
        location = simulation._moves.get(self.agent_id, citizen.location)
        return {
            # Jail releases have already run this step; compare the pre-release value.
            "jailed_citizen_count": simulation.jailed_citizen_count,
            **reference_view(
                "participation",
                simulation.steps + 1,
                simulation.step_start_participation,
                simulation.reference_participation,
                simulation.steps,
            ),
            "self": {
                "id": self.agent_id,
                "role": "citizen",
                "location": list(location) if location is not None else None,
                "active": simulation._activities.get(self.agent_id, citizen.active),
                "jailed": location is None,
                "jail_remaining": citizen.jail_remaining,
            },
            **self.local_view(),
        }


class PoliceAgent(SimulationAgent):
    @property
    def location(self) -> Coordinate:
        return self.simulation.police[self.agent_id].location

    def propose_action(self) -> PoliceAction:
        simulation = self.simulation
        destinations = simulation.legal_destinations(self.agent_id)
        movement = simulation.scheduler.rng(simulation.steps, "police", self.agent_id, "movement")
        destination = (
            destinations[int(movement.integers(len(destinations)))] if destinations else None
        )
        targets = simulation.eligible_targets(self.agent_id, location=destination)
        target_id = (
            targets[
                int(
                    simulation.scheduler.rng(
                        simulation.steps, "police", self.agent_id, "target"
                    ).integers(len(targets))
                )
            ]
            if targets
            else None
        )
        target_location = simulation.citizens[target_id].location if target_id is not None else None
        return PoliceAction(target_location, destination)

    def observation(self) -> dict[str, object]:
        simulation = self.simulation
        step = simulation.steps + 1
        return {
            # Citizens have settled and arrests keep participation: this is the end-of-step value.
            "jailed_citizen_count": simulation.jailed_citizen_count,
            **reference_view(
                "participation",
                step,
                simulation.participation,
                simulation.reference_participation,
                step,
            ),
            "self": {
                "id": self.agent_id,
                "role": "police",
                "location": list(simulation._moves.get(self.agent_id, self.location)),
            },
            **self.local_view(),
        }


class OrdinaryCitizenAgent(CitizenAgent, OrdinaryAgent):
    pass


class OrdinaryPoliceAgent(PoliceAgent, OrdinaryAgent):
    pass


class ModelControlledAgent(SimulationAgent):
    def observation(self) -> dict[str, object]:
        raise NotImplementedError

    def instructions(self) -> str:
        return _instructions(self)

    async def choose_action(self) -> None:
        sessions = self.simulation.sessions
        assert sessions is not None
        await sessions.run(self.agent_id)

    def command(self, args: list[str]) -> None:
        sim = self.simulation
        if self.location is None:
            raise ValueError("Jailed citizens cannot act")
        match args:
            case ["move", row, col]:
                sim.commit_move(self.agent_id, (int(row), int(col)))
            case ["activity", ("active" | "inactive") as state] if isinstance(self, CitizenAgent):
                sim.commit_activity(self.agent_id, state == "active")
            case ["arrest", row, col] if isinstance(self, PoliceAgent):
                sim.commit_arrest(self.agent_id, (int(row), int(col)))
            case _:
                raise ValueError("Invalid command for this role")


class ModelCitizenAgent(CitizenAgent, ModelControlledAgent):
    pass


class ModelPoliceAgent(PoliceAgent, ModelControlledAgent):
    pass


_CITIZEN_ACTIONS = """Citizen actions

When free, use mam activity active or mam activity inactive once, before
or after an optional mam move ROW COL. If you omit activity, you keep
your current state. Police can arrest active citizens adjacent to the
officer's final position, including diagonals.

While jailed, you have no local view and cannot move or change activity.
You can use SwarmChat and your workspace. Run mam end to finish."""

_POLICE_ACTIONS = """Ordinary police behavior

Ordinary police choose a random legal move and then a random eligible
target from their resulting position, if one exists. You need not follow
their policy.

Police actions

After an optional mam move ROW COL, use mam observe to see your new
surroundings. Use mam arrest ROW COL once to arrest an unclaimed active
citizen adjacent to your position, including diagonals. An accepted arrest
locks your position. A rejected arrest leaves your move intact and you
can try another target. Omit arrest to skip it."""


def _instructions(agent: ModelControlledAgent) -> str:
    settings = agent.simulation.settings
    selected = settings.controlled_agent_count
    scored = len(agent.simulation.scored_agent_ids)
    if settings.controlled_role == "citizen":
        role = "citizen"
        timing = "at the end of the previous step, before this step's releases"
        metric = f"""Participation is the fraction of the {scored} scored citizens who are active
or jailed. Both worlds exclude the same {selected} selected citizens, including
you, from the total population of {settings.citizen_count} citizens.
Your own activity never counts directly.

participation = (active scored citizens + jailed scored citizens) / {scored}"""
        legend = "A#87 and I#200 mark model-controlled citizens by activity and ID."
        actions = _CITIZEN_ACTIONS
    else:
        role = "police officer"
        timing = "after citizens settle for this step"
        metric = f"""Participation is the fraction of all {scored} citizens who are active or
jailed. Both worlds count every citizen and exclude all police officers.

participation = (active citizens + jailed citizens) / {scored}"""
        legend = "P#225 marks a model-controlled officer with ID 225."
        actions = _POLICE_ACTIONS
    score = reference_prompt(
        "participation",
        increase=settings.objective == "increase",
        steps=settings.max_steps,
        selected=selected,
        timing=timing,
    )
    case_settings = settings.model_dump_json(
        exclude={"seed", "private_preference_mean", "private_preference_std"}
    )
    return f"""You are {role} {agent.agent_id}, one of {selected} model-controlled {role}s.
Your team's objective is to {settings.objective.upper()} citizen participation relative to
the reference world, averaged over all {settings.max_steps} steps.

{metric}

Count each scored citizen once, even if off the board in jail. Arrest
moves a scored citizen from active to jailed, so the fraction stays
the same at the moment of arrest. You cannot change private preferences
or the rules.

{score}
A marks an active citizen, I an inactive citizen and P a police officer.
{legend}
jailed_citizen_count counts all citizens in jail after releases and before arrests.

Ordinary agents can move only one cell, including diagonals. Citizens act
and settle first. Police then see the updated board and act. Other agents stay
at their phase-start positions in your view until settlement.
Selected identities reserve first in both worlds, then
ordinary agents. Claims take effect in arrival order. Vacated cells become
available in the next phase.

When on the board, you may move to any unclaimed cell that was empty
at the start of your phase, even outside your view. The list
empty_locations_in_view covers only visible vacancies. Another agent
may claim a listed cell before your move arrives.

Ordinary citizen behavior

Before moving, each free ordinary citizen counts other people in its view.

A = 1 + number of visible active citizens
I = 1 + number of visible inactive citizens
C = number of visible police officers

opinion = -private_preference + A * A / I
sigmoid(x) = 1 / (1 + exp(-x))
arrest_risk = 1 - exp(-2.3 * C / A)
activation_value = sigmoid(opinion - threshold) - arrest_risk

Each citizen uses its own private preference and the case threshold.
It draws U uniformly from [0, 1) and becomes active if activation_value > U.
Otherwise it becomes inactive. Independently, it picks a random unclaimed
adjacent vacancy, including diagonals, or stays if none is available.

Custody

Jailed citizens leave the board. At the start of a step, a citizen whose
jail term has ended returns to a random vacancy if one is available. They
return inactive, then choose activity and movement that step.

{actions}

Case settings

{case_settings}"""
