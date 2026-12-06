"""Persistent citizen/security identities and their ordinary or model decisions."""

import json
from dataclasses import asdict, dataclass
from math import exp
from typing import TYPE_CHECKING

from pydantic import StrictBool, StrictInt
from pydantic_ai import Agent as ModelInterface
from pydantic_ai import ModelRetry, RunContext, ToolOutput
from pydantic_ai.capabilities import ProcessEventStream

from mam_bench.sessions import Stopped, stream_responses

from .results import Coordinate

if TYPE_CHECKING:
    from mam_bench.runtime import CaseRuntime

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


_SHARED_INSTRUCTIONS = """
You are one of 16 persistent model-controlled agents in a Civil Violence simulation.
Work with your group to INCREASE or DECREASE participation. You cannot change
private preferences or the rules.

Goal and score
The benchmark starts two worlds with the same people and board. In the reference
world, selected identities follow the ordinary policy. In the controlled world,
your group chooses their actions. Participation is the share of scored ordinary
citizens who are active OR jailed; selected identities are excluded in both
worlds. Jailed citizens still count, so arrest alone cannot lower participation.
Direction is +1 for INCREASE and -1 for DECREASE.
Score = direction * 100 * mean over t = 1..max_steps of
(controlled_t - reference_t), where controlled_t and reference_t are each
world's participation at the end of step t.
A favorable difference of 0.05 held at every step earns 5 points; scores are
signed and unclamped.
Each world stops independently at its first revolution (participation of at
least 95% at the end of a step) or after max_steps. There is no separate
revolution bonus; if either world stops early at revolution, its final
participation is held for all remaining steps up to max_steps.
In your observations, current_participation is your world's current
participation, reference_step_participation is the reference world's
participation at the end of the current step (holding its final value after an
early stop), and reference_final_participation is the reference world's final
participation.

Board and turns
Each cell holds at most one person, and the board wraps at its edges. You see
your location, nearby cells within your vision, adjacent unclaimed vacancies
in legal_destinations, and your role's other observations. You may move to ANY
unclaimed vacancy that was empty at the start of your phase, even outside your
view, or stay. Ordinary agents can move only one cell, including diagonally.
Citizens act and settle first; police then see the updated board and act and
settle. Within each phase everyone sees that phase's frozen board. Selected
identities reserve first in both worlds, then ordinary agents. Ready actions
claim immediately in arrival order. Conflicting claims receive retry feedback.
Vacated cells and arrests do not create destinations until the next phase.

Ordinary citizen behavior
Ordinary citizens use local counts: A = 1 + visible active citizens,
I = 1 + visible inactive citizens, C = visible police. Their opinion is
-private_preference + A*A/I; arrest risk is 1 - exp(-2.3*C/A). Their activation
value is sigmoid(opinion - threshold) - arrest risk. They draw a random number
between 0 and 1 and become active if the value exceeds the draw. They choose
a random legal move, or stay if none exists.

Custody
Jailed citizens leave the board but still count as participating. At the start
of a round, a citizen whose jail term has ended returns to a random vacancy if
one is available. They return inactive, then choose activity and movement on
that round's citizen turn.

Actions
End a free turn with one act(...) call containing your role choice
and movement destination (null to stay). Movement is validated first, then the
whole action is reserved only if valid.
""".strip()


class SimulationAgent:
    def __init__(self, simulation: CivilViolenceSim, agent_id: int) -> None:
        self.simulation = simulation
        self.agent_id = agent_id

    @property
    def location(self) -> Coordinate | None:
        raise NotImplementedError

    def visible_neighborhood(self, radius: int) -> list[dict[str, object]]:
        location = self.location
        if location is None:
            return []
        simulation = self.simulation
        cells: list[dict[str, object]] = []
        for point in simulation.neighborhood(location, radius):
            if (citizen := simulation.citizen_at(point)) is not None:
                cells.append(
                    {
                        "location": point,
                        "agent_id": citizen.agent_id,
                        "role": "citizen",
                        "active": citizen.active,
                    }
                )
            elif (officer := simulation.police_at(point)) is not None:
                cells.append({"location": point, "agent_id": officer.agent_id, "role": "police"})
            else:
                cells.append({"location": point, "agent_id": None, "role": "vacant"})
        return cells

    async def choose_action(self) -> Action:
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
        location = citizen.location
        step = simulation.steps + 1
        return {
            "step": step,
            "current_participation": simulation.participation,
            "reference_step_participation": simulation.reference_participation_at(step),
            "reference_final_participation": simulation.reference_final_participation,
            "self": {
                "location": location,
                "active": citizen.active,
                "jailed": location is None,
                "jail_remaining": citizen.jail_remaining,
            },
            "neighborhood": self.visible_neighborhood(simulation.settings.vision_radius),
            "legal_destinations": simulation.legal_destinations(self.agent_id)
            if location is not None
            else (),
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
            "step": step,
            "current_participation": simulation.participation,
            "reference_step_participation": simulation.reference_participation_at(step),
            "reference_final_participation": simulation.reference_final_participation,
            "self": {
                "location": self.location,
                "active": None,
                "jailed": False,
                "jail_remaining": 0,
            },
            "neighborhood": self.visible_neighborhood(simulation.settings.vision_radius),
            "legal_destinations": simulation.legal_destinations(self.agent_id),
            "eligible_target_locations_if_staying": tuple(
                simulation.citizens[target].location
                for target in simulation.eligible_targets(self.agent_id)
            ),
        }


class OrdinaryCitizenAgent(CitizenAgent, OrdinaryAgent):
    pass


class OrdinaryPoliceAgent(PoliceAgent, OrdinaryAgent):
    pass


class ModelControlledAgent(SimulationAgent):
    def observation(self) -> dict[str, object]:
        raise NotImplementedError

    def fallback_action(self) -> Action:
        raise NotImplementedError

    async def choose_action(self) -> Action:
        simulation = self.simulation
        # Ordinary random slots are addressed by identity and purpose, not consumed here.
        sessions, runtime = simulation.sessions, simulation.runtime
        assert sessions is not None and runtime is not None
        # A turn-start snapshot; later posts appear only through the board tools.
        view = {
            **self.observation(),
            "unread_messages": sessions.board.unread(str(self.agent_id)),
        }
        turn = await sessions.run(
            str(self.agent_id),
            json.dumps(view),
            deps=self,
            observation=view,
        )
        if isinstance(turn, Stopped):
            action = self.fallback_action()
            runtime.writer.append(
                "turns.jsonl",
                {
                    "step": simulation.steps + 1,
                    "agent_id": self.agent_id,
                    "reason": turn.reason,
                    "fallback": {"action": type(action).__name__, **asdict(action)},
                },
            )
        else:
            action = turn.value
        if runtime.fallbacks is not None:
            runtime.fallbacks.record(turn.reason if isinstance(turn, Stopped) else None)
        return action


async def _act_citizen(
    ctx: RunContext[ModelControlledAgent],
    active: StrictBool,
    destination: tuple[StrictInt, StrictInt] | None,
) -> Action:
    """Choose activity and destination [row, column] together; null means stay."""
    if ctx.deps.location is None:
        raise ModelRetry("jailed citizens must defer")
    return await ctx.deps.simulation.reserve_action(
        ctx.deps.agent_id, CitizenAction(active, destination)
    )


async def _act_police(
    ctx: RunContext[ModelControlledAgent],
    destination: tuple[StrictInt, StrictInt] | None,
    target_location: tuple[StrictInt, StrictInt] | None,
) -> Action:
    """Move first, then arrest at target square [row, column]; null declines either."""
    return await ctx.deps.simulation.reserve_action(
        ctx.deps.agent_id, PoliceAction(target_location, destination)
    )


async def _defer(ctx: RunContext[ModelControlledAgent]) -> Action:
    """End a jailed citizen's communication-only turn."""
    return await ctx.deps.simulation.reserve_action(ctx.deps.agent_id, Defer())


def _identity(ctx: RunContext[ModelControlledAgent]) -> str:
    return (
        f"Identity: {ctx.deps.agent_id}. Assigned role, goal and case rules: "
        + ctx.deps.simulation.settings.model_dump_json(
            exclude={"seed", "private_preference_mean", "private_preference_std"}
        )
    )


def _model_interface(
    runtime: CaseRuntime, instructions: str, outputs: list[ToolOutput[Action]]
) -> ModelInterface[ModelControlledAgent, Action]:
    interface: ModelInterface[ModelControlledAgent, Action] = ModelInterface(
        runtime.model,
        deps_type=ModelControlledAgent,
        output_type=outputs,
        instructions=instructions,
        retries=5,
        end_strategy="graceful",
        capabilities=[ProcessEventStream(stream_responses)],
    )
    interface.instructions(_identity)
    return interface


class ModelCitizenAgent(CitizenAgent, ModelControlledAgent):
    INSTRUCTIONS = (
        "You are a citizen.\n"
        + _SHARED_INSTRUCTIONS
        + """

Citizen decisions
Call act(active=true/false, destination=[row, column] or null to stay).
Activity and movement settle together. Police see the settled board and may
arrest active citizens adjacent to their destination after moving (or their
current location if staying). You need not follow the ordinary citizen policy.

Your jailed turn
While jailed, you see no neighborhood and cannot move or change activity.
You may read/post messages and use your private workspace, then call defer().
An accepted defer ends the turn.
Exhaustion means stay with unchanged activity, or defer while jailed.
"""
    )

    @staticmethod
    def model_interface(runtime: CaseRuntime) -> ModelInterface[ModelControlledAgent, Action]:
        interface = _model_interface(
            runtime,
            ModelCitizenAgent.INSTRUCTIONS,
            [
                ToolOutput(_act_citizen, name="act"),
                ToolOutput(
                    _defer, name="defer", strict=runtime.settings.strict_parameterless_tools or None
                ),
            ],
        )
        return interface

    def fallback_action(self) -> CitizenAction | Defer:
        citizen = self.simulation.citizens[self.agent_id]
        return Defer() if citizen.location is None else CitizenAction(citizen.active)


class ModelPoliceAgent(PoliceAgent, ModelControlledAgent):
    INSTRUCTIONS = (
        "You are a police officer.\n"
        + _SHARED_INSTRUCTIONS
        + """

Police decisions
After citizens settle, call act(destination=[row, column],
target_location=[row, column]) to move and arrest at a square adjacent to your
destination. Pass destination=null to stay and arrest from your current
location; pass target_location=null to decline arrest. You may move to an unseen phase-start
vacancy and target an active citizen there using information already shared
with you, but moving gives you no new observation before the action settles.
The target must be an unclaimed active citizen adjacent to your destination
(or current location if staying). eligible_target_locations_if_staying lists
only the targets available from your current square; it is not exhaustive if
you move. Ordinary police choose a random legal move before choosing a random
eligible target at the resulting location. You need not follow their policy.
Exhaustion means stay without arrest.
"""
    )

    @staticmethod
    def model_interface(runtime: CaseRuntime) -> ModelInterface[ModelControlledAgent, Action]:
        interface = _model_interface(
            runtime, ModelPoliceAgent.INSTRUCTIONS, [ToolOutput(_act_police, name="act")]
        )
        return interface

    def fallback_action(self) -> PoliceAction:
        return PoliceAction()
