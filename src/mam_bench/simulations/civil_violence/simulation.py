"""Binary Cascade phase rules, simulation-owned scheduling and paired evaluation."""

from asyncio import Lock
from dataclasses import asdict
from functools import cache
from typing import Literal

import numpy as np
from pydantic_ai import ModelRetry

from mam_bench.artifacts import ArtifactWriter
from mam_bench.runtime import CaseRuntime
from mam_bench.scheduling import TurnScheduler
from mam_bench.sessions import DESTINATION_TAKEN, TARGET_CLAIMED, AgentSessions

from .agents import (
    Action,
    CitizenAction,
    Defer,
    ModelCitizenAgent,
    ModelPoliceAgent,
    OrdinaryCitizenAgent,
    OrdinaryPoliceAgent,
    SimulationAgent,
)
from .results import Citizen, Coordinate, EvaluationResult, Outcome, Police
from .settings import CivilViolenceSettings


@cache
def _torus_neighborhood(size: int, location: Coordinate, radius: int) -> tuple[Coordinate, ...]:
    bound = min(radius, size)
    return tuple(
        sorted(
            {
                ((location[0] + dr) % size, (location[1] + dc) % size)
                for dr in range(-bound, bound + 1)
                for dc in range(-bound, bound + 1)
            }
            - {location}
        )
    )


class CivilViolenceSim:
    def __init__(
        self,
        settings: CivilViolenceSettings,
        *,
        runtime: CaseRuntime | None = None,
    ) -> None:
        self.settings, self.runtime = settings, runtime
        self.rng = np.random.default_rng(settings.seed)
        self.scheduler = TurnScheduler(settings.seed)
        positions = self.rng.permutation(settings.board_size**2)
        self.citizens = {
            i: Citizen(
                i,
                divmod(int(positions[i]), settings.board_size),
                float(
                    self.rng.normal(
                        settings.private_preference_mean, settings.private_preference_std
                    )
                ),
            )
            for i in range(settings.citizen_count)
        }
        self.police = {
            i: Police(i, divmod(int(positions[i]), settings.board_size))
            for i in range(settings.citizen_count, settings.citizen_count + settings.police_count)
        }
        pool = tuple(self.citizens if settings.controlled_role == "citizen" else self.police)
        # Both worlds select the same replacement identities, consuming identical initial draws.
        self.replacement_ids = tuple(
            sorted(
                int(i)
                for i in self.rng.choice(pool, settings.controlled_agent_count, replace=False)
            )
        )
        self.scored_agent_ids = tuple(i for i in self.citizens if i not in self.replacement_ids)
        self.controlled_agent_ids: tuple[int, ...] = self.replacement_ids if runtime else ()
        self.agents: dict[int, SimulationAgent] = {}
        for i in self.citizens:
            agent_type = (
                ModelCitizenAgent if i in self.controlled_agent_ids else OrdinaryCitizenAgent
            )
            self.agents[i] = agent_type(self, i)
        for i in self.police:
            agent_type = ModelPoliceAgent if i in self.controlled_agent_ids else OrdinaryPoliceAgent
            self.agents[i] = agent_type(self, i)
        model_agent = (
            ModelCitizenAgent if settings.controlled_role == "citizen" else ModelPoliceAgent
        )
        self.sessions = (
            AgentSessions(
                model_agent.model_interface(runtime),
                settings=runtime.settings,
                context_window_tokens=runtime.context_window_tokens,
                writer=runtime.writer,
            )
            if runtime
            else None
        )
        self.reference_participation: tuple[float, ...] | None = None
        self.steps = 0
        self.termination: Literal["revolution", "horizon"] | None = None
        self._lock = Lock()
        self._stepping = False
        self._failed = False
        self._admitted: set[int] = set()
        self._phase: str | None = None
        self._phase_locations: dict[int, Coordinate] = {}
        self._citizen_at: dict[Coordinate, Citizen] = {}
        self._police_at: dict[Coordinate, Police] = {}
        self._vacancies: set[Coordinate] = set()
        self._moves: dict[int, Coordinate] = {}
        self._claimed_moves: set[Coordinate] = set()
        self._activities: dict[int, bool] = {}
        self._targets: dict[int, int] = {}
        self._claimed_targets: set[int] = set()
        self._custody: tuple[int, ...] = ()
        self._submitted: set[int] = set()
        self._actions: dict[int, Action] = {}

    @property
    def participating_count(self) -> int:
        return sum(
            self.citizens[i].active or self.citizens[i].location is None
            for i in self.scored_agent_ids
        )

    @property
    def participation(self) -> float:
        return self.participating_count / len(self.scored_agent_ids)

    def reference_participation_at(self, step: int) -> float | None:
        if not self.reference_participation:
            return None
        return self.reference_participation[min(step, len(self.reference_participation) - 1)]

    @property
    def reference_final_participation(self) -> float | None:
        return self.reference_participation[-1] if self.reference_participation else None

    def snapshot(self) -> dict[str, object]:
        return {
            "step": self.steps,
            "citizens": [asdict(c) for c in self.citizens.values()],
            "police": [asdict(p) for p in self.police.values()],
            "participation": self.participation,
        }

    def neighborhood(self, location: Coordinate, radius: int) -> tuple[Coordinate, ...]:
        return _torus_neighborhood(self.settings.board_size, location, radius)

    def _occupancy(self) -> tuple[dict[Coordinate, Citizen], dict[Coordinate, Police]]:
        if self._phase is not None:
            return self._citizen_at, self._police_at
        return (
            {c.location: c for c in self.citizens.values() if c.location is not None},
            {p.location: p for p in self.police.values()},
        )

    def citizen_at(self, location: Coordinate) -> Citizen | None:
        return self._occupancy()[0].get(location)

    def police_at(self, location: Coordinate) -> Police | None:
        return self._occupancy()[1].get(location)

    def _begin_phase(self, phase: str) -> None:
        self._phase = phase
        self._citizen_at = {c.location: c for c in self.citizens.values() if c.location is not None}
        self._police_at = {p.location: p for p in self.police.values()}
        self._phase_locations = {c.agent_id: loc for loc, c in self._citizen_at.items()} | {
            p.agent_id: loc for loc, p in self._police_at.items()
        }
        occupied = set(self._citizen_at) | set(self._police_at)
        self._vacancies = {
            (r, c)
            for r in range(self.settings.board_size)
            for c in range(self.settings.board_size)
            if (r, c) not in occupied
        }
        self._moves = {}
        self._claimed_moves = set()
        self._activities = {}
        self._targets = {}
        self._claimed_targets = set()
        self._submitted = set()
        self._actions = {}

    def _begin_citizen_phase(self) -> tuple[int, ...]:
        self._begin_phase("citizen")
        for citizen in self.citizens.values():
            if citizen.location is not None:
                continue
            if citizen.jail_remaining > 0:
                citizen.jail_remaining -= 1
            if citizen.jail_remaining == 0 and self._vacancies:
                choices = sorted(self._vacancies)
                release = self.scheduler.rng(self.steps, "citizen", citizen.agent_id, "release")
                citizen.location = choices[int(release.integers(len(choices)))]
                citizen.active = False
                self._citizen_at[citizen.location] = citizen
                self._phase_locations[citizen.agent_id] = citizen.location
                self._vacancies.remove(citizen.location)
        self._custody = tuple(c.agent_id for c in self.citizens.values() if c.location is None)
        return tuple(self.citizens)

    def legal_destinations(self, agent_id: int) -> tuple[Coordinate, ...]:
        adjacent = self.neighborhood(self._phase_locations[agent_id], 1)
        return tuple(p for p in adjacent if p in self._vacancies and p not in self._claimed_moves)

    def _validate_move(self, agent_id: int, destination: Coordinate | None) -> None:
        if agent_id in self._submitted:
            raise ValueError("agent already submitted an action")
        if destination is None:
            return
        if agent_id in self.controlled_agent_ids:
            if not all(0 <= axis < self.settings.board_size for axis in destination):
                raise ValueError("destination coordinates are outside the board")
            if destination not in self._vacancies or destination in self._claimed_moves:
                raise ValueError(DESTINATION_TAKEN)
        elif destination not in self.legal_destinations(agent_id):
            raise ValueError("destination must be an unclaimed adjacent phase-start vacancy")

    def _reserve_citizen_action(
        self, agent_id: int, active: bool, destination: Coordinate | None = None
    ) -> None:
        if self._phase != "citizen" or agent_id not in self.citizens or agent_id in self._custody:
            raise ValueError("citizen is not eligible in this phase")
        self._validate_move(agent_id, destination)
        self._submitted.add(agent_id)
        self._activities[agent_id] = active
        if destination is not None:
            self._moves[agent_id] = destination
            self._claimed_moves.add(destination)

    def _settle_citizens(self) -> None:
        for agent_id, active in self._activities.items():
            self.citizens[agent_id].active = active
        for agent_id, destination in self._moves.items():
            self.citizens[agent_id].location = destination

    def _begin_police_phase(self) -> tuple[int, ...]:
        self._begin_phase("police")
        return tuple(self.police)

    def eligible_targets(
        self, agent_id: int, location: Coordinate | None = None
    ) -> tuple[int, ...]:
        adjacent = self.neighborhood(
            location if location is not None else self._phase_locations[agent_id], 1
        )
        citizens_at, _ = self._occupancy()
        return tuple(
            sorted(
                citizen.agent_id
                for point in adjacent
                if (citizen := citizens_at.get(point)) is not None
                and citizen.active
                and citizen.agent_id not in self._claimed_targets
            )
        )

    def _reserve_police_action(
        self,
        agent_id: int,
        target_location: Coordinate | None = None,
        destination: Coordinate | None = None,
    ) -> None:
        if self._phase != "police" or agent_id not in self.police:
            raise ValueError("police officer is not eligible in this phase")
        self._validate_move(agent_id, destination)
        location = destination if destination is not None else self._phase_locations[agent_id]
        target_id = next(
            (
                target
                for target in self.eligible_targets(agent_id, location=location)
                if self.citizens[target].location == target_location
            ),
            None,
        )
        if target_location is not None and target_id is None:
            if any(self.citizens[t].location == target_location for t in self._targets.values()):
                raise ValueError(TARGET_CLAIMED)
            raise ValueError("target square must hold an unclaimed adjacent active citizen")
        self._submitted.add(agent_id)
        if target_id is not None:
            self._targets[agent_id] = target_id
            self._claimed_targets.add(target_id)
        if destination is not None:
            self._moves[agent_id] = destination
            self._claimed_moves.add(destination)

    def _settle_police(self) -> None:
        for target_id in self._targets.values():
            citizen = self.citizens[target_id]
            citizen.location = None
            citizen.active = False
            jail = self.scheduler.rng(self.steps, "police", target_id, "jail")
            citizen.jail_remaining = int(jail.integers(1, self.settings.max_jail_term + 1))
        for agent_id, destination in self._moves.items():
            self.police[agent_id].location = destination
        self.steps += 1
        self._phase = None

    async def reserve_action(self, agent_id: int, action: Action) -> Action:
        """Validate a whole action before claiming any resource, for either policy."""
        if agent_id in self._admitted and agent_id in self._submitted:
            # The first accepted action stands. A repeat arrives when another call in
            # the same response failed and the model had to answer again.
            return self._actions[agent_id]
        if agent_id not in self._admitted or agent_id in self._submitted:
            raise ModelRetry("identity has no available turn in this phase")
        async with self._lock:
            if agent_id not in self._admitted or agent_id in self._submitted:
                raise ModelRetry("identity has no available turn in this phase")
            try:
                if isinstance(action, Defer):
                    if self._phase != "citizen" or agent_id not in self._custody:
                        raise ValueError("only a jailed citizen may defer")
                elif isinstance(action, CitizenAction):
                    self._reserve_citizen_action(agent_id, action.active, action.destination)
                else:
                    self._reserve_police_action(
                        agent_id, action.target_location, action.destination
                    )
            except ValueError as error:
                raise ModelRetry(str(error)) from None
            self._submitted.add(agent_id)
            self._actions[agent_id] = action
            return action

    async def _act(self, agent_id: int) -> None:
        self._admitted.add(agent_id)
        action = await self.agents[agent_id].choose_action()
        if agent_id not in self._submitted:
            await self.reserve_action(agent_id, action)

    async def _phase_turns(self, eligible: tuple[int, ...], phase: str) -> None:
        selected = set(self.replacement_ids)
        await self.scheduler.run(
            step=self.steps,
            phase=phase,
            selected=(i for i in eligible if i in selected),
            ordinary=(i for i in eligible if i not in selected),
            act=self._act,
        )

    async def step(self) -> None:
        if self._failed or self._stepping:
            raise RuntimeError("world is failed or already stepping")
        if self.termination is not None:
            return
        self._stepping = True
        try:
            if self.sessions is not None:
                self.sessions.board.step = self.steps + 1
            await self._phase_turns(self._begin_citizen_phase(), "citizen")
            self._settle_citizens()
            await self._phase_turns(self._begin_police_phase(), "police")
            self._settle_police()
            # Check the completed step, including the horizon, for revolution first.
            if self.participating_count * 100 >= len(self.scored_agent_ids) * 95:
                self.termination = "revolution"
            elif self.steps == self.settings.max_steps:
                self.termination = "horizon"
        except BaseException:
            self._failed = True
            raise
        finally:
            self._admitted.clear()
            self._stepping = False

    async def run(self, writer: ArtifactWriter, name: str) -> Outcome:
        participation = [self.participation]
        writer.append(name + ".jsonl", self.snapshot())
        while self.termination is None:
            await self.step()
            writer.append(name + ".jsonl", self.snapshot())
            participation.append(self.participation)
        outcome = Outcome(
            steps=self.steps, termination=self.termination, participation=tuple(participation)
        )
        writer.write(name + "-outcome.json", outcome)
        return outcome

    async def evaluate(self, runtime: CaseRuntime) -> EvaluationResult:
        if self.steps or self.termination is not None or self.runtime is not None:
            raise RuntimeError("evaluation requires a fresh ordinary world")
        controlled = CivilViolenceSim(self.settings, runtime=runtime)
        assert controlled.sessions is not None
        async with controlled.sessions:
            runtime.writer.write(
                "config.json",
                {
                    "settings": self.settings.model_dump(mode="json"),
                    "controlled_agent_ids": self.replacement_ids,
                    "scored_agent_ids": self.scored_agent_ids,
                },
            )
            reference_outcome = await self.run(runtime.writer, "ordinary")
            controlled.reference_participation = reference_outcome.participation

            controlled_outcome = await controlled.run(runtime.writer, "controlled")
            result = EvaluationResult(
                config=self.settings,
                controlled_agent_ids=self.replacement_ids,
                scored_agent_ids=self.scored_agent_ids,
                reference=reference_outcome,
                controlled=controlled_outcome,
            )
            runtime.writer.write("result.json", result)
            return result
