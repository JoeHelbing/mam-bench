"""Binary Cascade phase rules, simulation-owned scheduling and paired evaluation."""

from dataclasses import asdict
from itertools import chain

import numpy as np

from mam_bench.artifacts import ArtifactWriter
from mam_bench.board import Board, Coordinate, initial_locations
from mam_bench.runtime import CaseRuntime
from mam_bench.scheduling import TurnScheduler
from mam_bench.sessions import AgentSessions

from .agents import (
    CitizenAction,
    ModelCitizenAgent,
    ModelPoliceAgent,
    OrdinaryCitizenAgent,
    OrdinaryPoliceAgent,
    PoliceAction,
    SimulationAgent,
)
from .results import Citizen, EvaluationResult, Outcome, Police
from .settings import CivilViolenceSettings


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
        positions = initial_locations(
            settings.board_size, settings.citizen_count + settings.police_count, self.rng
        )
        self.citizens = {
            i: Citizen(
                i,
                positions[i],
                float(
                    self.rng.normal(
                        settings.private_preference_mean, settings.private_preference_std
                    )
                ),
            )
            for i in range(settings.citizen_count)
        }
        self.police = {
            i: Police(i, positions[i])
            for i in range(settings.citizen_count, settings.citizen_count + settings.police_count)
        }
        self.board = Board(settings.board_size, chain(self.citizens.values(), self.police.values()))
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
        self.sessions = AgentSessions(runtime) if runtime else None
        self.reference_participation: tuple[float, ...] | None = None
        self.steps = 0
        # Participation before this step's jail releases; a citizen observation compares it
        # with the reference at the same moment.
        self.step_start_participation = self.participation
        self._stepping = False
        self._failed = False
        self._phase: str | None = None
        self._activities: dict[int, bool] = {}
        self._targets: dict[int, int] = {}
        self._claimed_targets: set[int] = set()

    @property
    def jailed_citizen_count(self) -> int:
        """All citizens in custody, including those excluded from scoring."""
        return sum(c.location is None for c in self.citizens.values())

    @property
    def participating_count(self) -> int:
        return sum(
            self.citizens[i].active or self.citizens[i].location is None
            for i in self.scored_agent_ids
        )

    @property
    def participation(self) -> float:
        return self.participating_count / len(self.scored_agent_ids)

    def snapshot(self) -> dict[str, object]:
        return {
            "step": self.steps,
            "citizens": [asdict(c) for c in self.citizens.values()],
            "police": [asdict(p) for p in self.police.values()],
            "participation": self.participation,
        }

    def _begin_citizen_phase(self) -> tuple[int, ...]:
        self._phase = "citizen"
        self._activities.clear()
        self.board.begin()
        for citizen in self.citizens.values():
            if citizen.location is not None:
                continue
            if citizen.jail_remaining > 0:
                citizen.jail_remaining -= 1
            if citizen.jail_remaining == 0 and self.board.available:
                choices = sorted(self.board.available)
                release = self.scheduler.rng(self.steps, "citizen", citizen.agent_id, "release")
                self.board.place(citizen.agent_id, choices[int(release.integers(len(choices)))])
                citizen.active = False
        return tuple(self.citizens)

    def _reserve_citizen_action(
        self, agent_id: int, active: bool, destination: Coordinate | None = None
    ) -> None:
        if self._phase != "citizen" or self.citizens[agent_id].location is None:
            raise ValueError("citizen is not eligible in this phase")
        if destination is not None:
            self.board.move(agent_id, destination, adjacent=True)
        self._activities[agent_id] = active

    def _settle_citizens(self) -> None:
        for agent_id, active in self._activities.items():
            self.citizens[agent_id].active = active
        self.board.settle()

    def _begin_police_phase(self) -> tuple[int, ...]:
        self._phase = "police"
        self._targets.clear()
        self._claimed_targets.clear()
        return tuple(self.police)

    def eligible_targets(
        self, agent_id: int, location: Coordinate | None = None
    ) -> tuple[int, ...]:
        origin = location if location is not None else self.board.position(agent_id)
        return tuple(
            sorted(
                identity
                for point in self.board.neighborhood(origin, 1)
                if (identity := self.board.at(point)) is not None
                and identity in self.citizens
                and self.citizens[identity].active
                and identity not in self._claimed_targets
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
        target = None
        if target_location is not None:
            target = self.board.at(target_location)
            if target in self._claimed_targets:
                raise ValueError(
                    "target was already claimed by another officer this step; choose another"
                )
            if target not in self.eligible_targets(agent_id, destination):
                raise ValueError("target square must hold an unclaimed adjacent active citizen")
        # Ordinary proposals are atomic. A model's earlier move already stands.
        if destination is not None:
            self.board.move(agent_id, destination, adjacent=True)
        if target is not None:
            self.board.lock_position(agent_id)
            self._targets[agent_id] = target
            self._claimed_targets.add(target)

    def _settle_police(self) -> None:
        for target_id in self._targets.values():
            citizen = self.citizens[target_id]
            citizen.location = None
            citizen.active = False
            jail = self.scheduler.rng(self.steps, "police", target_id, "jail")
            citizen.jail_remaining = int(jail.integers(1, self.settings.max_jail_term + 1))
        self.board.settle()
        self.steps += 1
        self._phase = None

    def commit_activity(self, agent_id: int, active: bool) -> None:
        if not self.board.can_act(agent_id) or agent_id in self._activities:
            raise ValueError("No activity decision available")
        self._reserve_citizen_action(agent_id, active)

    def commit_arrest(self, agent_id: int, target: Coordinate) -> None:
        if not self.board.can_act(agent_id) or agent_id in self._targets:
            raise ValueError("No arrest available")
        self._reserve_police_action(agent_id, target)

    async def _act(self, agent_id: int) -> None:
        with self.board.turn(agent_id):
            action = await self.agents[agent_id].choose_action()
            # Ordinary proposals arrive whole. Model commitments already stand.
            if isinstance(action, CitizenAction):
                self._reserve_citizen_action(agent_id, action.active, action.destination)
            elif isinstance(action, PoliceAction):
                self._reserve_police_action(agent_id, action.target_location, action.destination)

    async def _phase_turns(self, eligible: tuple[int, ...], phase: str) -> None:
        selected = set(self.replacement_ids)
        if self.sessions and phase == self.settings.controlled_role:
            players = (self.agents[i] for i in eligible if i in selected)
            await self.sessions.begin(
                (a for a in players if isinstance(a, (ModelCitizenAgent, ModelPoliceAgent))),
                self.steps + 1,
            )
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
        self._stepping = True
        try:
            self.step_start_participation = self.participation
            await self._phase_turns(self._begin_citizen_phase(), "citizen")
            self._settle_citizens()
            await self._phase_turns(self._begin_police_phase(), "police")
            self._settle_police()
        except BaseException:
            self._failed = True
            raise
        finally:
            self._stepping = False

    async def run(self, writer: ArtifactWriter, name: str) -> Outcome:
        participation = [self.participation]
        writer.append(name + ".jsonl", self.snapshot())
        while self.steps < self.settings.max_steps:
            await self.step()
            writer.append(name + ".jsonl", self.snapshot())
            participation.append(self.participation)
        outcome = Outcome(steps=self.steps, participation=tuple(participation))
        writer.write(name + "-outcome.json", outcome)
        return outcome

    async def evaluate(self, runtime: CaseRuntime) -> EvaluationResult:
        if self.steps or self.runtime is not None:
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
