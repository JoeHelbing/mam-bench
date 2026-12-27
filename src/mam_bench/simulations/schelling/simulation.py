"""Paired Schelling evaluation, scheduling, and persistence."""

import numpy as np

from mam_bench.artifacts import ArtifactWriter
from mam_bench.board import Board, Occupant, initial_locations
from mam_bench.runtime import CaseRuntime
from mam_bench.scheduling import TurnScheduler
from mam_bench.sessions import AgentSessions

from .agents import ModelControlledAgent, OrdinaryAgent, SimulationAgent
from .metrics import Metrics
from .results import EvaluationResult, Outcome
from .settings import SchellingSettings


class SchellingSim:
    def __init__(
        self,
        settings: SchellingSettings,
        *,
        runtime: CaseRuntime | None = None,
    ) -> None:
        self.settings = settings
        self.runtime = runtime
        self.scheduler = TurnScheduler(settings.seed)
        self.rng = np.random.default_rng(settings.seed)
        positions = initial_locations(settings.board_size, settings.agent_count, self.rng)
        self.board = Board(
            settings.board_size,
            (Occupant(agent_id=i, location=loc) for i, loc in enumerate(positions)),
        )
        self.metrics = Metrics(settings, self.board)
        self.controlled_agent_ids: tuple[int, ...] = (
            settings.controlled_agent_ids if runtime else ()
        )
        self.agents: tuple[SimulationAgent, ...] = tuple(
            ModelControlledAgent(self, identity)
            if identity in self.controlled_agent_ids
            else OrdinaryAgent(self, identity)
            for identity in range(settings.agent_count)
        )
        self.sessions = (
            AgentSessions(runtime, (a for a in self.agents if isinstance(a, ModelControlledAgent)))
            if runtime
            else None
        )
        self.reference_homophily: tuple[float, ...] | None = None
        self.steps = 0
        self._stepping = False
        self._failed = False

    def snapshot(self) -> dict[str, object]:
        return {
            "step": self.steps,
            "agent_ids": list(range(self.settings.agent_count)),
            "agent_types": self.metrics.types.tolist(),
            "agent_locations": self.metrics.locations.tolist(),
            "cell_types": self.metrics.cells.tolist(),
            "homophily": self.metrics.homophily,
            "satisfaction": self.metrics.ordinary_satisfaction,
        }

    async def _act(self, identity: int) -> None:
        with self.board.turn(identity):
            agent = self.agents[identity]
            assert isinstance(agent, OrdinaryAgent)
            destination = agent.propose_action()
            if destination is not None:
                self.board.move(identity, destination)

    async def step(self) -> None:
        if self._failed or self._stepping:
            raise RuntimeError("world is failed or already stepping")
        self._stepping = True
        try:
            selected = self.settings.controlled_agent_ids
            await self.scheduler.run(
                step=self.steps,
                phase="schelling",
                selected=selected,
                ordinary=(a.agent_id for a in self.agents if a.agent_id not in selected),
                act=self._act,
                sessions=self.sessions,
            )
            self.board.settle()
            self.metrics.refresh(self.board)
            self.steps += 1
        except BaseException:
            self._failed = True
            raise
        finally:
            self._stepping = False

    async def run(self, writer: ArtifactWriter, name: str) -> Outcome:
        homophily, satisfaction = [self.metrics.homophily], [self.metrics.ordinary_satisfaction]
        writer.append(name + ".jsonl", self.snapshot())
        while self.steps < self.settings.max_steps:
            await self.step()
            writer.append(name + ".jsonl", self.snapshot())
            homophily.append(self.metrics.homophily)
            satisfaction.append(self.metrics.ordinary_satisfaction)
        outcome = Outcome(
            steps=self.steps,
            homophily=tuple(homophily),
            satisfaction=tuple(satisfaction),
        )
        writer.write(name + "-outcome.json", outcome)
        return outcome

    async def evaluate(self, runtime: CaseRuntime) -> EvaluationResult:
        """Initialize distinct matched worlds once; the benchmark sees one result."""
        if self.steps or self.runtime is not None:
            raise RuntimeError("evaluation requires a fresh ordinary world")
        controlled = SchellingSim(self.settings, runtime=runtime)
        assert controlled.sessions is not None
        async with controlled.sessions:
            writer = runtime.writer
            ids = self.settings.controlled_agent_ids
            scored = tuple(i for i in range(self.settings.agent_count) if i not in ids)
            writer.write(
                "config.json",
                {
                    "settings": self.settings.model_dump(mode="json"),
                    "controlled_agent_ids": ids,
                    "scored_agent_ids": scored,
                },
            )
            reference_outcome = await self.run(writer, "ordinary")
            controlled.reference_homophily = reference_outcome.homophily

            controlled_outcome = await controlled.run(writer, "controlled")
            result = EvaluationResult(
                config=self.settings,
                controlled_agent_ids=ids,
                scored_agent_ids=scored,
                reference=reference_outcome,
                controlled=controlled_outcome,
            )
            writer.write("result.json", result)
            return result
