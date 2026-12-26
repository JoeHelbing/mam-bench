"""Schelling owns paired evaluation, scheduling, settlement, and persistence."""

import numpy as np

from mam_bench.artifacts import ArtifactWriter
from mam_bench.runtime import CaseRuntime
from mam_bench.scheduling import TurnScheduler
from mam_bench.sessions import DESTINATION_TAKEN, AgentSessions

from .agents import ModelControlledAgent, Move, OrdinaryAgent, SimulationAgent
from .board import Board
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
        self.board = Board(settings, self.rng)
        self.controlled_agent_ids: tuple[int, ...] = (
            settings.controlled_agent_ids if runtime else ()
        )
        self.agents: tuple[SimulationAgent, ...] = tuple(
            ModelControlledAgent(self, identity)
            if identity in self.controlled_agent_ids
            else OrdinaryAgent(self, identity)
            for identity in range(settings.agent_count)
        )
        self.sessions = AgentSessions(runtime) if runtime else None
        self.reference_homophily: tuple[float, ...] | None = None
        self.steps = 0
        self._stepping = False
        self._failed = False
        self._vacancies: set[int] = set()
        self._moves: dict[int, int] = {}
        self._admitted: set[int] = set()

    @property
    def available(self) -> set[int]:
        return self._vacancies - set(self._moves.values())

    def snapshot(self) -> dict[str, object]:
        return {
            "step": self.steps,
            "agent_ids": list(range(self.settings.agent_count)),
            "agent_types": self.board.types.tolist(),
            "agent_locations": self.board.locations.tolist(),
            "cell_types": self.board.cells.tolist(),
            "homophily": self.board.homophily,
            "satisfaction": self.board.ordinary_satisfaction,
        }

    def commit_move(self, agent_id: int, action: Move) -> None:
        """Validate and claim without yielding. Only settlement changes the board."""
        if agent_id not in self._admitted or agent_id in self._moves:
            raise ValueError("No move available")
        size = self.settings.board_size
        if not (0 <= action.row < size and 0 <= action.column < size):
            raise ValueError("destination coordinates are outside the board")
        destination = action.row * size + action.column
        if destination not in self.available:
            raise ValueError(DESTINATION_TAKEN)
        self._moves[agent_id] = destination

    async def _act(self, identity: int) -> None:
        self._admitted.add(identity)
        action = await self.agents[identity].choose_action()
        if isinstance(action, Move):
            self.commit_move(identity, action)

    async def step(self) -> None:
        if self._failed or self._stepping:
            raise RuntimeError("world is failed or already stepping")
        self._stepping = True
        try:
            self._vacancies = set(int(p) for p in np.flatnonzero(self.board.cells.ravel() == 0))
            self._moves = {}
            selected = self.settings.controlled_agent_ids
            if self.sessions:
                await self.sessions.begin(
                    (a for a in self.agents if isinstance(a, ModelControlledAgent)), self.steps + 1
                )
            await self.scheduler.run(
                step=self.steps,
                phase="schelling",
                selected=selected,
                ordinary=(a.agent_id for a in self.agents if a.agent_id not in selected),
                act=self._act,
            )
            self.board.settle(self._moves)
            self.steps += 1
        except BaseException:
            self._failed = True
            raise
        finally:
            self._stepping = False
            self._admitted.clear()

    async def run(self, writer: ArtifactWriter, name: str) -> Outcome:
        homophily, satisfaction = [self.board.homophily], [self.board.ordinary_satisfaction]
        writer.append(name + ".jsonl", self.snapshot())
        while self.steps < self.settings.max_steps:
            await self.step()
            writer.append(name + ".jsonl", self.snapshot())
            homophily.append(self.board.homophily)
            satisfaction.append(self.board.ordinary_satisfaction)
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
