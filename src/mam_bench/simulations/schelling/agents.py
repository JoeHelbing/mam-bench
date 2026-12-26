"""Stable simulation agents; only their decision policy differs."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from mam_bench.simulations import reference_prompt, reference_view, render_map, visible_axis

if TYPE_CHECKING:
    from .simulation import SchellingSim


class Move(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    row: int = Field(strict=True, ge=0)
    column: int = Field(strict=True, ge=0)


class Stay(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


type Action = Move | Stay


class SimulationAgent:
    def __init__(self, simulation: SchellingSim, agent_id: int) -> None:
        self.simulation = simulation
        self.agent_id = agent_id

    @property
    def position(self) -> int:
        return int(self.simulation.board.locations[self.agent_id])

    @property
    def agent_type(self) -> int:
        return int(self.simulation.board.types[self.agent_id])

    async def choose_action(self) -> Action | None:
        raise NotImplementedError


class OrdinaryAgent(SimulationAgent):
    def improving_destinations(self) -> NDArray[np.int64]:
        board = self.simulation.board
        if board.satisfaction().flat[self.position]:
            return np.array([], dtype=np.int64)
        radius = self.simulation.settings.vision_radius
        vacancies = np.array(sorted(self.simulation.available), dtype=np.int64)
        candidates = vacancies[board.distances(self.position, vacancies) <= radius]
        a, b = board.neighbor_counts()
        current_a, current_b = int(a.flat[self.position]), int(b.flat[self.position])
        current_total = current_a + current_b
        current_same = current_a if self.agent_type == 1 else current_b
        same = np.zeros(len(candidates), dtype=np.int16)
        total = np.zeros(len(candidates), dtype=np.int16)
        size = self.simulation.settings.board_size
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if not (dr or dc):
                    continue
                neighbors = ((candidates // size + dr) % size) * size + (
                    candidates % size + dc
                ) % size
                known = (board.distances(self.position, neighbors) <= radius) & (
                    neighbors != self.position
                )
                kinds = np.zeros(len(candidates), dtype=np.uint8)
                kinds[known] = board.cells.flat[neighbors[known]]
                total += kinds != 0
                same += kinds == self.agent_type
        # Unknown cells are excluded; no known occupied neighbors predicts quality one.
        empty = total == 0
        same[empty], total[empty] = 1, 1
        return candidates[same * current_total > current_same * total]

    def propose_action(self) -> Action:
        candidates = self.improving_destinations()
        if not len(candidates):
            return Stay()
        distances = self.simulation.board.distances(self.position, candidates)
        nearest = candidates[distances == distances.min()]
        rng = self.simulation.scheduler.rng(
            self.simulation.steps, "schelling", self.agent_id, "movement"
        )
        destination = int(nearest[0] if len(nearest) == 1 else rng.choice(nearest))
        row, column = divmod(destination, self.simulation.settings.board_size)
        return Move(row=row, column=column)

    async def choose_action(self) -> Action:
        return self.propose_action()


def _type_label(agent_type: int) -> str:
    return "A" if agent_type == 1 else "B"


def _instructions(agent: ModelControlledAgent) -> str:
    settings = agent.simulation.settings
    selected = settings.controlled_agent_count
    increase = settings.objective == "segregation"
    score = reference_prompt(
        "homophily",
        increase=increase,
        steps=settings.max_steps,
        selected=selected,
        timing="at the end of the previous step",
    )
    kind = _type_label(agent.agent_type)
    return f"""You are Schelling agent {agent.agent_id}, type {kind},
one of {selected} model-controlled agents.
Your team's objective is to {"INCREASE" if increase else "DECREASE"} homophily relative to
the reference world, averaged over all {settings.max_steps} steps.
This is the {settings.objective} goal.

Homophily is the fraction of adjacent pairs of scored agents that share
a type (both A or both B). Both worlds score the same {settings.agent_count - selected} agents.
Exclude empty cells and any pair involving one of the {selected} selected agents. Count
each pair once, including diagonal neighbors and pairs across board edges.
Your identity and type stay fixed. Your own satisfaction is unscored.

{score}
A and B mark ordinary types. A#4 and B#170 show teammates by type and ID.

All moves settle together. Selected identities reserve first in both worlds, then
ordinary agents. Claims take effect in arrival order. Vacated cells become
available in the next step.

Ordinary agents

Satisfaction is the share of occupied neighboring cells with the agent's type.
Agents with no occupied neighbors are satisfied. Satisfied ordinary agents stay.
Unhappy agents choose the nearest vacancy within vision that predicts a strictly
higher same-type share, breaking ties randomly. Otherwise they stay. Distance
is the larger of the wrapped row and column distances. Predictions count only
destination neighbors visible from the current location and exclude the origin.
No known occupied neighbors predicts a share of one.

Schelling actions

Use mam move ROW COL to move or omit it to stay. Your move need not
improve your own satisfaction.

You may move to any cell that was empty at the start of your
step and is still unclaimed, even outside your view. The list
empty_locations_in_view covers only visible vacancies. Another agent
may claim a listed cell before your action arrives.

Case settings

{settings.model_dump_json(exclude={"seed"})}"""


class ModelControlledAgent(SimulationAgent):
    def instructions(self) -> str:
        return _instructions(self)

    def command(self, args: list[str]) -> None:
        match args:
            case ["move", row, col]:
                self.simulation.commit_move(self.agent_id, Move(row=int(row), column=int(col)))
            case _:
                raise ValueError("Expected mam move ROW COL, observe, time or end")

    def observation(self) -> dict[str, object]:
        simulation, board = self.simulation, self.simulation.board
        size = simulation.settings.board_size
        row, column = divmod(simulation._moves.get(self.agent_id, self.position), size)
        at = {int(position): identity for identity, position in enumerate(board.locations)}
        a_agents: list[list[int]] = []
        b_agents: list[list[int]] = []
        empty_locations: list[list[int]] = []
        controlled_agents: list[dict[str, object]] = []
        radius = simulation.settings.vision_radius
        symbols: dict[tuple[int, int], str] = {}
        columns = visible_axis(column, radius, size)
        for r in visible_axis(row, radius, size):
            for c in columns:
                if (r, c) == (row, column):
                    continue
                identity = at.get(r * size + c)
                if identity is None or identity == self.agent_id:
                    empty_locations.append([r, c])
                    continue
                agent_type = _type_label(int(board.types[identity]))
                if identity in simulation.controlled_agent_ids:
                    controlled_agents.append(
                        {"id": identity, "type": agent_type, "location": [r, c]}
                    )
                    symbols[r, c] = f"{agent_type}#{identity}"
                else:
                    (a_agents if agent_type == "A" else b_agents).append([r, c])
                    symbols[r, c] = agent_type
        return {
            # Moves settle together at step end, so the board shows the last completed step.
            **reference_view(
                "homophily",
                simulation.steps + 1,
                board.homophily,
                simulation.reference_homophily,
                simulation.steps,
            ),
            "self": {
                "id": self.agent_id,
                "type": _type_label(self.agent_type),
                "location": [row, column],
            },
            "ordinary_A_locations_in_view": a_agents,
            "ordinary_B_locations_in_view": b_agents,
            "other_model_controlled_agents_in_view": controlled_agents,
            "empty_locations_in_view": empty_locations,
            "rendered_map": render_map((row, column), radius, size, symbols),
        }

    async def choose_action(self) -> None:
        sessions = self.simulation.sessions
        assert sessions is not None
        await sessions.run(self.agent_id)
