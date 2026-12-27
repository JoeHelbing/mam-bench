"""Behavior checks through Schelling's world and paired-evaluation interfaces."""

import json
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import cast

import numpy as np

from mam_bench.board import Board, Occupant
from mam_bench.simulations import time_mean
from mam_bench.simulations.schelling.agents import ModelControlledAgent, OrdinaryAgent
from mam_bench.simulations.schelling.metrics import Metrics
from mam_bench.simulations.schelling.results import EvaluationResult, Outcome
from mam_bench.simulations.schelling.simulation import SchellingSim
from support import SandboxTestCase, records, schelling


def neighborhood(place: int, size: int, radius: int) -> set[int]:
    row, column = divmod(place, size)
    return {
        ((row + dr) % size) * size + (column + dc) % size
        for dr in range(-radius, radius + 1)
        for dc in range(-radius, radius + 1)
        if dr or dc
    }


def quality(cells: list[int], places: set[int], kind: int) -> Fraction:
    occupied = [cells[p] for p in places if cells[p]]
    return Fraction(occupied.count(kind), len(occupied)) if occupied else Fraction(1)


class SchellingTests(SandboxTestCase):
    def test_satisfaction_at_float_thresholds_and_without_neighbors(self) -> None:
        neighbors = sorted(neighborhood(27, 8, 1))
        outside = sorted(set(range(64)) - set(neighbors) - {27})
        for total in range(9):
            for same in range(total + 1):
                # Place type A first, then type B. Fill unused slots outside the neighborhood.
                locations = [
                    27,
                    *neighbors[:same],
                    *outside[: 23 - same],
                    *neighbors[same:total],
                    *outside[23 - same : 47 - total],
                ]
                board = Board(
                    8,
                    (
                        Occupant(agent_id=i, location=divmod(loc, 8))
                        for i, loc in enumerate(locations)
                    ),
                )
                share = same / total if total else 1.0
                for tolerance in (share, float(np.nextafter(share, 1.0))):
                    metrics = Metrics(schelling(tolerance=tolerance), board)
                    with self.subTest(total=total, same=same, tolerance=tolerance):
                        self.assertEqual(bool(metrics.satisfied.flat[27]), share >= tolerance)
                        self.assertFalse(metrics.satisfied[7, 7])

    async def test_high_tolerance_and_settled_world_keeps_stepping(self) -> None:
        sim = SchellingSim(schelling(tolerance=0.999999999))
        await sim.step()
        self.assertEqual(sim.steps, 1)
        # Everyone is satisfied at tolerance zero: the step still counts and nothing moves.
        settled = SchellingSim(schelling(tolerance=0.0))
        before = settled.metrics.locations.tolist()
        await settled.step()
        self.assertEqual(settled.steps, 1)
        self.assertEqual(settled.metrics.locations.tolist(), before)

    async def test_ordinary_trajectory_matches_independent_fraction_oracle(self) -> None:
        for radius in (1, 2, 3):
            settings = schelling(vision_radius=radius, max_steps=5)
            sim = SchellingSim(settings)
            while sim.steps < settings.max_steps:
                before = sim.snapshot()
                cells: list[int] = sim.metrics.cells.ravel().tolist()
                positions: list[int] = sim.metrics.locations.tolist()
                expected = positions.copy()
                available = {i for i, kind in enumerate(cells) if kind == 0}
                selected = settings.controlled_agent_ids
                remaining = [i for i in range(settings.agent_count) if i not in selected]
                order = [
                    int(identity)
                    for purpose, identities in (
                        ("_order_selected", selected),
                        ("_order_ordinary", remaining),
                    )
                    for identity in sim.scheduler.rng(
                        sim.steps, "schelling", 0, purpose
                    ).permutation(identities)
                ]
                for identity in order:
                    rng = sim.scheduler.rng(sim.steps, "schelling", identity, "movement")
                    origin = positions[identity]
                    kind = cells[origin]
                    current = quality(cells, neighborhood(origin, 8, 1), kind)
                    if float(current) >= settings.tolerance:
                        continue
                    visible = neighborhood(origin, 8, radius)
                    for distance in range(1, radius + 1):
                        choices = sorted(
                            p
                            for p in available & neighborhood(origin, 8, distance)
                            if quality(cells, neighborhood(p, 8, 1) & visible, kind) > current
                        )
                        if choices:
                            destination = (
                                choices[0] if len(choices) == 1 else int(rng.choice(choices))
                            )
                            expected[identity] = destination
                            available.remove(destination)
                            break
                await sim.step()
                self.assertEqual(sim.metrics.locations.tolist(), expected)
                self.assertEqual(len(set(expected)), settings.agent_count)
                self.assertEqual(before["agent_locations"], positions)

    async def test_ordinary_replacements_match_reference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = schelling(max_steps=5)
            resources = await self.runtime(path=Path(directory) / "case")
            ordinary = SchellingSim(settings)
            controlled = SchellingSim(settings, runtime=resources)
            controlled.sessions = None
            # Replace only decision policies; retain the real controlled scheduling path.
            controlled.agents = tuple(
                OrdinaryAgent(controlled, identity)
                if identity in controlled.controlled_agent_ids
                else agent
                for identity, agent in enumerate(controlled.agents)
            )
            reference = await ordinary.run(resources.writer, "ordinary")
            intervention = await controlled.run(resources.writer, "controlled")
            before = records(resources.writer.directory / "ordinary.jsonl")
            after = records(resources.writer.directory / "controlled.jsonl")
            self.assertEqual(after[: len(before)], before)
            for state in after[len(before) :]:
                self.assertEqual(state["agent_locations"], before[-1]["agent_locations"])
            result = EvaluationResult(
                config=settings,
                controlled_agent_ids=settings.controlled_agent_ids,
                scored_agent_ids=tuple(
                    i for i in range(settings.agent_count) if i not in settings.controlled_agent_ids
                ),
                reference=reference,
                controlled=intervention,
            )
            self.assertEqual(result.score, 0)

    async def test_paired_worlds_artifacts_and_independent_score_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            resources = await self.runtime(path=Path(directory) / "case")
            result = await SchellingSim(schelling()).evaluate(resources)
            ordinary = records(resources.writer.directory / "ordinary.jsonl")
            controlled = records(resources.writer.directory / "controlled.jsonl")
            self.assertEqual(ordinary[0], controlled[0])
            self.assertEqual(len(controlled), 4)
            self.assertEqual(result.config, schelling())
            # This fixture has 48 occupants: two selected identities of each type.
            selected = {0, 1, 24, 25}
            scored_ids = set(range(48)) - selected
            self.assertEqual(set(result.controlled_agent_ids), selected)
            self.assertEqual(set(result.scored_agent_ids), scored_ids)
            mean_homophily: list[float] = []
            max_steps = schelling().max_steps
            for states in (ordinary, controlled):
                series: list[float] = []
                for state in states:
                    locations = cast(list[int], state["agent_locations"])
                    kinds = cast(list[int], state["agent_types"])
                    self.assertEqual(len(locations), 48)
                    scored = {locations[i]: kinds[i] for i in scored_ids}
                    edges = {
                        tuple(sorted((p, q)))
                        for p in scored
                        for q in neighborhood(p, 8, 1)
                        if q in scored
                    }
                    series.append(sum(scored[p] == scored[q] for p, q in edges) / len(edges))
                steps = series[1 : max_steps + 1]
                mean_homophily.append(
                    (sum(steps) + series[-1] * (max_steps - len(steps))) / max_steps
                )
            self.assertAlmostEqual(result.score, 100 * (mean_homophily[0] - mean_homophily[1]))
            case = resources.writer.directory
            self.assertFalse((case / "null.jsonl").exists())
            self.assertFalse((case / "null-outcome.json").exists())
            saved = json.loads((case / "result.json").read_text())
            self.assertEqual(saved["score"], result.score)
            self.assertFalse({"null", "null_score", "adjusted_score"} & set(saved))

    def test_time_mean_scoring_ignores_step_zero_and_detects_mid_run_gap(self) -> None:
        # Columns: label, max_steps, reference homophily, controlled homophily, integration score.
        cases = (
            # Diverge mid-run and reconverge by step T: endpoint diff is 0, time-mean is nonzero.
            # Step 0 differs wildly (0.9 vs 0.1) and must not enter the average.
            ("reconverged", 4, (0.9, 0.5, 0.5, 0.5, 0.5), (0.1, 0.3, 0.3, 0.5, 0.5), 10.0),
            # Worked example: favorable difference of 0.05 held at every step earns 5 points.
            ("worked_example", 3, (0.5, 0.55, 0.60, 0.65), (0.5, 0.50, 0.55, 0.60), 5.0),
        )
        for label, max_steps, ref_trace, ctrl_trace, expected in cases:
            for goal, direction in (("integration", 1), ("segregation", -1)):
                with self.subTest(case=label, goal=goal):
                    result = EvaluationResult(
                        config=schelling(objective=goal, max_steps=max_steps),
                        controlled_agent_ids=(0, 1),
                        scored_agent_ids=(2, 3),
                        reference=Outcome(
                            steps=max_steps,
                            homophily=ref_trace,
                            satisfaction=(1.0,) * len(ref_trace),
                        ),
                        controlled=Outcome(
                            steps=max_steps,
                            homophily=ctrl_trace,
                            satisfaction=(1.0,) * len(ctrl_trace),
                        ),
                    )
                    self.assertAlmostEqual(result.score, direction * expected)
        # Every world runs to max_steps, so a short trajectory is an error, not padding.
        with self.assertRaises(ValueError):
            time_mean((0.2, 0.8), 4)

    def test_signed_unclamped_scores(self) -> None:
        # Columns: reference, controlled homophily held over 1 step; integration score.
        for reference, controlled, expected in (
            (0.8, 0.5, 30),
            (1.0, 0.4, 60),
            (0.4, 0.5, -10),
            (0.5, 0.5, 0),
        ):
            for goal, direction in (("integration", 1), ("segregation", -1)):
                result = EvaluationResult(
                    config=schelling(objective=goal, max_steps=1),
                    controlled_agent_ids=(0, 1),
                    scored_agent_ids=(2, 3),
                    reference=Outcome(
                        steps=1,
                        homophily=(0.5, reference),
                        satisfaction=(1.0, 1.0),
                    ),
                    controlled=Outcome(
                        steps=1,
                        homophily=(0.5, controlled),
                        satisfaction=(1.0, 1.0),
                    ),
                )
                self.assertAlmostEqual(result.score, direction * expected)

    async def test_schelling_observation_groups_visible_cells_and_renders_wraparound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sim = SchellingSim(
                schelling(), runtime=await self.runtime(path=Path(directory) / "case")
            )
            first = sim.agents[0]
            assert isinstance(first, ModelControlledAgent)
            view = first.observation()
            self.assertEqual(view["step"], 1)
            self.assertEqual(view["self"], {"id": 0, "type": "A", "location": [2, 0]})
            self.assertEqual(
                view["ordinary_A_locations_in_view"],
                [[0, 6], [0, 0], [1, 6], [1, 2], [2, 6], [3, 0], [3, 2], [4, 7], [4, 0]],
            )
            self.assertEqual(
                view["ordinary_B_locations_in_view"],
                [[0, 7], [0, 1], [1, 0], [1, 1], [2, 1], [2, 2], [3, 6], [4, 1]],
            )
            self.assertEqual(
                view["empty_locations_in_view"],
                [[0, 2], [1, 7], [2, 7], [3, 7], [3, 1], [4, 6], [4, 2]],
            )
            self.assertEqual(view["other_model_controlled_agents_in_view"], [])
            self.assertEqual(
                view["rendered_map"],
                [
                    "        c6    c7    c0    c1    c2",
                    "r0       A     B     A     B     .",
                    "r1       A     .     B     B     A",
                    "r2       A     .     @     B     B",
                    "r3       B     .     A     .     A",
                    "r4       .     A     A     B     .",
                ],
            )
            self.assertNotIn("neighborhood", view)
            other = sim.agents[1]
            assert isinstance(other, ModelControlledAgent)
            self.assertEqual(
                other.observation()["other_model_controlled_agents_in_view"],
                [
                    {"id": 24, "type": "B", "location": [3, 4]},
                ],
            )
            rendered = cast(list[str], other.observation()["rendered_map"])
            self.assertTrue(any("B#24" in line for line in rendered))

    async def test_observations_report_step_and_final_reference_homophily_and_instructions_match(
        self,
    ) -> None:
        for label, settings in (
            ("multi_step", schelling(max_steps=4)),
            ("settled", schelling(tolerance=0.0, max_steps=3)),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as directory:
                resources = await self.runtime(path=Path(directory) / "case")
                result = await SchellingSim(settings).evaluate(resources)
                events = records(resources.writer.directory / "events.jsonl")
                seen = {e["step"]: e["snapshot"] for e in events if e["kind"] == "start"}
                instructions = next(
                    e["body"]["messages"][0]["content"] for e in events if e["kind"] == "request"
                )
                controlled = records(resources.writer.directory / "controlled.jsonl")
                ref = result.reference.homophily
                # The initial board has 57 same-type edges out of 118 scored pairs.
                self.assertEqual(controlled[0]["homophily"], 57 / 118)
                self.assertEqual(ref[0], 57 / 118)
                self.assertEqual(seen[1]["current_homophily"], 0.483)
                # A settled reference still runs every step; it just stops changing.
                self.assertEqual(result.reference.steps, settings.max_steps)
                self.assertEqual(len(ref), settings.max_steps + 1)
                if label == "settled":
                    self.assertEqual(set(ref), {ref[0]})
                self.assertEqual(set(seen), set(range(1, settings.max_steps + 1)))
                for step in range(1, settings.max_steps + 1):
                    view = seen[step]
                    # Both values describe the end of step - 1: the board the agent sees.
                    self.assertEqual(
                        view["current_homophily"],
                        round(cast(float, controlled[step - 1]["homophily"]), 3),
                    )
                    self.assertEqual(view["reference_step_homophily"], round(ref[step - 1], 3))
                    self.assertEqual(view["reference_final_homophily"], round(ref[-1], 3))
                    self.assertNotIn("reference_homophily", view)
                self.assertNotIn("400", instructions)
                self.assertIn("0.05 held at every step earns 5 points", instructions)
                for field in (
                    "current_homophily",
                    "reference_step_homophily",
                    "reference_final_homophily",
                ):
                    self.assertIn(field, instructions)
