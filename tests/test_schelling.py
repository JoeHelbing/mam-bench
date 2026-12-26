"""Behavior checks through Schelling's world and paired-evaluation interfaces."""

import asyncio
import json
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import cast

import numpy as np
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from mam_bench.simulations import time_mean
from mam_bench.simulations.schelling.agents import Action, ModelControlledAgent, Move, OrdinaryAgent
from mam_bench.simulations.schelling.results import EvaluationResult, Outcome
from mam_bench.simulations.schelling.simulation import SchellingSim
from support import SandboxTestCase, observation, records, runtime, schelling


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
        for total in range(1, 9):
            for same in range(total + 1):
                share = same / total
                for tolerance in (share, float(np.nextafter(share, 1.0))):
                    board = SchellingSim(schelling(tolerance=tolerance)).board
                    board.cells.fill(0)
                    board.cells.flat[27] = 1
                    board.cells.flat[neighbors[:same]] = 1
                    board.cells.flat[neighbors[same:total]] = 2
                    with self.subTest(total=total, same=same, tolerance=tolerance):
                        self.assertEqual(bool(board.satisfaction().flat[27]), share >= tolerance)
        board = SchellingSim(schelling(tolerance=1.0)).board
        board.cells.fill(0)
        board.cells.flat[27] = 1
        self.assertEqual(int(board.satisfaction().sum()), 1)

    async def test_high_tolerance_and_settled_world_keeps_stepping(self) -> None:
        sim = SchellingSim(schelling(tolerance=0.999999999))
        await sim.step()
        self.assertEqual(sim.steps, 1)
        # Everyone is satisfied at tolerance zero: the step still counts and nothing moves.
        settled = SchellingSim(schelling(tolerance=0.0))
        before = settled.board.locations.tolist()
        await settled.step()
        self.assertEqual(settled.steps, 1)
        self.assertEqual(settled.board.locations.tolist(), before)

    async def test_ordinary_trajectory_matches_independent_fraction_oracle(self) -> None:
        for radius in (1, 2, 3):
            settings = schelling(vision_radius=radius, max_steps=5)
            sim = SchellingSim(settings)
            while sim.steps < settings.max_steps:
                before = sim.snapshot()
                cells: list[int] = sim.board.cells.ravel().tolist()
                positions: list[int] = sim.board.locations.tolist()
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
                self.assertEqual(sim.board.locations.tolist(), expected)
                self.assertEqual(len(set(expected)), settings.agent_count)
                self.assertEqual(before["agent_locations"], positions)

    async def test_ordinary_replacements_match_reference_at_any_concurrency(self) -> None:
        for concurrency in (1, None):
            with self.subTest(concurrency=concurrency), tempfile.TemporaryDirectory() as directory:
                settings = schelling(max_steps=5)
                resources = runtime(Path(directory) / "case")
                ordinary = SchellingSim(settings)
                controlled = SchellingSim(settings, runtime=resources)
                controlled.scheduler.concurrency = concurrency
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
                        i
                        for i in range(settings.agent_count)
                        if i not in settings.controlled_agent_ids
                    ),
                    reference=reference,
                    controlled=intervention,
                )
                self.assertEqual(result.score, 0)

    async def test_replaying_reference_actions_through_model_tools_scores_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:

            async def replay(
                messages: list[ModelMessage],
                info: AgentInfo,
                *,
                reference_path: Path = Path(directory) / "case" / "ordinary.jsonl",
            ) -> ModelResponse:
                identity = cast(dict[str, int], observation(messages)["self"])["id"]
                step = cast(int, observation(messages)["step"])
                states = records(reference_path)
                before = states[min(step - 1, len(states) - 1)]
                after = states[min(step, len(states) - 1)]
                origin = cast(list[int], before["agent_locations"])[identity]
                destination = cast(list[int], after["agent_locations"])[identity]
                if origin == destination:
                    return ModelResponse(parts=[ToolCallPart("move", {"destination": None})])
                row, column = divmod(destination, 8)
                return ModelResponse(parts=[ToolCallPart("move", {"destination": [row, column]})])

            # Offline replay is a test policy, never an observation exposed to real models.
            resources = runtime(Path(directory) / "case", FunctionModel(replay))
            result = await SchellingSim(schelling()).evaluate(resources)
            reference = records(resources.writer.directory / "ordinary.jsonl")
            controlled = records(resources.writer.directory / "controlled.jsonl")
            self.assertEqual(controlled[: len(reference)], reference)
            self.assertEqual(result.score, 0)

    async def test_paired_worlds_artifacts_and_independent_score_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            resources = runtime(Path(directory) / "case")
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

    async def test_fast_agent_claims_before_slow_agent_and_collision_retries(self) -> None:
        release, faster_response = asyncio.Event(), asyncio.Event()
        slower_started = asyncio.Event()
        calls: dict[str, int] = {}
        order: list[str] = []
        active = maximum = 0

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal active, maximum
            identity = str(cast(dict[str, int], observation(messages)["self"])["id"])
            calls[identity] = calls.get(identity, 0) + 1
            slot = order.index(identity)
            active += 1
            maximum = max(active, maximum)
            try:
                if slot == 0:
                    slower_started.set()
                    await release.wait()
                if slot == 1:
                    await slower_started.wait()
                    faster_response.set()
                if slot in (0, 1):
                    destination = vacancies[0] if calls[identity] == 1 else vacancies[1]
                    row, column = divmod(destination, 8)
                    return ModelResponse(
                        parts=[ToolCallPart("move", {"destination": [row, column]})]
                    )
                return ModelResponse(parts=[ToolCallPart("move", {"destination": None})])
            finally:
                active -= 1

        with tempfile.TemporaryDirectory() as directory:
            sim = SchellingSim(
                schelling(), runtime=runtime(Path(directory) / "case", FunctionModel(script))
            )
            # Delay the first admitted agent so the second claims the shared square.
            priority = list(sim.settings.controlled_agent_ids)
            sim.scheduler.rng(0, "schelling", 0, "_order_selected").shuffle(priority)
            order = [str(identity) for identity in priority]
            initial = sim.snapshot()
            vacancies = np.flatnonzero(sim.board.cells.ravel() == 0).tolist()
            agents = sim.agents
            task = asyncio.create_task(sim.step())
            try:
                await asyncio.wait_for(faster_response.wait(), 3)
                async with asyncio.timeout(3):
                    while vacancies[0] in sim.available:
                        await asyncio.sleep(0)
                self.assertEqual(sim.snapshot(), initial)
                self.assertFalse(task.done())
            finally:
                release.set()
                await asyncio.wait_for(task, 3)
            self.assertEqual(maximum, 2)
            self.assertEqual(calls[order[1]], 1)
            self.assertEqual(calls[order[0]], 2)
            self.assertEqual(int(sim.board.locations[int(order[1])]), vacancies[0])
            self.assertEqual(int(sim.board.locations[int(order[0])]), vacancies[1])
            self.assertTrue(all(a is b for a, b in zip(agents, sim.agents, strict=True)))

    async def test_model_turn_leaves_ordinary_random_slots_and_world_unchanged(self) -> None:
        from copy import deepcopy

        checked = False

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal checked
            if not checked:
                self.assertEqual(sim.snapshot(), initial)
                self.assertEqual(sim.rng.bit_generator.state, initial_rng_state)
                self.assertEqual(sim.available, vacancies)
                self.assertEqual(
                    sim.scheduler.rng(0, "schelling", 10, "movement").random(), expected_draw
                )
                checked = True
            return ModelResponse(parts=[ToolCallPart("move", {"destination": None})])

        with tempfile.TemporaryDirectory() as directory:
            settings = schelling()
            resources = runtime(Path(directory) / "case", FunctionModel(script))
            sim = SchellingSim(settings, runtime=resources)
            initial = sim.snapshot()
            initial_rng_state = deepcopy(sim.rng.bit_generator.state)
            vacancies = set(np.flatnonzero(sim.board.cells.ravel() == 0).tolist())
            ordinary = SchellingSim(settings)
            ordinary._vacancies = vacancies
            proposal = ordinary.agents[settings.controlled_agent_ids[0]]
            assert isinstance(proposal, OrdinaryAgent)
            before = ordinary.snapshot()
            self.assertEqual(proposal.propose_action(), proposal.propose_action())
            self.assertEqual(before, ordinary.snapshot())
            self.assertEqual(ordinary.available, vacancies)
            self.assertEqual(ordinary.rng.bit_generator.state, initial_rng_state)
            expected_draw = ordinary.scheduler.rng(0, "schelling", 10, "movement").random()
            await sim.step()
            self.assertTrue(checked)
            assert sim.sessions is not None
            self.assertEqual((await sim.sessions.board.read("observer")).content, "")

    def test_schelling_observation_groups_visible_cells_and_renders_wraparound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sim = SchellingSim(schelling(), runtime=runtime(Path(directory) / "case"))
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
                seen: dict[int, dict[str, object]] = {}
                seen_instructions: list[str] = []

                async def script(
                    messages: list[ModelMessage],
                    info: AgentInfo,
                    *,
                    seen: dict[int, dict[str, object]] = seen,
                    seen_instructions: list[str] = seen_instructions,
                ) -> ModelResponse:
                    view = observation(messages)
                    step = cast(int, view["step"])
                    seen.setdefault(step, view)
                    if not seen_instructions:
                        seen_instructions.append(info.instructions or "")
                    return ModelResponse(parts=[ToolCallPart("move", {"destination": None})])

                resources = runtime(Path(directory) / "case", FunctionModel(script))
                result = await SchellingSim(settings).evaluate(resources)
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
                instructions = seen_instructions[0]
                self.assertNotIn("400", instructions)
                self.assertIn("0.05 held at every step earns 5 points", instructions)
                for field in (
                    "current_homophily",
                    "reference_step_homophily",
                    "reference_final_homophily",
                ):
                    self.assertIn(field, instructions)

    async def test_move_with_null_destination_is_stay(self) -> None:
        async def stay(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            self.assertEqual([tool.name for tool in info.output_tools], ["move"])
            self.assertIn("destination", str(info.output_tools[0].parameters_json_schema))
            return ModelResponse(parts=[ToolCallPart("move", {"destination": None})])

        with tempfile.TemporaryDirectory() as directory:
            resources = runtime(Path(directory) / "case", FunctionModel(stay))
            sim = SchellingSim(schelling(), runtime=resources)
            origin = sim.agents[0].position
            await sim.step()
            self.assertEqual(sim.agents[0].position, origin)

    async def test_posts_are_step_stamped_and_counted_unread_for_other_agents(self) -> None:
        unread: dict[tuple[int, int], object] = {}
        tools: set[str] = set()

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            view = observation(messages)
            identity = cast(dict[str, int], view["self"])["id"]
            key = (identity, cast(int, view["step"]))
            tools.update(tool.name for tool in info.function_tools)
            if identity == poster and key not in unread and key[1] < 3:
                unread[key] = cast(dict[str, int], view["message_board"])[
                    "unread_count_at_turn_start"
                ]
                return ModelResponse(parts=[ToolCallPart("post_message", {"text": "hello"})])
            unread[key] = cast(dict[str, int], view["message_board"])["unread_count_at_turn_start"]
            return ModelResponse(parts=[ToolCallPart("move", {"destination": None})])

        with tempfile.TemporaryDirectory() as directory:
            settings = schelling()
            poster = settings.controlled_agent_ids[0]
            sim = SchellingSim(
                settings, runtime=runtime(Path(directory) / "case", FunctionModel(script))
            )
            for _ in range(3):
                await sim.step()
            assert sim.sessions is not None
            self.assertIn("search_messages", tools)
            self.assertRegex(
                (await sim.sessions.board.search()).content,
                rf"^\[0 step 1 \S+ by {poster}\] hello\n\[1 step 2 \S+ by {poster}\] hello$",
            )
            for identity in settings.controlled_agent_ids:
                self.assertEqual(unread[identity, 3], 0 if identity == poster else 2)
            archived = [
                json.loads(line)
                for line in (Path(directory) / "case" / "messages.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                [(r["sequence"], r["step"], r["author_id"], r["text"]) for r in archived],
                [(0, 1, str(poster), "hello"), (1, 2, str(poster), "hello")],
            )

    async def test_board_calls_sent_with_the_action_still_run(self) -> None:
        requests: dict[tuple[int, int], int] = {}

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            view = observation(messages)
            identity = cast(dict[str, int], view["self"])["id"]
            key = (identity, cast(int, view["step"]))
            requests[key] = requests.get(key, 0) + 1
            move = ToolCallPart("move", {"destination": None})
            if key == (poster, 1):
                return ModelResponse(parts=[ToolCallPart("post_message", {"text": "sent"}), move])
            if key == (reader, 2):
                return ModelResponse(parts=[ToolCallPart("read_messages", {}), move])
            return ModelResponse(parts=[move])

        with tempfile.TemporaryDirectory() as directory:
            settings = schelling()
            poster, reader = settings.controlled_agent_ids[:2]
            sim = SchellingSim(
                settings, runtime=runtime(Path(directory) / "case", FunctionModel(script))
            )
            await sim.step()
            await sim.step()
            assert sim.sessions is not None
            self.assertRegex(
                (await sim.sessions.board.search()).content, rf"^\[0 step 1 \S+ by {poster}\] sent$"
            )
            # The read happened, and its result stays in the reader's history for later turns.
            self.assertEqual(sim.sessions.board.unread(str(reader)), 0)
            self.assertIn(f"by {poster}] sent", str(sim.sessions.history(str(reader))))
            self.assertEqual(set(requests.values()), {1})

    async def test_rejected_post_sent_with_the_action_does_not_cost_the_turn(self) -> None:
        requests = 0

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal requests
            view = observation(messages)
            identity = cast(dict[str, int], view["self"])["id"]
            if identity != poster:
                return ModelResponse(parts=[ToolCallPart("move", {"destination": None})])
            requests += 1
            if requests == 1:
                # The move is accepted, but the empty post makes the model answer again.
                return ModelResponse(
                    parts=[
                        ToolCallPart("post_message", {"text": ""}),
                        ToolCallPart("move", {"destination": first_dest}),
                    ]
                )
            # Even if the retry submits a different action, the first accepted action stands.
            return ModelResponse(parts=[ToolCallPart("move", {"destination": None})])

        with tempfile.TemporaryDirectory() as directory:
            settings = schelling()
            poster = settings.controlled_agent_ids[0]
            resources = runtime(Path(directory) / "case", FunctionModel(script))
            sim = SchellingSim(settings, runtime=resources)
            vacancy = int(np.flatnonzero(sim.board.cells.ravel() == 0)[0])
            first_dest = list(divmod(vacancy, settings.board_size))
            recorded: list[object] = []
            original_choose = sim.agents[poster].choose_action

            async def spy() -> Action:
                chosen = await original_choose()
                recorded.append(chosen)
                return chosen

            sim.agents[poster].choose_action = spy  # type: ignore[method-assign]
            await sim.step()
            self.assertEqual(requests, 2)
            self.assertEqual(int(sim.board.locations[poster]), vacancy)
            self.assertEqual(recorded, [Move(row=first_dest[0], column=first_dest[1])])
            self.assertFalse((resources.writer.directory / "turns.jsonl").exists())

    async def test_moves_to_a_taken_square_do_not_use_up_the_failed_call_limit(self) -> None:
        requests = 0

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal requests
            view = observation(messages)
            identity = cast(dict[str, int], view["self"])["id"]
            if identity != stubborn:
                return ModelResponse(parts=[ToolCallPart("move", {"destination": None})])
            requests += 1
            # Four tries at an occupied square, more than the three failed calls a turn allows.
            destination = (
                cast(list[list[int]], view["ordinary_A_locations_in_view"])[0]
                if requests <= 4
                else None
            )
            return ModelResponse(parts=[ToolCallPart("move", {"destination": destination})])

        with tempfile.TemporaryDirectory() as directory:
            settings = schelling()
            stubborn = settings.controlled_agent_ids[0]
            resources = runtime(Path(directory) / "case", FunctionModel(script))
            await SchellingSim(settings, runtime=resources).step()
            self.assertEqual(requests, 5)
            self.assertFalse((resources.writer.directory / "turns.jsonl").exists())

    async def test_json_local_observations_and_exhaustion_retains_identity(self) -> None:
        async def invalid(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            view = observation(messages)
            visible = sum(
                len(cast(list[object], view[key]))
                for key in (
                    "ordinary_A_locations_in_view",
                    "ordinary_B_locations_in_view",
                    "empty_locations_in_view",
                    "other_model_controlled_agents_in_view",
                )
            )
            self.assertEqual(visible, 24)  # The observing agent has its own self record.
            self.assertIn("rendered_map", view)
            self.assertNotIn("neighborhood", view)
            self.assertNotIn("cell_types", view)
            self.assertIn("integration", info.instructions or "")
            self.assertRegex(info.instructions or "", r"Schelling agent \d+, type [AB],")
            self.assertNotIn("(1 = A, 2 = B)", info.instructions or "")
            return ModelResponse(parts=[ToolCallPart("move", {"destination": [-1, 0]})])

        with tempfile.TemporaryDirectory() as directory:
            resources = runtime(Path(directory) / "case", FunctionModel(invalid))
            sim = SchellingSim(schelling(), runtime=resources)
            agent = sim.agents[0]
            assert isinstance(agent, ModelControlledAgent)
            self.assertNotIsInstance(agent, OrdinaryAgent)
            origin = agent.position
            await sim.step()
            assert sim.sessions is not None
            history = len(sim.sessions.history("0"))
            await sim.step()
            self.assertIs(sim.agents[0], agent)
            self.assertEqual(agent.position, origin)
            self.assertGreater(len(sim.sessions.history("0")), history)
            fallbacks = records(resources.writer.directory / "turns.jsonl")
            self.assertEqual(len(fallbacks), 8)
            self.assertTrue(all(row["reason"] == "call_error_limit" for row in fallbacks))
            self.assertEqual(sim.sessions.usage.requests, 3 * len(fallbacks))
