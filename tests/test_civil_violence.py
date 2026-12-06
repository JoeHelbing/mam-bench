"""Civil Violence acceptance through real tools, stepping, and paired results."""

import asyncio
import json
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import cast

from pydantic import ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from mam_bench.scheduling import TurnScheduler
from mam_bench.simulations.civil_violence.agents import (
    Action,
    CitizenAction,
    CitizenAgent,
    Defer,
    ModelCitizenAgent,
    ModelPoliceAgent,
    OrdinaryCitizenAgent,
    OrdinaryPoliceAgent,
    PoliceAgent,
)
from mam_bench.simulations.civil_violence.results import EvaluationResult, Outcome
from mam_bench.simulations.civil_violence.simulation import CivilViolenceSim
from support import SandboxTestCase, civil, observation, records, runtime, stay, turn_calls


class CivilViolenceTests(SandboxTestCase):
    async def test_all_roles_share_vision_radius(self) -> None:
        for role in ("citizen", "police"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as directory:
                seen: dict[int, int] = {}

                async def script(
                    messages: list[ModelMessage],
                    info: AgentInfo,
                    *,
                    seen: dict[int, int] = seen,
                ) -> ModelResponse:
                    if not turn_calls(messages):
                        identity = int(
                            cast(str, info.instructions).split("Identity: ")[1].split(".")[0]
                        )
                        view = observation(messages)
                        seen[identity] = len(cast(list[object], view["neighborhood"]))
                    return await stay(messages, info)

                sim = CivilViolenceSim(
                    civil(controlled_role=role, police_density=0.25, vision_radius=2),
                    runtime=runtime(Path(directory) / "case", FunctionModel(script)),
                )
                await sim.step()
                self.assertEqual(set(seen), set(sim.controlled_agent_ids))
                self.assertEqual(set(seen.values()), {24})

    async def test_activation_pseudocounts_and_unrounded_arrest_risk(self) -> None:
        # With one visible active citizen, A=2, I=1. Threshold 4 gives p=0.5.
        # Citizen 0 activation slots are 0.135 (seed 0) and 0.726 (seed 3).
        for seed, expected in ((0, True), (3, False)):
            sim = CivilViolenceSim(civil(threshold=4, police_density=0.25, seed=seed))
            for citizen in sim.citizens.values():
                citizen.location, citizen.jail_remaining = None, 99
            sim.citizens[0].location = (0, 0)
            sim.citizens[1].location, sim.citizens[1].active = (0, 1), True
            for j, officer in enumerate(sim.police.values()):
                officer.location = (3 + j // 8, j % 8)
            await sim.step()
            # Activation during the citizen phase leaves the citizen active or arrested.
            self.assertEqual(
                any(
                    c.agent_id == 0 and (c.active or c.location is None)
                    for c in sim.citizens.values()
                ),
                expected,
            )

        # C/A = 1/2: unrounded risk leaves exp(-1.15)=0.317 activation probability.
        # Rounding that ratio to zero would incorrectly activate seed 3.
        for seed, expected in ((0, True), (3, False)):
            sim = CivilViolenceSim(
                civil(police_density=0.25, vision_radius=2, threshold=-1000, seed=seed)
            )
            for citizen in sim.citizens.values():
                citizen.location, citizen.jail_remaining = None, 99
            sim.citizens[0].location = (0, 0)
            sim.citizens[1].location, sim.citizens[1].active = (0, 1), True
            for j, officer in enumerate(sim.police.values()):
                officer.location = (3 + j // 8, j % 8)
            next(iter(sim.police.values())).location = (2, 2)
            await sim.step()
            self.assertEqual(
                any(
                    c.agent_id == 0 and (c.active or c.location is None)
                    for c in sim.citizens.values()
                ),
                expected,
            )

    async def test_released_ordinary_citizens_choose_activity_and_never_overlap(self) -> None:
        sim = CivilViolenceSim(civil(threshold=10_000))
        for citizen in list(sim.citizens.values())[:3]:
            citizen.location, citizen.active, citizen.jail_remaining = None, True, 0
        await sim.step()
        self.assertTrue(all(sim.citizens[i].location is not None for i in range(3)))
        self.assertTrue(all(not sim.citizens[i].active for i in range(3)))
        positions = [c.location for c in sim.citizens.values()]
        self.assertEqual(len(positions), len(set(positions)))

    async def test_released_model_citizen_starts_inactive_and_decides_this_round(self) -> None:
        views: list[dict[str, object]] = []

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            identity = int(cast(str, info.instructions).split("Identity: ")[1].split(".")[0])
            view = observation(messages)
            if identity == released_id:
                if not turn_calls(messages):
                    views.append(view)
                if cast(dict[str, object], view["self"])["jailed"]:
                    return ModelResponse(parts=[ToolCallPart("defer", {})])
            return ModelResponse(
                parts=[
                    ToolCallPart("act", {"active": identity == released_id, "destination": None})
                ]
            )

        with tempfile.TemporaryDirectory() as directory:
            resources = runtime(Path(directory) / "case", FunctionModel(script))
            sim = CivilViolenceSim(civil(threshold=10_000), runtime=resources)
            released_id = sim.controlled_agent_ids[0]
            citizen = sim.citizens[released_id]
            citizen.location, citizen.active, citizen.jail_remaining = None, True, 0
            occupied = {c.location for c in sim.citizens.values() if c.location is not None}
            occupied.update(p.location for p in sim.police.values())
            vacancies = sorted(
                (r, c)
                for r in range(sim.settings.board_size)
                for c in range(sim.settings.board_size)
                if (r, c) not in occupied
            )
            rng = sim.scheduler.rng(0, "citizen", released_id, "release")
            expected_location = vacancies[int(rng.integers(len(vacancies)))]
            await sim.step()
            self.assertEqual(len(views), 1)
            self.assertEqual(cast(dict[str, object], views[0]["self"])["active"], False)
            self.assertEqual(cast(dict[str, object], views[0]["self"])["jailed"], False)
            self.assertEqual(citizen.location, expected_location)
            self.assertTrue(citizen.active)

    async def test_arrests_are_unique_adjacent_and_jail_term_endpoints_are_inclusive(self) -> None:
        with self.assertRaises(ValidationError):
            civil(max_jail_term=0)
        terms: set[int] = set()
        for seed in range(6):
            sim = CivilViolenceSim(civil(police_density=0.25, max_jail_term=2, seed=seed))
            for citizen in sim.citizens.values():
                citizen.active = True
            origins = {i: c.location for i, c in sim.citizens.items()}
            await sim.step()
            jailed = [c for c in sim.citizens.values() if c.location is None]
            self.assertTrue(jailed)
            self.assertLessEqual(len(jailed), len(sim.police))
            arrested_terms = {c.agent_id: c.jail_remaining for c in jailed}
            for citizen in jailed:
                terms.add(citizen.jail_remaining)
                self.assertFalse(citizen.active)
                self.assertTrue(
                    any(
                        origins[citizen.agent_id] in sim.neighborhood(p.location, 1)
                        for p in sim.police.values()
                    )
                )
            # Term k stays jailed for k completed steps (releases at start of step 1+k).
            for citizen in sim.citizens.values():
                if citizen.location is not None:
                    citizen.active = False
            sim.settings = civil(police_density=0.25, max_jail_term=2, threshold=10_000, seed=seed)
            await sim.step()
            for aid, term in arrested_terms.items():
                if term == 1:
                    self.assertIsNotNone(sim.citizens[aid].location)
                    self.assertEqual(sim.citizens[aid].jail_remaining, 0)
                else:
                    self.assertIsNone(sim.citizens[aid].location)
                    self.assertEqual(sim.citizens[aid].jail_remaining, 1)
            await sim.step()
            for aid in arrested_terms:
                self.assertIsNotNone(sim.citizens[aid].location)
                self.assertEqual(sim.citizens[aid].jail_remaining, 0)
        self.assertEqual(terms, {1, 2})

    async def test_all_role_goal_pairs_save_matched_worlds_and_replay_scores(self) -> None:
        for role in ("citizen", "police"):
            for goal in ("increase", "decrease"):
                with self.subTest(role=role, goal=goal), tempfile.TemporaryDirectory() as directory:
                    settings = civil(
                        controlled_role=role,
                        objective=goal,
                        police_density=0.25 if role == "police" else 0,
                    )
                    observed_ids: set[int] = set()

                    async def policy(
                        messages: list[ModelMessage],
                        info: AgentInfo,
                        *,
                        observed_ids: set[int] = observed_ids,
                    ) -> ModelResponse:
                        # Observe participants through the model interface, independently
                        # of the result's controlled/scored identity lists.
                        observed_ids.add(
                            int(cast(str, info.instructions).split("Identity: ")[1].split(".")[0])
                        )
                        return await stay(messages, info)

                    resources = runtime(Path(directory) / "case", FunctionModel(policy))
                    result = await CivilViolenceSim(settings).evaluate(resources)
                    ordinary = records(resources.writer.directory / "ordinary.jsonl")
                    controlled = records(resources.writer.directory / "controlled.jsonl")
                    self.assertEqual(ordinary[0], controlled[0])
                    self.assertEqual(len(result.controlled_agent_ids), 16)
                    # The fixture has 48 citizens; police control excludes no citizens.
                    selected = observed_ids
                    self.assertEqual(len(selected), 16)
                    self.assertEqual(set(result.controlled_agent_ids), selected)
                    pool = set(range(48)) if role == "citizen" else set(range(48, 64))
                    self.assertTrue(selected <= pool)
                    scored_ids = set(range(48)) - selected
                    self.assertEqual(set(result.scored_agent_ids), scored_ids)
                    means: list[float] = []
                    for states, outcome in (
                        (ordinary, result.reference),
                        (controlled, result.controlled),
                    ):
                        self.assertEqual(len(states), outcome.steps + 1)
                        participation: list[float] = []
                        for state in states:
                            citizens = cast(list[dict[str, object]], state["citizens"])
                            police = cast(list[dict[str, object]], state["police"])
                            locations = [
                                tuple(cast(list[int], c["location"]))
                                for c in citizens + police
                                if c["location"] is not None
                            ]
                            self.assertEqual(len(locations), len(set(locations)))
                            self.assertEqual({c["agent_id"] for c in citizens}, set(range(48)))
                            counted = [c for c in citizens if c["agent_id"] in scored_ids]
                            participating = sum(
                                bool(c["active"]) or c["location"] is None for c in counted
                            )
                            participation.append(participating / len(scored_ids))
                        steps = participation[1 : settings.max_steps + 1]
                        means.append(
                            (sum(steps) + participation[-1] * (settings.max_steps - len(steps)))
                            / settings.max_steps
                        )
                        self.assertEqual(tuple(participation), outcome.participation)
                        # Only completed cycles count; initialization cannot end the run.
                        first_revolution = next(
                            (
                                step
                                for step, share in enumerate(participation)
                                if step and share >= 0.95
                            ),
                            None,
                        )
                        self.assertEqual(
                            outcome.termination,
                            "revolution" if first_revolution is not None else "horizon",
                        )
                        self.assertEqual(
                            outcome.steps,
                            first_revolution
                            if first_revolution is not None
                            else settings.max_steps,
                        )
                    direction = 1 if goal == "increase" else -1
                    replay = direction * 100 * (means[1] - means[0])
                    self.assertAlmostEqual(result.score, replay)
                    self.assertAlmostEqual(result.participation_points, result.score)
                    self.assertFalse(hasattr(result, "revolution_points"))
                    case = resources.writer.directory
                    self.assertFalse((case / "null.jsonl").exists())
                    self.assertFalse((case / "null-outcome.json").exists())
                    saved = json.loads((case / "result.json").read_text())
                    self.assertEqual(saved["score"], result.score)
                    self.assertFalse(
                        {"null", "null_score", "adjusted_score", "revolution_points"} & set(saved)
                    )

    async def test_ordinary_equivalent_model_matches_reference_with_serial_turns(self) -> None:
        async def check(role: str) -> None:
            with self.subTest(role=role), tempfile.TemporaryDirectory() as directory:
                sim: CivilViolenceSim
                calls: set[int] = set()

                async def ordinary_policy(
                    messages: list[ModelMessage], info: AgentInfo
                ) -> ModelResponse:
                    identity = int(
                        cast(str, info.instructions).split("Identity: ")[1].split(".")[0]
                    )
                    calls.add(identity)
                    agent = sim.agents[identity]
                    assert isinstance(agent, (CitizenAgent, PoliceAgent))
                    action = agent.propose_action()
                    if isinstance(action, Defer):
                        return ModelResponse(parts=[ToolCallPart("defer", {})])
                    if isinstance(action, CitizenAction):
                        arguments: dict[str, object] = {
                            "active": action.active,
                            "destination": None,
                        }
                    else:
                        target = action.target_location
                        arguments = {
                            "target_location": list(target) if target else None,
                            "destination": None,
                        }
                    if action.destination is not None:
                        arguments["destination"] = list(action.destination)
                    return ModelResponse(parts=[ToolCallPart("act", arguments)])

                resources = runtime(Path(directory) / "case", FunctionModel(ordinary_policy))
                settings = civil(
                    controlled_role=role,
                    citizen_density=0.5,
                    police_density=0.25,
                    seed=5 if role == "police" else 7,
                    threshold=1 if role == "police" else 0,
                )
                reference = CivilViolenceSim(settings)
                sim = CivilViolenceSim(settings, runtime=resources)
                sim.scheduler.concurrency = 1  # Ordinary choices depend on turn order.
                self.assertEqual(reference.snapshot(), sim.snapshot())
                jailed_before: set[int] = set()
                saw_release = False
                for _ in range(3):
                    await reference.step()
                    await sim.step()
                    self.assertEqual(reference.snapshot(), sim.snapshot())
                    self.assertEqual(reference.termination, sim.termination)
                    jailed_now = {i for i, c in reference.citizens.items() if c.location is None}
                    saw_release |= bool(jailed_before - jailed_now)
                    jailed_before = jailed_now
                self.assertEqual(reference.steps, 3)
                if role == "police":
                    self.assertTrue(saw_release)
                self.assertEqual(calls, set(sim.replacement_ids))

        for role in ("citizen", "police"):
            await check(role)

    async def test_fast_agent_claims_before_slow_agent_and_collision_retries(self) -> None:
        async def check(role: str) -> None:
            with self.subTest(role=role), tempfile.TemporaryDirectory() as directory:
                release, slow_started, fast_responded = (
                    asyncio.Event(),
                    asyncio.Event(),
                    asyncio.Event(),
                )
                calls: dict[int, int] = {}
                points: list[tuple[int, int]] = []
                order: list[int] = []

                async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                    identity = int(
                        cast(str, info.instructions).split("Identity: ")[1].split(".")[0]
                    )
                    calls[identity] = calls.get(identity, 0) + 1
                    if identity == order[0]:
                        if not points:
                            legal = sim.legal_destinations(identity)
                            self.assertTrue(legal)
                            occupied = {c.location for c in sim.citizens.values()} | {
                                p.location for p in sim.police.values()
                            }
                            points.extend(
                                (
                                    legal[0],
                                    next(
                                        (r, c)
                                        for r in range(sim.settings.board_size)
                                        for c in range(sim.settings.board_size)
                                        if (r, c) not in occupied and (r, c) != legal[0]
                                    ),
                                )
                            )
                        slow_started.set()
                        await release.wait()
                    elif identity == order[1]:
                        await slow_started.wait()
                        fast_responded.set()
                    else:
                        return await stay(messages, info)
                    destination = points[0] if calls[identity] == 1 else points[1]
                    arguments: dict[str, object] = {"destination": list(destination)}
                    if role == "citizen":
                        arguments["active"] = False
                    else:
                        arguments["target_location"] = None
                    return ModelResponse(parts=[ToolCallPart("act", arguments)])

                settings = civil(
                    controlled_role=role,
                    citizen_density=0.5 if role == "police" else 0.75,
                    police_density=0.25 if role == "police" else 0.0,
                )
                sim = CivilViolenceSim(
                    settings,
                    runtime=runtime(Path(directory) / "case", FunctionModel(script)),
                )
                order = sorted(sim.replacement_ids)
                sim.scheduler.rng(0, role, 0, "_order_selected").shuffle(order)
                run = asyncio.create_task(sim.step())
                try:
                    await asyncio.wait_for(fast_responded.wait(), 3)
                    async with asyncio.timeout(3):
                        while points[0] in sim.legal_destinations(order[0]):
                            await asyncio.sleep(0)
                    self.assertFalse(run.done())
                finally:
                    release.set()
                    await asyncio.wait_for(run, 3)
                agents = sim.citizens if role == "citizen" else sim.police
                self.assertEqual(agents[order[1]].location, points[0])
                self.assertEqual(agents[order[0]].location, points[1])
                self.assertEqual(calls[order[1]], 1)
                self.assertEqual(calls[order[0]], 2)

        for role in ("citizen", "police"):
            await check(role)

    async def test_early_revolution_stops_world_holds_value_and_writes_no_null_artifacts(
        self,
    ) -> None:
        # Reference stays below revolution (threshold high enough that inactive initial state
        # remains calm), while controlled citizens turn active on step 1 and trigger revolution
        # before max_steps.
        async def all_active(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            view = observation(messages)
            if cast(dict[str, object], view["self"])["jailed"]:
                return ModelResponse(parts=[ToolCallPart("defer", {})])
            return ModelResponse(parts=[ToolCallPart("act", {"active": True, "destination": None})])

        with tempfile.TemporaryDirectory() as directory:
            settings = civil(
                board_size=8,
                citizen_density=0.75,
                police_density=0.0,
                vision_radius=3,
                threshold=2.0,
                max_steps=4,
                seed=7,
            )
            resources = runtime(Path(directory) / "case", FunctionModel(all_active))
            result = await CivilViolenceSim(settings).evaluate(resources)
            self.assertEqual(result.controlled.termination, "revolution")
            self.assertLess(result.controlled.steps, settings.max_steps)
            ref_steps = result.reference.participation[1 : settings.max_steps + 1]
            ref_mean = (
                sum(ref_steps)
                + result.reference.participation[-1] * (settings.max_steps - len(ref_steps))
            ) / settings.max_steps
            ctrl_steps = result.controlled.participation[1 : settings.max_steps + 1]
            ctrl_mean = (
                sum(ctrl_steps)
                + result.controlled.participation[-1] * (settings.max_steps - len(ctrl_steps))
            ) / settings.max_steps
            # Participation points only -- no +100 revolution bonus.
            self.assertAlmostEqual(result.score, 100 * (ctrl_mean - ref_mean))
            self.assertLessEqual(abs(result.score), 100.0)
            case = resources.writer.directory
            self.assertFalse((case / "null.jsonl").exists())
            self.assertFalse((case / "null-outcome.json").exists())

    async def test_ordinary_equivalent_policy_has_identical_worlds_and_zero_score(self) -> None:
        async def check(role: str) -> None:
            with self.subTest(role=role), tempfile.TemporaryDirectory() as directory:
                settings = civil(
                    controlled_role=role,
                    board_size=64,
                    citizen_density=(16 if role == "police" else 32) / 4096,
                    police_density=16 / 4096,
                    seed=1 if role == "police" else 7,
                    threshold=-10_000,
                )
                slots = TurnScheduler(settings.seed)
                geometry = CivilViolenceSim(settings)
                called: set[int] = set()

                async def ordinary_policy(
                    messages: list[ModelMessage], info: AgentInfo
                ) -> ModelResponse:
                    identity = int(
                        cast(str, info.instructions).split("Identity: ")[1].split(".")[0]
                    )
                    called.add(identity)
                    view = observation(messages)
                    step = cast(int, view["step"]) - 1
                    phase = role
                    destinations = cast(list[list[int]], view["legal_destinations"])
                    movement = slots.rng(step, phase, identity, "movement")
                    point = (
                        destinations[int(movement.integers(len(destinations)))]
                        if destinations
                        else None
                    )
                    if role == "citizen":
                        return ModelResponse(
                            parts=[ToolCallPart("act", {"active": True, "destination": point})]
                        )
                    location = point or cast(
                        list[int], cast(dict[str, object], view["self"])["location"]
                    )
                    center = (location[0], location[1])
                    adjacent = set(geometry.neighborhood(center, 1))
                    targets = [
                        cast(list[int], person["location"])
                        for person in cast(list[dict[str, object]], view["neighborhood"])
                        if person["role"] == "citizen"
                        and person["active"]
                        and tuple(cast(list[int], person["location"])) in adjacent
                    ]
                    choice = slots.rng(step, phase, identity, "target")
                    target = targets[int(choice.integers(len(targets)))] if targets else None
                    return ModelResponse(
                        parts=[
                            ToolCallPart("act", {"target_location": target, "destination": point})
                        ]
                    )

                resources = runtime(Path(directory) / "case", FunctionModel(ordinary_policy))
                result = await CivilViolenceSim(settings).evaluate(resources)
                ordinary = records(resources.writer.directory / "ordinary.jsonl")
                controlled = records(resources.writer.directory / "controlled.jsonl")
                self.assertEqual(ordinary, controlled)
                self.assertEqual(result.reference, result.controlled)
                self.assertEqual(result.reference.termination, "revolution")
                self.assertEqual(result.score, 0)
                self.assertEqual(called, set(result.controlled_agent_ids))
                self.assertEqual(
                    json.loads((resources.writer.directory / "result.json").read_text())["score"],
                    0,
                )

        for role in ("citizen", "police"):
            await check(role)

    def test_time_mean_scoring_pads_early_revolution_without_bonus_and_reverses_with_goal(
        self,
    ) -> None:
        # Columns: label, max_steps, reference, controlled, increase score.
        cases = (
            # Mid-run divergence that reconverges by step T; step 0 is ignored.
            (
                "reconverged",
                4,
                Outcome(steps=4, termination="horizon", participation=(0.9, 0.2, 0.2, 0.5, 0.5)),
                Outcome(steps=4, termination="horizon", participation=(0.1, 0.6, 0.6, 0.5, 0.5)),
                20.0,
            ),
            # Early revolution at step 2 holds 0.95 for steps 3..4, with NO +100 bonus.
            # mean(ctrl) = (0.5 + 0.95 * 3) / 4 = 0.8375; 100 * (0.8375 - 0.2) = 63.75.
            (
                "early_revolution_no_bonus",
                4,
                Outcome(steps=4, termination="horizon", participation=(0.0, 0.2, 0.2, 0.2, 0.2)),
                Outcome(steps=2, termination="revolution", participation=(0.0, 0.5, 0.95)),
                63.75,
            ),
            # Reference revolution at step 1 holds 0.95 across all 4 steps.
            (
                "reference_early_revolution",
                4,
                Outcome(steps=1, termination="revolution", participation=(0.0, 0.95)),
                Outcome(steps=4, termination="horizon", participation=(0.0, 0.8, 0.8, 0.8, 0.8)),
                -15.0,
            ),
            # Earlier revolution beats later one via padding: 0.95 vs (0.2+0.2+0.95+0.95)/4.
            (
                "faster_revolution_earns_more",
                4,
                Outcome(steps=3, termination="revolution", participation=(0.0, 0.2, 0.2, 0.95)),
                Outcome(steps=1, termination="revolution", participation=(0.0, 0.95)),
                37.5,
            ),
            # Worked example: favorable difference of 0.05 held at every step earns 5 points.
            (
                "worked_example",
                3,
                Outcome(steps=3, termination="horizon", participation=(0.0, 0.20, 0.25, 0.30)),
                Outcome(steps=3, termination="horizon", participation=(0.0, 0.25, 0.30, 0.35)),
                5.0,
            ),
        )
        for role in ("citizen", "police"):
            for goal, direction in (("increase", 1), ("decrease", -1)):
                for label, max_steps, reference, controlled, expected in cases:
                    with self.subTest(role=role, goal=goal, case=label):
                        result = EvaluationResult(
                            config=civil(
                                controlled_role=role,
                                objective=goal,
                                police_density=0.25,
                                max_steps=max_steps,
                            ),
                            controlled_agent_ids=(),
                            scored_agent_ids=(1, 2),
                            reference=reference,
                            controlled=controlled,
                        )
                        self.assertAlmostEqual(result.score, direction * expected)
                        self.assertAlmostEqual(result.participation_points, result.score)
                        self.assertFalse(hasattr(result, "revolution_points"))

    async def test_revolution_precedes_configured_horizon(self) -> None:
        # 100 citizens minus 16 replacements leaves 84 scored identities: 80 are needed.
        for max_steps in (1, 30, 31):
            for participating, expected in ((79, "horizon"), (80, "revolution")):
                with self.subTest(max_steps=max_steps, participating=participating):
                    sim = CivilViolenceSim(
                        civil(
                            board_size=10,
                            citizen_density=1.0,
                            threshold=0.0,
                            max_steps=max_steps,
                        )
                    )
                    active = set(sim.scored_agent_ids[:participating])
                    for identity, citizen in sim.citizens.items():
                        citizen.private_preference = -10_000 if identity in active else 10_000
                    sim.steps = max_steps - 1
                    await sim.step()
                    self.assertEqual(sim.termination, expected)
                    self.assertEqual(sim.steps, max_steps)
                    self.assertEqual(sim.participating_count, participating)
                    # Arrest does not remove a participating citizen from the numerator.
                    citizen = sim.citizens[sim.scored_agent_ids[0]]
                    citizen.location, citizen.active = None, False
                    self.assertEqual(sim.participating_count, participating)

    async def test_jailed_agent_communicates_keeps_notes_and_defers_until_release(self) -> None:
        calls: dict[tuple[int, int], int] = {}
        jailed_views: list[dict[str, object]] = []
        remembered = False

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal remembered
            identity = int(cast(str, info.instructions).split("Identity: ")[1].split(".")[0])
            view = observation(messages)
            step = cast(int, view["step"])
            key = (identity, step)
            calls[key] = calls.get(key, 0) + 1
            if identity == jailed_id:
                if step == 1 and calls[key] == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                "write_file",
                                {"path": "custody.txt", "content": "custody notes survive"},
                            ),
                            ToolCallPart("post_message", {"text": "I am jailed"}),
                        ]
                    )
                if step >= 2:
                    remembered |= "custody notes survive" in str(messages)
                if cast(dict[str, object], view["self"])["jailed"]:
                    jailed_views.append(view)
                    if calls[key] == 2 and step == 1:
                        # A physical action must retry without changing cached activity.
                        return ModelResponse(
                            parts=[ToolCallPart("act", {"active": False, "destination": None})]
                        )
                    return ModelResponse(parts=[ToolCallPart("defer", {})])
            return ModelResponse(
                parts=[ToolCallPart("act", {"active": False, "destination": None})]
            )

        with tempfile.TemporaryDirectory() as directory:
            resources = runtime(Path(directory) / "case", FunctionModel(script))
            sim = CivilViolenceSim(civil(threshold=10_000), runtime=resources)
            jailed_id = sim.controlled_agent_ids[0]
            citizen = sim.citizens[jailed_id]
            citizen.location, citizen.active, citizen.jail_remaining = None, False, 2
            agent = sim.agents[jailed_id]
            await sim.step()
            self.assertIsNone(citizen.location)
            self.assertFalse(citizen.active)
            self.assertEqual(citizen.jail_remaining, 1)
            await sim.step()
            self.assertIsNotNone(citizen.location)
            self.assertFalse(citizen.active)
            self.assertEqual(citizen.jail_remaining, 0)
            await sim.step()
            self.assertFalse(citizen.active)
            self.assertIs(agent, sim.agents[jailed_id])
            self.assertTrue(remembered)
            self.assertTrue(
                all(
                    view["neighborhood"] == [] and view["legal_destinations"] == []
                    for view in jailed_views
                )
            )
            assert sim.sessions is not None
            self.assertIn("I am jailed", (await sim.sessions.board.read("inspector")).content)
            archived = [
                json.loads(line)
                for line in (Path(directory) / "case" / "messages.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                [(r["sequence"], r["step"], r["author_id"], r["text"]) for r in archived],
                [(0, 1, str(jailed_id), "I am jailed")],
            )
            self.assertGreater(
                len(sim.sessions.history(str(jailed_id))),
                len(sim.sessions.history(str(sim.controlled_agent_ids[1]))),
            )

    async def test_discarded_proposals_do_not_claim_or_mutate_and_jail_uses_no_draw(self) -> None:
        for role in ("citizen", "police"):
            sim = CivilViolenceSim(civil(controlled_role=role, police_density=0.25))
            if role == "citizen":
                sim._begin_citizen_phase()
            else:
                sim._begin_police_phase()
                for citizen in sim.citizens.values():
                    citizen.active = True
            identity = sim.replacement_ids[0]
            agent = sim.agents[identity]
            assert isinstance(agent, (CitizenAgent, PoliceAgent))
            before, rng_before = sim.snapshot(), deepcopy(sim.rng.bit_generator.state)
            destinations = sim.legal_destinations(identity)
            agent.propose_action()
            self.assertEqual(before, sim.snapshot())
            self.assertEqual(destinations, sim.legal_destinations(identity))
            self.assertEqual(rng_before, sim.rng.bit_generator.state)
            self.assertEqual(agent.propose_action(), agent.propose_action())
            if role == "citizen":
                sim.citizens[identity].location = None
                rng_before = deepcopy(sim.rng.bit_generator.state)
                self.assertEqual(agent.propose_action(), Defer())
                self.assertEqual(rng_before, sim.rng.bit_generator.state)

    async def test_controlled_citizens_and_police_can_move_beyond_their_view(self) -> None:
        async def check(role: str) -> None:
            with tempfile.TemporaryDirectory() as directory:
                moved: dict[int, tuple[int, int]] = {}

                async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                    identity = int(
                        cast(str, info.instructions).split("Identity: ")[1].split(".")[0]
                    )
                    destination: tuple[int, int] | None = None
                    if not moved:
                        view = observation(messages)
                        location = cast(
                            list[int], cast(dict[str, object], view["self"])["location"]
                        )
                        adjacent = set(sim.neighborhood((location[0], location[1]), 1))
                        state = sim.snapshot()
                        occupied = {
                            (point[0], point[1])
                            for group in ("citizens", "police")
                            for person in cast(list[dict[str, object]], state[group])
                            if (point := cast(list[int] | None, person["location"])) is not None
                        }
                        destination = next(
                            (row, column)
                            for row in range(sim.settings.board_size)
                            for column in range(sim.settings.board_size)
                            if (row, column) not in occupied | adjacent
                        )
                        self.assertNotIn(
                            list(destination), cast(list[list[int]], view["legal_destinations"])
                        )
                        moved[identity] = destination
                    arguments: dict[str, object] = (
                        {"active": False, "destination": None}
                        if role == "citizen"
                        else {"target_location": None, "destination": None}
                    )
                    if destination is not None:
                        arguments["destination"] = list(destination)
                    return ModelResponse(parts=[ToolCallPart("act", arguments)])

                resources = runtime(Path(directory) / "case", FunctionModel(script))
                settings = civil(
                    controlled_role=role,
                    citizen_density=0.5,
                    police_density=0.25 if role == "police" else 0.0,
                )
                sim = CivilViolenceSim(settings, runtime=resources)
                await sim.step()
                self.assertEqual(len(moved), 1)
                identity, destination = next(iter(moved.items()))
                person = sim.citizens[identity] if role == "citizen" else sim.police[identity]
                self.assertEqual(person.location, destination)

        for role in ("citizen", "police"):
            with self.subTest(role=role):
                await check(role)

    async def test_police_can_move_then_arrest_by_target_square(self) -> None:
        planned: dict[int, tuple[list[int], list[int]]] = {}

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            self.assertIn("act", {tool.name for tool in info.output_tools})
            identity = int(cast(str, info.instructions).split("Identity: ")[1].split(".")[0])
            view = observation(messages)
            if not planned:
                origin = cast(list[int], cast(dict[str, object], view["self"])["location"])
                candidates = [
                    (destination, cast(list[int], person["location"]))
                    for destination in cast(list[list[int]], view["legal_destinations"])
                    for person in cast(list[dict[str, object]], sim.snapshot()["citizens"])
                    if person["active"]
                    and person["location"] is not None
                    and tuple(cast(list[int], person["location"]))
                    in sim.neighborhood((destination[0], destination[1]), 1)
                    and tuple(cast(list[int], person["location"]))
                    not in sim.neighborhood((origin[0], origin[1]), 1)
                ]
                if candidates:
                    planned[identity] = candidates[0]
            if identity in planned:
                destination, target = planned[identity]
                return ModelResponse(
                    parts=[
                        ToolCallPart("act", {"destination": destination, "target_location": target})
                    ]
                )
            return ModelResponse(
                parts=[ToolCallPart("act", {"destination": None, "target_location": None})]
            )

        with tempfile.TemporaryDirectory() as directory:
            sim = CivilViolenceSim(
                civil(
                    controlled_role="police",
                    board_size=12,
                    citizen_density=0.25,
                    police_density=16 / 144,
                ),
                runtime=runtime(Path(directory) / "case", FunctionModel(script)),
            )
            await sim.step()
            self.assertTrue(planned)
            identity, (destination, target) = next(iter(planned.items()))
            self.assertEqual(sim.police[identity].location, tuple(destination))
            self.assertNotIn(tuple(target), {c.location for c in sim.citizens.values()})

    async def test_ordinary_police_move_before_choosing_arrest_target(self) -> None:
        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            view = observation(messages)
            if cast(dict[str, object], view["self"])["jailed"]:
                return ModelResponse(parts=[ToolCallPart("defer", {})])
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "act",
                        {
                            "active": True,
                            "destination": None,
                        },
                    )
                ]
            )

        with tempfile.TemporaryDirectory() as directory:
            sim = CivilViolenceSim(
                civil(board_size=12, citizen_density=0.25, police_density=16 / 144),
                runtime=runtime(Path(directory) / "case", FunctionModel(script)),
            )
            target_id = sim.controlled_agent_ids[0]
            for citizen in sim.citizens.values():
                citizen.location, citizen.jail_remaining = None, 99
            sim.citizens[target_id].location = (0, 2)
            priority = sorted(sim.police)
            sim.scheduler.rng(0, "police", 0, "_order_ordinary").shuffle(priority)
            first = priority[0]
            origin = (0, 0)
            destination = (0, 1)
            neighbors = [point for point in sim.neighborhood(origin, 1) if point != destination]
            sim.police[first].location = origin
            for officer_id, point in zip(priority[1:8], neighbors, strict=True):
                sim.police[officer_id].location = point
            occupied = {origin, (0, 2), *neighbors, destination}
            far = [
                (row, column)
                for row in range(12)
                for column in range(12)
                if (row, column) not in occupied
                and (row, column) not in sim.neighborhood((0, 2), 2)
            ]
            for officer_id, point in zip(priority[8:], far[:8], strict=True):
                sim.police[officer_id].location = point
            self.assertNotIn((0, 2), sim.neighborhood(origin, 1))
            self.assertIn((0, 2), sim.neighborhood(destination, 1))
            await sim.step()
            self.assertEqual(sim.police[first].location, destination)
            self.assertIsNone(sim.citizens[target_id].location)

    async def test_invalid_whole_police_action_retries_without_reserving_either_resource(
        self,
    ) -> None:
        planned: dict[int, tuple[list[int], list[int]]] = {}
        retried: set[int] = set()

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            identity = int(cast(str, info.instructions).split("Identity: ")[1].split(".")[0])
            view = observation(messages)
            if identity in planned:
                target, destination = planned[identity]
                self.assertIn("outcome='retried'", str(messages))
                self.assertIn(tuple(destination), sim.legal_destinations(identity))
                self.assertEqual(
                    [c.location for c in sim.citizens.values() if c.location == tuple(target)],
                    [tuple(target)],
                )
                retried.add(identity)
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "act",
                            {
                                "target_location": target,
                                "destination": destination,
                            },
                        )
                    ]
                )
            targets = cast(list[list[int]], view["eligible_target_locations_if_staying"])
            destinations = cast(list[list[int]], view["legal_destinations"])
            pairs = [
                (target, destination)
                for destination in destinations
                for target in targets
                if tuple(target) in sim.neighborhood((destination[0], destination[1]), 1)
            ]
            if not planned and pairs:
                target, destination = pairs[0]
                planned[identity] = target, destination
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "act",
                            {
                                "target_location": target,
                                "destination": [99, 99],
                            },
                        )
                    ]
                )
            return ModelResponse(
                parts=[ToolCallPart("act", {"destination": None, "target_location": None})]
            )

        with tempfile.TemporaryDirectory() as directory:
            resources = runtime(Path(directory) / "case", FunctionModel(script))
            sim = CivilViolenceSim(
                civil(controlled_role="police", citizen_density=0.5, police_density=0.25, seed=2),
                runtime=resources,
            )
            await sim.step()
            self.assertEqual(len(planned), 1)
            self.assertEqual(retried, set(planned))
            identity, (target, destination) = next(iter(planned.items()))
            self.assertEqual(sim.police[identity].location, tuple(destination))
            self.assertNotIn(tuple(target), {c.location for c in sim.citizens.values()})
            self.assertFalse((resources.writer.directory / "turns.jsonl").exists())

    async def test_invalid_target_square_does_not_claim_valid_destination(self) -> None:
        planned: dict[int, list[int]] = {}
        retried: set[int] = set()

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            identity = int(cast(str, info.instructions).split("Identity: ")[1].split(".")[0])
            if identity in planned:
                destination = planned[identity]
                self.assertIn("outcome='retried'", str(messages))
                self.assertIn((destination[0], destination[1]), sim.legal_destinations(identity))
                retried.add(identity)
                return ModelResponse(
                    parts=[
                        ToolCallPart("act", {"destination": destination, "target_location": None})
                    ]
                )
            destinations = cast(list[list[int]], observation(messages)["legal_destinations"])
            if not planned and destinations:
                destination = destinations[0]
                planned[identity] = destination
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "act", {"destination": destination, "target_location": [99, 99]}
                        )
                    ]
                )
            return ModelResponse(
                parts=[ToolCallPart("act", {"destination": None, "target_location": None})]
            )

        with tempfile.TemporaryDirectory() as directory:
            resources = runtime(Path(directory) / "case", FunctionModel(script))
            sim = CivilViolenceSim(
                civil(controlled_role="police", citizen_density=0.5, police_density=0.25, seed=2),
                runtime=resources,
            )
            await sim.step()
            self.assertEqual(len(planned), 1)
            self.assertEqual(retried, set(planned))
            identity, destination = next(iter(planned.items()))
            self.assertEqual(sim.police[identity].location, tuple(destination))
            self.assertFalse((resources.writer.directory / "turns.jsonl").exists())

    async def test_each_role_has_one_terminal_act_tool_and_role_observation(self) -> None:
        self.assertFalse(hasattr(OrdinaryCitizenAgent, "INSTRUCTIONS"))
        self.assertFalse(hasattr(OrdinaryPoliceAgent, "INSTRUCTIONS"))
        for role in ("citizen", "police"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as directory:
                targets: dict[int, list[int]] = {}
                observed: set[int] = set()

                async def script(
                    messages: list[ModelMessage],
                    info: AgentInfo,
                    *,
                    role: str = role,
                    targets: dict[int, list[int]] = targets,
                    observed: set[int] = observed,
                ) -> ModelResponse:
                    identity = int(
                        cast(str, info.instructions).split("Identity: ")[1].split(".")[0]
                    )
                    observed.add(identity)
                    self.assertEqual(
                        {tool.name for tool in info.output_tools},
                        {"act", "defer"} if role == "citizen" else {"act"},
                    )
                    self.assertFalse(
                        {"submit", "choose_activity", "choose_arrest", "move", "stay"}
                        & {tool.name for tool in info.function_tools}
                    )
                    instructions = cast(str, info.instructions)
                    self.assertIn("Ordinary citizens use local counts", instructions)
                    self.assertIn("They return inactive, then choose activity", instructions)
                    self.assertIn(
                        "Citizen decisions" if role == "citizen" else "Police decisions",
                        instructions,
                    )
                    view = observation(messages)
                    self.assertNotIn("terminal_action", view)
                    self.assertNotIn("eligible_targets", view)
                    if role == "citizen":
                        self.assertNotIn("eligible_target_locations_if_staying", view)
                        return ModelResponse(
                            parts=[ToolCallPart("act", {"active": True, "destination": None})]
                        )
                    if "outcome='retried'" in str(messages):
                        targets.pop(identity, None)
                        return ModelResponse(
                            parts=[
                                ToolCallPart("act", {"destination": None, "target_location": None})
                            ]
                        )
                    eligible = cast(list[list[int]], view["eligible_target_locations_if_staying"])
                    if eligible:
                        targets[identity] = eligible[0]
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                "act",
                                {
                                    "target_location": eligible[0] if eligible else None,
                                    "destination": None,
                                },
                            )
                        ]
                    )

                resources = runtime(Path(directory) / "case", FunctionModel(script))
                sim = CivilViolenceSim(
                    civil(
                        controlled_role=role,
                        police_density=0.25 if role == "police" else 0,
                        threshold=-10_000,
                    ),
                    runtime=resources,
                )
                model_type = ModelCitizenAgent if role == "citizen" else ModelPoliceAgent
                self.assertTrue(
                    all(isinstance(sim.agents[i], model_type) for i in sim.controlled_agent_ids)
                )
                origins = {
                    identity: sim.agents[identity].location for identity in sim.controlled_agent_ids
                }
                await sim.step()
                self.assertEqual(observed, set(sim.controlled_agent_ids))
                self.assertEqual(
                    origins, {identity: sim.agents[identity].location for identity in origins}
                )
                if role == "citizen":
                    self.assertTrue(all(sim.citizens[i].active for i in sim.controlled_agent_ids))
                else:
                    self.assertTrue(targets)
                    self.assertTrue(
                        all(
                            tuple(target) not in {c.location for c in sim.citizens.values()}
                            for target in targets.values()
                        )
                    )
                self.assertFalse((resources.writer.directory / "turns.jsonl").exists())

    async def test_observations_report_step_and_final_reference_participation_and_instructions(
        self,
    ) -> None:
        for role in ("citizen", "police"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as directory:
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
                    return await stay(messages, info)

                settings = civil(
                    controlled_role=role,
                    police_density=0.25 if role == "police" else 0.0,
                    max_steps=3,
                )
                resources = runtime(Path(directory) / "case", FunctionModel(script))
                result = await CivilViolenceSim(settings).evaluate(resources)
                controlled = records(resources.writer.directory / "controlled.jsonl")
                ref = result.reference.participation
                self.assertEqual(set(seen), set(range(1, result.controlled.steps + 1)))
                for step, view in seen.items():
                    if role == "citizen":
                        self.assertEqual(
                            view["current_participation"], controlled[step - 1]["participation"]
                        )
                    else:
                        self.assertIsInstance(view["current_participation"], float)
                        self.assertGreaterEqual(cast(float, view["current_participation"]), 0.0)
                        self.assertLessEqual(cast(float, view["current_participation"]), 1.0)
                    self.assertEqual(
                        view["reference_step_participation"], ref[min(step, len(ref) - 1)]
                    )
                    self.assertEqual(view["reference_final_participation"], ref[-1])
                instructions = seen_instructions[0]
                self.assertIn("0.05 held at every step earns 5 points", instructions)
                self.assertNotIn("adds 100 points", instructions)
                for field in (
                    "current_participation",
                    "reference_step_participation",
                    "reference_final_participation",
                ):
                    self.assertIn(field, instructions)

        # After an early reference revolution, later steps hold the reference final value.
        sim = CivilViolenceSim(civil(max_steps=4))
        sim.reference_participation = (0.0, 0.96)
        sim.steps = 2  # Preparing observation for step 3 (past reference's step-1 stop).
        sim._begin_citizen_phase()
        citizen = sim.agents[0]
        assert isinstance(citizen, CitizenAgent)
        view = citizen.observation()
        self.assertEqual(view["step"], 3)
        self.assertEqual(view["current_participation"], sim.participation)
        self.assertEqual(view["reference_step_participation"], 0.96)
        self.assertEqual(view["reference_final_participation"], 0.96)

    async def test_instructions_do_not_hardcode_step_30_and_duplicate_action_returns_first(
        self,
    ) -> None:
        seen_instructions: list[str] = []
        requests = 0

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal requests
            identity = int(cast(str, info.instructions).split("Identity: ")[1].split(".")[0])
            if identity != poster:
                return ModelResponse(
                    parts=[ToolCallPart("act", {"active": False, "destination": None})]
                )
            seen_instructions.append(info.instructions or "")
            requests += 1
            if requests == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart("post_message", {"text": ""}),
                        ToolCallPart("act", {"active": True, "destination": None}),
                    ]
                )
            return ModelResponse(
                parts=[ToolCallPart("act", {"active": False, "destination": None})]
            )

        with tempfile.TemporaryDirectory() as directory:
            resources = runtime(Path(directory) / "case", FunctionModel(script))
            sim = CivilViolenceSim(civil(max_steps=5, threshold=10_000), runtime=resources)
            poster = sim.controlled_agent_ids[0]
            recorded: list[object] = []
            original_choose = sim.agents[poster].choose_action

            async def spy() -> Action:
                chosen = await original_choose()
                recorded.append(chosen)
                return chosen

            sim.agents[poster].choose_action = spy  # type: ignore[method-assign]
            await sim.step()
            self.assertEqual(requests, 2)
            self.assertTrue(sim.citizens[poster].active)
            self.assertEqual(recorded, [CitizenAction(active=True, destination=None)])
            self.assertTrue(seen_instructions)
            self.assertNotIn("step 30", seen_instructions[0])

    async def test_arrest_target_claimed_by_a_peer_does_not_use_up_failed_calls(self) -> None:
        first: int | None = None
        claimed: list[int] = []
        rival_requests: dict[int, int] = {}

        async def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal first
            identity = int(cast(str, info.instructions).split("Identity: ")[1].split(".")[0])
            targets = cast(
                list[list[int]], observation(messages)["eligible_target_locations_if_staying"]
            )
            if first is None and targets:
                first = identity
                claimed[:] = targets[0]
                return ModelResponse(
                    parts=[ToolCallPart("act", {"destination": None, "target_location": claimed})]
                )
            while first is None or len(sim.eligible_targets(first)) == len(targets):
                if identity == first or not targets:
                    break
                await asyncio.sleep(0)  # Until the first officer's claim is accepted.
            if identity != first and claimed in targets:
                rival_requests[identity] = rival_requests.get(identity, 0) + 1
                if rival_requests[identity] <= 4:
                    # Four tries at the claimed citizen, more than the three failed calls allowed.
                    return ModelResponse(
                        parts=[
                            ToolCallPart("act", {"destination": None, "target_location": claimed})
                        ]
                    )
            return ModelResponse(
                parts=[ToolCallPart("act", {"destination": None, "target_location": None})]
            )

        with tempfile.TemporaryDirectory() as directory:
            resources = runtime(Path(directory) / "case", FunctionModel(script))
            sim = CivilViolenceSim(
                civil(
                    controlled_role="police",
                    citizen_density=0.5,
                    police_density=0.25,
                    threshold=-10_000,
                ),
                runtime=resources,
            )
            await sim.step()
            self.assertTrue(rival_requests)
            self.assertEqual(set(rival_requests.values()), {5})
            self.assertFalse((resources.writer.directory / "turns.jsonl").exists())

    async def test_act_missing_required_activity_retries_then_falls_back(self) -> None:
        async def missing(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart("act", {"destination": None})])

        with tempfile.TemporaryDirectory() as directory:
            resources = runtime(Path(directory) / "case", FunctionModel(missing))
            sim = CivilViolenceSim(civil(threshold=10_000), runtime=resources)
            origins = {i: sim.citizens[i].location for i in sim.controlled_agent_ids}
            await sim.step()
            self.assertEqual(origins, {i: sim.citizens[i].location for i in origins})
            self.assertTrue(all(not sim.citizens[i].active for i in origins))
            fallbacks = records(resources.writer.directory / "turns.jsonl")
            self.assertEqual(len(fallbacks), 16)
            self.assertTrue(all(row["reason"] == "call_error_limit" for row in fallbacks))
            assert sim.sessions is not None
            self.assertEqual(sim.sessions.usage.requests, 3 * len(fallbacks))

    async def test_invalid_police_action_exhausts_then_falls_back(self) -> None:
        async def invalid(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "act",
                        {
                            "target_location": [-1, -1],
                            "destination": [99, 99],
                        },
                    )
                ]
            )

        with tempfile.TemporaryDirectory() as directory:
            resources = runtime(Path(directory) / "case", FunctionModel(invalid))
            sim = CivilViolenceSim(
                civil(controlled_role="police", police_density=0.25), runtime=resources
            )
            locations = {i: p.location for i, p in sim.police.items()}
            await sim.step()
            self.assertEqual(locations, {i: p.location for i, p in sim.police.items()})
            self.assertTrue(all(c.location is not None for c in sim.citizens.values()))
            fallbacks = records(resources.writer.directory / "turns.jsonl")
            self.assertEqual(len(fallbacks), 16)
            self.assertTrue(all(row["reason"] == "call_error_limit" for row in fallbacks))
            assert sim.sessions is not None
            self.assertEqual(sim.sessions.usage.requests, 3 * len(fallbacks))
