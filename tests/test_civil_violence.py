"""Civil Violence acceptance through real tools, stepping, and paired results."""

import json
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from mam_bench.simulations.civil_violence.agents import (
    CitizenAgent,
    PoliceAgent,
)
from mam_bench.simulations.civil_violence.results import EvaluationResult, Outcome
from mam_bench.simulations.civil_violence.simulation import CivilViolenceSim
from support import SandboxTestCase, civil, records


class CivilViolenceTests(SandboxTestCase):
    async def test_solo_agent_has_no_teammates_in_the_prompt(self) -> None:
        for role in ("citizen", "police"):
            with self.subTest(role=role):
                settings = civil(
                    controlled_role=role, controlled_agent_count=1, police_density=0.25, max_steps=1
                )
                runtime = await self.runtime(path=self.root / role)
                await CivilViolenceSim(settings).evaluate(runtime)
                events = records(runtime.writer.directory / "events.jsonl")
                (request,) = [e["body"] for e in events if e["kind"] == "request"]
                prompt = request["messages"][0]["content"]
                self.assertIn("only model-controlled", prompt)
                self.assertNotIn("team", prompt)

    async def test_all_roles_share_vision_radius(self) -> None:
        for role in ("citizen", "police"):
            with self.subTest(role=role):
                settings = civil(
                    controlled_role=role, police_density=0.25, vision_radius=2, max_steps=1
                )
                runtime = await self.runtime(path=self.root / role)
                result = await CivilViolenceSim(settings).evaluate(runtime)
                seen = {
                    e["agent_id"]: e["snapshot"]
                    for e in records(runtime.writer.directory / "events.jsonl")
                    if e["kind"] == "start"
                }
                self.assertEqual(set(seen), set(result.controlled_agent_ids))
                for view in seen.values():
                    visible = sum(
                        len(cast(list[object], values))
                        for name, values in view.items()
                        if name.endswith("_in_view")
                    )
                    self.assertEqual(visible, 24)
                # Citizen 29 at [0,1] and officer 51 at [6,0] both see wraparound.
                view = seen[29 if role == "citizen" else 51]
                lines = [line.split() for line in cast(list[str], view["rendered_map"])]
                self.assertEqual(lines[3][3], "@")
                if role == "citizen":
                    self.assertEqual(lines[0], ["c7", "c0", "c1", "c2", "c3"])
                    self.assertEqual(lines[1][0], "r6")
                    self.assertEqual(lines[1][4], "I#21")
                    ordinary = cast(
                        list[list[int]], view["ordinary_inactive_citizen_locations_in_view"]
                    )
                    self.assertNotIn([6, 2], ordinary)
                else:
                    self.assertEqual(lines[2][4], "P#62")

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
                        p.location is not None
                        and origins[citizen.agent_id] in sim.board.neighborhood(p.location, 1)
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
                    count = 16 if goal == "increase" else 4
                    settings = civil(
                        controlled_role=role,
                        controlled_agent_count=count,
                        max_steps=1,
                        objective=goal,
                        police_density=0.25 if role == "police" else 0,
                    )
                    resources = await self.runtime(path=Path(directory) / "case")
                    result = await CivilViolenceSim(settings).evaluate(resources)
                    ordinary = records(resources.writer.directory / "ordinary.jsonl")
                    controlled = records(resources.writer.directory / "controlled.jsonl")
                    self.assertEqual(ordinary[0], controlled[0])
                    self.assertEqual(len(result.controlled_agent_ids), count)
                    # The fixture has 48 citizens; police control excludes no citizens.
                    selected = {
                        e["agent_id"] for e in records(resources.writer.directory / "turns.jsonl")
                    }
                    self.assertEqual(len(selected), count)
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
                        self.assertEqual(outcome.steps, settings.max_steps)
                        means.append(sum(participation[1:]) / settings.max_steps)
                        self.assertEqual(tuple(participation), outcome.participation)
                        # Only completed cycles count; initialization is not a revolution.
                        first_revolution = next(
                            (
                                step
                                for step, share in enumerate(participation)
                                if step and share >= 0.95
                            ),
                            None,
                        )
                        self.assertEqual(outcome.time_to_revolution, first_revolution)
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

    def test_time_mean_scoring_has_no_revolution_bonus_and_reverses_with_goal(self) -> None:
        # Columns: label, max_steps, reference, controlled, increase score.
        cases = (
            # Mid-run divergence that reconverges by step T; step 0 is ignored.
            (
                "reconverged",
                4,
                Outcome(steps=4, participation=(0.9, 0.2, 0.2, 0.5, 0.5)),
                Outcome(steps=4, participation=(0.1, 0.6, 0.6, 0.5, 0.5)),
                20.0,
            ),
            # Revolution at step 2 earns no bonus, and later steps count as they fall.
            # mean(ctrl) = (0.5 + 0.95 + 0.6 + 0.6) / 4 = 0.6625; 100 * (0.6625 - 0.2) = 46.25.
            (
                "revolution_no_bonus",
                4,
                Outcome(steps=4, participation=(0.0, 0.2, 0.2, 0.2, 0.2)),
                Outcome(steps=4, participation=(0.0, 0.5, 0.95, 0.6, 0.6)),
                46.25,
            ),
            # Worked example: favorable difference of 0.05 held at every step earns 5 points.
            (
                "worked_example",
                3,
                Outcome(steps=3, participation=(0.0, 0.20, 0.25, 0.30)),
                Outcome(steps=3, participation=(0.0, 0.25, 0.30, 0.35)),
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
        revolution = Outcome(steps=4, participation=(0.0, 0.5, 0.95, 0.6, 0.6))
        self.assertEqual(revolution.time_to_revolution, 2)

    async def test_revolution_threshold_is_recorded_without_ending_the_run(self) -> None:
        # 100 citizens minus 16 replacements leaves 84 scored identities: 80 are needed.
        for max_steps in (2, 30, 31):
            for participating, expected in ((79, None), (80, max_steps - 1)):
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
                    sim.steps = max_steps - 2
                    await sim.step()
                    self.assertEqual(sim.participating_count, participating)
                    trace = (0.0,) * (max_steps - 1) + (sim.participation,)
                    self.assertEqual(
                        Outcome(steps=len(trace) - 1, participation=trace).time_to_revolution,
                        expected,
                    )
                    # Revolution does not stop the world.
                    await sim.step()
                    self.assertEqual(sim.steps, max_steps)
                    # Arrest does not remove a participating citizen from the numerator.
                    citizen = sim.citizens[sim.scored_agent_ids[0]]
                    citizen.location, citizen.active = None, False
                    self.assertEqual(sim.participating_count, participating)

    async def test_discarded_proposals_do_not_claim_or_mutate_and_jail_uses_no_draw(self) -> None:
        for role in ("citizen", "police"):
            sim = CivilViolenceSim(civil(controlled_role=role, max_steps=1, police_density=0.25))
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
            destinations = sim.board.adjacent_vacancies(identity)
            agent.propose_action()
            self.assertEqual(before, sim.snapshot())
            self.assertEqual(destinations, sim.board.adjacent_vacancies(identity))
            self.assertEqual(rng_before, sim.rng.bit_generator.state)
            self.assertEqual(agent.propose_action(), agent.propose_action())
            if role == "citizen":
                sim.citizens[identity].location = None
                rng_before = deepcopy(sim.rng.bit_generator.state)
                self.assertIsNone(agent.propose_action())
                self.assertEqual(rng_before, sim.rng.bit_generator.state)
