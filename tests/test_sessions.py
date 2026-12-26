import asyncio
import json

from mam_bench.simulations.civil_violence.simulation import CivilViolenceSim
from mam_bench.simulations.schelling.simulation import SchellingSim
from support import SandboxTestCase, civil, records, schelling


class SessionsTests(SandboxTestCase):
    async def test_end_closes_only_the_named_step(self) -> None:
        runtime = self.runtime("mam end", "mam end")
        await SchellingSim(schelling(max_steps=2, controlled_agent_count=2)).evaluate(runtime)
        events = records(self.root / "case" / "events.jsonl")
        requests = [e["body"]["messages"] for e in events if e["kind"] == "request"]
        self.assertEqual(len(requests), 4)
        for messages in requests[:2]:
            self.assertIn("Step 1 is open", str(messages[-1]))
        for messages in requests[2:]:
            tools = [m["content"] for m in messages if m["role"] == "tool"]
            self.assertEqual(tools, ["Step 1 ended."])
            self.assertIn("Step 2 is open", str(messages[-1]))

    async def test_read_before_end_reaches_the_next_model_input(self) -> None:
        runtime = self.runtime(
            "swarmchat send general peer-note; mam end",
            "swarmchat read | head -c 800; mam move 8 8; mam end; echo too-late",
            "mam end",
        )
        await SchellingSim(schelling(max_steps=3, controlled_agent_count=2)).evaluate(runtime)
        events = records(self.root / "case" / "events.jsonl")
        requests = [e for e in events if e["kind"] == "request" and e["step"] == 3]
        self.assertEqual(len(requests), 2)
        for request in requests:
            tools = [m["content"] for m in request["body"]["messages"] if m["role"] == "tool"]
            self.assertIn("peer-note", tools[-1])
            self.assertNotIn("more unread", tools[-1])
            self.assertIn("outside the board", tools[-1])
            self.assertNotIn("too-late", tools[-1])
            self.assertIn("Step 2 ended.", tools[-1])

    async def test_unseen_post_stays_unread_until_delivered(self) -> None:
        runtime = self.runtime(
            "swarmchat send general unseen-post; mam end",
            "swarmchat read >/dev/null; mam end",
            "swarmchat read; mam end",
            "swarmchat read",
            "mam end",
        )
        await SchellingSim(schelling(max_steps=4, controlled_agent_count=2)).evaluate(runtime)
        events = records(self.root / "case" / "events.jsonl")
        reads = [e for e in events if e.get("method") == "read"]
        self.assertEqual(len(reads), 6)
        for e in reads:
            self.assertEqual("unseen-post" in e["body"], e["step"] in (2, 3))
        for e in events:
            if e["kind"] == "request":
                tools = [m["content"] for m in e["body"]["messages"] if m["role"] == "tool"]
                self.assertEqual("unseen-post" in str(tools), e["step"] == 4)

    async def test_private_move_and_end(self) -> None:
        settings = schelling(max_steps=1, controlled_agent_count=2)
        board = SchellingSim(settings).board
        dest = next(i for i in range(64) if not board.cells.flat[i])
        row, col = divmod(dest, 8)
        runtime = self.runtime(
            f"mam move {row} {col}; mam move {row} {col}; mam observe",
            "swarmchat send '#general' hello; mam end; mam move 1 2",
        )
        await SchellingSim(settings).evaluate(runtime)
        events = records(self.root / "case" / "events.jsonl")
        moves = [e for e in events if e.get("command") == ["move", str(row), str(col)]]
        self.assertEqual(len(moves), 4)
        self.assertEqual(sum(e["status"] == 200 for e in moves), 1)
        views = [e["snapshot"] for e in events if e.get("command") == ["observe"]]
        self.assertEqual(sum(v["self"]["location"] == [row, col] for v in views), 1)
        self.assertFalse(any(e.get("command") == ["move", "1", "2"] for e in events))
        self.assertEqual(len([e for e in events if e.get("method") == "send"]), 2)
        self.assertCountEqual(self.closed, self.sandboxes)
        turns = records(self.root / "case" / "turns.jsonl")
        self.assertEqual([t["reason"] for t in turns], ["end", "end"])
        self.assertEqual(len({t["deadline"] for t in turns}), 1)

    async def test_deadline_stops_waiting_shell_and_preserves_messages(self) -> None:
        settings = schelling(max_steps=1, controlled_agent_count=2)
        runtime = self.runtime(
            "swarmchat send '#general' before; sleep 20; mam end", timeout_seconds=1.5
        )
        async with asyncio.timeout(6):
            await SchellingSim(settings).evaluate(runtime)
        self.assertEqual(
            [e["reason"] for e in records(self.root / "case" / "turns.jsonl")], ["deadline"] * 2
        )
        events = records(self.root / "case" / "events.jsonl")
        self.assertEqual(len([e for e in events if e.get("method") == "send"]), 2)
        self.assertCountEqual(self.closed, self.sandboxes)

    async def test_background_end_interrupts_foreground_wait(self) -> None:
        runtime = self.runtime("(sleep .15; mam end) & swarmchat wait --timeout 20; sleep 20")
        async with asyncio.timeout(5):
            await SchellingSim(schelling(max_steps=1, controlled_agent_count=2)).evaluate(runtime)
        self.assertEqual(
            [t["reason"] for t in records(self.root / "case" / "turns.jsonl")], ["end"] * 2
        )

    async def test_workspace_persists_but_background_access_expires(self) -> None:
        runtime = self.runtime(
            "echo saved > note; (sleep .3; swarmchat send '#general' late) &",
            "mam end",
            "sleep .4; cat note; mam time",
            "mam end",
        )
        await SchellingSim(schelling(max_steps=2, controlled_agent_count=2)).evaluate(runtime)
        events = records(self.root / "case" / "events.jsonl")
        self.assertEqual(len([e for e in events if e.get("command") == ["time"]]), 2)
        self.assertFalse(any(e.get("method") == "send" for e in events))
        self.assertEqual(len([e for e in events if "saved" in str(e.get("output"))]), 2)
        self.assertEqual(len(self.sandboxes), 2)

    async def test_unlimited_retries_and_host_history(self) -> None:
        runtime = self.runtime(*(["false"] * 26), "echo distinct-result", "mam end")
        await SchellingSim(schelling(max_steps=1, controlled_agent_count=2)).evaluate(runtime)
        events = records(self.root / "case" / "events.jsonl")
        self.assertEqual(len([e for e in events if e["kind"] == "request"]), 56)
        self.assertEqual(
            len(
                [
                    e
                    for e in events
                    if e["kind"] == "request" and "distinct-result" in str(e["body"])
                ]
            ),
            2,
        )

    async def test_plain_text_keeps_citizen_activity_once(self) -> None:
        runtime = self.runtime("mam activity active; mam activity inactive", "PLAIN")
        await CivilViolenceSim(civil(max_steps=1)).evaluate(runtime)
        events = records(self.root / "case" / "events.jsonl")
        choices = [e for e in events if e.get("command") == ["activity", "inactive"]]
        self.assertEqual(len(choices), 16)
        self.assertTrue(all(e["status"] == 400 for e in choices))
        self.assertTrue(
            all(t["reason"] == "plain_text" for t in records(self.root / "case" / "turns.jsonl"))
        )
        ids = {e["agent_id"] for e in choices}
        world = records(self.root / "case" / "controlled.jsonl")[-1]
        self.assertTrue(all(c["active"] for c in world["citizens"] if c["agent_id"] in ids))

    async def test_police_move_observe_report_then_arrest(self) -> None:
        settings = civil(
            board_size=10,
            police_density=0.16,
            citizen_density=0.50,
            controlled_role="police",
            max_steps=1,
        )
        # All 16 police are controlled. Find a vacant destination in the actual
        # citizen-settled world by replaying just the ordinary citizen phase.
        world = CivilViolenceSim(settings)
        await world._phase_turns(world._begin_citizen_phase(), "citizen")
        world._settle_citizens()
        world._begin_police_phase()
        target, dest = next(
            (c.location, d)
            for c in world.citizens.values()
            if c.active and c.location
            for d in world.neighborhood(c.location, 1)
            if d in world._vacancies
        )
        runtime = self.runtime(
            f"mam move {dest[0]} {dest[1]} && (mam observe; "
            f"swarmchat send '#general' seen; mam arrest {target[0]} {target[1]}); mam end"
        )
        await CivilViolenceSim(settings).evaluate(runtime)
        events = records(self.root / "case" / "events.jsonl")
        winner = [e for e in events if e.get("command") == ["observe"]]
        self.assertEqual(len(winner), 1)
        view = winner[0]["snapshot"]
        self.assertEqual(view["self"]["location"], list(dest))
        self.assertIn(list(target), view["ordinary_active_citizen_locations_in_view"])
        self.assertTrue(any(e.get("method") == "send" and e["status"] == 200 for e in events))
        self.assertTrue(
            any(
                e.get("command") == ["arrest", *map(str, target)] and e["status"] == 200
                for e in events
            )
        )

    async def test_jailed_turn_only_allows_communication(self) -> None:
        runtime = self.runtime(
            "mam move 0 1; mam activity active; swarmchat send '#general' here; mam end"
        )
        world = CivilViolenceSim(civil(max_steps=1), runtime=runtime)
        jailed = world.controlled_agent_ids[0]
        world.citizens[jailed].location = None
        world.citizens[jailed].jail_remaining = 2
        assert world.sessions
        async with world.sessions:
            await world.step()
        events = [
            e for e in records(self.root / "case" / "events.jsonl") if e["agent_id"] == jailed
        ]
        self.assertEqual([e["status"] for e in events if e["kind"] == "mam"], [400, 400, 200])
        self.assertTrue(any(e.get("method") == "send" and e["status"] == 200 for e in events))
        view = next(e["snapshot"] for e in events if e["kind"] == "start")
        self.assertEqual(view["jailed_citizen_count"], 1)
        self.assertIsNone(view["self"]["location"])
        self.assertEqual(view["rendered_map"], [])
        self.assertIsNone(world.citizens[jailed].location)

    async def test_provider_failure_closes_every_connection(self) -> None:
        from unittest.mock import AsyncMock

        from mam_bench.diagnostics import ExecutionFailure

        runtime = self.runtime()
        runtime.model.request = AsyncMock(side_effect=ExecutionFailure("provider", "down"))
        with self.assertRaises(ExecutionFailure) as error:
            await SchellingSim(schelling(max_steps=1)).evaluate(runtime)
        self.assertEqual(error.exception.kind, "provider")
        self.assertEqual(len(self.finished), len(self.sandboxes))
        self.assertCountEqual(self.closed, self.sandboxes)

    async def test_background_command_can_end_during_inference(self) -> None:
        from unittest.mock import AsyncMock

        runtime = self.runtime("(sleep .2; mam end) &", timeout_seconds=1.5)
        request = runtime.model.request

        async def slow(body: dict) -> dict:
            if any(m.get("role") == "tool" for m in body["messages"]):
                await asyncio.sleep(10)
            return await request(body)

        runtime.model.request = AsyncMock(side_effect=slow)
        await SchellingSim(schelling(max_steps=1, controlled_agent_count=2)).evaluate(runtime)
        self.assertEqual(
            [t["reason"] for t in records(self.root / "case" / "turns.jsonl")], ["end"] * 2
        )

    async def test_host_keeps_script_reads_and_edits_outside_model_history(self) -> None:
        runtime = self.runtime(
            "echo payload > note; swarmchat send '#general' sample --attach note >/dev/null",
            "swarmchat read --search sample > /dev/null; echo visible; "
            """echo '{"items":[{"role":"user","content":"edited"}]}' > transcript.json""",
            "mam end",
        )
        await SchellingSim(schelling(max_steps=1, controlled_agent_count=2)).evaluate(runtime)
        events = records(self.root / "case" / "events.jsonl")
        for identity in (0, 24):
            own = [e for e in events if e["agent_id"] == identity]
            uploads = [e for e in own if e.get("method") == "send_files"]
            self.assertEqual([e["status"] for e in uploads], [200])
            self.assertTrue(
                any("attachments" in e["body"] for e in own if e.get("method") == "read")
            )
            requests = [e["body"] for e in own if e["kind"] == "request"]
            self.assertIn("rendered_map", str(requests[0]))
            self.assertEqual(requests[-1]["messages"][1]["content"], "edited")
            self.assertIn("visible", str(requests[-1]))
            self.assertNotIn("rendered_map", str(requests[-1]["messages"][1:]))
            self.assertNotIn("attachments", str(requests[-1]["messages"][1:]))
            self.assertIn("seconds remaining", str(requests[-1]))

    async def test_deadline_keeps_move_and_rejects_late_commands(self) -> None:
        settings = schelling(max_steps=1, controlled_agent_count=2)
        dest = next(i for i, cell in enumerate(SchellingSim(settings).board.cells.flat) if not cell)
        row, col = divmod(dest, 8)
        runtime = self.runtime(f"mam move {row} {col}; sleep 6; mam end", timeout_seconds=1.5)
        await SchellingSim(settings).evaluate(runtime)
        claims = [
            e
            for e in records(self.root / "case" / "events.jsonl")
            if e["kind"] == "mam" and e["status"] == 200
        ]
        self.assertEqual(len(claims), 1)
        after = records(self.root / "case" / "controlled.jsonl")[-1]
        self.assertEqual(after["agent_locations"][claims[0]["agent_id"]], dest)
        self.assertEqual(
            [t["reason"] for t in records(self.root / "case" / "turns.jsonl")], ["deadline"] * 2
        )

    async def test_turn_prompt_command_and_workspace_share_one_observation(self) -> None:
        for role, direction in (
            ("Schelling agent", "DECREASE"),
            ("citizen", "INCREASE"),
            ("police officer", "INCREASE"),
        ):
            with self.subTest(role=role):
                runtime = self.runtime(
                    "swarmchat send general hello; mam end",
                    "cat observation.json; echo; "
                    "python -c 'import json, observe; print(json.dumps(observe.observe()))'; "
                    "mam observe",
                    "mam end",
                    path=self.root / role,
                )
                sim = (
                    SchellingSim(schelling(max_steps=2, controlled_agent_count=2))
                    if role == "Schelling agent"
                    else CivilViolenceSim(
                        civil(max_steps=2, controlled_role=role.split()[0], police_density=0.25)
                    )
                )
                result = await sim.evaluate(runtime)
                events = [
                    e for e in records(runtime.writer.directory / "events.jsonl") if e["step"] == 2
                ]
                for identity in result.controlled_agent_ids:
                    own = [e for e in events if e["agent_id"] == identity]
                    view = next(e["snapshot"] for e in own if e["kind"] == "start")
                    messages = next(e["body"]["messages"] for e in own if e["kind"] == "request")
                    prompt = messages[0]["content"]
                    self.assertTrue(prompt.startswith(f"You are {role} "))
                    self.assertIn(direction, prompt.split("\n\n", 1)[0])
                    self.assertIn(
                        json.dumps(view), [m["content"] for m in messages if m["role"] == "user"]
                    )
                    self.assertEqual(
                        view["message_board"],
                        {"unread_count_at_turn_start": len(result.controlled_agent_ids) - 1},
                    )
                    self.assertFalse(
                        {
                            "legal_destinations",
                            "remaining_vacancies",
                            "eligible_target_locations_if_staying",
                        }
                        & view.keys()
                    )
                    output = next(e["output"] for e in own if e["kind"] == "result")
                    self.assertEqual(
                        [json.loads(line) for line in output.splitlines() if line.startswith("{")],
                        [view] * 3,
                    )
