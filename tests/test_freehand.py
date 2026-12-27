"""Offline HTTP at the native Freehand transports, including real provider parsing."""

import json
import os
from email.message import Message
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

import httpx2 as httpx
from anthropic import Anthropic

from mam_bench.artifacts import ArtifactWriter
from mam_bench.config import BenchmarkSettings, FreehandSettings, ModelSelection
from mam_bench.diagnostics import ExecutionFailure
from mam_bench.model_setup import resolve_model_setup
from mam_bench.runtime import CaseRuntime, Model
from mam_bench.simulations.schelling.simulation import SchellingSim
from support import (
    Reply,
    SandboxTestCase,
    records,
    reply,
    schelling,
    scripted,
    selection,
    served_model,
)


class ProviderTests(SandboxTestCase):
    async def test_probe_rejects_provider_refusal_before_cases(self) -> None:
        with served_model(), scripted(fail_when="Reply with OK.") as sent:
            model = Model(await resolve_model_setup(selection()))
            with self.assertRaises(ExecutionFailure) as failed:
                await model.probe(self.root / "probe")
            self.assertEqual(failed.exception.kind, "provider_probe")
            self.assertIn("overload", str(failed.exception))
            self.assertEqual(len(sent), 1)

    async def test_openrouter_overload_retries_with_backoff(self) -> None:
        for delay in (None, "7"):
            headers = Message()
            if delay:
                headers["Retry-After"] = delay
            error = {
                "code": 429,
                "metadata": {
                    "provider_name": "DeepInfra",
                    "provider_error_code": "engine_overloaded",
                    "limit_source": "upstream_provider_shared_pool",
                },
            }
            with (
                self.subTest(delay=delay),
                served_model(),
                HTTPError(
                    "https://openrouter.ai", 429, "busy", headers, reply({"error": error})
                ) as busy,
                patch("freehand.runtime.agent.Agent._sleep") as wait,
                patch(
                    "urllib.request.OpenerDirector.open",
                    side_effect=[
                        busy,
                        reply(
                            {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}
                        ),
                    ],
                ) as send,
            ):
                model = Model(await resolve_model_setup(selection()))
                await model.probe(self.root / f"probe-{delay}")
                self.assertEqual(send.call_count, 2)
                self.assertEqual(
                    send.call_args_list[0].args[0].data, send.call_args_list[1].args[0].data
                )
                wait.assert_called_once()
                if delay:
                    wait.assert_called_with(7)
                else:
                    self.assertGreater(wait.call_args.args[0], 0)

    async def test_openrouter_other_429_is_not_assumed_to_be_overload(self) -> None:
        error = {"code": 429, "message": "quota exhausted"}
        with (
            served_model(),
            HTTPError(
                "https://openrouter.ai", 429, "quota", Message(), reply({"error": error})
            ) as quota,
            patch("urllib.request.OpenerDirector.open", side_effect=quota) as send,
        ):
            model = Model(await resolve_model_setup(selection()))
            with self.assertRaisesRegex(ExecutionFailure, "quota exhausted"):
                await model.probe(self.root / "probe")
            self.assertEqual(send.call_count, 1)

    async def test_openrouter_incomplete_json_retries_and_preserves_budget(self) -> None:
        selected = selection().model_copy(
            update={
                "freehand": FreehandSettings(max_output_tokens=16),
                "benchmark": BenchmarkSettings(run_output_tokens=35),
            }
        )
        writer = ArtifactWriter(self.root / "run")
        replies = [
            reply({"choices": [{"message": {"content": "unfinished"}}]}),
            reply(
                {
                    "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 4},
                }
            ),
        ]
        with (
            served_model(),
            patch("urllib.request.OpenerDirector.open", side_effect=replies) as send,
        ):
            setup = await resolve_model_setup(selected)
            await Model(setup, writer).probe(self.root / "probe")
            self.assertEqual(send.call_count, 2)
            self.assertEqual(
                sum(row["tokens"] for row in records(writer.directory / "budget.jsonl")), 20
            )
            with self.assertRaises(ExecutionFailure) as failure:
                await Model(setup, writer).probe(self.root / "resume")
            self.assertEqual(failure.exception.kind, "budget")
            self.assertEqual(send.call_count, 2)

    async def test_probe_uses_discovered_route_and_retains_reservation_without_usage(self) -> None:
        writer = ArtifactWriter(self.root / "run")
        with (
            served_model(),
            patch.dict(os.environ, OPENROUTER_BASE_URL="https://openrouter.ai/api/v1"),
        ):
            setup = await resolve_model_setup(selection())
        self.assertNotIn("router", setup.model_dump())
        self.assertNotIn("offline-test-key", setup.model_dump_json())

        def respond(request: Request, **_: object) -> Reply:
            self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(request.get_header("Authorization"), "Bearer offline-test-key")
            return reply({"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]})

        with (
            patch.dict(
                os.environ,
                OPENROUTER_API_KEY="other-test-key",
                OPENROUTER_BASE_URL="https://other.test/v1",
            ),
            patch("urllib.request.OpenerDirector.open", side_effect=respond),
        ):
            await Model(setup, writer).probe(self.root / "probe")
        self.assertEqual(records(writer.directory / "budget.jsonl"), [{"tokens": 260_000}])

    async def test_openrouter_choice_error_preserves_non_retryable_provider_code(self) -> None:
        choice = {
            "message": {},
            "finish_reason": "error",
            "error": {"code": "invalid_request_error", "message": "unsupported option"},
        }
        with (
            served_model(),
            patch(
                "urllib.request.OpenerDirector.open",
                side_effect=[
                    reply({"choices": [choice]}),
                    AssertionError("retried invalid request"),
                ],
            ) as send,
        ):
            model = Model(await resolve_model_setup(selection()))
            with self.assertRaisesRegex(ExecutionFailure, "unsupported option") as failure:
                await model.probe(self.root / "probe")
            self.assertEqual(failure.exception.kind, "provider_probe")
            self.assertEqual(send.call_count, 1)

    async def test_native_openai_responses_runs_bash(self) -> None:
        def respond(request: Request, **_: object) -> Reply:
            self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
            assert isinstance(request.data, bytes)
            body = json.loads(request.data)
            self.assertEqual(body["max_output_tokens"], 512)
            self.assertEqual(body["reasoning"]["effort"], "low")
            self.assertEqual([tool["name"] for tool in body["tools"]], ["bash"])
            return reply(
                {
                    "status": "completed",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "test",
                            "name": "bash",
                            "arguments": json.dumps({"command": "mam end"}),
                        }
                    ],
                    "usage": {"input_tokens": 12, "output_tokens": 4},
                }
            )

        selected = ModelSelection(
            runtime="openai",
            model="gpt-5",
            freehand=FreehandSettings(max_output_tokens=512, reasoning_effort="low"),
        )
        with (
            patch.dict(os.environ, OPENAI_API_KEY="offline"),
            patch("urllib.request.OpenerDirector.open", side_effect=respond),
        ):
            await self.play_one_step(selected)

    async def test_native_anthropic_messages_runs_bash(self) -> None:
        def respond(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/v1/messages")
            body = json.loads(request.content)
            self.assertEqual(body["max_tokens"], 512)
            self.assertNotIn("thinking", body)
            self.assertEqual([tool["name"] for tool in body["tools"]], ["bash"])
            events = [
                (
                    "message_start",
                    {
                        "message": {
                            "type": "message",
                            "id": "m",
                            "role": "assistant",
                            "content": [],
                            "model": "claude-haiku-4-5",
                            "stop_reason": None,
                            "usage": {
                                "input_tokens": 10,
                                "output_tokens": 0,
                                "cache_read_input_tokens": 2,
                            },
                        }
                    },
                ),
                (
                    "content_block_start",
                    {
                        "index": 0,
                        "content_block": {
                            "type": "tool_use",
                            "id": "tool",
                            "name": "bash",
                            "input": {},
                        },
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "index": 0,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": json.dumps({"command": "mam end"}),
                        },
                    },
                ),
                ("content_block_stop", {"index": 0}),
                (
                    "message_delta",
                    {
                        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                        "usage": {"output_tokens": 4},
                    },
                ),
                ("message_stop", {}),
            ]
            stream = "".join(
                f"event: {name}\ndata: {json.dumps(dict(type=name, **value))}\n\n"
                for name, value in events
            )
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=stream)

        selected = ModelSelection(
            runtime="anthropic",
            model="claude-haiku-4-5",
            freehand=FreehandSettings(max_output_tokens=512),
        )

        # Freehand closes the SDK client after each request, even during concurrent turns.
        def client(**_: object) -> Anthropic:
            return Anthropic(
                api_key="offline",
                base_url="https://unit.test",
                http_client=httpx.Client(transport=httpx.MockTransport(respond)),
            )

        with (
            patch.dict(os.environ, ANTHROPIC_API_KEY="offline"),
            patch("anthropic.Anthropic", side_effect=client),
        ):
            await self.play_one_step(selected)
        with self.assertRaisesRegex(ValueError, "reasoning_effort"):
            await resolve_model_setup(
                selected.model_copy(update={"freehand": FreehandSettings(reasoning_effort="high")})
            )

    async def play_one_step(self, selected: ModelSelection) -> None:
        writer = ArtifactWriter(self.root / "case")
        model = Model(await resolve_model_setup(selected))
        await SchellingSim(schelling(max_steps=1, controlled_agent_count=2)).evaluate(
            CaseRuntime(model=model, writer=writer)
        )
        turns = records(writer.directory / "turns.jsonl")
        self.assertEqual(len(turns), 2)
        for turn in turns:
            self.assertEqual(turn["reason"], "end")
            self.assertEqual(turn["usage"]["output_tokens"], 4)
            self.assertEqual(turn["usage"]["input_tokens"], 12)
