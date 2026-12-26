import asyncio
import json
import tempfile
from collections.abc import AsyncIterable
from decimal import Decimal
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, patch

import httpx2 as httpx
import modal
from openai import APIConnectionError, APIError, AsyncOpenAI
from pydantic_ai import Agent, ModelMessage, ModelRetry, RunContext, ToolOutput, UsageLimits
from pydantic_ai.agent import EventStreamHandler
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import (
    AgentStreamEvent,
    CompactionPart,
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import RequestUsage
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness.detect_loops import LoopNudgePart
from pydantic_ai_harness.modal_sandbox import ModalSandboxBackend
from pydantic_ai_harness.wrap_up_at_limits import DEFAULT_WRAP_UP_PROMPT

from mam_bench.artifacts import ArtifactWriter
from mam_bench.communication import MessageBoard
from mam_bench.config import AgentSettings
from mam_bench.diagnostics import ExecutionFailure
from mam_bench.sessions import PROVIDER_RETRY_DELAYS, AgentSessions, Completed, Stopped
from mam_bench.simulations.civil_violence.simulation import CivilViolenceSim
from mam_bench.simulations.schelling.simulation import SchellingSim
from support import OfflineSandbox, SandboxTestCase, civil, observation, runtime, schelling, stay


def _transient_errors() -> list[Exception]:
    return [
        ModelHTTPError(408, "scripted"),
        ModelHTTPError(409, "scripted"),
        ModelHTTPError(429, "scripted"),
        ModelHTTPError(503, "scripted"),
        APIConnectionError(request=httpx.Request("POST", "https://provider.example.test/v1")),
    ]


def _response(
    *parts: TextPart | ToolCallPart, cost: Decimal | None = Decimal("0.01")
) -> ModelResponse:
    return ModelResponse(
        parts=list(parts),
        usage=RequestUsage(input_tokens=5, output_tokens=2, cost=cost),
        model_name="scripted",
        provider_name="test",
    )


def _latest_request(messages: list[ModelMessage]) -> ModelRequest:
    request = messages[-1]
    assert isinstance(request, ModelRequest)
    return request


def _assert_complete_tool_history(messages: list[ModelMessage]) -> None:
    pending: set[str] = set()
    for message in messages:
        if isinstance(message, ModelResponse):
            assert not pending, f"Unanswered calls before the next response: {pending}"
            pending.update(
                part.tool_call_id for part in message.parts if isinstance(part, ToolCallPart)
            )
        else:
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    pending.discard(part.tool_call_id)
    assert not pending, f"Unanswered calls at the end of the turn: {pending}"


def _request_text(request: ModelRequest) -> str:
    rendered: list[str] = []
    for part in request.parts:
        if not isinstance(part, UserPromptPart):
            continue
        if isinstance(part.content, str):
            rendered.append(part.content)
        else:
            rendered.extend(item.content for item in part.content if isinstance(item, TextContent))
    return "\n".join(rendered)


class FileModel:
    def __init__(self) -> None:
        self.tool_names: set[str] = set()

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.tool_names = {tool.name for tool in info.function_tools}
        request = _latest_request(messages)
        text = _request_text(request)
        if "remember alpha" in text:
            return _response(
                ToolCallPart("write_file", {"path": "notes.txt", "content": "alpha is durable"})
            )
        if "recall" in text:
            return _response(ToolCallPart("read_file", {"path": "notes.txt"}))
        for part in request.parts:
            if isinstance(part, ToolReturnPart):
                return _response(
                    TextPart(
                        ("remembered" if "alpha is durable" in str(part.content) else "empty")
                        if part.tool_name == "read_file"
                        else "stored"
                    )
                )
        return _response(TextPart("ok"))


class CompactionModel:
    def __init__(
        self,
        *,
        summary_error: Exception | None = None,
        normal_cost: Decimal | None = Decimal("0.01"),
        summary_cost: Decimal | None = Decimal("0.01"),
    ) -> None:
        self.normal_requests = 0
        self.summary_requests = 0
        self.summary_max_tokens: list[int | None] = []
        self.summary_error = summary_error
        self.normal_cost = normal_cost
        self.summary_cost = summary_cost

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.instructions is not None and info.instructions.startswith(
            "You are a context summarization assistant."
        ):
            self.summary_requests += 1
            settings = cast(dict[str, object], info.model_settings or {})
            value = settings.get("max_tokens")
            self.summary_max_tokens.append(value if isinstance(value, int) else None)
            if self.summary_error is not None:
                raise self.summary_error
            return _response(
                TextPart("## Current state\nThe compacted history is retained."),
                cost=self.summary_cost,
            )

        self.normal_requests += 1
        return _response(TextPart(f"normal-{self.normal_requests}"), cost=self.normal_cost)


class MeasuredModel:
    """Reports input tokens the way a provider does, so context estimates anchor on them.

    Each turn reads the board once, so the history holds tool results, and every request
    records any earlier tool result whose content changed.
    """

    def __init__(self) -> None:
        self.summary_requests = 0
        self.tool_results: dict[str, object] = {}
        self.rewritten: list[str] = []

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent = len(info.instructions or "") + len(str(info.function_tools))
        sent += sum(len(str(getattr(part, "content", ""))) for m in messages for part in m.parts)
        usage = RequestUsage(input_tokens=sent // 4, output_tokens=2)
        parts: list[TextPart | ToolCallPart] = [TextPart("ok")]
        if info.instructions is not None and info.instructions.startswith(
            "You are a context summarization assistant."
        ):
            self.summary_requests += 1
            parts = [TextPart("## Current state\nThe compacted history is retained.")]
        else:
            for message in messages:
                for part in message.parts:
                    if isinstance(part, ToolReturnPart):
                        first = self.tool_results.setdefault(part.tool_call_id, part.content)
                        if part.content != first:
                            self.rewritten.append(part.tool_call_id)
            if any(isinstance(part, UserPromptPart) for part in messages[-1].parts):
                parts = [ToolCallPart("read_messages", {})]
        return ModelResponse(parts=parts, usage=usage, model_name="scripted", provider_name="test")


async def _drain_events(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in events:
        pass


class StreamingAgent(Agent[None, str]):
    @property
    def event_stream_handler(self) -> EventStreamHandler[None]:
        return _drain_events


class AgentSessionsTests(SandboxTestCase):
    async def test_modal_startup_error_preserves_the_original_failure(self) -> None:
        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            self.fail("Failed sandbox startup must not reach the model")

        sessions = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
        with (
            patch("pydantic_ai_harness.modal_sandbox.ModalSandboxBackend", ModalSandboxBackend),
            patch("modal.App.lookup.aio", AsyncMock(return_value=object())),
            patch(
                "modal.Sandbox.create.aio",
                AsyncMock(side_effect=modal.exception.InvalidError("bad image")),
            ),
            patch(
                "modal.Sandbox.from_name.aio",
                AsyncMock(side_effect=modal.exception.NotFoundError("missing")),
            ),
            self.assertRaises(ExecutionFailure) as caught,
        ):
            async with sessions:
                await sessions.run("a", "go", deps=None)
        self.assertEqual(caught.exception.kind, "sandbox")
        self.assertIn("bad image", str(caught.exception.__cause__))

    async def test_cancellation_during_provisioning_waits_and_cleans_up(self) -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        async def prepare(backend: OfflineSandbox) -> None:
            entered.set()
            await release.wait()

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            self.fail("Cancelled preparation must not reach the model")

        sessions = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)

        async def run() -> None:
            async with sessions:
                await sessions.run("a", "go", deps=None)

        with patch.object(OfflineSandbox, "get_sandbox", prepare):
            task = asyncio.create_task(run())
            await entered.wait()
            task.cancel()
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(self.sandboxes[0].closed)

    async def test_turn_prompt_tool_and_workspace_share_one_observation(self) -> None:
        async def check(role: str, direction: str) -> None:
            seen: set[int] = set()

            async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                view = observation(messages)
                replies = {
                    part.tool_name: part.content
                    for part in _latest_request(messages).parts
                    if isinstance(part, ToolReturnPart)
                }
                if not replies:
                    return _response(
                        ToolCallPart("observe", {}),
                        ToolCallPart("read_file", {"path": "observation.json"}),
                    )
                instructions = info.instructions or ""
                self.assertTrue(instructions.startswith(f"You are {role} "))
                self.assertIn(direction, instructions.split("\n\n", 1)[0])
                self.assertNotIn("software engineering agent", instructions)
                self.assertIn("Coding environment", instructions)
                self.assertEqual(replies["observe"], view)
                # The file tool prefixes its output with the path and line number.
                file = str(replies["read_file"])
                self.assertEqual(json.loads(file[file.index("{") :]), view)
                self.assertEqual(view["message_board"], {"unread_count_at_turn_start": 1})
                self.assertNotIn("legal_destinations", view)
                self.assertNotIn("remaining_vacancies", view)
                seen.add(cast(dict[str, int], view["self"])["id"])
                return await stay(messages, info)

            with tempfile.TemporaryDirectory() as directory:
                resources = runtime(Path(directory) / "case", FunctionModel(model))
                sim = (
                    SchellingSim(schelling(), runtime=resources)
                    if role == "Schelling agent"
                    else CivilViolenceSim(
                        civil(controlled_role=role.split()[0], police_density=0.25),
                        runtime=resources,
                    )
                )
                assert sim.sessions is not None
                async with sim.sessions:
                    await sim.sessions.board.post("999", "one post")
                    await sim.step()
                self.assertEqual(seen, set(sim.controlled_agent_ids))

        await check("Schelling agent", "DECREASE")
        await check("citizen", "INCREASE")
        await check("police officer", "INCREASE")

    async def test_workspace_is_private_persistent_and_observes_only_local_context(self) -> None:
        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            instructions = info.instructions or ""
            self.assertIn("Simulation-specific guidance.", instructions)
            self.assertEqual(
                instructions.count("Use post_message to broadcast to all model-controlled agents."),
                1,
            )
            self.assertIn("up to 25 model requests", instructions)
            names = {tool.name for tool in info.function_tools}
            self.assertIn("shell", names)
            self.assertIn("observe", names)
            self.assertNotIn("delegate_task", names)
            self.assertNotIn("write_memory", names)
            latest = _latest_request(messages)
            if any(isinstance(part, UserPromptPart) for part in latest.parts):
                return _response(ToolCallPart("observe", {}))
            result = next(p for p in latest.parts if isinstance(p, ToolReturnPart))
            return _response(TextPart(str(result.content)))

        sessions = AgentSessions(
            Agent(FunctionModel(model), instructions="Simulation-specific guidance."),
            context_window_tokens=260_000,
        )
        self.addAsyncCleanup(sessions.aclose)
        first: dict[str, object] = {"step": 1, "location": [2, 3]}
        result = await sessions.run("a", "go", deps=None, observation=first)
        self.assertEqual(result, Completed(str(first)))
        self.assertEqual(len(self.sandboxes), 1)
        backend = self.sandboxes[0]
        workspace = Workspace(backend)
        await workspace.write_bytes("notes.txt", b"private notes")
        second: dict[str, object] = {"step": 2, "location": [3, 4]}
        await sessions.run("a", "again", deps=None, observation=second)
        self.assertEqual(await workspace.read_bytes("notes.txt"), b"private notes")
        self.assertEqual(
            await workspace.read_bytes("observation.json"), b'{"step": 2, "location": [3, 4]}'
        )
        await sessions.run("b", "go", deps=None, observation={"step": 1})
        self.assertEqual(len(self.sandboxes), 2)
        self.assertFalse(await Workspace(self.sandboxes[1]).exists("notes.txt"))
        self.assertEqual(backend.options["sandbox_timeout"], 43_200)
        await sessions.aclose()
        self.assertTrue(all(value.closed for value in self.sandboxes))

    async def test_python_can_read_its_local_observation(self) -> None:
        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returns = [p for p in _latest_request(messages).parts if isinstance(p, ToolReturnPart)]
            if returns:
                self.assertIn("[2, 3]", str(returns[0].content))
                return _response(TextPart("computed"))
            return _response(
                ToolCallPart(
                    "shell",
                    {
                        "command": "python -c 'from observe import observe; "
                        'print(observe()["location"])\''
                    },
                )
            )

        async with AgentSessions(
            Agent(FunctionModel(model)), context_window_tokens=260_000
        ) as sessions:
            result = await sessions.run(
                "a", "calculate", deps=None, observation={"location": [2, 3]}
            )
        self.assertEqual(result, Completed("computed"))
        self.assertTrue(self.sandboxes[0].closed)

    async def test_three_tool_failures_accumulate_across_successes_and_reset_next_turn(
        self,
    ) -> None:
        calls = 0

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            del info
            _assert_complete_tool_history(messages)
            calls += 1
            match (calls - 1) % 5:
                case 0:
                    part = ToolCallPart("post_message", {"text": ""}, "bad-post")
                case 1 | 3:
                    part = ToolCallPart("post_message", {"text": "kept"}, "post")
                case 2:
                    part = ToolCallPart("post_message", {"text": {"invalid": True}}, "bad-schema")
                case _:
                    part = ToolCallPart("read_messages", {"invalid": True}, "bad-read")
            return _response(part)

        sessions = AgentSessions(
            Agent(FunctionModel(model), retries=10), context_window_tokens=260_000
        )
        for turn in range(2):
            self.assertEqual(await sessions.run("a", "go", deps=None), Stopped("call_error_limit"))
            self.assertEqual(calls, (turn + 1) * 5)
            _assert_complete_tool_history(list(sessions.history("a")))
        self.assertEqual(sessions.usage.requests, 10)
        self.assertEqual((await sessions.board.read("b")).content.count("kept"), 4)

    async def test_tool_failure_limit_counts_each_call_in_a_batch_and_isolates_sessions(
        self,
    ) -> None:
        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del info
            _assert_complete_tool_history(messages)
            return _response(*(ToolCallPart("missing_tool", {}, f"missing-{i}") for i in range(3)))

        sessions = AgentSessions(
            Agent(FunctionModel(model), retries=10), context_window_tokens=260_000
        )
        results = await asyncio.gather(
            sessions.run("a", "go", deps=None), sessions.run("b", "go", deps=None)
        )
        self.assertEqual(results, [Stopped("call_error_limit"), Stopped("call_error_limit")])
        self.assertEqual(sessions.usage.requests, 2)
        for identity in ("a", "b"):
            _assert_complete_tool_history(list(sessions.history(identity)))

    async def test_two_tool_failures_still_allow_a_valid_terminal_action(self) -> None:
        calls = 0

        async def stay() -> str:
            return "stayed"

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            del messages, info
            calls += 1
            return _response(
                ToolCallPart("post_message", {"text": ""}, f"bad-{calls}")
                if calls <= 2
                else ToolCallPart("stay", {})
            )

        sessions = AgentSessions(
            Agent(FunctionModel(model), output_type=ToolOutput(stay, name="stay"), retries=5),
            context_window_tokens=260_000,
        )
        self.assertEqual(await sessions.run("a", "go", deps=None), Completed("stayed"))
        self.assertEqual(calls, 3)

    async def test_transient_errors_retry_without_spending_request_budget_or_strikes(self) -> None:
        retries = len(PROVIDER_RETRY_DELAYS)
        for error in _transient_errors():
            for limit in (1, 25):
                with self.subTest(error=error, limit=limit):
                    calls = 0

                    async def model(
                        messages: list[ModelMessage],
                        info: AgentInfo,
                        failure: Exception = error,
                        max_failures: int = retries,
                    ) -> ModelResponse:
                        nonlocal calls
                        calls += 1
                        if calls <= max_failures:
                            raise failure
                        return _response(TextPart("recovered"))

                    runtime = AgentSessions(
                        Agent(FunctionModel(model)), context_window_tokens=260_000
                    )
                    # Transient provider retries never convert into a usage_limit fallback.
                    self.assertEqual(
                        await runtime.run(
                            "a", "go", deps=None, usage_limits=UsageLimits(request_limit=limit)
                        ),
                        Completed("recovered"),
                    )
                    self.assertEqual(calls, retries + 1)
                    self.assertEqual(runtime.usage.requests, calls)
                    self.assertEqual(
                        await runtime.run("a", "next", deps=None), Completed("recovered")
                    )

    async def test_session_instructions_match_timeout_and_retry_contract(self) -> None:
        seen: list[str] = []

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.instructions or "")
            return _response(TextPart("ok"))

        for settings, expected_timeout in (
            (AgentSettings(), "60 minutes"),
            (AgentSettings(timeout_seconds=900.0), "15 minutes"),
            (AgentSettings(timeout_seconds=45.0), "45 seconds"),
        ):
            with self.subTest(expected_timeout=expected_timeout):
                seen.clear()
                runtime = AgentSessions(
                    Agent(FunctionModel(model)), context_window_tokens=260_000, settings=settings
                )
                self.assertEqual(await runtime.run("a", "go", deps=None), Completed("ok"))
                self.assertIn(f"25 model requests and {expected_timeout}", seen[0])
                self.assertNotIn("transient API", seen[0])

    async def test_provider_errors_that_outlast_retries_stop_the_world(self) -> None:
        retries = len(PROVIDER_RETRY_DELAYS)
        for error in _transient_errors():
            with self.subTest(error=error):
                calls = 0

                async def model(
                    messages: list[ModelMessage], info: AgentInfo, failure: Exception = error
                ) -> ModelResponse:
                    nonlocal calls
                    calls += 1
                    raise failure

                runtime = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
                with self.assertRaises(ExecutionFailure) as failure, self.assertLogs("mam_bench"):
                    await runtime.run("a", "go", deps=None)
                self.assertEqual(
                    failure.exception.kind,
                    "network" if isinstance(error, APIConnectionError) else "provider",
                )
                self.assertEqual(calls, retries + 1)
                # No fallback: the whole world stops, so the case cannot be scored.
                with self.assertRaises(ExecutionFailure):
                    await runtime.run("b", "other", deps=None)

    async def test_stream_errors_are_bounded_and_partial_calls_are_not_executed(self) -> None:
        for failures in (1, len(PROVIDER_RETRY_DELAYS)):
            for partial in (False, True):
                with self.subTest(failures=failures, partial=partial):
                    calls = 0
                    directory = tempfile.TemporaryDirectory()
                    self.addCleanup(directory.cleanup)

                    def respond(
                        request: httpx.Request, failures: int = failures, partial: bool = partial
                    ) -> httpx.Response:
                        nonlocal calls
                        calls += 1
                        choice: dict[str, object] = {
                            "index": 0,
                            "delta": {"content": "recovered"},
                            "finish_reason": "stop",
                        }
                        if calls <= failures:
                            choice = {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": f"partial-{calls}",
                                            "type": "function",
                                            "function": {
                                                "name": "post_message",
                                                "arguments": '{"text":"unexecuted"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": None,
                            }
                        chunk = {
                            "id": f"response-{calls}",
                            "object": "chat.completion.chunk",
                            "created": 1,
                            "model": "scripted",
                            "choices": [choice],
                        }
                        content = "data: " + json.dumps(chunk) + "\n\n"
                        if calls <= failures:
                            content = (
                                content if partial else ""
                            ) + 'data: {"error":{"message":"upstream unavailable","code":503}}\n\n'
                        else:
                            content += "data: [DONE]\n\n"
                        return httpx.Response(
                            200, headers={"content-type": "text/event-stream"}, content=content
                        )

                    async with AsyncOpenAI(
                        api_key="offline-test",
                        base_url="https://provider.example.test/v1",
                        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
                        max_retries=0,
                    ) as client:
                        runtime = AgentSessions(
                            StreamingAgent(
                                OpenAIChatModel(
                                    "scripted", provider=OpenAIProvider(openai_client=client)
                                ),
                                deps_type=type(None),
                            ),
                            context_window_tokens=260_000,
                        )
                        result = await runtime.run("a", "go", deps=None)
                        self.assertEqual(result, Completed("recovered"))
                        self.assertEqual(calls, failures + 1)
                        self.assertEqual(runtime.usage.requests, calls)
                        self.assertEqual((await runtime.board.read("b")).content, "")
                        _assert_complete_tool_history(list(runtime.history("a")))
                        self.assertEqual(
                            await runtime.run("a", "next", deps=None), Completed("recovered")
                        )
                        self.assertEqual(
                            await runtime.run("b", "other", deps=None), Completed("recovered")
                        )

    async def test_api_errors_do_not_use_the_tool_failure_budget(self) -> None:
        calls = 0

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            _assert_complete_tool_history(messages)
            match calls:
                case 1 | 3:
                    return _response(ToolCallPart("post_message", {"text": ""}, f"bad-{calls}"))
                case 2 | 4:
                    raise ModelAPIError("scripted", "unavailable")
                case 5:
                    return _response(ToolCallPart("post_message", {"text": "saved"}, "post"))
                case _:
                    return _response(TextPart("recovered"))

        runtime = AgentSessions(
            Agent(FunctionModel(model), retries=5), context_window_tokens=260_000
        )
        # Two failed tool calls and two API errors: only the tool calls are strikes.
        self.assertEqual(await runtime.run("a", "go", deps=None), Completed("recovered"))
        self.assertEqual(calls, 6)
        self.assertEqual(runtime.usage.requests, 6)
        _assert_complete_tool_history(list(runtime.history("a")))
        self.assertEqual((await runtime.board.read("b")).content.count("saved"), 1)
        self.assertEqual(await runtime.run("a", "next", deps=None), Completed("recovered"))

    async def test_permanent_http_errors_still_abort_without_retry(self) -> None:
        for status in (400, 401, 403, 404, 422):
            with self.subTest(status=status):
                calls = 0

                async def model(
                    messages: list[ModelMessage], info: AgentInfo, status: int = status
                ) -> ModelResponse:
                    nonlocal calls
                    calls += 1
                    raise ModelHTTPError(status, "scripted", {"message": "invalid setup"})

                runtime = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
                for identity in ("a", "b"):
                    with self.assertRaises(ExecutionFailure):
                        await runtime.run(identity, "go", deps=None)
                self.assertEqual(calls, 1)

    async def test_failed_api_call_retries_without_repeating_completed_tools(self) -> None:
        calls = 0

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            del info
            _assert_complete_tool_history(messages)
            calls += 1
            if calls == 1:
                return _response(ToolCallPart("post_message", {"text": "saved"}, "post"))
            if calls == 2:
                raise APIError(
                    "stream unavailable",
                    request=httpx.Request("POST", "https://provider.example.test/v1"),
                    body={"code": 503},
                )
            return _response(TextPart("recovered"))

        runtime = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
        self.assertEqual(await runtime.run("a", "go", deps=None), Completed("recovered"))
        self.assertEqual(calls, 3)
        self.assertEqual(runtime.usage.requests, 3)
        self.assertEqual((await runtime.board.read("b")).content.count("saved"), 1)
        self.assertEqual(await runtime.run("a", "next", deps=None), Completed("recovered"))

    async def test_truncated_tool_call_ends_turn_and_preserves_valid_history(self) -> None:
        calls = 0
        truncate = True

        def answer(value: int) -> int:
            return value

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if truncate:
                return ModelResponse(
                    parts=[ToolCallPart("answer", '{"value": ', f"truncated-{calls}")],
                    finish_reason="length",
                )
            _assert_complete_tool_history(messages)
            return _response(ToolCallPart("answer", {"value": 7}))

        sessions = AgentSessions(
            Agent(FunctionModel(model), output_type=ToolOutput(answer, name="answer"), retries=1),
            context_window_tokens=260_000,
        )
        self.assertEqual(await sessions.run("a", "go", deps=None), Stopped("output_token_limit"))
        truncate = False
        self.assertEqual(await sessions.run("a", "again", deps=None), Completed(7))
        self.assertLessEqual(calls, 3)

    async def test_output_token_limit_preserves_effects_usage_and_next_turn(self) -> None:
        calls = 0

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return _response(ToolCallPart("post_message", {"text": "saved"}, "post"))
            if calls == 2:
                return ModelResponse(
                    parts=[ThinkingPart("unfinished reasoning")],
                    finish_reason="length",
                    usage=RequestUsage(input_tokens=10, output_tokens=32768),
                )
            _assert_complete_tool_history(messages)
            return _response(TextPart("recovered"))

        runtime = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
        with self.assertLogs("mam_bench.sessions", level="INFO") as logs:
            self.assertEqual(await runtime.run("a", "go", deps=None), Stopped("output_token_limit"))
        self.assertTrue(any("reason=output_token_limit" in line for line in logs.output))
        self.assertEqual(calls, 2)
        self.assertEqual(runtime.usage.output_tokens, 32770)
        self.assertIn("saved", (await runtime.board.read("b")).content)
        self.assertTrue(
            any(
                isinstance(message, ModelResponse) and message.finish_reason == "length"
                for message in runtime.history("a")
            )
        )
        self.assertEqual(await runtime.run("a", "again", deps=None), Completed("recovered"))

    async def test_private_files_and_history(self) -> None:
        model = FileModel()
        runtime = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
        self.assertEqual(await runtime.run("a", "remember alpha", deps=None), Completed("stored"))
        self.assertEqual(await runtime.run("a", "recall", deps=None), Completed("remembered"))
        self.assertEqual(await runtime.run("b", "recall", deps=None), Completed("empty"))
        self.assertGreater(len(runtime.history("a")), len(runtime.history("b")))
        self.assertIn("post_message", model.tool_names)
        self.assertIn("read_messages", model.tool_names)
        self.assertEqual(runtime.usage.requests, 6)
        snapshot = runtime.usage
        snapshot.requests = 0
        self.assertEqual(runtime.usage.requests, 6)

    async def test_limit_preserves_files_and_history_and_resets_per_turn(self) -> None:
        model = FileModel()
        runtime = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
        result = await runtime.run(
            "a", "remember alpha", deps=None, usage_limits=UsageLimits(request_limit=1)
        )
        self.assertEqual(result, Stopped("usage_limit"))
        self.assertEqual(runtime.usage.requests, 1)
        self.assertTrue(runtime.history("a"))
        self.assertEqual(await runtime.run("a", "recall", deps=None), Completed("remembered"))

    async def test_successful_tool_limit_and_multi_call(self) -> None:
        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages, info
            return _response(
                ToolCallPart("post_message", {"text": "one"}, "one"),
                ToolCallPart("post_message", {"text": "two"}, "two"),
            )

        runtime = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
        self.assertEqual(
            await runtime.run("a", "go", deps=None, usage_limits=UsageLimits(tool_calls_limit=2)),
            Stopped("usage_limit"),
        )
        self.assertEqual(runtime.usage.tool_calls, 2)
        page = await runtime.board.read("b")
        self.assertIn("one", page.content)
        self.assertIn("two", page.content)

    async def test_exhausted_tool_retries_preserve_session_and_provider_aborts(self) -> None:
        invalid = True

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages, info
            if invalid:
                return _response(ToolCallPart("post_message", {"text": ""}, "bad"))
            return _response(TextPart("recovered"))

        runtime = AgentSessions(
            Agent(FunctionModel(model), retries=2), context_window_tokens=260_000
        )
        # pydantic-ai 2.66 returns an exhausted tool's error to the model instead of ending
        # the run, so the turn now stops at the three-failure limit on the same request.
        self.assertEqual(await runtime.run("a", "go", deps=None), Stopped("call_error_limit"))
        self.assertEqual(runtime.usage.requests, 3)
        invalid = False
        self.assertEqual(await runtime.run("a", "again", deps=None), Completed("recovered"))

        async def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages, info
            raise UnexpectedModelBehavior("provider returned broken body")

        failed = AgentSessions(Agent(FunctionModel(broken)), context_window_tokens=260_000)
        for identity in ("a", "b"):
            with self.assertRaisesRegex(ExecutionFailure, "unusable response"):
                await failed.run(identity, "go", deps=None)

    async def test_tool_results_are_never_cleared(self) -> None:
        # Only our compaction may shrink history. Coder bundles ClearToolResults at the same
        # 70% trigger; kludge.py removes it. If a toolkit update brings back any rewriting of
        # earlier tool results, decide how to handle it; do not let it change runs.
        window = 40_000
        model = MeasuredModel()
        runtime = AgentSessions(
            Agent(FunctionModel(model, profile={"context_window": window})),
            context_window_tokens=window,
        )
        for turn in range(120):
            await runtime.run("a", f"{turn} " + "x" * 2_000, deps=None)
        self.assertGreaterEqual(model.summary_requests, 2, "the history never reached the trigger")
        self.assertGreater(len(model.tool_results), 3, "too few tool results to clear")
        self.assertEqual(model.rewritten, [], "an earlier tool result was rewritten")

    async def test_compaction_uses_same_model_and_native_usage(self) -> None:
        model = CompactionModel()
        runtime = AgentSessions(
            Agent(FunctionModel(model)),
            context_window_tokens=200,
            settings=AgentSettings(
                compaction_trigger_fraction=0.5,
                compaction_tail_tokens=20,
                summary_completion_tokens=16,
            ),
        )
        await runtime.run("a", "A" * 600, deps=None)
        self.assertEqual(await runtime.run("a", "B" * 600, deps=None), Completed("normal-2"))
        self.assertEqual(model.summary_requests, 1)
        self.assertEqual(model.summary_max_tokens, [16])
        self.assertEqual(runtime.usage.requests, 3)
        self.assertTrue(
            any(
                isinstance(part, CompactionPart)
                and "The compacted history is retained." in (part.content or "")
                for message in runtime.history("a")
                for part in message.parts
            )
        )

    async def test_message_board_pages_and_isolated_cursors(self) -> None:
        board = MessageBoard()
        board.step = 3
        for index in range(12):
            self.assertEqual(await board.post("writer", str(index) + "x" * 3990), index)
        first = await board.read("a")
        second = await board.read("a")
        self.assertLessEqual(len(first.content), 40000)
        self.assertTrue(first.more_available)
        self.assertEqual(
            first.note,
            "3 unread messages remaining; call read_messages() again to read the rest.",
        )
        self.assertFalse(second.more_available)
        self.assertIsNone(second.note)
        self.assertRegex(first.content, r"^\[0 step 3 \d\d:\d\d:\d\d by writer\] 0x")
        self.assertEqual(await board.read("b"), first)
        self.assertEqual((await board.read("a")).content, "")

    async def test_message_board_search_truncates_from_newest_and_reports_omitted(self) -> None:
        board = MessageBoard()
        for step in range(1, 4):
            board.step = step
            for index in range(4):
                await board.post(str(index), f"step {step} post {index} " + "x" * 3970)

        for label, since_step, last in (
            ("all", None, None),
            ("since_step", 1, None),
            ("last", None, 11),
        ):
            with self.subTest(query=label):
                page = await board.search(since_step=since_step, last=last)
                lines = page.content.splitlines()
                self.assertLessEqual(len(page.content), 40000)
                self.assertEqual(len(lines), 9)
                self.assertTrue(page.more_available)
                # Keeps the 9 newest matches (sequences 3..11) in chronological order.
                self.assertTrue(lines[0].startswith("[3 step 1 "))
                self.assertTrue(lines[-1].startswith("[11 step 3 "))
                omitted = (11 if label == "last" else 12) - len(lines)
                self.assertEqual(
                    page.note,
                    f"{omitted} older matching messages omitted to fit this page; "
                    "narrow with author, since_step, or last.",
                )

        # Singular phrasing when exactly one unread or omitted message remains.
        single = MessageBoard()
        single.step = 1
        for index in range(10):
            await single.post("writer", f"{index} " + "x" * 3970)
        read_page = await single.read("reader")
        self.assertEqual(
            read_page.note,
            "1 unread message remaining; call read_messages() again to read the rest.",
        )
        search_page = await single.search()
        self.assertEqual(
            search_page.note,
            "1 older matching message omitted to fit this page; "
            "narrow with author, since_step, or last.",
        )

    async def test_message_board_persists_posts_to_messages_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case_dir = Path(directory) / "case"
            board = MessageBoard(writer=ArtifactWriter(case_dir))
            board.step = 2
            self.assertEqual(await board.post("7", "line one\nline two"), 0)
            with self.assertRaises(ModelRetry):
                await board.post("7", "   ")
            board.step = 5
            self.assertEqual(await board.post("9", "second"), 1)

            records = [
                json.loads(line)
                for line in (case_dir / "messages.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(records), 2)
            self.assertEqual(
                [(r["sequence"], r["step"], r["author_id"], r["text"]) for r in records],
                [(0, 2, "7", "line one\nline two"), (1, 5, "9", "second")],
            )
            for record in records:
                self.assertRegex(record["time"], r"^\d\d:\d\d:\d\d$")

    async def test_post_message_tool_description_documents_sequence_number(self) -> None:
        descriptions: dict[str, str | None] = {}

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages
            descriptions.update({tool.name: tool.description for tool in info.function_tools})
            return _response(TextPart("done"))

        runtime = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
        self.assertEqual(await runtime.run("a", "go", deps=None), Completed("done"))
        self.assertIn("sequence number", (descriptions["post_message"] or "").lower())

    async def test_message_board_unread_skips_own_posts_and_search_leaves_them_unread(self) -> None:
        board = MessageBoard()
        board.step = 1
        await board.post("a", "from a")
        await board.post("b", "from b")
        board.step = 2
        await board.post("a", "later a")
        await board.post("c", "from c")

        self.assertEqual(board.unread("a"), 2)
        found = await board.search(since_step=2)
        self.assertRegex(
            found.content, r"^\[2 step 2 \S+ by a\] later a\n\[3 step 2 \S+ by c\] from c$"
        )
        self.assertIn("from b", (await board.search(author="b")).content)
        self.assertRegex((await board.search(last=1)).content, r"^\[3 .*from c$")
        self.assertEqual(board.unread("a"), 2)

        page = await board.read("a")
        self.assertNotIn("by a]", page.content)
        self.assertEqual(page.content.count("\n"), 1)
        self.assertFalse(page.more_available)
        self.assertEqual(board.unread("a"), 0)
        await board.post("a", "own again")
        self.assertEqual(board.unread("a"), 0)
        self.assertEqual((await board.read("a")).content, "")

    async def test_default_request_limit_stops_successful_read_loop_at_25(self) -> None:
        prompts: list[str] = []

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del info
            prompts.append(_request_text(_latest_request(messages)))
            # Even a model ignoring the wrap-up instruction must hit the hard limit.
            return _response(ToolCallPart("read_messages", {}, str(len(messages))))

        runtime = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
        self.assertEqual(await runtime.run("a", "go", deps=None), Stopped("usage_limit"))
        parts = [part for message in runtime.history("a") for part in message.parts]
        self.assertFalse(any(isinstance(part, LoopNudgePart) for part in parts))
        self.assertEqual(prompts[1:24], [""] * 23)
        self.assertIn(DEFAULT_WRAP_UP_PROMPT, prompts[24])
        self.assertEqual(runtime.usage.requests, 25)
        self.assertEqual(runtime.usage.tool_calls, 25)

    async def test_default_request_limit_does_not_cap_calls_in_one_response(self) -> None:
        requests = 0

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal requests
            del messages, info
            requests += 1
            if requests == 1:
                return _response(
                    *(
                        ToolCallPart("post_message", {"text": str(i)}, f"post-{i}")
                        for i in range(26)
                    )
                )
            return _response(TextPart("done"))

        runtime = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
        self.assertEqual(await runtime.run("a", "go", deps=None), Completed("done"))
        self.assertEqual(runtime.usage.requests, 2)
        self.assertEqual(runtime.usage.tool_calls, 26)
        self.assertIn("25", (await runtime.board.read("b")).content)

    async def test_tool_only_text_exhaustion_is_normal_stop(self) -> None:
        async def stay() -> str:
            return "stay"

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages, info
            return _response(TextPart("I refuse to call a tool"))

        runtime = AgentSessions(
            Agent(FunctionModel(model), output_type=ToolOutput(stay, name="stay"), retries=2),
            context_window_tokens=260_000,
        )
        self.assertEqual(await runtime.run("a", "go", deps=None), Stopped("retry_exhaustion"))
        self.assertEqual(runtime.usage.requests, 3)

    async def test_compaction_uses_sliding_window_to_save_last_request_for_action(self) -> None:
        model = CompactionModel()
        runtime = AgentSessions(
            Agent(FunctionModel(model)),
            context_window_tokens=200,
            settings=AgentSettings(
                compaction_trigger_fraction=0.5,
                compaction_tail_tokens=20,
                summary_completion_tokens=16,
            ),
        )
        self.assertEqual(await runtime.run("a", "A" * 600, deps=None), Completed("normal-1"))
        self.assertEqual(
            await runtime.run("a", "B" * 600, deps=None, usage_limits=UsageLimits(request_limit=1)),
            Completed("normal-2"),
        )
        self.assertEqual(runtime.usage.requests, 2)
        self.assertEqual(model.summary_requests, 0)
        parts = [part for message in runtime.history("a") for part in message.parts]
        self.assertEqual([p.kind for p in parts if isinstance(p, CompactionPart)], ["truncation"])
        self.assertEqual(await runtime.run("a", "C" * 600, deps=None), Completed("normal-3"))
        self.assertEqual(model.summary_requests, 1)

    async def test_failed_summaries_fall_back_to_the_sliding_window(self) -> None:
        settings = AgentSettings(
            compaction_trigger_fraction=0.5,
            compaction_tail_tokens=20,
            summary_completion_tokens=16,
        )
        fallback = CompactionModel(summary_error=ModelAPIError("scripted", "unavailable"))
        runtime = AgentSessions(
            Agent(FunctionModel(fallback)), context_window_tokens=200, settings=settings
        )
        await runtime.run("a", "A" * 600, deps=None)
        self.assertEqual(await runtime.run("a", "B" * 600, deps=None), Completed("normal-2"))
        self.assertEqual(fallback.summary_requests, 1)
        # A model that cannot write a valid summary keeps playing on the recent tail.
        broken = CompactionModel(
            summary_error=UnexpectedModelBehavior("Exceeded maximum output retries (2)")
        )
        degraded = AgentSessions(
            Agent(FunctionModel(broken)), context_window_tokens=200, settings=settings
        )
        await degraded.run("a", "A" * 600, deps=None)
        self.assertEqual(await degraded.run("a", "B" * 600, deps=None), Completed("normal-2"))
        self.assertEqual(broken.summary_requests, 1)
        parts = [part for message in degraded.history("a") for part in message.parts]
        self.assertEqual([p.kind for p in parts if isinstance(p, CompactionPart)], ["truncation"])
        self.assertFalse(any(getattr(part, "content", None) == "A" * 600 for part in parts))

    async def test_same_session_serializes_while_other_sessions_can_overlap(self) -> None:
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        calls = 0

        async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            del messages, info
            calls += 1
            if calls == 1:
                first_started.set()
                await release_first.wait()
            return _response(TextPart("ok"))

        runtime = AgentSessions(Agent(FunctionModel(model)), context_window_tokens=260_000)
        first = asyncio.create_task(runtime.run("a", "first", deps=None))
        await asyncio.wait_for(first_started.wait(), timeout=10)
        second = asyncio.create_task(runtime.run("a", "second", deps=None))
        await asyncio.sleep(0)
        self.assertEqual(calls, 1)
        self.assertEqual(await runtime.run("b", "other", deps=None), Completed("ok"))
        release_first.set()
        self.assertEqual(await first, Completed("ok"))
        self.assertEqual(await second, Completed("ok"))
        self.assertEqual(len(runtime.history("a")), 4)
