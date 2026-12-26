"""Private agent sessions, workspaces, and bounded individual turns."""

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from time import monotonic
from types import TracebackType
from typing import cast

from anyio import Lock
from openai import APIConnectionError, APIError, APITimeoutError
from pydantic_ai import (
    Agent,
    ModelMessage,
    RunContext,
    RunUsage,
    UsageLimits,
    UserContent,
    capture_run_messages,
)
from pydantic_ai.agent import ModelRequestNode
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, CompactionThreshold
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult
from pydantic_ai.exceptions import (
    IncompleteToolCall,
    ModelAPIError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai.messages import (
    ERROR_OUTCOMES,
    AgentStreamEvent,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryInfo,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.settings import ModelSettings
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.workspaces import Workspace, WorkspaceError
from pydantic_ai_harness import (
    SlidingWindowCompaction,
    SummarizingCompaction,
    modal_sandbox,
)

from mam_bench.artifacts import ArtifactWriter
from mam_bench.communication import MessageBoard, MessagePage
from mam_bench.config import AgentSettings
from mam_bench.diagnostics import ExecutionFailure, failure_trace
from mam_bench.kludge import coder_without_tool_result_clearing, exclude_summary_from_parent_span
from mam_bench.sandboxes import new_workspace

logger = logging.getLogger(__name__)


async def stream_responses(
    _ctx: RunContext[object], _events: AsyncIterable[AgentStreamEvent]
) -> None:
    """Enable native streaming without adding a second recorder."""


# Waits before each session-level retry of a transient provider error, after the
# provider client's own retries. Exhausting them stops the world: a provider error
# never becomes a simulation fallback.
PROVIDER_RETRY_DELAYS = (15.0, 30.0, 60.0, 120.0, 240.0)
# Bound total transient provider retries across a single turn even when interspersed with successes.
MAX_TURN_PROVIDER_RETRIES = 25


# Retry feedback for a destination on the board that another agent holds or has claimed.
DESTINATION_TAKEN = "destination is occupied or already claimed this step; choose another"
# Retry feedback for an arrest target another officer claimed first in this step.
TARGET_CLAIMED = "target was already claimed by another officer this step; choose another"


class _CallErrorLimitReached(Exception):
    pass


class _CallErrors[DepsT](AbstractCapability[DepsT]):
    """Bound failed tool calls per turn; retry transient provider errors with backoff."""

    def __init__(self, history: Sequence[ModelMessage], usage_limits: UsageLimits) -> None:
        self._seen = self._tool_failures(history)
        self._usage_limits = usage_limits
        self._count = 0
        self._provider_retries = 0
        self._total_provider_retries = 0
        self._requests_before = 0

    @staticmethod
    def _tool_failures(messages: Sequence[ModelMessage]) -> set[tuple[datetime | None, str]]:
        # A taken destination or claimed target is a lost race, not a broken call. The
        # agent's own output-retry limit and the request allowance still bound it.
        return {
            (message.timestamp, part.tool_call_id)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
            and part.outcome in ERROR_OUTCOMES
            and DESTINATION_TAKEN not in str(part.content)
            and TARGET_CLAIMED not in str(part.content)
        }

    async def before_model_request(
        self, ctx: RunContext[DepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        # Settled tool batches retain all replies and accepted effects.
        failures = self._tool_failures(request_context.messages)
        self._count += len(failures - self._seen)
        self._seen.update(failures)
        if self._count >= 3:
            raise _CallErrorLimitReached
        self._requests_before = ctx.usage.requests
        return request_context

    async def after_model_request(
        self,
        ctx: RunContext[DepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        exclude_summary_from_parent_span(request_context)
        self._provider_retries = 0  # Backoff applies to consecutive failures only.
        return response

    async def on_node_run_error(
        self, ctx: RunContext[DepsT], *, node: AgentNode[DepsT], error: Exception
    ) -> NodeResult[DepsT]:
        # The node boundary also catches errors while consuming an open stream.
        if not isinstance(node, ModelRequestNode) or not isinstance(
            error, (APIError, ModelAPIError)
        ):
            raise error
        detail = error
        while isinstance(detail.__cause__, (APIError, ModelAPIError)):
            detail = detail.__cause__
        status = getattr(detail, "status_code", None)
        body = getattr(detail, "body", None)
        if status is None and isinstance(body, dict):
            status = cast(dict[str, object], body).get("code")
        if isinstance(status, int) and 400 <= status < 500 and status not in (408, 409, 429):
            raise error
        # Native streaming increments only after the stream opens; failed opens count too.
        if ctx.usage.requests == self._requests_before:
            ctx.usage.requests += 1
        if (
            self._provider_retries == len(PROVIDER_RETRY_DELAYS)
            or self._total_provider_retries >= MAX_TURN_PROVIDER_RETRIES
        ):
            raise error
        delay = PROVIDER_RETRY_DELAYS[self._provider_retries]
        self._provider_retries += 1
        self._total_provider_retries += 1
        # Keep usage.requests accurate without letting transient provider retries trip usage_limit.
        if self._usage_limits.request_limit is not None:
            self._usage_limits.request_limit += 1
        logger.warning(
            "request.failed session=%s retry=%d/%d wait_s=%.0f exception=%s status=%s "
            "error=%s body=%r",
            ctx.conversation_id,
            self._provider_retries,
            len(PROVIDER_RETRY_DELAYS),
            delay,
            type(error).__name__,
            status if isinstance(status, int) else None,
            error,
            cast(object, body),
        )
        parts: list[ToolReturnPart | RetryFeedbackPart] = []
        if ctx.messages and isinstance(last := ctx.messages[-1], ModelResponse):
            # Partial streamed tool calls were never executed. Pair them before retrying.
            parts.extend(
                ToolReturnPart(
                    tool_name=part.tool_name,
                    tool_call_id=part.tool_call_id,
                    content="Provider request failed; this tool call was not executed.",
                )
                for part in last.parts
                if isinstance(part, ToolCallPart)
            )
        parts.append(
            RetryFeedbackPart(
                content="Provider request failed. Try again.",
                retry=RetryInfo(cause="model_retry"),
            )
        )
        await asyncio.sleep(delay)
        return ModelRequestNode(ModelRequest(parts=parts))


@dataclass(frozen=True)
class Completed[T]:
    value: T


@dataclass(frozen=True)
class Stopped:
    reason: str


@dataclass
class _SessionState:
    history: list[ModelMessage] = field(default_factory=lambda: list[ModelMessage]())
    lock: Lock = field(default_factory=Lock)
    workspace: modal_sandbox.ModalSandboxBackend | None = None
    preparation: asyncio.Task[None] | None = None


class AgentSessions[AgentDepsT, OutputDataT]:
    """Share one model and message board across private histories and sandboxes."""

    INSTRUCTIONS = """
Turn limits and retries

Respond with tool calls. You have up to 25 model requests and {timeout}
per turn. Wait for any results you need before submitting your action.
An accepted action ends your turn and cannot be changed. Other calls in
the same response still run. You see their results on your next turn.

A counted failure is a tool call that fails or asks you to retry, including
a call with invalid arguments. Your role's action rules list the exceptions.
A rejected action reserves nothing. You may retry within the turn limits.

You start each turn with zero counted failures. Each call counts separately,
even in one response. Successful calls do not reset the count. On the third
counted failure, the calls in that response finish and your turn ends.
You get no further attempt that turn. Any accepted action stands.

Coding environment

You start in /workspace, your private working directory for this case.
At the start of the case it contains two files.

- observation.json holds your turn-start observation. The simulation
  replaces it at the start of each turn.
- observe.py lets you read that file in Python.

The sandbox includes Python 3.14.2, NumPy 2.5.2, Git 2.39.5 and
ripgrep 13.0.0 (rg).

Use list_files to see your files, read_file to inspect them, write_file
or edit_file to save work, and shell to run commands.
You can load the snapshot in Python with this code.

    from observe import observe
    snapshot = observe()

Save notes, scripts, and results in separate files under /workspace.
They persist across your turns in this case. Leave the two supplied
files unchanged.

Observations and communication

The observe() tool returns your turn-start observation. Other agents act
concurrently. Posts can arrive during your turn even though the board
in your observation stays fixed.

Use post_message to broadcast to all model-controlled agents. Posts include
the author's ID, step, and UTC time.
message_board.unread_count_at_turn_start counts unread posts from other
agents when your turn began. read_messages returns the next page and marks
it read. search_messages searches past posts without changing read status.
""".strip()

    def _instructions(self) -> str:
        seconds = self._settings.timeout_seconds
        timeout = f"{int(seconds // 60)} minutes" if seconds % 60 == 0 else f"{seconds:g} seconds"
        return self.INSTRUCTIONS.format(timeout=timeout)

    def __init__(
        self,
        agent: Agent[AgentDepsT, OutputDataT],
        *,
        context_window_tokens: int,
        settings: AgentSettings | None = None,
        writer: ArtifactWriter | None = None,
    ) -> None:
        self._agent = agent
        self._settings = settings or AgentSettings()
        self._context_window_tokens = context_window_tokens
        self._states: dict[str, _SessionState] = {}
        self._closed = False
        self._failure: BaseException | None = None
        self._usage = RunUsage()
        self.board = MessageBoard(writer=writer)

    async def __aenter__(self) -> AgentSessions[AgentDepsT, OutputDataT]:
        self._check_active()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        cleanup = asyncio.create_task(self.aclose())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise
        except Exception:
            if exc is None:
                raise
            logger.exception("sandbox.cleanup_failed while unwinding failed case")

    async def aclose(self) -> None:
        """Finish provisioning, then destroy every sandbox owned by this case."""
        self._closed = True

        async def close(state: _SessionState) -> None:
            if state.preparation is not None:
                # Creation is shielded from turn cancellation, so retain its eventual ref.
                await asyncio.gather(state.preparation, return_exceptions=True)
            if state.workspace is not None and (ref := state.workspace.ref) is not None:
                await modal_sandbox.ModalSandbox().destroy(ref)
                state.workspace = None

        results = await asyncio.gather(
            *(close(s) for s in self._states.values()), return_exceptions=True
        )
        failures = [r for r in results if isinstance(r, BaseException)]
        if failures:
            raise ExecutionFailure(
                "sandbox_cleanup", "could not terminate all case sandboxes"
            ) from failures[0]

    async def _prepare_workspace(self, session_id: str, state: _SessionState) -> None:
        assert state.workspace is not None
        await state.workspace.get_sandbox()
        logger.info("sandbox.ready session=%s ref=%s", session_id, state.workspace.ref)
        await Workspace(state.workspace).write_text(
            "observe.py",
            "import json\nfrom pathlib import Path\n\n"
            "def observe():\n"
            '    return json.loads(Path(__file__).with_name("observation.json").read_text())\n',
        )

    @property
    def settings(self) -> AgentSettings:
        return self._settings

    @property
    def usage(self) -> RunUsage:
        """Return a snapshot of native usage across all sessions."""
        return deepcopy(self._usage)

    def history(self, session_id: str) -> tuple[ModelMessage, ...]:
        return tuple(self._state(session_id).history)

    def _board_tools(
        self, session_id: str, observation: dict[str, object] | None
    ) -> FunctionToolset[AgentDepsT]:
        tools: FunctionToolset[AgentDepsT] = FunctionToolset()

        async def read_messages() -> MessagePage:
            """Read the next page of unread messages from other model agents and mark it read."""
            return await self.board.read(session_id)

        async def post_message(text: str) -> int:
            """Post up to 4000 characters to the shared board and return its sequence number."""
            return await self.board.post(session_id, text)

        tools.add_function(
            read_messages,
            takes_ctx=False,
            strict=self._settings.strict_parameterless_tools or None,
        )

        async def search_messages(
            since_step: int | None = None, author: int | None = None, last: int | None = None
        ) -> MessagePage:
            """Re-read world messages, your own included, without marking any as read.

            Optionally keep only messages from since_step onward, by one author ID, or the last N.
            """
            return await self.board.search(
                since_step=since_step, author=None if author is None else str(author), last=last
            )

        tools.add_function(post_message, takes_ctx=False)
        tools.add_function(search_messages, takes_ctx=False)
        if observation is not None:

            def observe() -> dict[str, object]:
                """Read your local observation; in Python use from observe import observe."""
                return observation

            tools.add_function(
                observe, takes_ctx=False, strict=self._settings.strict_parameterless_tools or None
            )
        return tools

    async def run_turn(
        self,
        session_id: str,
        observation: dict[str, object],
        *,
        instructions: str,
        deps: AgentDepsT,
    ) -> Completed[OutputDataT] | Stopped:
        """Freeze the same turn-start view for the prompt, observe() and workspace."""
        view = {
            **observation,
            "message_board": {"unread_count_at_turn_start": self.board.unread(session_id)},
        }
        return await self.run(
            session_id, json.dumps(view), deps=deps, observation=view, instructions=instructions
        )

    async def run(
        self,
        session_id: str,
        user_prompt: str | Sequence[UserContent] | None,
        *,
        deps: AgentDepsT,
        model_settings: ModelSettings | None = None,
        usage_limits: UsageLimits | None = None,
        capabilities: Sequence[AgentCapability[AgentDepsT]] = (),
        observation: dict[str, object] | None = None,
        instructions: str = "",
    ) -> Completed[OutputDataT] | Stopped:
        """Run a bounded turn; native limit/retry stops preserve the session.

        The simulation decides its fallback action for a stopped turn.
        Execution failures stop all sessions in this world.
        """
        if self._settings.max_completion_tokens is not None:
            model_settings = {
                "max_tokens": self._settings.max_completion_tokens,
                **(model_settings or {}),
            }
        state = self._state(session_id)
        async with state.lock:
            self._check_active()
            usage = RunUsage()
            started = monotonic()
            outcome = "completed"
            deadline = asyncio.timeout(self._settings.timeout_seconds)
            logger.debug(
                "turn.start session=%s timeout_s=%s history_messages=%d",
                session_id,
                self._settings.timeout_seconds,
                len(state.history),
            )
            with capture_run_messages() as messages:
                try:
                    if state.preparation is None:
                        state.workspace = new_workspace(self._settings.sandbox_timeout_seconds)
                        state.preparation = asyncio.create_task(
                            self._prepare_workspace(session_id, state)
                        )
                    await asyncio.shield(state.preparation)
                    assert state.workspace is not None
                    if observation is not None:
                        await Workspace(state.workspace).write_text(
                            "observation.json", json.dumps(observation)
                        )
                    effective_limits = (
                        deepcopy(usage_limits)
                        if usage_limits is not None
                        else UsageLimits(request_limit=25)
                    )
                    async with deadline:
                        result = await self._agent.run(
                            user_prompt,
                            conversation_id=session_id,
                            message_history=state.history,
                            # Literal instructions keep the objective first and cacheable.
                            instructions=[instructions, self._instructions()]
                            if instructions
                            else self._instructions(),
                            deps=deps,
                            workspace=state.workspace,
                            model_settings=model_settings,
                            usage=usage,
                            usage_limits=effective_limits,
                            capabilities=(
                                _CallErrors[AgentDepsT](state.history, effective_limits),
                                *self._compaction(),
                                coder_without_tool_result_clearing(),
                                *capabilities,
                            ),
                            toolsets=[self._board_tools(session_id, observation)],
                        )
                except _CallErrorLimitReached:
                    outcome = "call_error_limit"
                    logger.info("turn.stop session=%s reason=%s", session_id, outcome)
                    turn: Completed[OutputDataT] | Stopped = Stopped(outcome)
                except UsageLimitExceeded:
                    outcome = "usage_limit"
                    logger.info("turn.stop session=%s reason=usage_limit", session_id)
                    turn = Stopped(outcome)

                except IncompleteToolCall:
                    outcome = "output_token_limit"
                    turn = Stopped(outcome)
                except UnexpectedModelBehavior as error:
                    # These native PydanticAI errors have no dedicated subtype.
                    # Only exhausted turn budgets are recoverable; other failures abort.
                    if re.fullmatch(
                        r"Model token limit \([^)]+\) exceeded before any response "
                        r"was generated\..*",
                        error.message,
                    ):
                        outcome = "output_token_limit"
                    elif re.fullmatch(
                        r"Exceeded maximum output retries \(\d+\)|"
                        r"Tool .+ exceeded max retries count of \d+\..*",
                        error.message,
                    ):
                        outcome = "retry_exhaustion"
                    else:
                        self._failure = ExecutionFailure(
                            "provider", "model returned an unusable response"
                        )
                        raise self._failure from error
                    logger.info("turn.stop session=%s reason=%s", session_id, outcome)
                    turn = Stopped(outcome)
                except (APITimeoutError, TimeoutError) as error:
                    scope = (
                        "turn_deadline"
                        if deadline.expired()
                        else (
                            "http_request"
                            if isinstance(error, APITimeoutError)
                            else "internal_operation"
                        )
                    )
                    logger.error(
                        "turn.timeout session=%s scope=%s timeout_s=%s elapsed_s=%.3f",
                        session_id,
                        scope,
                        self._settings.timeout_seconds,
                        monotonic() - started,
                    )
                    self._failure = ExecutionFailure("timeout", f"{scope} timed out")
                    raise self._failure from error
                except APIConnectionError as error:
                    self._failure = ExecutionFailure("network", "model connection failed")
                    raise self._failure from error
                except (APIError, ModelAPIError) as error:
                    logger.error(
                        "provider.failed session=%s error=%s body=%r",
                        session_id,
                        error,
                        getattr(error, "body", None),
                    )
                    self._failure = ExecutionFailure("provider", "model request failed")
                    raise self._failure from error
                except WorkspaceError as error:
                    self._failure = ExecutionFailure("sandbox", "agent workspace failed")
                    raise self._failure from error
                except BaseException as error:
                    self._failure = error
                    raise
                else:
                    turn = Completed(result.output)
                finally:
                    if self._failure is not None:
                        outcome = "failed"
                        logger.error(
                            "turn.failed session=%s trace=%s",
                            session_id,
                            failure_trace(self._failure),
                        )
                    logger.debug(
                        "turn.end session=%s outcome=%s elapsed_s=%.3f requests=%d tools=%d "
                        "input_tokens=%d output_tokens=%d",
                        session_id,
                        outcome,
                        monotonic() - started,
                        usage.requests,
                        usage.tool_calls,
                        usage.input_tokens,
                        usage.output_tokens,
                    )
                    self._usage.incr(usage)
                state.history = list(messages)
                return turn

    def _state(self, session_id: str) -> _SessionState:
        if not session_id:
            raise ValueError("session_id must not be empty")
        return self._states.setdefault(session_id, _SessionState())

    def _check_active(self) -> None:
        if self._failure is not None:
            raise self._failure
        if self._closed:
            raise RuntimeError("agent sessions are closed")

    def _compaction(self) -> tuple[AgentCapability[AgentDepsT], ...]:
        settings = self._settings
        model = self._agent.model
        if model is None:
            raise ExecutionFailure("compaction", "Session runtime requires an Agent with a model")
        tail = settings.compaction_tail(self._context_window_tokens)
        # Automatic compaction uses the first strategy that accepts the request.
        return (
            CompactionThreshold(
                fraction=settings.compaction_trigger_fraction,
                context_window=self._context_window_tokens,
            ),
            SummarizingCompaction[AgentDepsT](
                model=model,
                keep_tokens=tail,
                incremental=True,
                receipts=True,
                model_settings={"max_tokens": settings.summary_completion_tokens}
                if settings.summary_completion_tokens is not None
                else None,
            ),
            SlidingWindowCompaction[AgentDepsT](
                keep_tokens=tail, preserve_first_user_message=False, receipts=True
            ),
        )
