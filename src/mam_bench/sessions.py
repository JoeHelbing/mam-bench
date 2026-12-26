"""Freehand controls the conversation. The host owns time, identity and physical claims."""

import asyncio
import base64
import json
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import AsyncExitStack
from contextvars import copy_context
from time import monotonic, time
from typing import Any, Protocol

from freehand.runtime.agent import Agent, Cancelled
from modal import Sandbox

from mam_bench.communication import WorldChat
from mam_bench.runtime import CaseRuntime
from mam_bench.sandboxes import Channel, connect, new_workspace, terminate
from mam_bench.telemetry import current_meter

DESTINATION_TAKEN = "destination is occupied or already claimed this step; choose another"
TARGET_CLAIMED = "target was already claimed by another officer this step; choose another"

INSTRUCTIONS = """
Use Bash in your private persistent workspace. mam observe prints your current
view, also in observation.json and available via 'from observe import observe'.
mam move ROW COL commits one move. A rejection leaves that choice open.
Accepted actions refresh your view in the file and Python helper.
Only you see your new position until settlement. You can continue working.
message_board.unread_count_at_turn_start counts unread posts from others
across your chats when the turn opened. It stays fixed during this turn.
mam time reports seconds remaining in this shared turn. Run mam end to finish
only this step. Each new step gives you a fresh turn.
Ending or running out of time closes all commands and chat, including background
requests. Accepted choices stand. Missing choices mean stay, unchanged activity
and no arrest. A text-only response forfeits the rest of the turn.
Use swarmchat --help for channels, DMs, threads, search and files. Everyone
starts in #general. Accounts are simulation IDs. Messages never wake you.
Use swarmchat read in a separate Bash call before mam end to see messages
and respond this step. Output before mam end is available on the next step.
You may edit prior history in transcript.json (items); the host retains a record.
"""


def tool_outputs(body: dict[str, Any]) -> Iterator[str]:
    """Only the most recent batch of Bash results, in the selected provider's format."""
    for item in reversed(body.get("messages") or body.get("input") or []):
        if item.get("role") == "assistant" or item.get("type") == "function_call":
            break
        if item.get("role") == "tool":
            yield item["content"]
        elif item.get("type") == "function_call_output":
            yield item["output"]
        elif isinstance(item.get("content"), list):
            for block in item["content"]:
                if block.get("type") == "tool_result":
                    yield block["content"]


class Player(Protocol):
    agent_id: int

    def instructions(self) -> str: ...
    def observation(self) -> dict[str, object]: ...
    def command(self, args: list[str]) -> None: ...


class Session(Agent):
    """Run upstream run_turn off the event loop. Only these two calls cross back."""

    def __init__(self, runtime: CaseRuntime, player: Player, chat: WorldChat) -> None:
        super().__init__(runtime.writer.directory / "agents" / str(player.agent_id))
        self.runtime = runtime
        self.player = player
        self.chat = chat
        self.loop = asyncio.get_running_loop()
        runtime.model.configure(self, runtime.context_window_tokens)
        self.prompt = player.instructions() + INSTRUCTIONS
        self.channel: Channel
        self.close: Callable[[], Awaitable[None]] | None = None
        self.outputs: asyncio.Queue[str] = asyncio.Queue()
        self.deadline = 0.0
        self.step = 0
        self.unread_at_start = 0
        self.ended = False
        self.closing_output = ""
        self.failure: Exception | None = None

    @property
    def tools(self) -> list[dict[str, Any]]:
        specs = super().tools
        specs[0]["description"] = (
            "Run Bash in the private workspace. Returns combined stdout and stderr "
            "(first 65536 bytes) and exit status. timeout_s defaults to time remaining."
        )
        return specs

    def record(self, kind: str, **fields: object) -> None:
        self.runtime.writer.append(
            "events.jsonl",
            {
                "time": time(),
                "agent_id": self.player.agent_id,
                "step": self.step,
                "kind": kind,
                **fields,
            },
        )

    def remaining(self) -> float:
        return max(0.0, self.deadline - monotonic())

    def status_line(self) -> str:
        if self.ended:
            return f"[harness] Step {self.step} ended."
        return (
            f"[harness] Step {self.step} is open. You may act now. "
            f"{self.remaining():.2f} seconds remaining."
        )

    def bridge[T](self, operation: Coroutine[Any, Any, T]) -> T:
        future = asyncio.run_coroutine_threadsafe(operation, self.loop)

        def abort() -> None:
            future.cancel()

        self._set_abort(abort)
        try:
            return future.result(timeout=self.remaining())
        except CancelledError:
            raise Cancelled() from None
        except TimeoutError as exc:
            if self.remaining() and future.done():
                self.failure = exc
            raise Cancelled() from None
        except Cancelled:
            raise
        except Exception as exc:
            # Freehand normally reports tool errors to the model. Infrastructure
            # failures must instead stop the case, even during compaction.
            self.failure = exc
            raise Cancelled() from exc
        finally:
            self._set_abort(None)
            future.cancel()

    def call_model(self) -> dict[str, Any]:
        return self.bridge(self.request())

    async def request(self) -> dict[str, Any]:
        if self.ended or self._cancel.is_set() or not self.remaining():
            raise Cancelled()
        model = self.runtime.model
        body = model.body(self._summary_request or self)
        self.record("request", body=body)
        if not self._summary_request:
            self.chat.delivered(self.player.agent_id, tool_outputs(body))
        start = monotonic()
        result = await model.request(body)
        result["_latency_s"] = monotonic() - start
        self.record("response", body=result)
        if meter := current_meter.get():
            counter = meter.create_counter("gen_ai.client.token.usage")
            for name in ("input_tokens", "output_tokens"):
                counter.add((result.get("usage") or {}).get(name, 0), {"type": name})
        return result

    def observation(self) -> dict[str, object]:
        return {
            **self.player.observation(),
            "message_board": {"unread_count_at_turn_start": self.unread_at_start},
        }

    async def handle(self, frame: dict[str, Any]) -> None:
        if self.ended or self._cancel.is_set() or not self.remaining():
            return
        data = base64.b64decode(frame["data"])
        method = frame["method"]
        if method == "mam":
            args = None
            try:
                args = json.loads(data)
                if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
                    raise ValueError("Expected a command")
                answer: dict[str, Any] = {"status": 200, "body": "ok"}
                if args == ["end"]:
                    self.closing_output = frame.get("closing_output", "")
                    self.ended = True
                elif args == ["time"]:
                    answer["body"] = str(round(self.remaining(), 3))
                else:
                    if args != ["observe"]:
                        self.player.command(args)
                    answer["snapshot"] = self.observation()
                    if args == ["observe"]:
                        answer["body"] = json.dumps(answer["snapshot"])
            except ValueError as exc:
                answer = {"status": 400, "body": str(exc)}
            self.record("mam", command=args, **answer)
        else:
            answer = await self.chat.request(self.player.agent_id, method, data)
            self.record(
                "chat",
                method=method,
                request=data.partition(b"\n")[0].decode(errors="replace"),
                **answer,
            )
        if not self.ended and self.remaining():
            await self.channel.send({"id": frame["id"], **answer})

    def tool_bash(self, args: dict[str, Any], k: int) -> str:
        try:
            return self.bridge(self.shell(args))
        except Cancelled:
            if not self.ended:
                raise
            return f"{self.closing_output}\nStep {self.step} ended.".lstrip("\n")

    async def shell(self, args: dict[str, Any]) -> str:
        if self.ended or self._cancel.is_set() or not self.remaining():
            raise Cancelled()
        timeout = min(float(args.get("timeout_s") or self.remaining()), self.remaining())
        if timeout <= 0:
            return "timeout_s must be positive"
        if len(args["command"].encode()) > 120_000 or "\x00" in args["command"]:
            return "Command exceeds 120000 bytes or contains NUL"
        path = self.h / "transcript.json"
        self.record("bash", args=args)
        await self.channel.send(
            {"command": args["command"], "timeout": timeout, "transcript": path.read_text()}
        )
        return await self.outputs.get()

    async def serve(self) -> None:
        """Service background commands even while the model is thinking."""
        waits = set()
        try:
            async with asyncio.TaskGroup() as group:
                try:
                    while self.remaining() and not self.ended:
                        frame = await self.channel.read()
                        if "output" in frame:
                            self.record("result", output=frame["output"], edit=frame.get("edit"))
                            if frame.get("edit") is not None:
                                (self.h / "transcript.json").write_text(frame["edit"])
                            self.outputs.put_nowait(frame["output"])
                        elif frame["method"] == "wait":
                            task = group.create_task(self.handle(frame))
                            waits.add(task)
                            task.add_done_callback(waits.discard)
                        else:
                            await self.handle(frame)
                finally:
                    for task in waits:
                        task.cancel()
        finally:
            self.cancel()

    async def disconnect(self) -> None:
        if self.close is None:
            return
        task = asyncio.ensure_future(self.close())
        self.close = None
        try:
            await asyncio.shield(task)
        finally:
            await task

    async def prepare(self, sandbox: Sandbox, step: int) -> None:
        self.outputs = asyncio.Queue()
        self.step = step
        self.ended = False
        self.closing_output = ""
        self.reset_cancel()
        self.unread_at_start = self.chat.unread(self.player.agent_id)
        snapshot = self.observation()
        self.record("start", snapshot=snapshot)
        self.channel, self.close = await connect(
            sandbox, snapshot, self.runtime.settings.timeout_seconds
        )
        self.items.append(
            self.provider.user([{"type": "input_text", "text": json.dumps(snapshot)}])
        )
        self.save_transcript()

    def work(self) -> str:
        try:
            status, _ = self.run_turn()
            return "plain_text" if status == "done" else status
        except Cancelled:
            if self.failure:
                raise self.failure from None
            return "end" if self.ended else "deadline"
        finally:
            self.cancel()
            self.provider.pair_calls(self.items, f"Step {self.step} ended.")
            self.save_transcript()
            self.save_meta()

    async def play(self, pool: ThreadPoolExecutor) -> None:
        start = monotonic()
        usage = {k: self.meta[k] for k in ("input_tokens", "output_tokens", "cost_usd")}
        self.append_note(self.status_line())
        expiry = self.loop.call_later(self.remaining(), self.cancel)
        reader = asyncio.create_task(self.serve())
        task = self.loop.run_in_executor(pool, copy_context().run, self.work)
        try:
            reason = await asyncio.shield(task)
        finally:
            expiry.cancel()
            self.cancel()
            reader.cancel()
            await asyncio.gather(reader, task, return_exceptions=True)
            if not reader.cancelled():
                reader.result()
        self.runtime.writer.append(
            "turns.jsonl",
            {
                "agent_id": self.player.agent_id,
                "step": self.step,
                "reason": reason,
                "deadline": self.deadline,
                "timeout_seconds": self.runtime.settings.timeout_seconds,
                "elapsed_seconds": monotonic() - start,
                "usage": {
                    **{k: self.meta[k] - value for k, value in usage.items()},
                    "cost_known": self.meta["cost_known"],
                },
            },
        )
        if self.runtime.fallbacks:
            self.runtime.fallbacks.record(None if reason == "end" else reason)


class AgentSessions:
    def __init__(self, runtime: CaseRuntime) -> None:
        self.runtime = runtime
        self.stack = AsyncExitStack()
        self.sessions: dict[int, Session] = {}
        self.sandboxes: dict[int, Sandbox] = {}

    async def __aenter__(self) -> AgentSessions:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.stack.aclose()

    async def begin(self, players: Iterable[Player], step: int) -> None:
        cohort = {agent.agent_id: agent for agent in players}
        if not cohort:
            return
        if not self.sessions:
            # Each synchronous Freehand loop needs a worker, even on a small host.
            self.pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=len(cohort)))
            chat = WorldChat(self.runtime.writer.directory, tuple(cohort))
            self.stack.callback(chat.store.close)
            self.sessions = {i: Session(self.runtime, a, chat) for i, a in cohort.items()}

        async def prepare(i: int) -> None:
            if i not in self.sandboxes:
                sandbox = await new_workspace(self.runtime.settings.sandbox_timeout_seconds)
                self.sandboxes[i] = sandbox
                self.stack.push_async_callback(terminate, sandbox)
                self.stack.push_async_callback(self.sessions[i].disconnect)
            await self.sessions[i].prepare(self.sandboxes[i], step)

        async with asyncio.TaskGroup() as group:
            for i in cohort:
                group.create_task(prepare(i))
        deadline = monotonic() + self.runtime.settings.timeout_seconds
        for i in cohort:
            self.sessions[i].deadline = deadline

    async def run(self, agent_id: int) -> None:
        session = self.sessions[agent_id]
        try:
            await session.play(self.pool)
        finally:
            await session.disconnect()
