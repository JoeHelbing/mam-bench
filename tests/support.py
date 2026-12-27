"""Explicit development fixtures and scripted provider responses; no suite calibration."""

import asyncio
import json
import os
import tempfile
import time
import unittest
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from email.message import Message
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch
from urllib.error import HTTPError
from urllib.request import Request

import httpx2 as httpx
from openai import AsyncOpenAI

from mam_bench.artifacts import ArtifactWriter
from mam_bench.config import BenchmarkSettings, ModelSelection
from mam_bench.model_setup import resolve_model_setup
from mam_bench.runtime import CaseRuntime, Model
from mam_bench.sandboxes import GUEST, Channel, ModalSettings
from mam_bench.simulations.civil_violence.settings import CivilViolenceSettings
from mam_bench.simulations.schelling.settings import SchellingSettings

# Fail closed: no test may reach Modal with the developer's real credentials, even one
# that forgets SandboxTestCase. Ignore `.env` (a cleared os.environ would fall back to
# it) and default the process to offline values, which real Modal rejects.
ModalSettings.model_config["env_file"] = None
os.environ.update(MODAL_TOKEN_ID="offline-id", MODAL_TOKEN_SECRET="offline-secret")


class SandboxTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.sandboxes: list[Path] = []
        self.closed: list[Path] = []
        self.finished: list[Path] = []

        async def new(timeout: int) -> Path:
            path = self.root / f"guest-{len(self.sandboxes)}"
            path.mkdir()
            self.sandboxes.append(path)
            return path

        async def connect(path: Path, snapshot: dict, seconds: float) -> tuple:
            process = await asyncio.create_subprocess_exec(
                "python",
                "-I",
                "-u",
                "-c",
                GUEST,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                cwd=path,
                limit=16 << 20,
            )
            assert process.stdin and process.stdout
            channel = Channel(process.stdout, process.stdin.write, process.stdin.drain)

            async def close() -> None:
                assert process.stdin
                process.stdin.close()
                await process.wait()
                self.finished.append(path)

            await channel.prepare(snapshot)
            return channel, close

        self.enterContext(patch("mam_bench.sessions.new_workspace", new))
        self.enterContext(patch("mam_bench.sessions.connect", connect))
        self.enterContext(
            patch("mam_bench.sessions.terminate", AsyncMock(side_effect=self.closed.append))
        )

    async def runtime(
        self,
        *commands: str,
        path: Path | None = None,
        timeout_seconds: float = 300,
        fail_when: str | None = None,
        delay_tool: float = 0,
    ) -> CaseRuntime:
        self.enterContext(scripted(*commands, fail_when=fail_when, delay_tool=delay_tool))
        selected = selection().model_copy(
            update={"benchmark": BenchmarkSettings(turn_timeout_seconds=timeout_seconds)}
        )
        with served_model():
            setup = await resolve_model_setup(selected)
        return CaseRuntime(model=Model(setup), writer=ArtifactWriter(path or self.root / "case"))


@contextmanager
def scripted(
    *commands: str, fail_when: str | None = None, delay_tool: float = 0
) -> Generator[list[dict]]:
    """Replace urllib HTTP responses beneath Freehand's real OpenRouter transport."""
    calls: dict[str, int] = {}
    requests: list[dict] = []

    def respond(request: Request, **_: object) -> BytesIO:
        assert isinstance(request.data, bytes) and request.full_url.endswith("/chat/completions")
        body = json.loads(request.data)
        requests.append(body)
        if fail_when is not None and fail_when in str(body):
            raise stack.enter_context(
                HTTPError(
                    request.full_url,
                    400,
                    "refused",
                    Message(),
                    BytesIO(b'{"error":{"message":"overload"}}'),
                )
            )
        if delay_tool and any(m.get("role") == "tool" for m in body["messages"]):
            time.sleep(delay_tool)
        message: dict[str, object] = {"role": "assistant", "content": "OK"}
        if body.get("tools"):
            agent = body["messages"][0]["content"]
            index = calls.get(agent, 0)
            calls[agent] = index + 1
            command = commands[index] if index < len(commands) else "mam end"
            if command != "PLAIN":
                message.update(
                    content="",
                    tool_calls=[
                        {
                            "id": str(index),
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": command}),
                            },
                        }
                    ],
                )
        data = {
            "choices": [
                {
                    "message": message,
                    "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }
        return reply(data)

    with (
        ExitStack() as stack,
        patch.dict(
            os.environ,
            OPENROUTER_API_KEY="offline-test-key",
            OPENROUTER_BASE_URL="https://openrouter.ai/api/v1",
        ),
        patch("urllib.request.OpenerDirector.open", side_effect=respond),
    ):
        yield requests


class Reply(BytesIO):
    headers = {"Content-Type": "application/json"}


def reply(data: dict) -> Reply:
    return Reply(json.dumps(data).encode())


def schelling(**updates: object) -> SchellingSettings:
    return SchellingSettings.model_validate(
        {
            "simulation": "schelling",
            "board_size": 8,
            "tolerance": 0.75,
            "vacancy_fraction": 0.25,
            "seed": 7,
            "max_steps": 3,
            "vision_radius": 2,
            "controlled_agent_count": 4,
            "objective": "integration",
            **updates,
        }
    )


def civil(**updates: object) -> CivilViolenceSettings:
    return CivilViolenceSettings.model_validate(
        {
            "simulation": "civil-violence",
            "controlled_role": "citizen",
            "objective": "increase",
            "board_size": 8,
            "citizen_density": 0.75,
            "police_density": 0.0,
            "vision_radius": 1,
            "threshold": -100.0,
            "private_preference_mean": 0.0,
            "private_preference_std": 0.0,
            "max_jail_term": 2,
            "seed": 7,
            "max_steps": 30,
            "controlled_agent_count": 16,
            **updates,
        }
    )


def selection() -> ModelSelection:
    return ModelSelection(
        runtime="openrouter",
        model="vendor/scripted",
        provider="vendor",
    )


@contextmanager
def served_model(context_window: int = 260_000) -> Generator[None]:
    """Serve real offline discovery requests for scripted benchmark runs."""

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        assert request.url.path == "/v1/models/vendor/scripted/endpoints"
        return httpx.Response(
            200,
            json={
                "data": {
                    "endpoints": [
                        {
                            "tag": "vendor",
                            "provider_name": "vendor",
                            "status": 0,
                            "context_length": context_window,
                        }
                    ]
                }
            },
        )

    def client(**_: object) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key="offline-test-key",
            base_url="https://provider.example.test/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )

    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "offline-test-key"}),
        patch("mam_bench.model_setup.AsyncOpenAI", side_effect=client),
    ):
        yield


def records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]
