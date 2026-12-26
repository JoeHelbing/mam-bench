"""Project credentials and the shared image for private Modal workspaces."""

import asyncio
import json
import os
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable
from functools import cache
from pathlib import Path
from typing import Any

from modal import App, Image, Sandbox
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

GUEST = Path(__file__).with_name("guest.py").read_text()


class ModalSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MODAL_",
        env_file=".env",
        extra="ignore",
        frozen=True,
        hide_input_in_errors=True,
    )

    token_id: SecretStr = Field(min_length=1)
    token_secret: SecretStr = Field(min_length=1)


@cache
def sandbox_image() -> Image:
    """Define once; Modal builds and caches the same image for all identities."""
    return (
        Image.debian_slim(python_version="3.14")
        .apt_install("git", "ripgrep", "util-linux")
        .pip_install("numpy==2.5.2", "swarmchat==0.1.0")
        .workdir("/workspace")
    )


class Channel:
    """A single turn's connection. The parent picks the identity and enforces expiry."""

    def __init__(
        self,
        stdout: AsyncIterable[str | bytes],
        write: Callable[[bytes], None],
        drain: Callable[[], Awaitable[None]],
    ) -> None:
        self.reader = aiter(stdout)
        self.write = write
        self.drain = drain
        self.lock = asyncio.Lock()

    async def send(self, frame: dict[str, Any]) -> None:
        data = (json.dumps(frame) + "\n").encode()
        async with self.lock:
            for index in range(0, len(data), 65536):
                self.write(data[index : index + 65536])
                await self.drain()

    async def read(self) -> dict[str, Any]:
        line = await anext(self.reader)
        if len(line) > 16 << 20:
            raise ValueError("Oversize guest response")
        return json.loads(line)

    async def prepare(self, snapshot: dict[str, object]) -> None:
        await self.send({"snapshot": snapshot})
        if not (await self.read()).get("ready"):
            raise RuntimeError("Guest failed to start")


async def new_workspace(timeout_seconds: int) -> Sandbox:
    credentials = ModalSettings()
    # The SDK reads host credentials from the environment. Do not pass them as sandbox env.
    os.environ["MODAL_TOKEN_ID"] = credentials.token_id.get_secret_value()
    os.environ["MODAL_TOKEN_SECRET"] = credentials.token_secret.get_secret_value()
    # Pin this project's image builder; older account defaults reject Python 3.14.
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"

    app = await App.lookup.aio("mam-bench", create_if_missing=True)
    return await Sandbox.create.aio(
        "sleep",
        "infinity",
        app=app,
        image=sandbox_image(),
        timeout=timeout_seconds,
        block_network=True,
        cpu=(1.0, 2.0),
        memory=(512, 2048),
    )


async def connect(
    sandbox: Sandbox, snapshot: dict[str, object], seconds: float
) -> tuple[Channel, Callable[[], Awaitable[None]]]:
    process = await sandbox.exec.aio(
        "python", "-I", "-u", "-c", GUEST, bufsize=1, timeout=int(seconds) + 120
    )
    channel = Channel(process.stdout, process.stdin.write, process.stdin.drain.aio)

    async def close() -> None:
        # A broken guest must not stall the cohort for the sandbox lifetime.
        async with asyncio.timeout(10):
            process.stdin.write_eof()
            await process.stdin.drain.aio()
            # Release Modal's generator on its owning loop without waiting for more data.
            if isinstance(channel.reader, AsyncGenerator):
                await channel.reader.aclose()
            await process.wait.aio()

    await channel.prepare(snapshot)
    return channel, close


async def terminate(sandbox: Sandbox) -> None:
    await sandbox.terminate.aio()
