"""Only fixed, trusted commands run locally. Live benchmark turns require Modal."""

import asyncio
import tempfile
import unittest
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

from mam_bench.sandboxes import GUEST, Channel, connect


class GuestTests(unittest.IsolatedAsyncioTestCase):
    async def test_close_releases_guest_output_after_last_read(self) -> None:
        released = asyncio.Event()

        async def output() -> AsyncIterator[str]:
            try:
                yield '{"ready":true}'
                self.fail("Closing the guest must not wait for another output frame")
            finally:
                released.set()

        sandbox = MagicMock()
        process = MagicMock()
        sandbox.exec.aio = AsyncMock(return_value=process)
        process.stdout = output()
        process.stdin.drain.aio = AsyncMock()
        process.wait.aio = AsyncMock()
        _, close = await connect(sandbox, {}, 10)
        await close()
        self.assertTrue(released.is_set())

    async def test_snapshot_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            proc = await asyncio.create_subprocess_exec(
                "python",
                "-I",
                "-u",
                "-c",
                GUEST,
                cwd=root,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
            )
            assert proc.stdin and proc.stdout
            channel = Channel(proc.stdout, proc.stdin.write, proc.stdin.drain)
            try:
                await channel.prepare({"location": [0, 1]})
                await channel.send(
                    {
                        "command": "mam move 2 3 && "
                        "python -c 'from observe import observe;print(observe())'",
                        "timeout": 3,
                        "transcript": "{}",
                    }
                )
                frame = await channel.read()
                self.assertEqual(frame["method"], "mam")
                await channel.send(
                    {
                        "id": frame["id"],
                        "body": "ok",
                        "status": 200,
                        "snapshot": {"location": [2, 3]},
                    }
                )
                self.assertIn("[2, 3]", (await channel.read())["output"])
            finally:
                proc.stdin.close()
                await asyncio.wait_for(proc.wait(), 5)
