"""Only fixed, trusted commands run locally. Live benchmark turns require Modal."""

import asyncio
import tempfile
import unittest

from mam_bench.sandboxes import GUEST, Channel


class GuestTests(unittest.IsolatedAsyncioTestCase):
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
