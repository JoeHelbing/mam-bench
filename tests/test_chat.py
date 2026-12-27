import json
import tempfile
import unittest
from pathlib import Path

from mam_bench.communication import WorldChat


class ChatTests(unittest.IsolatedAsyncioTestCase):
    async def test_server_binds_sender_and_scopes_private_messages(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        chat = WorldChat(Path(directory), (1, 2, 3))
        self.addCleanup(chat.store.close)

        async def call(me: int, name: str, **params: object) -> dict:
            result = await chat.request(me, name, json.dumps(params).encode())
            self.assertEqual(result["status"], 200, result)
            return json.loads(result["body"])

        await call(1, "send", chat="#general", text="hello")
        await call(2, "send", chat="@1", text="private")
        self.assertIn("private", str(await call(1, "read", search="private")))
        self.assertNotIn("private", str(await call(3, "read", search="private")))
        self.assertIn("hello", str(await call(3, "read", search="hello")))
        self.assertNotEqual((await chat.request(1, "add_user", b"{}"))["status"], 200)

    async def test_read_confirms_the_displayed_version_only_after_model_success(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        chat = WorldChat(Path(directory), (1, 2))
        self.addCleanup(chat.store.close)

        async def call(me: int, name: str, **params: object) -> dict:
            result = await chat.request(me, name, json.dumps(params).encode())
            self.assertEqual(result["status"], 200, result)
            return json.loads(result["body"])

        await call(1, "send", chat="#general", text="first")
        for failed in (True, False):
            post = (await call(2, "read", peek=True))["messages"][0]
            await call(2, "mark_read", shown={post["chat"]: [post["seq"]]})
            output = json.dumps(post)
            if failed:
                with self.assertRaises(TimeoutError), chat.delivery(2, [output]):
                    raise TimeoutError
                self.assertEqual((await call(2, "notifications", all=True))["unread"], 1)
            else:
                await call(1, "edit", id=post["id"], text="revised")
                with chat.delivery(2, [output]):
                    self.assertEqual((await call(2, "notifications", all=True))["unread"], 1)
                self.assertEqual((await call(2, "notifications", all=True))["unread"], 0)

    async def test_private_channel_thread_edit_and_binary_download(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        chat = WorldChat(Path(directory), (1, 2, 3))
        self.addCleanup(chat.store.close)

        async def call(me: int, method: str, **fields: object) -> dict:
            response = await chat.request(me, method, json.dumps(fields).encode())
            self.assertEqual(response["status"], 200, response)
            return json.loads(response["body"])

        await call(1, "channel_create", name="code", members=["2"])
        header = {"chat": "#code", "files": [{"name": "coords.bin", "size": 3}]}
        result = await chat.request(1, "send_files", json.dumps(header).encode() + b"\n\0\xffa")
        self.assertEqual(result["status"], 200, result)
        start = json.loads(result["body"])["message"]
        reply = await call(2, "send", chat="#code", text="before", reply_to=start["id"])
        await call(2, "edit", id=reply["message"]["id"], text="after")
        thread = await call(1, "read", thread=start["id"])
        self.assertEqual(thread["messages"][-1]["text"], "after")
        ref = json.dumps({"id": start["attachments"][0]["id"]}).encode()
        self.assertEqual((await chat.request(2, "download", ref))["body"], "AP9h")
        self.assertNotEqual((await chat.request(3, "download", ref))["status"], 200)
