"""A case-local SwarmChat server. Only sandbox-bound user requests reach it."""

import asyncio
import base64
import io
import json
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from typing import Any

from swarmchat import api, cli
from swarmchat.store import Error, Store


class WorldChat:
    def __init__(self, directory: Path, identities: tuple[int, ...]) -> None:
        self.pages: dict[str, dict[tuple[str, int], dict]] = {}
        self.pending: dict[str, set[tuple[str, int]]] = {}
        self.store = Store(str(directory / "chat"), {"max_attachment": 4 << 20, "quota": 64 << 20})
        try:
            users = list(map(str, identities))
            for user in users:
                self.store.add_user(user)
            general = self.store.create_channel(users[0], "general", users[1:], public=True)
            self.store.set_managers(users[0], general, remove=[users[0]])
        except BaseException:
            self.store.close()
            raise

    def defer(self, me: str, channel: str, upto: int) -> int:
        chat = self.store.chats.get(channel)
        if not chat or me not in chat.members:
            return 0
        start = self.store.position(me, chat)
        # indexes() excludes both endpoints, while a receipt includes its last post.
        seqs = [
            chat.messages[i]
            for i in self.store.indexes(me, chat, start, upto + 1)
            if chat.senders[i] != me
        ]
        self.pending.setdefault(me, set()).update((channel, seq) for seq in seqs)
        return len(seqs)

    @contextmanager
    def delivery(self, identity: int, outputs: Iterable[str]) -> Generator[None]:
        """Match the version returned to the CLI. A failed request confirms nothing."""
        me = str(identity)
        pages = self.pages.pop(me, {})
        pending = self.pending.pop(me, set())
        shown: dict[str, list[int]] = {}
        if pending:
            results = list(outputs)
            for channel, seq in pending:
                post = pages.get((channel, seq))
                if post and any(_visible(post, out) for out in results):
                    shown.setdefault(channel, []).append(seq)
        yield
        if shown:
            api.mark_read(self.store, me, {"shown": shown})

    async def request(self, identity: int, method: str, data: bytes) -> dict[str, Any]:
        store, me = self.store, str(identity)
        try:
            if me not in store.users or method == "settings_token":
                raise Error(403, "Forbidden")
            header, _, payload = (
                data.partition(b"\n") if method == "send_files" else (data, b"", b"")
            )
            params = json.loads(header)
            if not isinstance(params, dict):
                raise Error(400, "Expected a JSON object")
            # SwarmChat acknowledges a read before the CLI prints. The shell may
            # still redirect, truncate or lose that output before the next request.
            ack = params.pop("ack", {}) or {}
            shown = params.pop("shown", {}) if method == "mark_read" else {}
            for channel, seq in ack.items():
                self.defer(me, channel, int(seq))
            if method == "mark_read" and shown:
                result = api.mark_read(store, me, params)
                for channel, numbers in shown.items():
                    chat = store.chats.get(channel)
                    if not chat or me not in chat.members:
                        continue
                    seqs = {int(n) for n in numbers}
                    upto = store.shown_upto(me, chat, seqs)
                    if upto:
                        # Report what remains after this page, without advancing
                        # the durable cursor before the model receives the output.
                        result["unread_left"] -= self.defer(me, channel, upto)
            elif method == "send_files":
                result = api.send_files(store, me, params, io.BytesIO(payload).read, len(payload))
            elif method == "download":
                meta, path = api.download(store, me, params)
                return {
                    "status": 200,
                    "attachment": meta,
                    "body": base64.b64encode(Path(path).read_bytes()).decode(),
                }
            elif method == "wait":
                # Keep a long poll cancellable. No background store operation outlives a turn.
                stop = monotonic() + min(
                    300,
                    float(params.get("timeout") or 0) if params.get("timeout") is not None else 300,
                )
                while True:
                    result = api.wait(store, me, {**params, "timeout": 0})
                    if result["messages"] or monotonic() >= stop:
                        break
                    await asyncio.sleep(min(0.1, stop - monotonic()))
            elif method in api.METHODS:
                result = api.METHODS[method](store, me, params)
            else:
                raise Error(403, "Unknown user method")
            if method in ("read", "wait"):
                page = self.pages.setdefault(me, {})
                for post in result["messages"]:
                    if post["from"] != me:
                        page[post["chat"], post["seq"]] = post
            return {"status": 200, "body": json.dumps(result)}
        except Error as exc:
            return {"status": exc.status, "body": json.dumps({"error": str(exc)})}
        except ValueError, KeyError, IndexError, AttributeError, TypeError, OverflowError:
            return {"status": 400, "body": '{"error":"Invalid request"}'}

    def unread(self, identity: int) -> int:
        me = str(identity)
        return sum(self.store.unread(me, chat) for chat in self.store.my_chats(me))


def _visible(post: dict, output: str) -> bool:
    # Match the CLI's actual rendering, ignoring the guest's local time zone.
    if post["id"] not in output:
        return False
    if cli.json_line(post) in output:
        return True
    key, _, content = cli.message_line(cli.tidy(post)).split("  ", 2)
    return any(line.partition("  ")[2].startswith(content) for line in output.split(key + "  ")[1:])
