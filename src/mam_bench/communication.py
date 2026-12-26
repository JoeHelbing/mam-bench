"""A case-local SwarmChat server. Only sandbox-bound user requests reach it."""

import asyncio
import base64
import io
import json
from pathlib import Path
from time import monotonic
from typing import Any

from swarmchat import api
from swarmchat.store import Error, Store


class WorldChat:
    def __init__(self, directory: Path, identities: tuple[int, ...]) -> None:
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
            if params.get("ack"):
                api.confirm(store, me, params.pop("ack"))
            if method == "send_files":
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
            return {"status": 200, "body": json.dumps(result)}
        except Error as exc:
            return {"status": exc.status, "body": json.dumps({"error": str(exc)})}
        except ValueError, KeyError, IndexError, AttributeError, TypeError, OverflowError:
            return {"status": 400, "body": '{"error":"Invalid request"}'}

    def unread(self, identity: int) -> int:
        me = str(identity)
        return sum(self.store.unread(me, chat) for chat in self.store.my_chats(me))
