"""A world-owned append-only message board with private unread positions."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

from anyio import Lock
from pydantic_ai import ModelRetry

from mam_bench.artifacts import ArtifactWriter


@dataclass(frozen=True)
class Message:
    sequence: int
    step: int
    time: str
    author_id: str
    text: str


@dataclass(frozen=True)
class MessagePage:
    content: str
    more_available: bool
    note: str | None = None


class MessageBoard:
    """Publish authored messages and read complete records in chronological pages."""

    def __init__(self, *, writer: ArtifactWriter | None = None) -> None:
        self.step = 0  # The simulation step stamped on new posts.
        self._messages: list[Message] = []
        self._cursors: dict[str, int] = {}
        self._writer = writer
        self._lock = Lock()

    async def post(self, author_id: str, text: str) -> int:
        if not author_id:
            raise ValueError("author_id must not be empty")
        if not text.strip() or len(text) > 4000:
            raise ModelRetry("Messages must contain 1 to 4000 characters of nonempty text.")
        async with self._lock:
            sequence = len(self._messages)
            time = datetime.now(UTC).strftime("%H:%M:%S")
            message = Message(sequence, self.step, time, author_id, text)
            if self._writer is not None:
                self._writer.append("messages.jsonl", asdict(message))
            self._messages.append(message)
            return sequence

    def unread(self, session_id: str) -> int:
        """Count other agents' messages this session has not read."""
        cursor = self._cursors.get(session_id, 0)
        return sum(m.author_id != session_id for m in self._messages[cursor:])

    async def read(self, session_id: str) -> MessagePage:
        """Return the next page of other agents' unread messages and mark it read."""
        if not session_id:
            raise ValueError("session_id must not be empty")
        async with self._lock:
            cursor = self._cursors.get(session_id, 0)
            content, taken = self._page(
                m for m in self._messages[cursor:] if m.author_id != session_id
            )
            # Own posts never count as unread, so the cursor skips past them too.
            for message in self._messages[cursor:]:
                if message.author_id != session_id:
                    if not taken:
                        break
                    taken -= 1
                cursor += 1
            self._cursors[session_id] = cursor
            remaining = self.unread(session_id)
            note = (
                f"{remaining} unread {'message' if remaining == 1 else 'messages'} remaining; "
                "call read_messages() again to read the rest."
                if remaining
                else None
            )
            return MessagePage(content, remaining > 0, note)

    async def search(
        self, *, since_step: int | None = None, author: str | None = None, last: int | None = None
    ) -> MessagePage:
        """Return matching messages, own posts included, without marking anything read."""
        async with self._lock:
            found = [
                m
                for m in self._messages
                if (since_step is None or m.step >= since_step)
                and (author is None or m.author_id == author)
            ]
            if last is not None:
                found = found[-last:] if last > 0 else []
            content, taken = self._page(found, newest=True)
            omitted = len(found) - taken
            note = (
                f"{omitted} older matching {'message' if omitted == 1 else 'messages'} "
                "omitted to fit this page; narrow with author, since_step, or last."
                if omitted
                else None
            )
            return MessagePage(content, omitted > 0, note)

    @staticmethod
    def _page(messages: Iterable[Message], *, newest: bool = False) -> tuple[str, int]:
        items: Iterable[Message] = reversed(list(messages)) if newest else messages
        lines: list[str] = []
        length = 0
        for m in items:
            line = f"[{m.sequence} step {m.step} {m.time} by {m.author_id}] {m.text}"
            if lines and length + 1 + len(line) > 40000:
                break
            lines.append(line)
            length += len(line) + bool(length)
        if newest:
            lines.reverse()
        return "\n".join(lines), len(lines)
