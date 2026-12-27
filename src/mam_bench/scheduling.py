"""Concurrent turns with addressed randomness and staged cohorts."""

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Iterable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mam_bench.sessions import AgentSessions


class TurnScheduler:
    """Run the selected cohort first, with independent, replayable random streams."""

    def __init__(self, seed: int) -> None:
        if seed < 0:
            raise ValueError("seed must be nonnegative")
        self.seed = seed
        self._running = False

    def rng(self, step: int, phase: str, agent_id: int, purpose: str) -> np.random.Generator:
        """Create an independent, replayable stream for one named turn slot."""
        if step < 0 or agent_id < 0:
            raise ValueError("step and agent_id must be nonnegative")
        parts = (
            self.seed.to_bytes(max(1, (self.seed.bit_length() + 7) // 8), "big"),
            step.to_bytes(max(1, (step.bit_length() + 7) // 8), "big"),
            phase.encode("utf-8"),
            agent_id.to_bytes(max(1, (agent_id.bit_length() + 7) // 8), "big"),
            purpose.encode("utf-8"),
        )
        digest = hashlib.blake2b(digest_size=16)
        for part in parts:
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
        return np.random.default_rng(int.from_bytes(digest.digest(), "big"))

    async def run(
        self,
        *,
        step: int,
        phase: str,
        selected: Iterable[int],
        ordinary: Iterable[int],
        act: Callable[[int], Awaitable[None]],
        sessions: AgentSessions | None = None,
    ) -> None:
        """Run selected turns, then ordinary, without waiting for claim priority."""
        if self._running:
            raise RuntimeError("scheduler is already running")
        cohorts = [sorted(selected), sorted(ordinary)]
        identities = cohorts[0] + cohorts[1]
        if len(identities) != len(set(identities)):
            raise ValueError("cohorts must contain distinct identities")
        for purpose, cohort in zip(("_order_selected", "_order_ordinary"), cohorts, strict=True):
            self.rng(step, phase, 0, purpose).shuffle(cohort)
        self._running = True
        try:
            if sessions and cohorts[0]:
                await sessions.begin(step + 1)
            await _run_cohort(cohorts[0], sessions.run if sessions else act)
            await _run_cohort(cohorts[1], act)
        finally:
            self._running = False


async def _run_cohort(ids: list[int], act: Callable[[int], Awaitable[None]]) -> None:
    tasks = [asyncio.ensure_future(act(i)) for i in ids]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        # Propagate the original failure only after every peer has released its turn.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
