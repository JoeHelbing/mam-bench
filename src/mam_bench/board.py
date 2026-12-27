"""A wrapped square board. Only the mover sees a reservation until settlement."""

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from functools import cache
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

type Coordinate = tuple[int, int]
BoardSize = Annotated[int, Field(strict=True, ge=3, le=255)]


class Occupant(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: int
    location: Coordinate | None


def initial_locations(size: int, count: int, rng: np.random.Generator) -> list[Coordinate]:
    return [divmod(int(i), size) for i in rng.permutation(size**2)[:count]]


class Board:
    def __init__(self, size: int, people: Iterable[Occupant]) -> None:
        self.size = size
        self.people = {person.agent_id: person for person in people}
        self._moves: dict[int, Coordinate] = {}
        self._admitted: set[int] = set()
        self.begin()

    def begin(self) -> None:
        """Freeze occupancy for a phase. Vacated cells reopen only next phase."""
        self._moves.clear()
        self._at = {p.location: i for i, p in self.people.items() if p.location is not None}
        self.available = {divmod(i, self.size) for i in range(self.size**2)} - self._at.keys()

    def place(self, identity: int, destination: Coordinate) -> None:
        """Place a returning occupant before the first turn."""
        self.available.remove(destination)
        self.people[identity].location = destination
        self._at[destination] = identity

    def at(self, point: Coordinate, *, observer: int | None = None) -> int | None:
        identity = self._at.get(point)
        if observer is not None and observer in self._moves:
            if point == self._moves[observer]:
                return observer
            if identity == observer:
                return None
        return identity

    def position(self, identity: int) -> Coordinate:
        location = self._moves.get(identity, self.people[identity].location)
        if location is None:
            raise ValueError("Agent is off the board")
        return location

    @contextmanager
    def turn(self, identity: int) -> Generator[None]:
        self._admitted.add(identity)
        try:
            yield
        finally:
            self._admitted.remove(identity)

    def can_act(self, identity: int) -> bool:
        return identity in self._admitted and self.people[identity].location is not None

    def move(self, identity: int, destination: Coordinate, *, adjacent: bool = False) -> None:
        """Validate and reserve without yielding. Rejection leaves the choice open."""
        if not self.can_act(identity) or identity in self._moves:
            raise ValueError("No move available")
        if not all(0 <= axis < self.size for axis in destination):
            raise ValueError("destination coordinates are outside the board")
        if adjacent and destination not in self.neighborhood(self.position(identity), 1):
            raise ValueError("destination must be adjacent")
        if destination not in self.available:
            raise ValueError("destination is occupied or already claimed this step; choose another")
        self.available.remove(destination)
        self._moves[identity] = destination

    def lock_position(self, identity: int) -> None:
        """Commit to staying if the occupant has not already moved."""
        self._moves[identity] = self.position(identity)

    def settle(self) -> None:
        for identity, destination in self._moves.items():
            self.people[identity].location = destination
        self.begin()

    def neighborhood(self, center: Coordinate, radius: int) -> tuple[Coordinate, ...]:
        return _neighborhood(self.size, center, radius)

    def adjacent_vacancies(self, identity: int) -> tuple[Coordinate, ...]:
        adjacent = self.neighborhood(self.position(identity), 1)
        return tuple(cell for cell in adjacent if cell in self.available)

    def flat_vacancies(self) -> NDArray[np.int64]:
        return np.array(sorted(r * self.size + c for r, c in self.available), dtype=np.int64)

    def distances(self, origin: int, destinations: NDArray[np.int64]) -> NDArray[np.int64]:
        row, column = divmod(origin, self.size)
        dr = np.abs(destinations // self.size - row)
        dc = np.abs(destinations % self.size - column)
        return np.maximum(np.minimum(dr, self.size - dr), np.minimum(dc, self.size - dc))


@cache
def _neighborhood(size: int, center: Coordinate, radius: int) -> tuple[Coordinate, ...]:
    # Stable row-major order preserves the meaning of seeded policy draws.
    return tuple(
        sorted(
            (r, c)
            for r in visible_axis(center[0], radius, size)
            for c in visible_axis(center[1], radius, size)
            if (r, c) != center
        )
    )


def visible_axis(center: int, radius: int, size: int) -> list[int]:
    """Keep wrapped cells in display order, showing each coordinate at most once."""
    start = center - min(radius, size // 2)
    return [(start + i) % size for i in range(min(2 * radius + 1, size))]


def render_map(
    center: tuple[int, int], radius: int, size: int, symbols: dict[tuple[int, int], str]
) -> list[str]:
    """Label a local map with absolute coordinates. Unoccupied cells are dots."""
    rows = visible_axis(center[0], radius, size)
    columns = visible_axis(center[1], radius, size)
    width = max(6, 1 + max(map(len, symbols.values()), default=0))
    header = "    " + "".join(f"{'c' + str(c):>{width}}" for c in columns)
    lines = [header]
    for r in rows:
        cells = ["@" if (r, c) == center else symbols.get((r, c), ".") for c in columns]
        lines.append(f"r{r:<3}" + "".join(f"{cell:>{width}}" for cell in cells))
    return lines
