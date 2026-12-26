"""Schelling measurements on the settled board."""

import numpy as np
from numpy.typing import NDArray

from mam_bench.board import Board

from .settings import SchellingSettings

type CellGrid = NDArray[np.uint8]
type Locations = NDArray[np.int64]


class Metrics:
    def __init__(self, settings: SchellingSettings, board: Board) -> None:
        self.settings = settings
        self.types: CellGrid = np.repeat(
            np.array([1, 2], dtype=np.uint8), settings.agent_count // 2
        )
        self.cells: CellGrid = np.zeros((board.size, board.size), dtype=np.uint8)
        self.refresh(board)

    def refresh(self, board: Board) -> None:
        self.locations: Locations = np.array(
            [r * board.size + c for r, c in (board.position(i) for i in range(len(self.types)))],
            dtype=np.int64,
        )
        self.cells.fill(0)
        self.cells.flat[self.locations] = self.types

    def neighbor_counts(self) -> tuple[NDArray[np.int16], NDArray[np.int16]]:
        a = np.zeros(self.cells.shape, dtype=np.int16)
        b = np.zeros(self.cells.shape, dtype=np.int16)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    neighbor = np.roll(self.cells, shift=(-dr, -dc), axis=(0, 1))
                    a += neighbor == 1
                    b += neighbor == 2
        return a, b

    def satisfaction(self) -> NDArray[np.bool_]:
        a, b = self.neighbor_counts()
        total = a + b
        same = np.where(self.cells == 1, a, b)
        return (self.cells != 0) & (
            (total == 0) | (same / np.maximum(total, 1) >= self.settings.tolerance)
        )

    @property
    def homophily(self) -> float:
        """Undirected radius-one edges between the fixed scored identities."""
        scored = np.ones(len(self.types), dtype=np.bool_)
        scored[list(self.settings.controlled_agent_ids)] = False
        grid = np.zeros_like(self.cells)
        grid.flat[self.locations[scored]] = self.types[scored]
        same = total = 0
        for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
            neighbor = np.roll(grid, shift=(-dr, -dc), axis=(0, 1))
            edges = (grid != 0) & (neighbor != 0)
            total += int(np.count_nonzero(edges))
            same += int(np.count_nonzero(edges & (grid == neighbor)))
        if not total:
            raise ValueError("homophily requires a scored edge")
        return same / total

    @property
    def ordinary_satisfaction(self) -> float:
        scored = np.ones(len(self.types), dtype=np.bool_)
        scored[list(self.settings.controlled_agent_ids)] = False
        return float(np.mean(self.satisfaction().flat[self.locations[scored]]))
