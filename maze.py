"""Maze generation and grid utilities."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

Position = Tuple[int, int]
Direction = Tuple[int, int]

DIRS: List[Direction] = [(0, -1), (1, 0), (0, 1), (-1, 0)]
DIR_NAMES = ["up", "right", "down", "left"]


@dataclass
class Maze:
    width: int
    height: int
    grid: List[List[int]]
    start: Position
    goal: Position

    @property
    def shape(self) -> Tuple[int, int]:
        return self.height, self.width

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def is_wall(self, row: int, col: int) -> bool:
        return self.grid[row][col] == 1

    def is_free(self, row: int, col: int) -> bool:
        return self.in_bounds(row, col) and not self.is_wall(row, col)

    def neighbors(self, row: int, col: int) -> List[Position]:
        result: List[Position] = []
        for dr, dc in DIRS:
            nr, nc = row + dr, col + dc
            if self.is_free(nr, nc):
                result.append((nr, nc))
        return result

    def copy(self) -> "Maze":
        return Maze(
            self.width,
            self.height,
            [row[:] for row in self.grid],
            self.start,
            self.goal,
        )


def generate_maze(width: int, height: int, seed: Optional[int] = None) -> Maze:
    """Generate a perfect maze using recursive backtracking."""
    if seed is not None:
        random.seed(seed)

    # Work on odd-sized cell grid; walls are 1, paths are 0.
    grid = [[1 for _ in range(width)] for _ in range(height)]

    def carve(row: int, col: int) -> None:
        grid[row][col] = 0
        directions = DIRS[:]
        random.shuffle(directions)
        for dr, dc in directions:
            nr, nc = row + dr * 2, col + dc * 2
            if 0 < nr < height - 1 and 0 < nc < width - 1 and grid[nr][nc] == 1:
                grid[row + dr][col + dc] = 0
                carve(nr, nc)

    carve(1, 1)
    start = (1, 1)
    goal = (height - 2, width - 2)
    grid[start[0]][start[1]] = 0
    grid[goal[0]][goal[1]] = 0
    return Maze(width, height, grid, start, goal)


def local_features(maze: Maze, pos: Position) -> List[float]:
    """Sensor features for the MLP: walls, goal vector, and normalized position."""
    row, col = pos
    goal_r, goal_c = maze.goal
    features: List[float] = []

    for dr, dc in DIRS:
        nr, nc = row + dr, col + dc
        features.append(1.0 if maze.is_wall(nr, nc) or not maze.in_bounds(nr, nc) else 0.0)

    d_row = (goal_r - row) / max(maze.height, 1)
    d_col = (goal_c - col) / max(maze.width, 1)
    dist = ((goal_r - row) ** 2 + (goal_c - col) ** 2) ** 0.5
    max_dist = (maze.height ** 2 + maze.width ** 2) ** 0.5
    features.extend([d_row, d_col, dist / max(max_dist, 1)])
    features.extend([row / max(maze.height, 1), col / max(maze.width, 1)])
    return features
