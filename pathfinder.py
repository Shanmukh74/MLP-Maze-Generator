"""Breadth-first search for optimal maze paths."""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

from maze import DIRS, Maze, Position

Path = List[Position]


def bfs_shortest_path(maze: Maze) -> Optional[Path]:
    """Return shortest path from start to goal, or None if unreachable."""
    start, goal = maze.start, maze.goal
    if start == goal:
        return [start]

    queue: deque[Position] = deque([start])
    parent: Dict[Position, Position] = {}
    visited = {start}

    while queue:
        row, col = queue.popleft()
        if (row, col) == goal:
            path: Path = [goal]
            cur = goal
            while cur != start:
                cur = parent[cur]
                path.append(cur)
            path.reverse()
            return path

        for dr, dc in DIRS:
            nr, nc = row + dr, col + dc
            nxt = (nr, nc)
            if maze.is_free(nr, nc) and nxt not in visited:
                visited.add(nxt)
                parent[nxt] = (row, col)
                queue.append(nxt)

    return None


def path_to_actions(path: Path) -> List[int]:
    """Convert consecutive positions into direction indices."""
    actions: List[int] = []
    for i in range(len(path) - 1):
        r0, c0 = path[i]
        r1, c1 = path[i + 1]
        dr, dc = r1 - r0, c1 - c0
        for idx, (d_r, d_c) in enumerate(DIRS):
            if (d_r, d_c) == (dr, dc):
                actions.append(idx)
                break
    return actions


def optimal_action_field(maze: Maze) -> Dict[Position, int]:
    """For every reachable cell, return the optimal first-step action toward goal."""
    goal = maze.goal
    queue: deque[Position] = deque([goal])
    dist: Dict[Position, int] = {goal: 0}
    field: Dict[Position, int] = {}

    while queue:
        row, col = queue.popleft()
        for dr, dc in DIRS:
            nr, nc = row - dr, col - dc
            nxt = (nr, nc)
            if maze.is_free(nr, nc) and nxt not in dist:
                dist[nxt] = dist[(row, col)] + 1
                for idx, (d_r, d_c) in enumerate(DIRS):
                    if (d_r, d_c) == (dr, dc):
                        field[nxt] = idx
                        break
                queue.append(nxt)

    return field
