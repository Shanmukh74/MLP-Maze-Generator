"""Multi-layer perceptron for maze navigation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from maze import DIRS, Maze, Position, local_features

INPUT_SIZE = 9
NUM_ACTIONS = 4


class MazeMLP(nn.Module):
    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_SIZE, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, NUM_ACTIONS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class MLPSolver:
    model: MazeMLP = field(default_factory=MazeMLP)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    trained: bool = False
    loss_history: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.model.to(self.device)

    def predict_action(
        self,
        maze: Maze,
        pos: Position,
        avoid: Optional[set] = None,
    ) -> int:
        feats = torch.tensor([local_features(maze, pos)], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.model(feats)
            probs = F.softmax(logits, dim=-1).squeeze().tolist()

        ranked = sorted(range(NUM_ACTIONS), key=lambda i: probs[i], reverse=True)
        avoid = avoid or set()
        for action in ranked:
            dr, dc = DIRS[action]
            nxt = (pos[0] + dr, pos[1] + dc)
            if maze.is_free(*nxt) and nxt not in avoid:
                return action

        for action in ranked:
            dr, dc = DIRS[action]
            nxt = (pos[0] + dr, pos[1] + dc)
            if maze.is_free(*nxt):
                return action
        return ranked[0]

    def solve(
        self, maze: Maze, max_steps: Optional[int] = None
    ) -> Tuple[List[Position], List[int], bool]:
        """Navigate maze using the MLP. Returns path, actions, reached_goal."""
        limit = max_steps or maze.width * maze.height * 3
        path: List[Position] = [maze.start]
        actions: List[int] = []
        pos = maze.start
        recent: List[Position] = []

        for _ in range(limit):
            if pos == maze.goal:
                return path, actions, True

            avoid = set(recent[-6:])
            action = self.predict_action(maze, pos, avoid=avoid)
            dr, dc = DIRS[action]
            nr, nc = pos[0] + dr, pos[1] + dc
            if not maze.is_free(nr, nc):
                break

            nxt = (nr, nc)
            actions.append(action)
            path.append(nxt)
            recent.append(nxt)
            pos = nxt

        return path, actions, pos == maze.goal
