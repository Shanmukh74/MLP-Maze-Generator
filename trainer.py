"""Train the MLP on BFS expert demonstrations."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from maze import generate_maze, local_features
from mlp_solver import MLPSolver
from pathfinder import optimal_action_field


def collect_training_data(
    num_mazes: int,
    maze_size: int,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate (features, action) pairs from random mazes."""
    xs: List[List[float]] = []
    ys: List[int] = []

    for i in range(num_mazes):
        size = maze_size + (i % 3) * 2
        w = h = size if size % 2 == 1 else size + 1
        maze = generate_maze(w, h, seed=i * 17 + 3)
        field = optimal_action_field(maze)
        if maze.start not in field:
            continue
        for pos, action in field.items():
            xs.append(local_features(maze, pos))
            ys.append(action)
        if progress_cb:
            progress_cb(i + 1, num_mazes)

    if not xs:
        raise RuntimeError("No training samples collected.")

    x_tensor = torch.tensor(xs, dtype=torch.float32)
    y_tensor = torch.tensor(ys, dtype=torch.long)
    return x_tensor, y_tensor


def train_mlp(
    solver: MLPSolver,
    num_mazes: int = 150,
    maze_size: int = 21,
    epochs: int = 60,
    batch_size: int = 128,
    lr: float = 0.001,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
) -> List[float]:
    """Train solver model and return loss history."""
    x_data, y_data = collect_training_data(num_mazes, maze_size)
    dataset = TensorDataset(x_data, y_data)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(solver.model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    solver.model.train()
    solver.loss_history.clear()

    for epoch in range(epochs):
        epoch_loss = 0.0
        batches = 0
        for xb, yb in loader:
            xb = xb.to(solver.device)
            yb = yb.to(solver.device)
            optimizer.zero_grad()
            logits = solver.model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(batches, 1)
        solver.loss_history.append(avg_loss)
        if progress_cb:
            progress_cb(epoch + 1, epochs, avg_loss)

    solver.model.eval()
    solver.trained = True
    return solver.loss_history
