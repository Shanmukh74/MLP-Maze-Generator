"""Attractive Pygame UI for the MLP Maze Solver."""

from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pygame
import torch
import torch.nn.functional as F

from maze import DIRS, Maze, generate_maze, local_features
from mlp_solver import MLPSolver
from pathfinder import bfs_shortest_path
from trainer import train_mlp

# ── Palette ──────────────────────────────────────────────────────────────────
BG_TOP = (15, 12, 35)
BG_BOTTOM = (28, 22, 58)
PANEL_BG = (22, 18, 48)
PANEL_BORDER = (90, 70, 180)
WALL = (55, 45, 95)
PATH = (30, 26, 58)
START = (46, 213, 115)
GOAL = (255, 107, 129)
AGENT = (80, 200, 255)
AGENT_GLOW = (80, 200, 255, 80)
BFS_TRAIL = (255, 200, 80)
MLP_TRAIL = (120, 220, 255)
MANUAL_TRAIL = (255, 165, 50)
MANUAL_PLAYER = (255, 230, 100)
HINT_COLOR = (160, 120, 255)
SOLUTION_COLOR = (255, 210, 90)
MLP_ARROW = (100, 220, 255)
TEXT = (235, 230, 255)
TEXT_DIM = (160, 150, 200)
ACCENT = (140, 100, 255)
BTN = (70, 55, 140)
BTN_HOVER = (100, 75, 190)
BTN_ACTIVE = (50, 40, 110)
BTN_ON = (90, 60, 160)
SUCCESS = (80, 230, 150)
FAIL = (255, 100, 120)

WINDOW_W, WINDOW_H = 1220, 820
PANEL_W = 360
MAZE_AREA_W = WINDOW_W - PANEL_W - 40
MAZE_AREA_H = WINDOW_H - 100
FPS = 60

DIFFICULTIES = {"Easy": 15, "Medium": 19, "Hard": 23, "Expert": 27}
SPEED_PRESETS = {"Slow": 0.18, "Normal": 0.08, "Fast": 0.03, "Instant": 0.0}

KEY_TO_DIR = {
    pygame.K_UP: 0, pygame.K_w: 0,
    pygame.K_RIGHT: 1, pygame.K_d: 1,
    pygame.K_DOWN: 2, pygame.K_s: 2,
    pygame.K_LEFT: 3, pygame.K_a: 3,
}


@dataclass
class Button:
    rect: pygame.Rect
    label: str
    action: str
    enabled: bool = True
    toggled: bool = False

    def draw(self, surf: pygame.Surface, font: pygame.font.Font, mouse_pos: Tuple[int, int]) -> None:
        hover = self.enabled and self.rect.collidepoint(mouse_pos)
        if self.toggled:
            color = BTN_ON
        elif hover:
            color = BTN_HOVER
        elif not self.enabled:
            color = BTN_ACTIVE
        else:
            color = BTN
        pygame.draw.rect(surf, color, self.rect, border_radius=8)
        pygame.draw.rect(surf, PANEL_BORDER, self.rect, 2, border_radius=8)
        text = font.render(self.label, True, TEXT if self.enabled else TEXT_DIM)
        surf.blit(text, text.get_rect(center=self.rect.center))


@dataclass
class GameStats:
    manual_steps: int = 0
    manual_time: float = 0.0
    manual_won: bool = False
    bfs_steps: int = 0
    mlp_steps: int = 0
    mlp_reached: bool = False
    best_steps: Optional[int] = None
    best_time: Optional[float] = None


class MazeApp:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("MLP Maze Solver — Play, Train & Compare")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock = pygame.time.Clock()
        self.font_lg = pygame.font.SysFont("segoeui", 24, bold=True)
        self.font_md = pygame.font.SysFont("segoeui", 16)
        self.font_sm = pygame.font.SysFont("consolas", 13)
        self.font_xs = pygame.font.SysFont("consolas", 11)

        self.difficulty = "Medium"
        self.maze: Maze = generate_maze(DIFFICULTIES[self.difficulty], DIFFICULTIES[self.difficulty])
        self.solver = MLPSolver()
        self.cell_size = self._calc_cell_size()
        self.stats = GameStats()

        # Animation state
        self.anim_path: List[Tuple[int, int]] = []
        self.anim_index = 0
        self.anim_timer = 0.0
        self.anim_speed = SPEED_PRESETS["Normal"]
        self.anim_mode = ""
        self.anim_done = False
        self.anim_paused = False

        # Manual play state
        self.manual_active = False
        self.player_pos = self.maze.start
        self.player_path: List[Tuple[int, int]] = [self.maze.start]
        self.manual_start_time: Optional[float] = None
        self.manual_elapsed = 0.0

        # Overlays
        self.show_hint = False
        self.show_solution = False
        self.show_mlp_arrows = False
        self.cached_bfs_path: Optional[List[Tuple[int, int]]] = None

        self.status_msg = "Click Play Manual or train the MLP!"
        self.training = False
        self.train_progress = ""
        self.particles: List[dict] = []
        self.compare_lines: List[str] = []

        self.buttons = self._make_buttons()

    def _calc_cell_size(self) -> int:
        h, w = self.maze.shape
        return max(10, min(MAZE_AREA_W // w, MAZE_AREA_H // h))

    def _make_buttons(self) -> List[Button]:
        x = WINDOW_W - PANEL_W + 14
        col_w = (PANEL_W - 38) // 2
        gap = 8
        rows = [
            [("New Maze", "new"), (f"Size: {self.difficulty}", "difficulty")],
            [("Play Manual", "manual"), ("Stop Play", "stop_manual")],
            [("Undo (U)", "undo"), ("Reset (R)", "reset_player")],
            [("Train MLP", "train", 2)],
            [("Solve BFS", "bfs"), ("Solve MLP", "mlp")],
            [("Hint (H)", "hint"), ("Solution (O)", "solution")],
            [("MLP Arrows", "mlp_arrows"), (f"Speed: Normal", "speed")],
            [("Compare", "compare"), ("Reset View", "reset")],
        ]
        buttons: List[Button] = []
        y = 108
        for row in rows:
            cx = x
            for item in row:
                label, action = item[0], item[1]
                span = item[2] if len(item) > 2 else 1
                w = col_w * span + gap * (span - 1) if span > 1 else col_w
                buttons.append(Button(pygame.Rect(cx, y, w, 34), label, action))
                cx += w + gap
            y += 40
        return buttons

    def _refresh_button_labels(self) -> None:
        for btn in self.buttons:
            if btn.action == "difficulty":
                btn.label = f"Size: {self.difficulty}"
            elif btn.action == "speed":
                name = next(k for k, v in SPEED_PRESETS.items() if v == self.anim_speed)
                btn.label = f"Speed: {name}"
            elif btn.action == "manual":
                btn.toggled = self.manual_active
            elif btn.action == "hint":
                btn.toggled = self.show_hint
            elif btn.action == "solution":
                btn.toggled = self.show_solution
            elif btn.action == "mlp_arrows":
                btn.toggled = self.show_mlp_arrows

    def _invalidate_bfs_cache(self) -> None:
        self.cached_bfs_path = None

    def _get_bfs_path(self) -> Optional[List[Tuple[int, int]]]:
        if self.cached_bfs_path is None:
            self.cached_bfs_path = bfs_shortest_path(self.maze)
        return self.cached_bfs_path

    def _maze_origin(self) -> Tuple[int, int]:
        h, w = self.maze.shape
        total_w = w * self.cell_size
        total_h = h * self.cell_size
        ox = 20 + (MAZE_AREA_W - total_w) // 2
        oy = 70 + (MAZE_AREA_H - total_h) // 2
        return ox, oy

    def _cell_rect(self, row: int, col: int) -> pygame.Rect:
        ox, oy = self._maze_origin()
        return pygame.Rect(ox + col * self.cell_size, oy + row * self.cell_size, self.cell_size, self.cell_size)

    def _draw_background(self) -> None:
        for y in range(WINDOW_H):
            t = y / WINDOW_H
            r = int(BG_TOP[0] * (1 - t) + BG_BOTTOM[0] * t)
            g = int(BG_TOP[1] * (1 - t) + BG_BOTTOM[1] * t)
            b = int(BG_TOP[2] * (1 - t) + BG_BOTTOM[2] * t)
            pygame.draw.line(self.screen, (r, g, b), (0, y), (WINDOW_W, y))

    def _draw_panel(self) -> None:
        panel = pygame.Rect(WINDOW_W - PANEL_W, 0, PANEL_W, WINDOW_H)
        pygame.draw.rect(self.screen, PANEL_BG, panel)
        pygame.draw.line(self.screen, PANEL_BORDER, (WINDOW_W - PANEL_W, 0), (WINDOW_W - PANEL_W, WINDOW_H), 2)

        px = WINDOW_W - PANEL_W + 16
        self.screen.blit(self.font_lg.render("MLP Maze Lab", True, ACCENT), (px, 18))
        self.screen.blit(self.font_xs.render("Play · Train · Compare", True, TEXT_DIM), (px, 46))

        # Live stats box
        sy = 378
        box = pygame.Rect(px, sy, PANEL_W - 32, 130)
        pygame.draw.rect(self.screen, (18, 14, 40), box, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, box, 1, border_radius=8)
        self.screen.blit(self.font_sm.render("Session Stats", True, ACCENT), (px + 10, sy + 8))

        bfs = self._get_bfs_path()
        optimal = len(bfs) - 1 if bfs else 0
        lines = [
            f"Optimal (BFS): {optimal} steps",
            f"Your steps: {self.stats.manual_steps if self.manual_active or self.stats.manual_won else '-'}",
            f"Your time: {self._fmt_time(self.manual_elapsed if self.manual_active else self.stats.manual_time)}",
            f"MLP steps: {self.stats.mlp_steps if self.stats.mlp_steps else '-'}",
        ]
        if self.stats.best_steps is not None:
            lines.append(f"Best run: {self.stats.best_steps} steps")
        for i, line in enumerate(lines):
            self.screen.blit(self.font_xs.render(line, True, TEXT_DIM), (px + 10, sy + 30 + i * 18))

        # Compare results
        if self.compare_lines:
            cy = sy + 138
            cbox = pygame.Rect(px, cy, PANEL_W - 32, min(90, 18 + len(self.compare_lines) * 16))
            pygame.draw.rect(self.screen, (18, 14, 40), cbox, border_radius=8)
            pygame.draw.rect(self.screen, ACCENT, cbox, 1, border_radius=8)
            self.screen.blit(self.font_xs.render("Comparison", True, ACCENT), (px + 10, cy + 6))
            for i, line in enumerate(self.compare_lines[:4]):
                color = SUCCESS if "Win" in line or "beat" in line.lower() else TEXT_DIM
                self.screen.blit(self.font_xs.render(line, True, color), (px + 10, cy + 24 + i * 16))

        # Loss chart
        if len(self.solver.loss_history) > 1:
            self._draw_loss_chart(px, 620, PANEL_W - 32, 90)

        # Controls help
        help_y = WINDOW_H - 118
        self.screen.blit(self.font_xs.render("Controls", True, TEXT_DIM), (px, help_y))
        hints = ["WASD / Arrows — move", "U undo · R reset · H hint", "O solution · Space pause"]
        for i, h in enumerate(hints):
            self.screen.blit(self.font_xs.render(h, True, (120, 110, 160)), (px, help_y + 16 + i * 14))

        # Status
        status_rect = pygame.Rect(px, WINDOW_H - 52, PANEL_W - 32, 42)
        pygame.draw.rect(self.screen, (18, 14, 40), status_rect, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, status_rect, 1, border_radius=8)
        wrapped = self._wrap_text(self.status_msg, self.font_xs, PANEL_W - 48)
        for i, line in enumerate(wrapped[:2]):
            self.screen.blit(self.font_xs.render(line, True, TEXT), (px + 8, WINDOW_H - 46 + i * 14))

        if self.training:
            self.screen.blit(self.font_xs.render(self.train_progress, True, ACCENT), (px, 358))

    def _fmt_time(self, seconds: float) -> str:
        if seconds <= 0:
            return "-"
        m, s = divmod(int(seconds), 60)
        return f"{m:02d}:{s:02d}" if m else f"{s:.1f}s"

    def _draw_loss_chart(self, x: int, y: int, w: int, h: int) -> None:
        pygame.draw.rect(self.screen, (18, 14, 40), (x, y, w, h), border_radius=6)
        pygame.draw.rect(self.screen, PANEL_BORDER, (x, y, w, h), 1, border_radius=6)
        self.screen.blit(self.font_xs.render("Training Loss", True, TEXT_DIM), (x + 8, y + 4))
        data = self.solver.loss_history
        if len(data) < 2:
            return
        lo, hi = min(data), max(data)
        span = hi - lo if hi > lo else 1.0
        pts = []
        for i, v in enumerate(data):
            px = x + 8 + i * (w - 16) / max(len(data) - 1, 1)
            py = y + h - 8 - (v - lo) / span * (h - 24)
            pts.append((px, py))
        if len(pts) >= 2:
            pygame.draw.lines(self.screen, ACCENT, False, pts, 2)

    def _wrap_text(self, text: str, font: pygame.font.Font, max_w: int) -> List[str]:
        words = text.split()
        lines: List[str] = []
        cur = ""
        for word in words:
            test = f"{cur} {word}".strip()
            if font.size(test)[0] <= max_w:
                cur = test
            else:
                if cur:
                    lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines or [text]

    def _draw_overlay_path(self, path: List[Tuple[int, int]], color: Tuple[int, int, int], alpha: int) -> None:
        surf = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        for i in range(1, len(path)):
            r, c = path[i]
            rect = self._cell_rect(r, c).inflate(-8, -8)
            pygame.draw.rect(surf, (*color, alpha), rect, border_radius=4)
        self.screen.blit(surf, (0, 0))

    def _draw_mlp_arrows(self, pos: Tuple[int, int]) -> None:
        if not self.solver.trained:
            return

        feats = torch.tensor([local_features(self.maze, pos)], dtype=torch.float32)
        with torch.no_grad():
            probs = F.softmax(self.solver.model(feats), dim=-1).squeeze().tolist()

        rect = self._cell_rect(*pos)
        cx, cy = rect.center
        for idx, (dr, dc) in enumerate(DIRS):
            pr = probs[idx]
            if pr < 0.08:
                continue
            nr, nc = pos[0] + dr, pos[1] + dc
            if not self.maze.is_free(nr, nc):
                continue
            nrect = self._cell_rect(nr, nc)
            nx, ny = nrect.center
            dx, dy = nx - cx, ny - cy
            length = math.hypot(dx, dy)
            if length < 1:
                continue
            ux, uy = dx / length, dy / length
            tip = (int(cx + ux * length * 0.32), int(cy + uy * length * 0.32))
            alpha = int(80 + pr * 175)
            pygame.draw.line(self.screen, (*MLP_ARROW[:3],), tip, (cx, cy), max(1, int(2 * pr * 4)))
            angle = math.atan2(dy, dx)
            for sign in (-1, 1):
                a = angle + sign * 2.5
                end = (int(tip[0] - math.cos(a) * 6), int(tip[1] - math.sin(a) * 6))
                pygame.draw.line(self.screen, MLP_ARROW, tip, end, 2)

    def _draw_maze(self) -> None:
        h, w = self.maze.shape
        ox, oy = self._maze_origin()
        total = pygame.Rect(ox - 4, oy - 4, w * self.cell_size + 8, h * self.cell_size + 8)
        pygame.draw.rect(self.screen, (12, 10, 30), total, border_radius=12)
        pygame.draw.rect(self.screen, PANEL_BORDER, total, 2, border_radius=12)

        for row in range(h):
            for col in range(w):
                rect = self._cell_rect(row, col)
                inner = rect.inflate(-1, -1)
                if self.maze.is_wall(row, col):
                    pygame.draw.rect(self.screen, WALL, inner, border_radius=3)
                else:
                    pygame.draw.rect(self.screen, PATH, inner, border_radius=2)

        # Solution / hint overlays
        bfs = self._get_bfs_path()
        if bfs:
            if self.show_solution:
                self._draw_overlay_path(bfs, SOLUTION_COLOR, 90)
            elif self.show_hint:
                self._draw_overlay_path(bfs, HINT_COLOR, 45)

        sr, sc = self.maze.start
        gr, gc = self.maze.goal
        pygame.draw.rect(self.screen, START, self._cell_rect(sr, sc).inflate(-4, -4), border_radius=6)
        pygame.draw.rect(self.screen, GOAL, self._cell_rect(gr, gc).inflate(-4, -4), border_radius=6)

        # Manual trail
        if self.manual_active or self.stats.manual_won:
            for i in range(1, len(self.player_path)):
                r, c = self.player_path[i]
                pygame.draw.rect(self.screen, MANUAL_TRAIL, self._cell_rect(r, c).inflate(-6, -6), border_radius=4)

        # Auto-solver trail
        if self.anim_path and self.anim_index > 0 and not self.manual_active:
            color = BFS_TRAIL if self.anim_mode == "bfs" else MLP_TRAIL
            for i in range(1, min(self.anim_index + 1, len(self.anim_path))):
                r, c = self.anim_path[i]
                pygame.draw.rect(self.screen, color, self._cell_rect(r, c).inflate(-6, -6), border_radius=4)

        # MLP prediction arrows at player or animated agent
        if self.show_mlp_arrows and self.solver.trained:
            arrow_pos = self.player_pos if self.manual_active else (
                self.anim_path[self.anim_index] if self.anim_path else self.maze.start
            )
            self._draw_mlp_arrows(arrow_pos)

        # Draw agent
        agent_pos = None
        agent_color = AGENT
        if self.manual_active or (self.stats.manual_won and not self.anim_path):
            agent_pos = self.player_pos
            agent_color = MANUAL_PLAYER
        elif self.anim_path and 0 <= self.anim_index < len(self.anim_path):
            agent_pos = self.anim_path[self.anim_index]

        if agent_pos:
            center = self._cell_rect(*agent_pos).center
            pulse = 1.0 + 0.12 * math.sin(pygame.time.get_ticks() / 200)
            radius = int(self.cell_size * 0.35 * pulse)
            glow_surf = pygame.Surface((radius * 4, radius * 4), pygame.SRCALPHA)
            glow_color = (*agent_color[:3], 80)
            pygame.draw.circle(glow_surf, glow_color, (radius * 2, radius * 2), radius * 2)
            self.screen.blit(glow_surf, (center[0] - radius * 2, center[1] - radius * 2))
            pygame.draw.circle(self.screen, agent_color, center, radius)

        for p in self.particles:
            alpha = max(0, min(255, int(p["life"] * 255)))
            s = pygame.Surface((6, 6), pygame.SRCALPHA)
            s.fill((*p["color"], alpha))
            self.screen.blit(s, (int(p["x"]), int(p["y"])))

        # Header bar on maze side
        mode = "MANUAL" if self.manual_active else (self.anim_mode.upper() if self.anim_mode else "IDLE")
        if self.anim_paused:
            mode += " (PAUSED)"
        self.screen.blit(self.font_md.render("Neural Maze Navigator", True, TEXT), (24, 20))
        self.screen.blit(self.font_sm.render(f"Mode: {mode}", True, TEXT_DIM), (24, 46))
        if self.manual_active:
            timer = self._fmt_time(self.manual_elapsed)
            self.screen.blit(self.font_sm.render(f"Steps: {self.stats.manual_steps}  Time: {timer}", True, ACCENT), (24, 66))

    def _spawn_particles(self, pos: Tuple[int, int]) -> None:
        ox, oy = self._maze_origin()
        cx = ox + pos[1] * self.cell_size + self.cell_size // 2
        cy = oy + pos[0] * self.cell_size + self.cell_size // 2
        colors = [START, GOAL, ACCENT, AGENT, MANUAL_PLAYER]
        for _ in range(35):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(1, 5)
            self.particles.append({
                "x": cx, "y": cy,
                "vx": math.cos(angle) * speed,
                "vy": math.sin(angle) * speed,
                "life": 1.0,
                "color": random.choice(colors),
            })

    def _update_particles(self, dt: float) -> None:
        self.particles = [
            {**p, "x": p["x"] + p["vx"], "y": p["y"] + p["vy"], "life": p["life"] - dt * 0.8}
            for p in self.particles if p["life"] - dt * 0.8 > 0
        ]

    def _stop_auto_modes(self) -> None:
        self.anim_path = []
        self.anim_index = 0
        self.anim_mode = ""
        self.anim_done = False
        self.anim_paused = False

    def _start_manual(self) -> None:
        self._stop_auto_modes()
        self.manual_active = True
        self.stats.manual_won = False
        self.stats.manual_steps = 0
        self.player_pos = self.maze.start
        self.player_path = [self.maze.start]
        self.manual_start_time = time.perf_counter()
        self.manual_elapsed = 0.0
        self.compare_lines.clear()
        self.status_msg = "Manual mode! Use WASD or arrow keys."

    def _stop_manual(self) -> None:
        self.manual_active = False
        self.manual_start_time = None
        self.status_msg = "Manual mode stopped."

    def _reset_player(self) -> None:
        if not self.manual_active:
            self._start_manual()
            return
        self.player_pos = self.maze.start
        self.player_path = [self.maze.start]
        self.stats.manual_steps = 0
        self.stats.manual_won = False
        self.manual_start_time = time.perf_counter()
        self.manual_elapsed = 0.0
        self.status_msg = "Player reset to start."

    def _undo_move(self) -> None:
        if not self.manual_active or len(self.player_path) <= 1:
            return
        self.player_path.pop()
        self.player_pos = self.player_path[-1]
        self.stats.manual_steps = max(0, self.stats.manual_steps - 1)
        self.stats.manual_won = False

    def _move_player(self, direction: int) -> None:
        if not self.manual_active or self.stats.manual_won:
            return
        dr, dc = DIRS[direction]
        nr, nc = self.player_pos[0] + dr, self.player_pos[1] + dc
        if not self.maze.is_free(nr, nc):
            self.status_msg = "Can't move into a wall!"
            return
        self.player_pos = (nr, nc)
        self.player_path.append(self.player_pos)
        self.stats.manual_steps += 1

        if self.player_pos == self.maze.goal:
            self.stats.manual_won = True
            self.manual_elapsed = time.perf_counter() - (self.manual_start_time or time.perf_counter())
            self.stats.manual_time = self.manual_elapsed
            if self.stats.best_steps is None or self.stats.manual_steps < self.stats.best_steps:
                self.stats.best_steps = self.stats.manual_steps
            if self.stats.best_time is None or self.manual_elapsed < self.stats.best_time:
                self.stats.best_time = self.manual_elapsed
            bfs = self._get_bfs_path()
            optimal = len(bfs) - 1 if bfs else 0
            if self.stats.manual_steps == optimal:
                self.status_msg = f"Perfect! {self.stats.manual_steps} steps in {self._fmt_time(self.manual_elapsed)}"
            else:
                extra = self.stats.manual_steps - optimal
                self.status_msg = f"Goal reached! +{extra} steps vs optimal. Click Compare."
            self._spawn_particles(self.maze.goal)

    def _start_animation(self, path: List[Tuple[int, int]], mode: str, success: bool) -> None:
        self.manual_active = False
        self.manual_start_time = None
        self.anim_path = path
        self.anim_index = 0
        self.anim_timer = 0.0
        self.anim_mode = mode
        self.anim_done = False
        self.anim_paused = False
        self.particles.clear()
        if mode == "mlp":
            self.stats.mlp_steps = len(path) - 1
            self.stats.mlp_reached = success
        if success:
            self.status_msg = f"{mode.upper()} reached goal in {len(path) - 1} steps!"
        else:
            self.status_msg = f"{mode.upper()} could not reach the goal."

    def _on_new_maze(self) -> None:
        size = DIFFICULTIES[self.difficulty]
        self.maze = generate_maze(size, size)
        self.cell_size = self._calc_cell_size()
        self._invalidate_bfs_cache()
        self._stop_auto_modes()
        self.manual_active = False
        self.player_pos = self.maze.start
        self.player_path = [self.maze.start]
        self.stats.manual_steps = 0
        self.stats.manual_won = False
        self.stats.mlp_steps = 0
        self.manual_elapsed = 0.0
        self.manual_start_time = None
        self.particles.clear()
        self.compare_lines.clear()
        self.status_msg = f"New {self.difficulty} maze ({size}x{size}). Play or train!"

    def _cycle_difficulty(self) -> None:
        keys = list(DIFFICULTIES.keys())
        idx = (keys.index(self.difficulty) + 1) % len(keys)
        self.difficulty = keys[idx]
        self._on_new_maze()

    def _cycle_speed(self) -> None:
        keys = list(SPEED_PRESETS.keys())
        cur = next(k for k, v in SPEED_PRESETS.items() if v == self.anim_speed)
        idx = (keys.index(cur) + 1) % len(keys)
        self.anim_speed = SPEED_PRESETS[keys[idx]]
        self.status_msg = f"Animation speed: {keys[idx]}"

    def _on_train(self) -> None:
        if self.training:
            return
        self.training = True
        self.status_msg = "Training MLP on BFS expert paths..."
        self.train_progress = "Starting..."

        def run_training() -> None:
            def prog(epoch: int, total: int, loss: float) -> None:
                self.train_progress = f"Epoch {epoch}/{total}  loss={loss:.4f}"

            try:
                train_mlp(self.solver, num_mazes=150, maze_size=21, epochs=55, progress_cb=prog)
                self.status_msg = "Training complete! Try Solve MLP or MLP Arrows."
            except Exception as exc:
                self.status_msg = f"Training failed: {exc}"
            finally:
                self.training = False
                self.train_progress = ""

        threading.Thread(target=run_training, daemon=True).start()

    def _on_bfs(self) -> None:
        path = self._get_bfs_path()
        if path:
            self.stats.bfs_steps = len(path) - 1
            self._start_animation(path, "bfs", True)
        else:
            self.status_msg = "No BFS path found."

    def _on_mlp(self) -> None:
        if not self.solver.trained:
            self.status_msg = "Train the MLP first!"
            return
        path, _, success = self.solver.solve(self.maze)
        self._start_animation(path, "mlp", success)

    def _on_compare(self) -> None:
        bfs = self._get_bfs_path()
        optimal = len(bfs) - 1 if bfs else 0
        self.stats.bfs_steps = optimal
        lines = [f"BFS optimal: {optimal} steps"]

        if self.stats.manual_won:
            diff = self.stats.manual_steps - optimal
            eff = (optimal / max(self.stats.manual_steps, 1)) * 100
            lines.append(f"You: {self.stats.manual_steps} steps ({self._fmt_time(self.stats.manual_time)})")
            lines.append(f"Efficiency: {eff:.0f}%")
            if diff == 0:
                lines.append("Perfect path — you beat the maze!")
            elif diff > 0:
                lines.append(f"+{diff} extra steps vs optimal")
        else:
            lines.append("You: not finished yet")

        if self.solver.trained:
            if self.stats.mlp_steps:
                md = self.stats.mlp_steps - optimal
                lines.append(f"MLP: {self.stats.mlp_steps} steps ({'OK' if self.stats.mlp_reached else 'fail'})")
                if self.stats.mlp_reached and md == 0:
                    lines.append("MLP found optimal path!")
            else:
                path, _, ok = self.solver.solve(self.maze)
                self.stats.mlp_steps = len(path) - 1
                self.stats.mlp_reached = ok
                lines.append(f"MLP: {self.stats.mlp_steps} steps ({'OK' if ok else 'fail'})")

        self.compare_lines = lines[:5]
        self.status_msg = "Comparison updated."

    def _toggle_hint(self) -> None:
        self.show_hint = not self.show_hint
        if self.show_hint:
            self.show_solution = False
        self.status_msg = f"Hint {'on' if self.show_hint else 'off'}"

    def _toggle_solution(self) -> None:
        self.show_solution = not self.show_solution
        if self.show_solution:
            self.show_hint = False
        self.status_msg = f"Solution {'on' if self.show_solution else 'off'}"

    def _toggle_mlp_arrows(self) -> None:
        self.show_mlp_arrows = not self.show_mlp_arrows
        self.status_msg = f"MLP arrows {'on' if self.show_mlp_arrows else 'off'}"

    def _handle_action(self, action: str) -> None:
        actions = {
            "new": self._on_new_maze,
            "difficulty": self._cycle_difficulty,
            "manual": self._start_manual,
            "stop_manual": self._stop_manual,
            "undo": self._undo_move,
            "reset_player": self._reset_player,
            "train": self._on_train,
            "bfs": self._on_bfs,
            "mlp": self._on_mlp,
            "hint": self._toggle_hint,
            "solution": self._toggle_solution,
            "mlp_arrows": self._toggle_mlp_arrows,
            "speed": self._cycle_speed,
            "compare": self._on_compare,
            "reset": self._reset_view,
        }
        fn = actions.get(action)
        if fn:
            fn()

    def _reset_view(self) -> None:
        self._stop_auto_modes()
        self.show_hint = False
        self.show_solution = False
        self.particles.clear()
        self.compare_lines.clear()
        self.status_msg = "View reset."

    def _update_animation(self, dt: float) -> None:
        if not self.anim_path or self.anim_done or self.anim_paused:
            return
        if self.anim_speed <= 0:
            self.anim_index = len(self.anim_path) - 1
            self.anim_done = True
            if self.anim_path[-1] == self.maze.goal:
                self._spawn_particles(self.maze.goal)
            return
        self.anim_timer += dt
        while self.anim_timer >= self.anim_speed and self.anim_index < len(self.anim_path) - 1:
            self.anim_timer -= self.anim_speed
            self.anim_index += 1
        if self.anim_index >= len(self.anim_path) - 1:
            self.anim_done = True
            if self.anim_path[-1] == self.maze.goal:
                self._spawn_particles(self.maze.goal)

    def _handle_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            if self.manual_active:
                self._stop_manual()
            return
        if key == pygame.K_SPACE:
            if self.anim_path and not self.anim_done:
                self.anim_paused = not self.anim_paused
                self.status_msg = "Animation paused." if self.anim_paused else "Animation resumed."
            return
        if key == pygame.K_u:
            self._undo_move()
            return
        if key == pygame.K_r:
            self._reset_player()
            return
        if key == pygame.K_h:
            self._handle_action("hint")
            return
        if key == pygame.K_o:
            self._handle_action("solution")
            return
        if key in KEY_TO_DIR:
            self._move_player(KEY_TO_DIR[key])

    def run(self) -> None:
        running = True
        while running:
            dt = self.clock.tick(FPS) / 1000.0
            mouse = pygame.mouse.get_pos()

            if self.manual_active and self.manual_start_time and not self.stats.manual_won:
                self.manual_elapsed = time.perf_counter() - self.manual_start_time

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for btn in self.buttons:
                        if btn.enabled and btn.rect.collidepoint(event.pos):
                            self._handle_action(btn.action)
                elif event.type == pygame.KEYDOWN:
                    self._handle_key(event.key)

            for btn in self.buttons:
                btn.enabled = not (btn.action == "train" and self.training)
            self._refresh_button_labels()

            self._update_animation(dt)
            self._update_particles(dt)

            self._draw_background()
            self._draw_maze()
            self._draw_panel()
            for btn in self.buttons:
                btn.draw(self.screen, self.font_md, mouse)

            pygame.display.flip()

        pygame.quit()


def main() -> None:
    app = MazeApp()
    app.run()


if __name__ == "__main__":
    main()
