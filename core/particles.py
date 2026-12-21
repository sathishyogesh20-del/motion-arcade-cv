"""Bounded confetti and spark particle system for arcade juice effects."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np

CONFETTI_COLORS = (
    (0, 215, 255),    # Gold
    (255, 240, 0),    # Cyan
    (200, 0, 255),    # Magenta
    (90, 255, 120),   # Neon green
    (0, 140, 255),    # Orange
    (255, 120, 180),  # Pink
)


@dataclass
class _Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    size: int
    color: tuple[int, int, int]
    gravity: float
    kind: str  # "confetti" or "spark"
    angle: float = 0.0
    spin: float = 0.0


class ParticleSystem:
    """Lightweight particle emitter with hard caps and dt > 0 safety."""

    def __init__(self, max_particles: int = 450) -> None:
        self.max_particles = max(1, int(max_particles))
        self._particles: list[_Particle] = []

    def __len__(self) -> int:
        return len(self._particles)

    def clear(self) -> None:
        """Remove all active particles immediately."""
        self._particles.clear()

    def _trim_if_needed(self, incoming: int) -> None:
        overflow = (len(self._particles) + incoming) - self.max_particles
        if overflow > 0:
            del self._particles[:overflow]

    def spawn_confetti(self, x: float, y: float, count: int = 28) -> None:
        """Spawn a festive burst of tumbling confetti squares."""
        n = max(0, min(int(count), self.max_particles))
        if n == 0:
            return
        self._trim_if_needed(n)
        for _ in range(n):
            angle = random.uniform(-math.pi * 0.95, -math.pi * 0.05)
            speed = random.uniform(140.0, 420.0)
            max_life = random.uniform(0.65, 1.45)
            self._particles.append(
                _Particle(
                    x=float(x),
                    y=float(y),
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed,
                    life=max_life,
                    max_life=max_life,
                    size=random.randint(4, 8),
                    color=random.choice(CONFETTI_COLORS),
                    gravity=460.0,
                    kind="confetti",
                    angle=random.uniform(0.0, math.tau),
                    spin=random.uniform(-9.0, 9.0),
                )
            )

    def spawn_sparks(
        self,
        x: float,
        y: float,
        count: int = 18,
        color: tuple[int, int, int] = (0, 220, 255),
    ) -> None:
        """Spawn fast radial energy sparks from an impact point."""
        n = max(0, min(int(count), self.max_particles))
        if n == 0:
            return
        self._trim_if_needed(n)
        for _ in range(n):
            angle = random.uniform(0.0, math.tau)
            speed = random.uniform(90.0, 380.0)
            max_life = random.uniform(0.22, 0.58)
            self._particles.append(
                _Particle(
                    x=float(x),
                    y=float(y),
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed,
                    life=max_life,
                    max_life=max_life,
                    size=random.randint(2, 5),
                    color=color,
                    gravity=160.0,
                    kind="spark",
                )
            )

    def update(self, dt: float) -> None:
        """Advance particle physics and drop expired particles."""
        if dt <= 0.0:
            return
        step = min(float(dt), 0.1)
        alive: list[_Particle] = []
        for p in self._particles:
            p.life -= step
            if p.life <= 0.0:
                continue
            p.vy += p.gravity * step
            p.x += p.vx * step
            p.y += p.vy * step
            p.vx *= max(0.0, 1.0 - 0.8 * step)
            p.angle += p.spin * step
            alive.append(p)
        self._particles = alive

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Render all active particles onto frame."""
        if not self._particles:
            return frame

        h, w = frame.shape[:2]
        for p in self._particles:
            ix, iy = int(p.x), int(p.y)
            if ix < -16 or ix > w + 16 or iy < -16 or iy > h + 16:
                continue
            ratio = max(0.0, min(1.0, p.life / p.max_life))
            col = (
                int(p.color[0] * ratio),
                int(p.color[1] * ratio),
                int(p.color[2] * ratio),
            )
            if p.kind == "confetti":
                half = max(2, int(p.size))
                dx = int(math.cos(p.angle) * half)
                dy = int(math.sin(p.angle) * half)
                pts = np.array(
                    [
                        [ix - dx, iy - dy],
                        [ix + dy, iy - dx],
                        [ix + dx, iy + dy],
                        [ix - dy, iy + dx],
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(frame, pts, col, cv2.LINE_AA)
            else:
                tx = int(p.x - p.vx * 0.028)
                ty = int(p.y - p.vy * 0.028)
                cv2.line(frame, (tx, ty), (ix, iy), col, max(1, p.size // 2), cv2.LINE_AA)
                cv2.circle(frame, (ix, iy), max(1, p.size - 1), col, -1, cv2.LINE_AA)
        return frame
