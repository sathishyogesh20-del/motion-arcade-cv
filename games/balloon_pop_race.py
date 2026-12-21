"""Balloon Pop Race: 2-player rising balloon pop competition with bonus targets."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import cv2
import numpy as np

from core.app import BACK, QUIT, GameContext, countdown, footer_hint, show
from core.draw_utils import (
    CYAN,
    DARK_BG,
    GOLD,
    MAGENTA,
    MUTED_TEXT,
    WHITE,
    draw_panel,
    put_text,
    text_centered,
)
from core.hand_tracker import HandTracker, draw_hand_skeleton
from core.particles import ParticleSystem

ROUND_SECONDS = 30.0
KEY_DEBOUNCE = 0.35
MAX_BALLOONS = 14


@dataclass
class Balloon:
    x: float
    y: float
    vy: float
    radius: int
    owner: int  # 0 = P1, 1 = P2, 2 = GOLD BONUS
    color: tuple[int, int, int]
    points: int
    sway_phase: float
    sway_amp: float


def run(ctx: GameContext, max_duration: float | None = None, skip_countdown: bool = False) -> str | None:
    """Run the Balloon Pop Race 2-player mode."""
    if not skip_countdown:
        if not countdown(ctx, seconds=3, title="BALLOON POP RACE"):
            return BACK

    hand_tracker = HandTracker(num_hands=2)
    particles = ParticleSystem(max_particles=400)

    balloons: list[Balloon] = []
    scores = [0, 0]
    spawn_timer = 0.0
    round_start = time.perf_counter()
    showcase_start = round_start
    last_frame_t = round_start
    last_r_t = -10.0
    last_space_t = -10.0
    finished = False

    def reset_game() -> None:
        nonlocal round_start, spawn_timer, finished
        balloons.clear()
        scores[0], scores[1] = 0, 0
        spawn_timer = 0.0
        particles.clear()
        round_start = time.perf_counter()
        finished = False

    def spawn_balloon(w: int, h: int) -> None:
        roll = random.random()
        if roll < 0.18:
            owner, col, pts, r = 2, GOLD, 3, random.randint(24, 30)
            x = random.uniform(60.0, float(w - 60))
            vy = random.uniform(145.0, 210.0)
        elif roll < 0.59:
            owner, col, pts, r = 0, CYAN, 1, random.randint(30, 42)
            x = random.uniform(55.0, float(w // 2 - 45))
            vy = random.uniform(95.0, 155.0)
        else:
            owner, col, pts, r = 1, MAGENTA, 1, random.randint(30, 42)
            x = random.uniform(float(w // 2 + 45), float(w - 55))
            vy = random.uniform(95.0, 155.0)
        balloons.append(
            Balloon(
                x=x,
                y=float(h + r + 10),
                vy=vy,
                radius=r,
                owner=owner,
                color=col,
                points=pts,
                sway_phase=random.uniform(0.0, math.tau),
                sway_amp=random.uniform(10.0, 26.0),
            )
        )

    try:
        while True:
            frame = ctx.read_frame(mirror=True)
            if frame is None:
                return BACK

            now = time.perf_counter()
            dt = now - last_frame_t
            last_frame_t = now
            dt = max(0.0, min(dt, 0.1))

            if max_duration is not None and (now - showcase_start) >= max_duration:
                return None

            h, w = frame.shape[:2]
            mid_x = w // 2
            elapsed = max(0.0, now - round_start)
            remaining = max(0.0, ROUND_SECONDS - elapsed)
            if remaining <= 0.0:
                finished = True

            draw_panel(frame, 0, 0, w, h, color=(12, 12, 22), alpha=0.22)
            cv2.line(frame, (mid_x, 76), (mid_x, h - 34), (65, 70, 90), 1, cv2.LINE_AA)

            hands = hand_tracker.detect(frame)
            hit_points: list[tuple[int, int, int]] = []  # (x, y, player_id)

            for hand in hands:
                pid = 0 if hand.center[0] < mid_x else 1
                draw_hand_skeleton(frame, hand, line_color=CYAN if pid == 0 else MAGENTA, joint_color=WHITE, thickness=2)
                for tip in ("index", "middle", "wrist"):
                    tx, ty = hand.fingertip(tip)
                    hit_points.append((tx, ty, pid))
                    cv2.circle(frame, (tx, ty), 7, WHITE, -1, cv2.LINE_AA)

            if not finished and dt > 0.0:
                spawn_timer -= dt
                if spawn_timer <= 0.0 and len(balloons) < MAX_BALLOONS:
                    spawn_balloon(w, h)
                    spawn_timer = random.uniform(0.42, 0.78)

                alive: list[Balloon] = []
                for b in balloons:
                    b.y -= b.vy * dt
                    b.sway_phase += dt * 2.4
                    bx = b.x + math.sin(b.sway_phase) * b.sway_amp
                    if b.y + b.radius < 70:
                        continue

                    popped_by: int | None = None
                    for hx, hy, pid in hit_points:
                        if math.hypot(hx - bx, hy - b.y) <= b.radius + 14:
                            if b.owner == 2 or b.owner == pid:
                                popped_by = pid
                                break

                    if popped_by is not None:
                        scores[popped_by] += b.points
                        particles.spawn_confetti(bx, b.y, count=22 if b.owner == 2 else 14)
                        ctx.sounds.play("pop", volume=0.8)
                    else:
                        alive.append(b)
                balloons = alive

            particles.update(dt)

            # Draw balloons
            for b in balloons:
                bx = int(b.x + math.sin(b.sway_phase) * b.sway_amp)
                by = int(b.y)
                cv2.line(frame, (bx, by + b.radius), (bx, by + b.radius + 26), (180, 180, 195), 2, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), b.radius, b.color, -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), b.radius, WHITE, 2, cv2.LINE_AA)
                # Specular shine
                cv2.circle(frame, (bx - b.radius // 3, by - b.radius // 3), max(4, b.radius // 5), WHITE, -1, cv2.LINE_AA)
                if b.owner == 2:
                    text_centered(frame, "+3", by + 7, scale=0.62, color=(20, 20, 25), thickness=2, x_center=bx, shadow=False)

            particles.draw(frame)

            # Header HUD
            draw_panel(frame, 0, 0, w, 74, color=DARK_BG, alpha=0.76)
            text_centered(frame, "BALLOON POP RACE", 30, scale=0.82, color=GOLD, thickness=2)
            tcol = (60, 80, 255) if remaining <= 5.0 and not finished else WHITE
            text_centered(frame, f"{int(math.ceil(remaining)):02d}s", 62, scale=1.0, color=tcol, thickness=3)
            put_text(frame, f"P1: {scores[0]}", (26, 46), scale=0.95, color=CYAN, thickness=2)
            put_text(frame, f"P2: {scores[1]}", (w - 150, 46), scale=0.95, color=MAGENTA, thickness=2)

            if finished:
                draw_panel(frame, w // 2 - 240, h // 2 - 88, w // 2 + 240, h // 2 + 88, color=DARK_BG, alpha=0.88, border_color=GOLD, border_thickness=2, radius=16)
                if scores[0] > scores[1]:
                    headline, hcol = "P1 WINS!", CYAN
                elif scores[1] > scores[0]:
                    headline, hcol = "P2 WINS!", MAGENTA
                else:
                    headline, hcol = "TIE RACE!", GOLD
                text_centered(frame, headline, h // 2 - 22, scale=1.55, color=hcol, thickness=4)
                text_centered(frame, f"P1: {scores[0]}   |   P2: {scores[1]}", h // 2 + 24, scale=0.9, color=WHITE, thickness=2)
                text_centered(frame, "Press SPACE for Rematch  |  R to Restart", h // 2 + 64, scale=0.60, color=MUTED_TEXT, thickness=1)

            footer_hint(frame, "Pop your color + GOLD (+3) balloons!   R: Restart   SPACE: Rematch   ESC: Menu")
            show(ctx, frame)

            sig = ctx.poll_signal()
            if sig == QUIT:
                return QUIT
            if sig == BACK:
                return BACK

            if ctx.key_pressed("r") and (now - last_r_t) >= KEY_DEBOUNCE:
                last_r_t = now
                reset_game()
            elif finished and ctx.key_pressed(" ") and (now - last_space_t) >= KEY_DEBOUNCE:
                last_space_t = now
                reset_game()
    finally:
        hand_tracker.close()
